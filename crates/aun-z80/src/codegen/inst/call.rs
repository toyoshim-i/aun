use super::super::EmitCtx;
use crate::analysis::z80_sym;
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask, extern_clobber_mask};
use aun_ir::*;

impl<'a> EmitCtx<'a> {
    /// Loads a 2-byte argument into `IX` for an `ExternCall` or `CallIndirect` (`in IX`) without
    /// clobbering any already-loaded caller argument registers (`A`, `BC`, `DE`, `HL`) (#641).
    fn emit_load_ix_arg_for_ext_call(&mut self, arg_val: ValueId, ix_arg_parked: bool) {
        if ix_arg_parked {
            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
        } else if let Some(&(addr, is_u)) = self.const_addrs.get(&arg_val) {
            let imm = self.fmt_addr_imm(addr, is_u);
            emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&imm)).unwrap();
        } else if let Some((sym, off)) = self.rom_addrs.get(&arg_val) {
            if *off == 0 {
                emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(sym)).unwrap();
            } else {
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r16(Reg16::IX),
                    b::offset_arg(b::arg(sym), b::arg(off), false)
                )
                .unwrap();
            }
        } else if let Some(&c) = self.const_vals.get(&arg_val) {
            emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&(c as u16))).unwrap();
        } else if self.val_in_reg.get(&arg_val) == Some(&RegLoc::BC) {
            emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
        } else if self.val_in_reg.get(&arg_val) == Some(&RegLoc::DE) {
            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&arg_val) {
            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::L),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
            )
            .unwrap();
            emit_inst!(
                self.asm,
                Ld,
                b::r8(Reg8::H),
                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false)
            )
            .unwrap();
            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
        } else if let Some(&disp) = self.ix_addrs.get(&arg_val) {
            if disp != 0 {
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::arg(&(disp as i16 as u16))
                )
                .unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
        } else if self.in_inner_ix_region
            && let Some(&disp) = self.outer_ix_addrs.get(&arg_val)
            && let Some(sa) = self.outer_ix_spill_addr
        {
            let sa_mem = self.fmt_ram_mem(sa);
            if disp == 0 {
                emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&sa_mem)).unwrap();
            } else {
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::arg(&(disp as i16 as u16))
                )
                .unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
        } else if let Some(&disp) = self.iy_addrs.get(&arg_val) {
            if disp == 0 {
                emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
            } else {
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                emit_inst!(
                    self.asm,
                    Ld,
                    b::r16(Reg16::DE),
                    b::arg(&(disp as i16 as u16))
                )
                .unwrap();
                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            }
        } else {
            let aa_mem = self.fmt_val_addr_mem(arg_val, 0);
            emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&aa_mem)).unwrap();
        }
    }

    pub(super) fn emit_inst_call(
        &mut self,
        bb_idx: usize,
        inst_idx: usize,
        inst: &IrInst,
    ) -> Result<(), String> {
        match inst {
            IrInst::Call {
                dst,
                func: callee_id,
                args,
                ..
            } => {
                let cidx = *callee_id as usize;
                let callee_fa = &self.analysis.fns[cidx];
                let reg_p1 = callee_fa.uses_reg_param1;
                let reg_p2 = callee_fa.uses_reg_param2;
                let caller_has_matching_ix = self.fa.ix_loop_lockstep.is_some()
                    || self.fa.ix_static_elem.as_ref().is_some_and(|ise| {
                        (ise.hoist_param.is_some() && (!self.opts.check_bounds || ise.len == 0))
                            || ise.hoist_local.is_some()
                    });
                let callee_fast_entry = callee_fa.uses_ix_static_fast_entry(self.opts.check_bounds);
                let callee_only_fast = callee_fa.uses_ix_static_only_fast(self.opts.check_bounds);
                let use_ix_static_fast_call = caller_has_matching_ix
                    && callee_fast_entry
                    && self.fa.ix_static_fast_calls.contains(&(bb_idx, inst_idx));
                let skip_fast_idx_slot: Option<SlotId> = if use_ix_static_fast_call
                    && let Some(c_ise) = callee_fa.ix_static_elem.as_ref()
                    && c_ise.hoist_param_dead_in_body
                {
                    c_ise.hoist_param
                } else {
                    None
                };
                let ix_reg_slot = if callee_fa.ix_in_reg {
                    callee_fa.ix_param_slot
                } else {
                    None
                };
                let ram_start = if reg_p2 {
                    3
                } else if reg_p1 {
                    2
                } else {
                    1
                };
                // Write arguments ram_start..N directly into callee's Uchiguri parameter slots,
                // skipping dead parameter slots (e.g., unused `site: u16` in saturating or
                // unchecked BCD helpers, #566).
                let callee_can_skip_dead_params = {
                    let callee = &self.program.functions[cidx];
                    !callee.blocks.is_empty()
                        && !self.program.naked_bodies.contains_key(&callee.id)
                        && !callee.blocks.iter().any(|bb| {
                            bb.insts
                                .iter()
                                .any(|inst| matches!(inst, IrInst::InlineAsm(_)))
                        })
                };
                let callee_stack_params = &self.program.functions[cidx].fixed_abi_stack_params;
                for (idx, &arg_val) in args.iter().enumerate().skip(ram_start) {
                    if skip_fast_idx_slot == Some(idx as SlotId)
                        || callee_fa.extra_reg_params.iter().any(|&(p, _)| p == idx)
                        || callee_stack_params.contains(&idx)
                    {
                        continue;
                    }
                    let slot_info = {
                        let callee = &self.program.functions[cidx];
                        callee.locals.get(idx).and_then(|p| {
                            if callee_can_skip_dead_params
                                && !callee.blocks.iter().any(|bb| {
                                    bb.insts.iter().any(|inst| {
                                        matches!(
                                            inst,
                                            IrInst::LoadLocal { slot, .. }
                                                | IrInst::AddrLocal { slot, .. }
                                                if *slot == p.id
                                        )
                                    })
                                })
                            {
                                return None;
                            }
                            Some((
                                *self.layout.slot_addrs.get(&(callee.id, p.id))?,
                                self.program.type_size(&p.ty),
                            ))
                        })
                    };
                    if let Some((pa, psz)) = slot_info {
                        let pa_mem = self.fmt_ram_mem(pa);
                        if self.ix_addrs.get(&arg_val) == Some(&0) {
                            emit_inst!(self.asm, Ld, b::arg(&pa_mem), b::r16(Reg16::IX)).unwrap();
                            continue;
                        }
                        match psz {
                            1 => {
                                self.emit_load_a_from(arg_val);
                                emit_inst!(self.asm, Ld, b::arg(&pa_mem), b::r8(Reg8::A)).unwrap();
                            }
                            2 => {
                                self.emit_load_hl_from(arg_val);
                                emit_inst!(self.asm, Ld, b::arg(&pa_mem), b::r16(Reg16::HL))
                                    .unwrap();
                            }
                            4 => {
                                if let Some(&c) = self.const_vals.get(&arg_val) {
                                    self.emit_const32_to(pa, true, c);
                                } else if let Some(&(ptr, len)) = self.const_slices.get(&arg_val) {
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
                            _ => {}
                        }
                    }
                }
                let live_regs = self.fa.reg_alloc.call_live_mask(bb_idx, inst_idx);
                let callee_clob = self
                    .analysis
                    .fn_clobbers
                    .get(cidx)
                    .copied()
                    .unwrap_or(RegMask::BC.union(RegMask::DE));
                let need_save_bc = (live_regs.0 & callee_clob.0 & RegMask::BC.0) != 0;
                let need_save_de = (live_regs.0 & callee_clob.0 & RegMask::DE.0) != 0;
                if need_save_de {
                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                }
                // #627: Classify extra register parameters (`B` / `D`) into direct non-staging
                // buckets (`const`, `(ix+d)`, non-conflicting `val_in_reg`, or direct RAM load via
                // free `A`) and fall back to stack staging (`push af` / `pop hl`) only when a
                // register conflict requires it.
                let mut staged_regs = Vec::new();
                let mut const_regs = Vec::new();
                let mut direct_ix_regs = Vec::new();
                let mut direct_reg_regs: Vec<(RegLoc, RegLoc)> = Vec::new();
                let mut direct_ram_regs: Vec<(RegLoc, ValueId)> = Vec::new();
                let ix_preserved_for_call = ix_reg_slot.is_none() && !use_ix_static_fast_call;
                let p0_sz_call = self.program.functions[cidx]
                    .locals
                    .first()
                    .map(|p| self.program.type_size(&p.ty));
                let a0_uses_a = ix_reg_slot != Some(0)
                    && skip_fast_idx_slot != Some(0)
                    && !args.is_empty()
                    && p0_sz_call == Some(1);
                let a1_write_mask = if reg_p1
                    && ix_reg_slot != Some(1)
                    && skip_fast_idx_slot != Some(1)
                    && args.len() > 1
                {
                    match self.program.functions[cidx]
                        .locals
                        .get(1)
                        .map(|p| self.program.type_size(&p.ty))
                    {
                        Some(1) => RegMask::E,
                        Some(_) => RegMask::DE,
                        None => RegMask::NONE,
                    }
                } else {
                    RegMask::NONE
                };
                let a2_write_mask = if reg_p2 && skip_fast_idx_slot != Some(2) && args.len() > 2 {
                    match self.program.functions[cidx]
                        .locals
                        .get(2)
                        .map(|p| self.program.type_size(&p.ty))
                    {
                        Some(1) => RegMask::C,
                        Some(_) => RegMask::BC,
                        None => RegMask::NONE,
                    }
                } else {
                    RegMask::NONE
                };
                let a0_clob_mask = if ix_reg_slot != Some(0)
                    && skip_fast_idx_slot != Some(0)
                    && p0_sz_call == Some(4)
                {
                    RegMask::DE
                } else {
                    RegMask::NONE
                };
                let ix_clob_mask = if ix_reg_slot == Some(1) {
                    RegMask::DE
                } else {
                    RegMask::NONE
                };
                let early_clob_mask = a1_write_mask
                    .union(a2_write_mask)
                    .union(a0_clob_mask)
                    .union(ix_clob_mask);
                let all_extra_mask = callee_fa
                    .extra_reg_params
                    .iter()
                    .fold(RegMask::NONE, |acc, &(_, r)| acc.union(r.mask()));
                let ix_arg_reg_mask = ix_reg_slot
                    .and_then(|p| args.get(p as usize))
                    .and_then(|v| self.val_in_reg.get(v))
                    .map_or(RegMask::NONE, |r| r.mask());
                let can_defer_a0_for_extra = a0_uses_a
                    && args.first().is_some_and(|&a0| {
                        self.entry_a_val != Some(a0)
                            && !self.val_in_reg.get(&a0).is_some_and(|vr| {
                                vr.mask().intersects(a2_write_mask.union(all_extra_mask))
                            })
                    });
                for &(p, reg) in &callee_fa.extra_reg_params {
                    let Some(&arg) = args.get(p) else {
                        continue;
                    };
                    if let Some(c) = crate::analysis::const_value_of(self.func, arg)
                        .or_else(|| self.const_vals.get(&arg).copied())
                    {
                        const_regs.push((reg, c as u8));
                    } else if ix_preserved_for_call
                        && let Some(&(disp, _)) = self.ix_val_loads.get(&arg)
                    {
                        direct_ix_regs.push((reg, disp));
                    } else if let Some(&vr) = self.val_in_reg.get(&arg) {
                        let other_extra_mask = callee_fa
                            .extra_reg_params
                            .iter()
                            .filter(|&&(op, _)| op != p)
                            .fold(RegMask::NONE, |acc, &(_, r)| acc.union(r.mask()));
                        if !vr.mask().intersects(early_clob_mask)
                            && !vr.mask().intersects(other_extra_mask)
                        {
                            direct_reg_regs.push((reg, vr));
                        } else {
                            staged_regs.push((reg, arg));
                        }
                    } else if self.entry_a_val != Some(arg)
                        && !self.ix_val_loads.contains_key(&arg)
                        && (!a0_uses_a
                            || (can_defer_a0_for_extra && !ix_arg_reg_mask.intersects(reg.mask())))
                    {
                        direct_ram_regs.push((reg, arg));
                    } else {
                        staged_regs.push((reg, arg));
                    }
                }
                let direct_ram_mask = direct_ram_regs
                    .iter()
                    .fold(RegMask::NONE, |acc, &(r, _)| acc.union(r.mask()));
                let will_save_ix = ix_reg_slot.is_some_and(|p| {
                    args.get(p as usize)
                        .is_some_and(|ix_arg| self.ix_addrs.get(ix_arg) != Some(&0))
                }) && self.fa.uses_ix();
                let bc_saved_early =
                    need_save_bc && (!staged_regs.is_empty() || !callee_stack_params.is_empty());
                if bc_saved_early {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                }
                if !callee_stack_params.is_empty() {
                    for &p_idx in callee_stack_params.iter().rev() {
                        if let Some(&arg_val) = args.get(p_idx)
                            && let Some(p) = self.program.functions[cidx].locals.get(p_idx)
                        {
                            let psz = self.program.type_size(&p.ty);
                            match psz {
                                1 => {
                                    self.emit_load_a_from(arg_val);
                                    emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                                    emit_inst!(self.asm, Inc, b::r16(Reg16::SP)).unwrap();
                                }
                                2 => {
                                    if self.ix_addrs.get(&arg_val) == Some(&0) {
                                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                    } else {
                                        self.emit_load_hl_from(arg_val);
                                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    }
                                }
                                4 => {
                                    self.emit_load_hlde_from(arg_val);
                                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                                }
                                _ => {}
                            }
                        }
                    }
                }
                let ix_saved_early = will_save_ix && !staged_regs.is_empty();
                if ix_saved_early {
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                }
                for &(_, arg) in &staged_regs {
                    self.emit_load_a_from(arg);
                    emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                }
                // Pass argument 1 in E (1-byte) or DE (2-byte) when eligible and not passed in IX
                if reg_p1
                    && ix_reg_slot != Some(1)
                    && skip_fast_idx_slot != Some(1)
                    && let Some(&a1) = args.get(1)
                {
                    let p1_sz = self.program.functions[cidx]
                        .locals
                        .get(1)
                        .map(|p| self.program.type_size(&p.ty));
                    if let Some(sz) = p1_sz {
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
                                        if reg != RegLoc::E {
                                            emit_inst!(
                                                self.asm,
                                                Ld,
                                                b::r8(Reg8::E),
                                                b::arg(&reg.reg8_name())
                                            )
                                            .unwrap();
                                        }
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
                }
                // Pass argument 0 in A (1-byte) or HL (2-byte) when not passed in IX.
                // Defer a 1-byte `a0` load past a 1-byte RAM-spilled `a2` (`ld a, (nn); ld c, a`)
                // whenever `a0` does not live in `A` (`entry_a_val`) or `C`/`BC`, avoiding
                // `push af; ld a, (nn); ld c, a; pop af` and 4-byte `ld bc, (nn)` (#550).
                let mut deferred_a0: Option<ValueId> = None;
                let a2_is_1b_ram = reg_p2
                    && skip_fast_idx_slot != Some(2)
                    && args.get(2).is_some_and(|&a2| {
                        self.program
                            .type_size(&self.program.functions[cidx].locals[2].ty)
                            == 1
                            && !self.const_vals.contains_key(&a2)
                            && !self.val_in_reg.contains_key(&a2)
                            && !self.ix_val_loads.contains_key(&a2)
                    });
                if ix_reg_slot != Some(0)
                    && skip_fast_idx_slot != Some(0)
                    && !callee_stack_params.contains(&0)
                    && let Some(&a0) = args.first()
                {
                    let p0_sz = self.program.functions[cidx]
                        .locals
                        .first()
                        .map(|p| self.program.type_size(&p.ty));
                    if let Some(sz) = p0_sz {
                        if self.ix_addrs.get(&a0) == Some(&0) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        } else {
                            match sz {
                                1 if (a2_is_1b_ram || !direct_ram_regs.is_empty())
                                    && self.entry_a_val != Some(a0)
                                    && !self.val_in_reg.get(&a0).is_some_and(|vr| {
                                        vr.mask().intersects(a2_write_mask.union(direct_ram_mask))
                                    }) =>
                                {
                                    deferred_a0 = Some(a0);
                                }
                                1 => self.emit_load_a_from(a0),
                                2 => self.emit_load_hl_from(a0),
                                4 => self.emit_load_hlde_from(a0),
                                _ => {}
                            }
                        }
                    }
                }
                if need_save_bc && !bc_saved_early {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                }
                // An `IX` argument still held in `BC` must leave it before argument 2 lands in
                // `C` / `BC`. It waits on the stack and is exchanged into `IX` afterwards.
                let ix_arg_parked = reg_p2
                    && skip_fast_idx_slot != Some(2)
                    && args.len() > 2
                    && ix_reg_slot
                        .and_then(|p| args.get(p as usize))
                        .is_some_and(|v| {
                            self.val_in_reg.get(v) == Some(&RegLoc::BC)
                                && !self.const_addrs.contains_key(v)
                                && !self.rom_addrs.contains_key(v)
                                && !self.const_vals.contains_key(v)
                                && !self.ix_addrs.contains_key(v)
                                && !(self.in_inner_ix_region
                                    && self.outer_ix_spill_addr.is_some()
                                    && self.outer_ix_addrs.contains_key(v))
                        });
                if ix_arg_parked {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                }
                if reg_p2
                    && skip_fast_idx_slot != Some(2)
                    && let Some(&a2) = args.get(2)
                {
                    let p2_sz = self
                        .program
                        .type_size(&self.program.functions[cidx].locals[2].ty);
                    let a0_in_a = deferred_a0.is_none()
                        && ix_reg_slot != Some(0)
                        && skip_fast_idx_slot != Some(0)
                        && self.program.functions[cidx]
                            .locals
                            .first()
                            .is_some_and(|p| self.program.type_size(&p.ty) == 1);
                    if p2_sz == 2 {
                        if self.ix_addrs.get(&a2) == Some(&0) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        } else if let Some(&disp) = self.ix_addrs.get(&a2) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::DE),
                                b::arg(&(disp as i16 as u16))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        } else if self.iy_addrs.get(&a2) == Some(&0) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                        } else if let Some(&disp) = self.iy_addrs.get(&a2) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::DE),
                                b::arg(&(disp as i16 as u16))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        } else if self.in_inner_ix_region
                            && let Some(&disp) = self.outer_ix_addrs.get(&a2)
                            && let Some(sa) = self.outer_ix_spill_addr
                        {
                            let sa_mem = self.fmt_ram_mem(sa);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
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
                            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        } else if let Some(&c) = self.const_vals.get(&a2) {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(c as u16)))
                                .unwrap();
                        } else if let Some(&(addr, is_u)) = self.const_addrs.get(&a2) {
                            let imm = self.fmt_addr_imm(addr, is_u);
                            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&imm)).unwrap();
                        } else if let Some((sym, off)) = self.rom_addrs.get(&a2) {
                            if *off == 0 {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&sym)).unwrap();
                            } else {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r16(Reg16::BC),
                                    b::offset_arg(b::arg(&sym), b::arg(&off), false)
                                )
                                .unwrap();
                            }
                        } else if self.val_in_reg.get(&a2) == Some(&RegLoc::BC) {
                            // already in BC
                        } else if self.val_in_reg.get(&a2) == Some(&RegLoc::DE) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
                        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&a2) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::C),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::B),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                            )
                            .unwrap();
                        } else {
                            let va_mem = self.fmt_val_mem(a2);
                            emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&va_mem)).unwrap();
                        }
                    } else if p2_sz == 1 {
                        if let Some(&c) = self.const_vals.get(&a2) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::arg(&((c & 0xFF) as u8)))
                                .unwrap();
                        } else if let Some(&reg) = self.val_in_reg.get(&a2) {
                            match reg {
                                RegLoc::C | RegLoc::BC => {}
                                RegLoc::B => {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::B))
                                        .unwrap();
                                }
                                RegLoc::D => {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::D))
                                        .unwrap();
                                }
                                RegLoc::E | RegLoc::DE => {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E))
                                        .unwrap();
                                }
                            }
                        } else if let Some(&(disp, _)) = self.ix_val_loads.get(&a2) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::C),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                            )
                            .unwrap();
                        } else {
                            let va_mem = self.fmt_val_mem(a2);
                            if a0_in_a {
                                emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&va_mem)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&va_mem)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                            }
                        }
                    }
                }
                if a0_uses_a && !direct_ram_regs.is_empty() {
                    for &(reg, arg) in &direct_ram_regs {
                        self.emit_load_a_from(arg);
                        emit_inst!(self.asm, Ld, b::arg(&reg.reg8_name()), b::r8(Reg8::A)).unwrap();
                    }
                }
                if let Some(a0) = deferred_a0 {
                    self.emit_load_a_from(a0);
                }
                // Pass shared-IX argument directly in IX (without clobbering already-loaded A/HL, E/DE, or C/BC)
                let mut caller_saved_ix = false;
                if let Some(p) = ix_reg_slot
                    && let Some(&ix_arg) = args.get(p as usize)
                    && self.ix_addrs.get(&ix_arg) != Some(&0)
                {
                    caller_saved_ix = self.fa.uses_ix();
                    if caller_saved_ix && !ix_arg_parked && !ix_saved_early {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                    }
                    if ix_arg_parked {
                        // Swapping leaves the caller's `IX` on the stack when it must survive.
                        if caller_saved_ix && !ix_saved_early {
                            emit_inst!(self.asm, Ex, b::mem(b::r16(Reg16::SP)), b::r16(Reg16::IX))
                                .unwrap();
                        } else {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                    } else if let Some(&(addr, is_u)) = self.const_addrs.get(&ix_arg) {
                        let imm = self.fmt_addr_imm(addr, is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&imm)).unwrap();
                    } else if let Some((sym, off)) = self.rom_addrs.get(&ix_arg) {
                        if *off == 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&sym)).unwrap();
                        } else {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::IX),
                                b::offset_arg(b::arg(&sym), b::arg(&off), false)
                            )
                            .unwrap();
                        }
                    } else if let Some(&c) = self.const_vals.get(&ix_arg) {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&(c as u16))).unwrap();
                    } else if let Some(&disp) = self.ix_addrs.get(&ix_arg) {
                        if p == 0 {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::DE),
                                b::arg(&(disp as i16 as u16))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::DE),
                                b::arg(&(disp as i16 as u16))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Ex, b::mem(b::r16(Reg16::SP)), b::r16(Reg16::HL))
                                .unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                    } else if let Some(&disp) = self.iy_addrs.get(&ix_arg) {
                        if disp == 0 {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else if p == 0 {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            crate::codegen::emit_add_hl_disp_preserve_de(self.asm, disp);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            crate::codegen::emit_add_hl_disp_clobber_de(self.asm, disp);
                            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                    } else if self.in_inner_ix_region
                        && let Some(&disp) = self.outer_ix_addrs.get(&ix_arg)
                        && let Some(sa) = self.outer_ix_spill_addr
                    {
                        let sa_mem = self.fmt_ram_mem(sa);
                        if disp == 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&sa_mem)).unwrap();
                        } else if p == 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                            crate::codegen::emit_add_hl_disp_preserve_de(self.asm, disp);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                            crate::codegen::emit_add_hl_disp_clobber_de(self.asm, disp);
                            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                    } else if self.val_in_reg.get(&ix_arg) == Some(&RegLoc::BC) {
                        // No argument 2 was loaded over `BC` (see `ix_arg_parked`).
                        emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    } else if self.val_in_reg.get(&ix_arg) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&ix_arg) {
                        if p == 0 {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::L),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::H),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                            )
                            .unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::E),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::D),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                            )
                            .unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                    } else {
                        let va_mem = self.fmt_val_mem(ix_arg);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&va_mem)).unwrap();
                    }
                }
                // Neither form disturbs the arguments already in place (`HL` is restored).
                for &(reg, _) in staged_regs.iter().rev() {
                    emit_inst!(self.asm, Ex, b::mem(b::r16(Reg16::SP)), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&reg.reg8_name()), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
                for &(reg, vr) in &direct_reg_regs {
                    if vr != reg {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::arg(&reg.reg8_name()),
                            b::arg(&vr.reg8_name())
                        )
                        .unwrap();
                    }
                }
                if !a0_uses_a && !direct_ram_regs.is_empty() {
                    for &(reg, arg) in &direct_ram_regs {
                        self.emit_load_a_from(arg);
                        emit_inst!(self.asm, Ld, b::arg(&reg.reg8_name()), b::r8(Reg8::A)).unwrap();
                    }
                }
                for &(reg, c) in &const_regs {
                    emit_inst!(self.asm, Ld, b::arg(&reg.reg8_name()), b::arg(&c)).unwrap();
                }
                for &(reg, disp) in &direct_ix_regs {
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::arg(&reg.reg8_name()),
                        b::index_arg(
                            crate::lir::IndexReg::IX,
                            b::arg(&disp.unsigned_abs()),
                            disp < 0
                        )
                    )
                    .unwrap();
                }
                let spill_outer_call_ix = use_ix_static_fast_call && self.in_inner_ix_region;
                if spill_outer_call_ix && let Some(sa) = self.outer_ix_spill_addr {
                    let sa_mem = self.fmt_ram_mem(sa);
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&sa_mem)).unwrap();
                }
                let callee_sym = z80_sym(&self.program.functions[cidx].name);
                let uses_annot = {
                    // Registers the callee may read on entry under the WPO-ABI (param 0 in A/HL/HLDE,
                    // param 1 in E/DE, param 2 in C/BC). Consumed by peephole liveness analysis.
                    let callee = &self.program.functions[cidx];
                    let psz = |i: usize| {
                        if i < args.len() {
                            callee.locals.get(i).map(|p| self.program.type_size(&p.ty))
                        } else {
                            None
                        }
                    };
                    let mut regs: Vec<&str> = Vec::new();
                    if ix_reg_slot != Some(0) && skip_fast_idx_slot != Some(0) {
                        match psz(0) {
                            Some(1) => regs.push("a"),
                            Some(2) => regs.extend(["h", "l"]),
                            Some(4) => regs.extend(["h", "l", "d", "e"]),
                            _ => {}
                        }
                    }
                    if reg_p1 && ix_reg_slot != Some(1) && skip_fast_idx_slot != Some(1) {
                        match psz(1) {
                            Some(1) => regs.push("e"),
                            Some(_) => regs.extend(["d", "e"]),
                            None => {}
                        }
                    }
                    if reg_p2 && ix_reg_slot != Some(2) && skip_fast_idx_slot != Some(2) {
                        match psz(2) {
                            Some(1) => regs.push("c"),
                            Some(_) => regs.extend(["b", "c"]),
                            None => {}
                        }
                    }
                    for &(_, reg) in &callee_fa.extra_reg_params {
                        regs.push(reg.reg8_name());
                    }
                    regs.sort_unstable();
                    regs.dedup();
                    Some(
                        regs.into_iter()
                            .map(|r| crate::lir::Reg8::parse(r).unwrap())
                            .collect(),
                    )
                };
                let caller_in_overlay = self.plan.is_fn_in_overlay(self.func.id as usize);
                let callee_in_overlay = self.plan.is_fn_in_overlay(cidx);
                let resolve_direct_call_sym = |sym: String| -> String {
                    if !callee_in_overlay || caller_in_overlay {
                        return sym;
                    }
                    if let Some(&addr) = self.resolved_overlay_syms.get(&sym) {
                        return format!("0x{addr:04X}");
                    }
                    if self.pass1_placeholders {
                        return format!("0x{:04X}", 0xF001u16.wrapping_add(cidx as u16));
                    }
                    sym
                };
                if use_ix_static_fast_call && !callee_only_fast {
                    let target = resolve_direct_call_sym(format!("{callee_sym}__ix"));
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Call, vec![b::arg(&target)]),
                            uses_annot.clone(),
                            None,
                        )
                        .unwrap();
                } else {
                    let target = resolve_direct_call_sym(callee_sym);
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Call, vec![b::arg(&target)]),
                            uses_annot.clone(),
                            None,
                        )
                        .unwrap();
                }
                if spill_outer_call_ix && self.outer_ix_spill_addr.is_some() {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                if caller_saved_ix {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                if need_save_bc {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                } else {
                    let bc_clob = RegMask(callee_clob.0 & RegMask::BC.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !bc_clob.intersects(vr.mask()));
                }
                if need_save_de {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                } else {
                    let de_clob = RegMask(callee_clob.0 & RegMask::DE.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !de_clob.intersects(vr.mask()));
                }
                if let Some(d) = dst {
                    let ret_sz = self.program.type_size(&self.program.functions[cidx].ret_ty);
                    match ret_sz {
                        1 => self.emit_store_dst_a(*d),
                        2 => self.emit_store_dst_hl(*d),
                        4 => {
                            let da = self.val_addr(*d);
                            self.emit_store_hlde_to(da, true);
                        }
                        _ => {
                            debug_assert!(false, "unexpected non-unit return size {ret_sz}");
                        }
                    }
                }
            }
            IrInst::CallIndirect {
                dst,
                addr,
                args,
                sig: Some(sig_id),
            } => {
                let direct_target = if let Some(&c) = self.const_vals.get(addr) {
                    Some(b::imm(c as u16))
                } else if let Some(&(ca, is_u)) = self.const_addrs.get(addr) {
                    Some(self.fmt_addr_imm(ca, is_u))
                } else if let Some((sym, off)) = self.rom_addrs.get(addr) {
                    if *off == 0 {
                        Some(b::symbol(sym.clone()))
                    } else {
                        Some(b::offset(b::symbol(sym.clone()), i32::from(*off)))
                    }
                } else {
                    None
                };
                let fsig = self.program.fn_ptr_sigs[*sig_id as usize].clone();
                let hl_used_by_param = fsig.params.iter().any(|(_, r)| {
                    matches!(
                        r.to_ascii_lowercase().as_str(),
                        "hl" | "h" | "l" | "hlde" | "dehl"
                    )
                });
                let use_jp_hl = direct_target.is_none() && !hl_used_by_param;
                let use_jp_iy = direct_target.is_none() && !use_jp_hl;
                let save_iy = use_jp_iy
                    && (self.func.is_pub || self.analysis.fns.iter().any(|f| f.uses_iy()));
                if use_jp_hl {
                    self.runtime_needs.jp_hl = true;
                } else if use_jp_iy {
                    self.runtime_needs.jp_iy = true;
                    if save_iy {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                    }
                    self.emit_load_hl_from(*addr);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }

                let live_regs = self.fa.reg_alloc.call_live_mask(bb_idx, inst_idx);
                let ext_clob = crate::regalloc::fn_ptr_clobber_mask(&fsig);
                let need_save_bc = (live_regs.0 & ext_clob.0 & RegMask::BC.0) != 0;
                let need_save_de = (live_regs.0 & ext_clob.0 & RegMask::DE.0) != 0;
                let ix_param: Option<(usize, ValueId)> =
                    args.iter().zip(fsig.params.iter()).enumerate().find_map(
                        |(i, ((arg_val, _), (pty, reg)))| {
                            (self.program.type_size(pty) == 2 && reg.eq_ignore_ascii_case("ix"))
                                .then_some((i, *arg_val))
                        },
                    );
                let ix_param_needs_load =
                    ix_param.is_some_and(|(_, v)| self.ix_addrs.get(&v) != Some(&0));
                let sig_body_clobbers_ix = fsig.clobbers.as_ref().is_some_and(|cs| {
                    cs.iter()
                        .any(|r| crate::regalloc::parse_reg_mask(r).intersects(RegMask::IX))
                }) || fsig.ret.as_ref().is_some_and(|(_, r)| {
                    crate::regalloc::parse_reg_mask(r).intersects(RegMask::IX)
                });
                let need_save_ix = (self.fa.uses_ix() || self.in_inner_ix_region)
                    && (ix_param_needs_load || sig_body_clobbers_ix);
                if need_save_ix {
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                }

                let mut stack_args: Vec<(ValueId, u16)> = Vec::new();
                for ((arg_val, _), (pty, reg)) in args.iter().zip(fsig.params.iter()) {
                    if reg.eq_ignore_ascii_case("stack") {
                        stack_args.push((*arg_val, self.program.type_size(pty)));
                    }
                }
                let has_stack_args = !stack_args.is_empty();
                if has_stack_args {
                    if need_save_de {
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                    }
                    if need_save_bc {
                        emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                    }
                }
                for (arg_val, psz) in stack_args.into_iter().rev() {
                    match psz {
                        1 => {
                            self.emit_load_a_from(arg_val);
                            emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::SP)).unwrap();
                        }
                        2 => {
                            if self.ix_addrs.get(&arg_val) == Some(&0) {
                                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            } else {
                                self.emit_load_hl_from(arg_val);
                                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            }
                        }
                        4 => {
                            self.emit_load_hlde_from(arg_val);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        }
                        _ => {}
                    }
                }

                let mut ix_arg_parked = false;
                if let Some((ix_i, ix_v)) = ix_param
                    && ix_param_needs_load
                    && let Some(&vr) = self.val_in_reg.get(&ix_v)
                    && matches!(vr, RegLoc::BC | RegLoc::DE)
                    && fsig.params.iter().enumerate().any(|(j, (_, reg))| {
                        j != ix_i && crate::regalloc::parse_reg_mask(reg).intersects(vr.mask())
                    })
                {
                    let r16 = if vr == RegLoc::BC {
                        Reg16::BC
                    } else {
                        Reg16::DE
                    };
                    emit_inst!(self.asm, Push, b::r16(r16)).unwrap();
                    ix_arg_parked = true;
                }

                let mut deferred_a: Option<ValueId> = None;
                let mut deferred_hlde: Option<ValueId> = None;
                for ((arg_val, _), (pty, reg)) in args.iter().zip(fsig.params.iter()) {
                    let psz = self.program.type_size(pty);
                    let r = reg.to_ascii_lowercase();
                    if r == "stack" || r == "ix" {
                        continue;
                    }
                    match psz {
                        1 => {
                            if r == "a" {
                                deferred_a = Some(*arg_val);
                            } else if let Some(&c) = self.const_vals.get(arg_val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&((c & 0xFF) as u8)))
                                    .unwrap();
                            } else if let Some(&reg) = self.val_in_reg.get(arg_val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&reg.reg8_name()))
                                    .unwrap();
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(arg_val) {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::arg(&r),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                                )
                                .unwrap();
                            } else {
                                self.emit_load_a_from(*arg_val);
                                emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        2 => {
                            if let Some(&c) = self.const_vals.get(arg_val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&(c as u16))).unwrap();
                            } else if let Some(&(addr_c, is_u)) = self.const_addrs.get(arg_val) {
                                let imm = self.fmt_addr_imm(addr_c, is_u);
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&imm)).unwrap();
                            } else if let Some((sym, off)) = self.rom_addrs.get(arg_val) {
                                if *off == 0 {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&sym)).unwrap();
                                } else {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::arg(&r),
                                        b::offset_arg(b::arg(&sym), b::arg(&off), false)
                                    )
                                    .unwrap();
                                }
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::BC) && r == "bc"
                            {
                                // already in BC
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::BC) && r == "hl"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::BC) && r == "de"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::B)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::DE) && r == "hl"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::DE) && r == "de"
                            {
                                // already in DE
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::DE) && r == "bc"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(arg_val)
                                && r == "hl"
                            {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::L),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::H),
                                    b::index_arg(
                                        crate::lir::IndexReg::IX,
                                        b::arg(&(disp + 1)),
                                        false,
                                    )
                                )
                                .unwrap();
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(arg_val)
                                && r == "de"
                            {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::E),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::D),
                                    b::index_arg(
                                        crate::lir::IndexReg::IX,
                                        b::arg(&(disp + 1)),
                                        false,
                                    )
                                )
                                .unwrap();
                            } else if let Some(&disp) = self.ix_addrs.get(arg_val) {
                                if disp == 0 {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                    emit_inst!(self.asm, Pop, b::arg(&r)).unwrap();
                                } else if r == "hl" {
                                    self.emit_load_hl_from(*arg_val);
                                } else if r == "de" {
                                    self.emit_load_de_from(*arg_val);
                                } else {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r16(Reg16::DE),
                                        b::arg(&(disp as i16 as u16))
                                    )
                                    .unwrap();
                                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                }
                            } else if self.in_inner_ix_region
                                && let Some(&disp) = self.outer_ix_addrs.get(arg_val)
                                && let Some(sa) = self.outer_ix_spill_addr
                            {
                                let sa_mem = self.fmt_ram_mem(sa);
                                if r == "hl" {
                                    self.emit_load_hl_from(*arg_val);
                                } else if r == "de" {
                                    self.emit_load_de_from(*arg_val);
                                } else if disp == 0 {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&sa_mem)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem))
                                        .unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r16(Reg16::DE),
                                        b::arg(&(disp as i16 as u16))
                                    )
                                    .unwrap();
                                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                }
                            } else {
                                let aa_mem = self.fmt_val_addr_mem(*arg_val, 0);
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&aa_mem)).unwrap();
                            }
                        }
                        4 if r == "hlde" || r == "dehl" => {
                            deferred_hlde = Some(*arg_val);
                        }
                        _ => {}
                    }
                }
                if use_jp_hl {
                    self.emit_load_hl_from(*addr);
                }
                if let Some(hv) = deferred_hlde {
                    self.emit_load_hlde_from(hv);
                }
                if let Some(av) = deferred_a {
                    self.emit_load_a_from(av);
                }
                if let Some((_, ix_v)) = ix_param
                    && ix_param_needs_load
                {
                    self.emit_load_ix_arg_for_ext_call(ix_v, ix_arg_parked);
                }
                if !has_stack_args {
                    if need_save_de {
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                    }
                    if need_save_bc {
                        emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                    }
                }
                let uses_annot = {
                    let mut regs: Vec<char> = Vec::new();
                    let mut known = true;
                    for (_, reg) in &fsig.params {
                        let r = reg.to_ascii_lowercase();
                        if r == "stack" {
                            continue;
                        }
                        for c in r.chars() {
                            if matches!(c, 'a' | 'b' | 'c' | 'd' | 'e' | 'h' | 'l') {
                                regs.push(c);
                            } else {
                                known = false;
                            }
                        }
                    }
                    if use_jp_hl {
                        regs.push('h');
                        regs.push('l');
                    }
                    regs.sort_unstable();
                    regs.dedup();
                    if !known {
                        None
                    } else {
                        Some(
                            regs.into_iter()
                                .map(|r| crate::lir::Reg8::parse(&r.to_string()).unwrap())
                                .collect(),
                        )
                    }
                };
                if let Some(target) = direct_target {
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Call, vec![b::arg(&target)]),
                            uses_annot,
                            None,
                        )
                        .unwrap();
                } else if use_jp_hl {
                    self.asm
                        .emit_annotated(
                            b::build(
                                b::Opcode::Call,
                                vec![b::symbol(if has_stack_args {
                                    format!("__aun_jp_hl_sig{sig_id}")
                                } else {
                                    "__aun_jp_hl".to_string()
                                })],
                            ),
                            uses_annot,
                            None,
                        )
                        .unwrap();
                } else {
                    self.asm
                        .emit_annotated(
                            b::build(
                                b::Opcode::Call,
                                vec![b::symbol(if has_stack_args {
                                    format!("__aun_jp_iy_sig{sig_id}")
                                } else {
                                    "__aun_jp_iy".to_string()
                                })],
                            ),
                            uses_annot,
                            None,
                        )
                        .unwrap();
                }
                if need_save_bc {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                } else {
                    let bc_clob = RegMask(ext_clob.0 & RegMask::BC.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !bc_clob.intersects(vr.mask()));
                }
                if need_save_de {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                } else {
                    let de_clob = RegMask(ext_clob.0 & RegMask::DE.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !de_clob.intersects(vr.mask()));
                }
                let ret_is_ix = fsig
                    .ret
                    .as_ref()
                    .is_some_and(|(_, r)| r.eq_ignore_ascii_case("ix"));
                if ret_is_ix
                    && let (Some(d), Some((rty, _))) = (dst, &fsig.ret)
                    && self.program.type_size(rty) == 2
                {
                    let da_mem = self.fmt_dst_mem(*d);
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::IX)).unwrap();
                }
                if need_save_ix {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                if save_iy {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }
                if !ret_is_ix && let (Some(d), Some((rty, rreg))) = (dst, &fsig.ret) {
                    let r = rreg.to_ascii_lowercase();
                    match self.program.type_size(rty) {
                        1 => {
                            let da_mem = self.fmt_dst_mem(*d);
                            if r != "a" {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                        }
                        2 => {
                            let da_mem = self.fmt_dst_mem(*d);
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::arg(&r)).unwrap();
                        }
                        4 if r == "hlde" || r == "dehl" => {
                            let da = self.val_addr(*d);
                            self.emit_store_hlde_to(da, true);
                        }
                        _ => {}
                    }
                }
            }
            IrInst::CallIndirect {
                dst: _,
                addr,
                args,
                sig: None,
            } => {
                let direct_target = if let Some(&c) = self.const_vals.get(addr) {
                    Some(b::imm(c as u16))
                } else if let Some(&(ca, is_u)) = self.const_addrs.get(addr) {
                    Some(self.fmt_addr_imm(ca, is_u))
                } else if let Some((sym, off)) = self.rom_addrs.get(addr) {
                    if *off == 0 {
                        Some(b::symbol(sym.clone()))
                    } else {
                        Some(b::offset(b::symbol(sym.clone()), i32::from(*off)))
                    }
                } else {
                    None
                };
                let arg0_uses_hl = args
                    .first()
                    .is_some_and(|(_, t0)| self.program.type_size(t0) >= 2);
                let use_jp_hl = direct_target.is_none() && args.len() <= 1 && !arg0_uses_hl;
                let use_jp_iy = direct_target.is_none() && !use_jp_hl;
                let save_iy = use_jp_iy
                    && (self.func.is_pub || self.analysis.fns.iter().any(|f| f.uses_iy()));
                if use_jp_hl {
                    self.runtime_needs.jp_hl = true;
                } else if use_jp_iy {
                    self.runtime_needs.jp_iy = true;
                    if save_iy {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                    }
                    self.emit_load_hl_from(*addr);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }
                let live_regs = self.fa.reg_alloc.call_live_mask(bb_idx, inst_idx);
                let need_save_bc = live_regs.intersects(RegMask::BC);
                let need_save_de = live_regs.intersects(RegMask::DE);
                if need_save_de {
                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                }
                if let Some((a1, t1)) = args.get(1) {
                    let sz = self.program.type_size(t1);
                    if self.ix_addrs.get(a1) == Some(&0) {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                    } else {
                        match sz {
                            1 => {
                                if let Some(&c) = self.const_vals.get(a1) {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r8(Reg8::E),
                                        b::arg(&((c & 0xFF) as u8))
                                    )
                                    .unwrap();
                                } else if let Some(&reg) = self.val_in_reg.get(a1) {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r8(Reg8::E),
                                        b::arg(&reg.reg8_name())
                                    )
                                    .unwrap();
                                } else if let Some(&(disp, _)) = self.ix_val_loads.get(a1) {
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
                                    self.emit_load_a_from(*a1);
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A))
                                        .unwrap();
                                }
                            }
                            2 => self.emit_load_de_from(*a1),
                            _ => {}
                        }
                    }
                }
                if use_jp_hl {
                    // Load target into HL before loading the 1-byte arg into A (emit_load_a_from preserves HL).
                    self.emit_load_hl_from(*addr);
                }
                if let Some((a0, t0)) = args.first() {
                    let sz = self.program.type_size(t0);
                    if self.ix_addrs.get(a0) == Some(&0) {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    } else {
                        match sz {
                            1 => self.emit_load_a_from(*a0),
                            2 => self.emit_load_hl_from(*a0),
                            4 => self.emit_load_hlde_from(*a0),
                            _ => {}
                        }
                    }
                }
                if need_save_bc {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                }
                if let Some(target) = direct_target {
                    emit_inst!(self.asm, Call, b::arg(&target)).unwrap();
                } else if use_jp_hl {
                    emit_inst!(self.asm, Call, b::symbol("__aun_jp_hl".to_string())).unwrap();
                } else {
                    emit_inst!(self.asm, Call, b::symbol("__aun_jp_iy".to_string())).unwrap();
                }
                if need_save_bc {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                } else {
                    self.val_in_reg
                        .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
                }
                if need_save_de {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                } else {
                    self.val_in_reg
                        .retain(|_, &mut vr| !RegMask::DE.intersects(vr.mask()));
                }
                if save_iy {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }
            }
            IrInst::ExternCall {
                dst,
                extern_fn,
                args,
            } => {
                let ef_idx = *extern_fn as usize;
                let param_count = self.program.externs[ef_idx].params.len();
                let live_regs = self.fa.reg_alloc.call_live_mask(bb_idx, inst_idx);
                let ext_clob = extern_clobber_mask(&self.program.externs[ef_idx]);
                let need_save_bc = (live_regs.0 & ext_clob.0 & RegMask::BC.0) != 0;
                let need_save_de = (live_regs.0 & ext_clob.0 & RegMask::DE.0) != 0;
                let ix_param: Option<(usize, ValueId)> = args
                    .iter()
                    .enumerate()
                    .take(param_count)
                    .find_map(|(i, &arg_val)| {
                        let (_, pty, reg) = &self.program.externs[ef_idx].params[i];
                        (self.program.type_size(pty) == 2 && reg.eq_ignore_ascii_case("ix"))
                            .then_some((i, arg_val))
                    });
                let ix_param_needs_load =
                    ix_param.is_some_and(|(_, v)| self.ix_addrs.get(&v) != Some(&0));
                let ef_body_clobbers_ix = self.program.externs[ef_idx]
                    .clobbers
                    .as_ref()
                    .is_some_and(|cs| {
                        cs.iter()
                            .any(|r| crate::regalloc::parse_reg_mask(r).intersects(RegMask::IX))
                    })
                    || self.program.externs[ef_idx]
                        .ret
                        .as_ref()
                        .is_some_and(|(_, r)| {
                            crate::regalloc::parse_reg_mask(r).intersects(RegMask::IX)
                        });
                // Preserve caller's live `IX` whenever an `extern "asm"` or `#[naked]` callee
                // takes a different `in IX` argument or clobbers `IX` (#641).
                let need_save_ix = (self.fa.uses_ix() || self.in_inner_ix_region)
                    && (ix_param_needs_load || ef_body_clobbers_ix);

                let mut stack_args: Vec<(ValueId, u16)> = Vec::new();
                for (arg_val, i) in args.iter().zip(0..param_count) {
                    let (psz, is_stack) = {
                        let (_, pty, reg) = &self.program.externs[ef_idx].params[i];
                        (
                            self.program.type_size(pty),
                            reg.eq_ignore_ascii_case("stack"),
                        )
                    };
                    if is_stack {
                        stack_args.push((*arg_val, psz));
                    }
                }
                let has_stack_args = !stack_args.is_empty();
                // Always save caller-live IX/BC/DE BEFORE loading stack or register arguments (#574, #641):
                // - Put `BC` (typically longer-lived loop locals) outside `DE` so `pop bc; ...; push bc`
                //   coalesces across consecutive calls even when `DE` is read between calls (#560, #581).
                if need_save_ix {
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                }
                if need_save_bc {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                }
                if need_save_de {
                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                }
                for (arg_val, psz) in stack_args.into_iter().rev() {
                    match psz {
                        1 => {
                            self.emit_load_a_from(arg_val);
                            emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::SP)).unwrap();
                        }
                        2 => {
                            if self.ix_addrs.get(&arg_val) == Some(&0) {
                                emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            } else {
                                self.emit_load_hl_from(arg_val);
                                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            }
                        }
                        4 => {
                            self.emit_load_hlde_from(arg_val);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        }
                        _ => {}
                    }
                }

                let live_a_on_entry = if has_stack_args {
                    self.last_a_val = None;
                    None
                } else {
                    self.last_a_val.take()
                };

                // #570: Track 8-bit registers populated during `ExternCall` arg setup so duplicate
                // 1-byte arguments (same `ValueId` or same 1-byte RAM slot) reuse an already-loaded
                // register (`ld dst, prev_r`) instead of reloading from RAM, and move any non-`A`
                // 1-byte arg whose value is already live in `A` into its destination register first
                // before `ld a, (nn)` clobbers `A`.
                let mut loaded_reg8: Vec<(ValueId, Option<u16>, String)> = Vec::new();
                let mut loaded_a_val: Option<(ValueId, Option<u16>)> =
                    live_a_on_entry.map(|v| (v, self.try_val_addr(v)));
                let mut already_loaded = vec![false; param_count];

                let evict_reg_overlap = |loaded: &mut Vec<(ValueId, Option<u16>, String)>,
                                         reg_name: &str| {
                    loaded.retain(|(_, _, lr)| match reg_name {
                        "bc" => lr != "b" && lr != "c",
                        "de" => lr != "d" && lr != "e",
                        "hl" => lr != "h" && lr != "l",
                        other => lr != other,
                    });
                };

                // Pre-pass: move any non-`A` 1-byte arg whose value is already live in `A`
                // into its target register first, provided that target register does not hold
                // another pending argument's `val_in_reg` source.
                if let Some(live_a) = live_a_on_entry {
                    for (arg_val, i) in args.iter().zip(0..param_count) {
                        if *arg_val != live_a {
                            continue;
                        }
                        let (psz, r) = {
                            let (_, pty, reg) = &self.program.externs[ef_idx].params[i];
                            (self.program.type_size(pty), reg.to_ascii_lowercase())
                        };
                        if psz != 1 || !matches!(r.as_str(), "b" | "c" | "d" | "e" | "h" | "l") {
                            continue;
                        }
                        let r_mask = match r.as_str() {
                            "b" => RegMask::B,
                            "c" => RegMask::C,
                            "d" => RegMask::D,
                            "e" => RegMask::E,
                            _ => RegMask::NONE,
                        };
                        let conflicts_pending_src = r_mask != RegMask::NONE
                            && args.iter().zip(0..param_count).any(|(other_arg, j)| {
                                j != i
                                    && !already_loaded[j]
                                    && self
                                        .val_in_reg
                                        .get(other_arg)
                                        .is_some_and(|vr| vr.mask().intersects(r_mask))
                            });
                        if conflicts_pending_src {
                            continue;
                        }
                        emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                        evict_reg_overlap(&mut loaded_reg8, &r);
                        loaded_reg8.push((*arg_val, None, r));
                        already_loaded[i] = true;
                    }
                }

                let mut ix_arg_parked = false;
                if let Some((ix_i, ix_v)) = ix_param
                    && ix_param_needs_load
                    && let Some(&vr) = self.val_in_reg.get(&ix_v)
                    && matches!(vr, RegLoc::BC | RegLoc::DE)
                    && (0..param_count).any(|j| {
                        j != ix_i
                            && crate::regalloc::parse_reg_mask(
                                &self.program.externs[ef_idx].params[j].2,
                            )
                            .intersects(vr.mask())
                    })
                {
                    let r16 = if vr == RegLoc::BC {
                        Reg16::BC
                    } else {
                        Reg16::DE
                    };
                    emit_inst!(self.asm, Push, b::r16(r16)).unwrap();
                    ix_arg_parked = true;
                }

                // #581 / #585: Handle a pending 1-byte `in A` argument whose value lives in a
                // register (`val_in_reg`) before non-A parameters can overwrite that register.
                let mut pushed_a_for_reg_in_a = false;
                let reg_in_a = args.iter().zip(0..param_count).find_map(|(arg_val, i)| {
                    if already_loaded[i] {
                        return None;
                    }
                    let (psz, r) = {
                        let (_, pty, reg) = &self.program.externs[ef_idx].params[i];
                        (self.program.type_size(pty), reg.to_ascii_lowercase())
                    };
                    if psz == 1
                        && r == "a"
                        && let Some(&reg) = self.val_in_reg.get(arg_val)
                    {
                        Some((*arg_val, i, reg))
                    } else {
                        None
                    }
                });
                if let Some((a_arg_val, a_idx, src_reg)) = reg_in_a {
                    let src_r = src_reg.reg8_name();
                    let src_mask = src_reg.mask();
                    let param_write_mask = |psz: u16, r: &str| -> RegMask {
                        match r {
                            "b" => RegMask::B,
                            "c" => RegMask::C,
                            "bc" => RegMask::BC,
                            "d" => RegMask::D,
                            "e" => RegMask::E,
                            "de" => RegMask::DE,
                            "hlde" if psz == 4 => RegMask::DE,
                            _ => RegMask::NONE,
                        }
                    };
                    let pending_non_a_preserves_a =
                        |this: &Self,
                         already: &[bool],
                         loaded_r8: &[(ValueId, Option<u16>, String)]|
                         -> bool {
                            args.iter().zip(0..param_count).all(|(av, j)| {
                                if already[j] {
                                    return true;
                                }
                                let (psz, r) = {
                                    let (_, pty, reg) = &this.program.externs[ef_idx].params[j];
                                    (this.program.type_size(pty), reg.to_ascii_lowercase())
                                };
                                if r == "stack" || r == "a" {
                                    return true;
                                }
                                match psz {
                                    1 => {
                                        this.const_vals.contains_key(av)
                                            || this.val_in_reg.contains_key(av)
                                            || this.ix_val_loads.contains_key(av)
                                            || loaded_r8.iter().any(|(v, _, _)| *v == *av)
                                    }
                                    2 => true,
                                    _ => false,
                                }
                            })
                        };
                    let src_overwritten = args.iter().zip(0..param_count).any(|(_, j)| {
                        if already_loaded[j] {
                            return false;
                        }
                        let (psz, r) = {
                            let (_, pty, reg) = &self.program.externs[ef_idx].params[j];
                            (self.program.type_size(pty), reg.to_ascii_lowercase())
                        };
                        r != "a" && r != "stack" && param_write_mask(psz, &r).intersects(src_mask)
                    });
                    if pending_non_a_preserves_a(self, &already_loaded, &loaded_reg8) {
                        if live_a_on_entry != Some(a_arg_val) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&src_r)).unwrap();
                        }
                        loaded_a_val = Some((a_arg_val, None));
                        already_loaded[a_idx] = true;
                    } else if src_overwritten {
                        // If a live `entry_a_val` is still waiting to be moved out of `A`, move it
                        // to its target register first so loading RAM args or `src_r` into `A`
                        // never clobbers it.
                        let mut swapped_entry_a = false;
                        if let Some(ev) = self.entry_a_val {
                            let mut conflict_idx: Option<(usize, String)> = None;
                            for (arg_val, j) in args.iter().zip(0..param_count) {
                                if already_loaded[j] || *arg_val != ev {
                                    continue;
                                }
                                let (psz, r) = {
                                    let (_, pty, reg) = &self.program.externs[ef_idx].params[j];
                                    (self.program.type_size(pty), reg.to_ascii_lowercase())
                                };
                                if psz != 1
                                    || !matches!(r.as_str(), "b" | "c" | "d" | "e" | "h" | "l")
                                {
                                    continue;
                                }
                                let r_mask = param_write_mask(psz, &r);
                                let conflicts = r_mask != RegMask::NONE
                                    && args.iter().zip(0..param_count).any(|(oa, k)| {
                                        k != j
                                            && !already_loaded[k]
                                            && self
                                                .val_in_reg
                                                .get(oa)
                                                .is_some_and(|vr| vr.mask().intersects(r_mask))
                                    });
                                if !conflicts {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((ev, None, r));
                                    already_loaded[j] = true;
                                } else if r == src_r {
                                    conflict_idx = Some((j, r));
                                }
                            }
                            if let Some((j, r)) = conflict_idx {
                                let tmp = if !loaded_reg8.iter().any(|(_, _, lr)| lr == "h") {
                                    Some("h")
                                } else if !loaded_reg8.iter().any(|(_, _, lr)| lr == "l") {
                                    Some("l")
                                } else {
                                    None
                                };
                                if let Some(tmp_r) = tmp {
                                    emit_inst!(self.asm, Ld, b::arg(tmp_r), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&src_r))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(tmp_r)).unwrap();
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((ev, None, r));
                                    already_loaded[j] = true;
                                    self.entry_a_val = None;
                                    loaded_a_val = Some((a_arg_val, None));
                                    swapped_entry_a = true;
                                }
                            } else {
                                self.entry_a_val = None;
                            }
                        }

                        if swapped_entry_a {
                            if !pending_non_a_preserves_a(self, &already_loaded, &loaded_reg8) {
                                emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                                pushed_a_for_reg_in_a = true;
                            }
                            already_loaded[a_idx] = true;
                        } else {
                            // Eagerly load pending 1-byte RAM-sourced non-A args whose target
                            // register does not conflict with `src_r` (or any other pending
                            // `val_in_reg` source). If all remaining non-A args then preserve `A`
                            // (e.g. `(ix+d)`, immediates, or register moves), `ld a, src_r` needs
                            // no `push af / pop af` at all!
                            let has_pending_hl = args.iter().zip(0..param_count).any(|(_, j)| {
                                !already_loaded[j] && {
                                    let r = self.program.externs[ef_idx].params[j]
                                        .2
                                        .to_ascii_lowercase();
                                    r == "hl" || r == "hlde"
                                }
                            });
                            for (arg_val, j) in args.iter().zip(0..param_count) {
                                if already_loaded[j] {
                                    continue;
                                }
                                let (psz, r) = {
                                    let (_, pty, reg) = &self.program.externs[ef_idx].params[j];
                                    (self.program.type_size(pty), reg.to_ascii_lowercase())
                                };
                                if psz != 1
                                    || !matches!(r.as_str(), "b" | "c" | "d" | "e" | "h" | "l")
                                {
                                    continue;
                                }
                                if has_pending_hl && matches!(r.as_str(), "h" | "l") {
                                    continue;
                                }
                                if self.const_vals.contains_key(arg_val)
                                    || self.val_in_reg.contains_key(arg_val)
                                    || self.ix_val_loads.contains_key(arg_val)
                                    || loaded_reg8.iter().any(|(v, _, _)| *v == *arg_val)
                                {
                                    continue;
                                }
                                let r_mask = param_write_mask(psz, &r);
                                let conflicts_pending_src = r_mask != RegMask::NONE
                                    && args.iter().zip(0..param_count).any(|(oa, k)| {
                                        k != j
                                            && !already_loaded[k]
                                            && self
                                                .val_in_reg
                                                .get(oa)
                                                .is_some_and(|vr| vr.mask().intersects(r_mask))
                                    });
                                if conflicts_pending_src {
                                    continue;
                                }
                                let mem_key = self.try_val_addr(*arg_val);
                                if let Some(mk) = mem_key
                                    && let Some((_, _, prev_r)) =
                                        loaded_reg8.iter().find(|(_, m, _)| *m == Some(mk))
                                {
                                    let prev_r = prev_r.clone();
                                    if prev_r != r {
                                        emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&prev_r))
                                            .unwrap();
                                    }
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((*arg_val, mem_key, r));
                                } else if loaded_a_val.is_some_and(|(av, am)| {
                                    av == *arg_val || (mem_key.is_some() && am == mem_key)
                                }) {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((*arg_val, mem_key, r));
                                } else {
                                    self.emit_load_a_from(*arg_val);
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                                    loaded_a_val = Some((*arg_val, mem_key));
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((*arg_val, mem_key, r));
                                }
                                already_loaded[j] = true;
                            }

                            if loaded_a_val.is_none_or(|(lav, _)| lav != a_arg_val) {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&src_r)).unwrap();
                            }
                            loaded_a_val = Some((a_arg_val, None));
                            if !pending_non_a_preserves_a(self, &already_loaded, &loaded_reg8) {
                                emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                                pushed_a_for_reg_in_a = true;
                            }
                            already_loaded[a_idx] = true;
                        }
                    }
                }

                // Load non-A arguments first so `ld a, (addr); ld r, a` never clobbers an `in A` argument
                let mut deferred_a: Option<ValueId> = None;
                let mut deferred_hlde: Option<ValueId> = None;
                for (arg_val, i) in args.iter().zip(0..param_count) {
                    if already_loaded[i] {
                        continue;
                    }
                    let (psz, r) = {
                        let (_, pty, reg) = &self.program.externs[ef_idx].params[i];
                        (self.program.type_size(pty), reg.to_ascii_lowercase())
                    };
                    if r == "stack" || r == "ix" {
                        continue;
                    }
                    match psz {
                        1 => {
                            if r == "a" {
                                deferred_a = Some(*arg_val);
                            } else if let Some(&c) = self.const_vals.get(arg_val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&((c & 0xFF) as u8)))
                                    .unwrap();
                                evict_reg_overlap(&mut loaded_reg8, &r);
                                loaded_reg8.push((*arg_val, None, r));
                            } else if let Some(&reg) = self.val_in_reg.get(arg_val) {
                                let src_r = reg.reg8_name();
                                if src_r != r {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&src_r)).unwrap();
                                }
                                evict_reg_overlap(&mut loaded_reg8, &r);
                                loaded_reg8.push((*arg_val, None, r));
                            } else if let Some((_, _, prev_r)) =
                                loaded_reg8.iter().find(|(v, _, _)| *v == *arg_val)
                            {
                                let prev_r = prev_r.clone();
                                if prev_r != r {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&prev_r)).unwrap();
                                }
                                evict_reg_overlap(&mut loaded_reg8, &r);
                                loaded_reg8.push((*arg_val, None, r));
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(arg_val) {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::arg(&r),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                                )
                                .unwrap();
                                evict_reg_overlap(&mut loaded_reg8, &r);
                                loaded_reg8.push((*arg_val, None, r));
                            } else {
                                let mem_key = (!self.const_vals.contains_key(arg_val)
                                    && !self.val_in_reg.contains_key(arg_val)
                                    && !self.ix_val_loads.contains_key(arg_val))
                                .then(|| self.try_val_addr(*arg_val))
                                .flatten();
                                if let Some(mk) = mem_key
                                    && let Some((_, _, prev_r)) =
                                        loaded_reg8.iter().find(|(_, m, _)| *m == Some(mk))
                                {
                                    let prev_r = prev_r.clone();
                                    if prev_r != r {
                                        emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&prev_r))
                                            .unwrap();
                                    }
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((*arg_val, mem_key, r));
                                } else if loaded_a_val.is_some_and(|(av, am)| {
                                    av == *arg_val || (mem_key.is_some() && am == mem_key)
                                }) {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((*arg_val, mem_key, r));
                                } else {
                                    self.emit_load_a_from(*arg_val);
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                                    loaded_a_val = Some((*arg_val, mem_key));
                                    evict_reg_overlap(&mut loaded_reg8, &r);
                                    loaded_reg8.push((*arg_val, mem_key, r));
                                }
                            }
                        }
                        2 => {
                            evict_reg_overlap(&mut loaded_reg8, &r);
                            loaded_a_val = None;
                            if let Some(&c) = self.const_vals.get(arg_val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&(c as u16))).unwrap();
                            } else if let Some(&(addr, is_u)) = self.const_addrs.get(arg_val) {
                                let imm = self.fmt_addr_imm(addr, is_u);
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&imm)).unwrap();
                            } else if let Some((sym, off)) = self.rom_addrs.get(arg_val) {
                                if *off == 0 {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&sym)).unwrap();
                                } else {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::arg(&r),
                                        b::offset_arg(b::arg(&sym), b::arg(&off), false,)
                                    )
                                    .unwrap();
                                }
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::BC) && r == "bc"
                            {
                                // already in BC
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::BC) && r == "hl"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::BC) && r == "de"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::B)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::C)).unwrap();
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::DE) && r == "hl"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::DE) && r == "de"
                            {
                                // already in DE
                            } else if self.val_in_reg.get(arg_val) == Some(&RegLoc::DE) && r == "bc"
                            {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::E)).unwrap();
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(arg_val)
                                && r == "hl"
                            {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::L),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::H),
                                    b::index_arg(
                                        crate::lir::IndexReg::IX,
                                        b::arg(&(disp + 1)),
                                        false,
                                    )
                                )
                                .unwrap();
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(arg_val)
                                && r == "de"
                            {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::E),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::D),
                                    b::index_arg(
                                        crate::lir::IndexReg::IX,
                                        b::arg(&(disp + 1)),
                                        false,
                                    )
                                )
                                .unwrap();
                            } else if let Some(&disp) = self.ix_addrs.get(arg_val) {
                                if disp == 0 {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                    emit_inst!(self.asm, Pop, b::arg(&r)).unwrap();
                                } else if r == "hl" {
                                    self.emit_load_hl_from(*arg_val);
                                } else if r == "de" {
                                    self.emit_load_de_from(*arg_val);
                                } else {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r16(Reg16::DE),
                                        b::arg(&(disp as i16 as u16))
                                    )
                                    .unwrap();
                                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                }
                            } else if self.in_inner_ix_region
                                && let Some(&disp) = self.outer_ix_addrs.get(arg_val)
                                && let Some(sa) = self.outer_ix_spill_addr
                            {
                                let sa_mem = self.fmt_ram_mem(sa);
                                if r == "hl" {
                                    self.emit_load_hl_from(*arg_val);
                                } else if r == "de" {
                                    self.emit_load_de_from(*arg_val);
                                } else if disp == 0 {
                                    emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&sa_mem)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem))
                                        .unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r16(Reg16::DE),
                                        b::arg(&(disp as i16 as u16))
                                    )
                                    .unwrap();
                                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L))
                                        .unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                }
                            } else if let Some(&disp) = self.iy_addrs.get(arg_val) {
                                if disp == 0 {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                                    emit_inst!(self.asm, Pop, b::arg(&r)).unwrap();
                                } else if r == "hl" {
                                    self.emit_load_hl_from(*arg_val);
                                } else if r == "de" {
                                    self.emit_load_de_from(*arg_val);
                                } else {
                                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r16(Reg16::DE),
                                        b::arg(&(disp as i16 as u16))
                                    )
                                    .unwrap();
                                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                        .unwrap();
                                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                                    emit_inst!(self.asm, Pop, b::arg(&r)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                                }
                            } else {
                                let aa_mem = self.fmt_val_addr_mem(*arg_val, 0);
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&aa_mem)).unwrap();
                            }
                        }
                        4 if r == "hlde" => {
                            deferred_hlde = Some(*arg_val);
                        }
                        _ => {}
                    }
                }
                if let Some(hv) = deferred_hlde {
                    self.emit_load_hlde_from(hv);
                    evict_reg_overlap(&mut loaded_reg8, "hl");
                    evict_reg_overlap(&mut loaded_reg8, "de");
                    loaded_a_val = None;
                }
                if let Some(av) = deferred_a {
                    let mem_key = (!self.const_vals.contains_key(&av)
                        && !self.val_in_reg.contains_key(&av)
                        && !self.ix_val_loads.contains_key(&av))
                    .then(|| self.try_val_addr(av))
                    .flatten();
                    if loaded_a_val.is_some_and(|(lav, lam)| {
                        lav == av || (mem_key.is_some() && lam == mem_key)
                    }) {
                        // Already in A!
                    } else if let Some((_, _, prev_r)) = loaded_reg8
                        .iter()
                        .find(|(v, m, _)| *v == av || (mem_key.is_some() && *m == mem_key))
                    {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(prev_r)).unwrap();
                    } else {
                        self.emit_load_a_from(av);
                    }
                }
                if pushed_a_for_reg_in_a {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                }
                if let Some((_, ix_v)) = ix_param
                    && ix_param_needs_load
                {
                    self.emit_load_ix_arg_for_ext_call(ix_v, ix_arg_parked);
                }
                let ef = &self.program.externs[ef_idx];
                let uses_annot = {
                    // Registers bound to `in <reg>` parameters (consumed by peephole liveness).
                    let mut regs: Vec<char> = Vec::new();
                    let mut known = true;
                    for (_, _, reg) in ef.params.iter() {
                        let r = reg.to_ascii_lowercase();
                        if r == "stack" {
                            continue;
                        }
                        for c in r.chars() {
                            if matches!(c, 'a' | 'b' | 'c' | 'd' | 'e' | 'h' | 'l') {
                                regs.push(c);
                            } else {
                                known = false;
                            }
                        }
                    }
                    regs.sort_unstable();
                    regs.dedup();
                    if !known {
                        None
                    } else {
                        Some(
                            regs.into_iter()
                                .map(|r| crate::lir::Reg8::parse(&r.to_string()).unwrap())
                                .collect(),
                        )
                    }
                };
                if let Some(fixed) = ef.fixed_addr {
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Call, vec![b::arg(&fixed)]),
                            uses_annot.clone(),
                            None,
                        )
                        .unwrap();
                } else {
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Call, vec![b::arg(&ef.name)]),
                            uses_annot.clone(),
                            None,
                        )
                        .unwrap();
                }
                if need_save_de {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                } else {
                    let de_clob = RegMask(ext_clob.0 & RegMask::DE.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !de_clob.intersects(vr.mask()));
                }
                if need_save_bc {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                } else {
                    let bc_clob = RegMask(ext_clob.0 & RegMask::BC.0);
                    self.val_in_reg
                        .retain(|_, &mut vr| !bc_clob.intersects(vr.mask()));
                }
                let ret_is_ix = ef
                    .ret
                    .as_ref()
                    .is_some_and(|(_, r)| r.eq_ignore_ascii_case("ix"));
                if ret_is_ix
                    && let (Some(d), Some((rty, _))) = (dst, &ef.ret)
                    && self.program.type_size(rty) == 2
                {
                    let da_mem = self.fmt_dst_mem(*d);
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::IX)).unwrap();
                }
                if need_save_ix {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                if !ret_is_ix && let (Some(d), Some((rty, rreg))) = (dst, &ef.ret) {
                    let r = rreg.to_ascii_lowercase();
                    match self.program.type_size(rty) {
                        1 => {
                            let da_mem = self.fmt_dst_mem(*d);
                            if r != "a" {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                        }
                        2 => {
                            let da_mem = self.fmt_dst_mem(*d);
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::arg(&r)).unwrap();
                        }
                        4 if r == "hlde" => {
                            let da = self.val_addr(*d);
                            self.emit_store_hlde_to(da, true);
                        }
                        _ => {}
                    }
                }
            }
            _ => unreachable!("unexpected instruction in emit_inst_call"),
        }
        Ok(())
    }
}
