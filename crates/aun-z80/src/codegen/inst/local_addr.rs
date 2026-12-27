use super::super::runtime::{
    emit_mul_hl_const, emit_mul_u8_const, is_small_u8_array_mul, ranges_overlap,
};
use super::super::{EmitCtx, HlBase, IndexKey};
use crate::analysis::{
    ConstAddrSrc, can_alias_const_addr_load, can_alias_local_load, can_alias_reg_load,
    is_const_addr_always_folded, is_const_always_folded, z80_sym,
};
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;

use super::*;

impl<'a> EmitCtx<'a> {
    pub(super) fn emit_inst_local_addr(
        &mut self,
        bb_idx: usize,
        inst_idx: usize,
        inst: &IrInst,
    ) -> Result<(), String> {
        let fused_cmp_dsts = &self.fa.fused_cmp_dsts;
        let val_sizes = &self.fa.val_sizes;
        match inst {
            IrInst::BcdCompare {
                dst,
                lhs,
                rhs,
                digits,
                op,
            } => self.emit_bcd_compare(*dst, *lhs, *rhs, *digits, *op),
            IrInst::BcdRight {
                out,
                val,
                digits,
                amount,
            } => self.emit_bcd_right(*out, *val, *digits, *amount),
            IrInst::BcdFromInt {
                out,
                val,
                int,
                digits,
            } => self.emit_bcd_from_int(*out, *val, *int, *digits),
            IrInst::BcdChain {
                dst,
                out,
                lhs,
                rhs,
                digits,
                subtract,
            } => {
                if let (Some(&(la, lu)), Some(&(ra, ru)), Some(&(oa, ou))) = (
                    self.const_addrs.get(lhs),
                    self.const_addrs.get(rhs),
                    self.const_addrs.get(out),
                ) {
                    let l_imm = self.fmt_addr_imm(la, lu);
                    let r_imm = self.fmt_addr_imm(ra, ru);
                    let o_imm = self.fmt_addr_imm(oa, ou);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&l_imm)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&r_imm)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&o_imm)).unwrap();
                } else {
                    self.emit_load_hl_from(*lhs);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    self.clear_hl_tracking();
                    self.emit_load_hl_from(*rhs);
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    self.clear_hl_tracking();
                    self.emit_load_hl_from(*out);
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                }
                emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                let bytes = digits.div_ceil(2);
                for i in 0..bytes {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::BC))).unwrap();
                    self.asm
                        .emit_instruction(b::build(
                            if *subtract {
                                b::Opcode::Sbc
                            } else {
                                b::Opcode::Adc
                            },
                            vec![b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))],
                        ))
                        .unwrap();
                    emit_inst!(self.asm, Daa).unwrap();
                    if i + 1 == bytes && digits % 2 == 1 {
                        let ok = self.fresh_label("bcd_chain_no_overflow");
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, And, b::imm(0xF0)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&ok)).unwrap();
                        emit_inst!(self.asm, Inc, b::r8(Reg8::H)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(ok.to_string()))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, And, b::imm(0x0F)).unwrap();
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    } else {
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A))
                            .unwrap();
                        if i + 1 < bytes {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::BC)).unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                        }
                    }
                }
                if digits % 2 == 0 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                    emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                }
                self.clear_hl_tracking();
                self.val_in_reg
                    .retain(|_, r| !RegMask::BC.union(RegMask::DE).intersects(r.mask()));
                self.emit_store_dst_a(*dst);
            }
            IrInst::BcdChainConst {
                dst,
                out,
                lhs,
                imm0,
                digits,
                subtract,
                in_place,
            } => {
                let bytes = digits.div_ceil(2);
                let is_odd = digits % 2 == 1;
                if *in_place {
                    if let Some(&(oa, ou)) = self.const_addrs.get(out) {
                        let o_imm = self.fmt_addr_imm(oa, ou);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&o_imm)).unwrap();
                    } else {
                        self.emit_load_hl_from(*out);
                    }
                    let done_lbl = if bytes > 1 && dst.is_none() {
                        Some(self.fresh_label("bcd_const_done"))
                    } else {
                        None
                    };
                    for i in 0..bytes {
                        if i > 0 {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                        if i == 0 {
                            if *subtract {
                                emit_inst!(self.asm, Sub, b::imm(u16::from(*imm0))).unwrap();
                            } else {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(u16::from(*imm0)))
                                    .unwrap();
                            }
                        } else if *subtract {
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        } else {
                            emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        }
                        emit_inst!(self.asm, Daa).unwrap();
                        if i + 1 == bytes && is_odd {
                            emit_inst!(self.asm, And, b::imm(0x0F)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                            .unwrap();
                        if let Some(ref lbl) = done_lbl
                            && i + 1 < bytes
                        {
                            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(lbl))
                                .unwrap();
                        }
                    }
                    if let Some(lbl) = done_lbl {
                        self.asm.emit_item(crate::lir::LirItem::Label(lbl)).unwrap();
                    }
                    if let Some(d) = dst {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        self.emit_store_dst_a(*d);
                    }
                    self.clear_hl_tracking();
                } else {
                    if let (Some(&(la, lu)), Some(&(oa, ou))) =
                        (self.const_addrs.get(lhs), self.const_addrs.get(out))
                    {
                        let l_imm = self.fmt_addr_imm(la, lu);
                        let o_imm = self.fmt_addr_imm(oa, ou);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&l_imm)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&o_imm)).unwrap();
                    } else {
                        self.emit_load_hl_from(*lhs);
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        self.clear_hl_tracking();
                        self.emit_load_hl_from(*out);
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    }
                    for i in 0..bytes {
                        if i > 0 {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                        if i == 0 {
                            if *subtract {
                                emit_inst!(self.asm, Sub, b::imm(u16::from(*imm0))).unwrap();
                            } else {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(u16::from(*imm0)))
                                    .unwrap();
                            }
                        } else if *subtract {
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        } else {
                            emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        }
                        emit_inst!(self.asm, Daa).unwrap();
                        if i + 1 == bytes && is_odd {
                            emit_inst!(self.asm, And, b::imm(0x0F)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::DE)), b::r8(Reg8::A))
                            .unwrap();
                    }
                    if let Some(d) = dst {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                        self.emit_store_dst_a(*d);
                    }
                    self.clear_hl_tracking();
                    self.val_in_reg
                        .retain(|_, r| !RegMask::DE.intersects(r.mask()));
                }
            }
            IrInst::BcdByte {
                dst,
                lhs,
                rhs,
                carry,
                subtract,
            } => {
                self.emit_load_a_from(*lhs);
                emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                self.emit_load_a_from(*rhs);
                emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                self.emit_load_a_from(*carry);
                emit_inst!(self.asm, Rra).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                self.asm
                    .emit_instruction(b::build(
                        if *subtract {
                            b::Opcode::Sbc
                        } else {
                            b::Opcode::Adc
                        },
                        vec![b::r8(Reg8::A), b::r8(Reg8::H)],
                    ))
                    .unwrap();
                emit_inst!(self.asm, Daa).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::imm(0)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                self.clear_hl_tracking();
                self.val_in_reg
                    .retain(|_, r| !crate::regalloc::RegMask::DE.intersects(r.mask()));
                self.emit_store_dst_hl(*dst);
            }
            IrInst::BcdShiftByte {
                dst,
                addr,
                carry,
                left,
            } => {
                self.emit_load_hl_from(*addr);
                emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                self.emit_load_a_from(*carry);
                emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                if *left {
                    emit_inst!(self.asm, Rld).unwrap();
                } else {
                    emit_inst!(self.asm, Rrd).unwrap();
                }
                self.clear_hl_tracking();
                self.emit_store_dst_a(*dst);
            }
            IrInst::Check {
                cond,
                site,
                code,
                kind,
            } => {
                let enabled = match kind {
                    None => true,
                    Some(CheckKind::Overflow) => self.opts.check_overflow,
                    Some(CheckKind::Bounds) => self.opts.check_bounds,
                    Some(CheckKind::Bank) => self.opts.check_bank,
                    Some(CheckKind::Transition) => self.opts.check_transitions,
                };
                if enabled && self.const_vals.get(cond) != Some(&1) {
                    self.runtime_needs.panic_stub = true;
                    self.emit_load_a_from(*cond);
                    let ok = self.fresh_label("bcd_check_ok");
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok)).unwrap();
                    self.emit_load_hl_from(*site);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&(*code as u8))).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok.to_string()))
                        .unwrap();
                    self.clear_hl_tracking();
                }
            }
            IrInst::ConstInt { dst, ty, val } => {
                self.const_vals.insert(*dst, *val);
                if is_const_always_folded(
                    self.program,
                    self.func,
                    *dst,
                    fused_cmp_dsts,
                    self.fused_skip_insts,
                ) {
                    return Ok(());
                }
                let da = self.val_addr(*dst);
                let da_mem = self.fmt_dst_mem(*dst);
                match self.program.type_size(ty) {
                    1 => {
                        self.invalidate_hl_ram(da, 1);
                        let b = (*val & 0xFF) as u8;
                        if b == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                    }
                    2 => {
                        self.clear_hl_tracking();
                        let w = *val as u16;
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&w)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    }
                    4 => self.emit_const32_to(da, true, *val),
                    _ => {}
                }
            }
            IrInst::ConstBool { dst, val } => {
                self.const_vals.insert(*dst, if *val { 1 } else { 0 });
                if is_const_always_folded(
                    self.program,
                    self.func,
                    *dst,
                    fused_cmp_dsts,
                    self.fused_skip_insts,
                ) {
                    return Ok(());
                }
                let da = self.val_addr(*dst);
                self.invalidate_hl_ram(da, 1);
                let da_mem = self.fmt_dst_mem(*dst);
                if *val {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                } else {
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                }
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
            }
            IrInst::LoadLocal { dst, slot, ty } => {
                if self.fa.iy_param_slot == Some(*slot)
                    || self.fa.iy_local_slot.is_some_and(|(s, _)| s == *slot)
                    || self.fa.is_iy_stepped_slot(*slot)
                {
                    self.iy_addrs.insert(*dst, 0);
                    return Ok(());
                }
                if let Some(disp) = self.fa.iy_alias_slot_disp(*slot) {
                    self.iy_addrs.insert(*dst, disp);
                    return Ok(());
                }
                if self.fa.uses_iy_inner_region() {
                    let inner_local_slot = self.fa.ix_inner_region.as_ref().and_then(|r| {
                        matches!(r.kind, crate::analysis::IxInnerKind::LocalSlot { .. })
                            .then_some(self.fa.ix_local_slot)
                            .flatten()
                    });
                    let inner_disp = if inner_local_slot == Some(*slot) {
                        Some(0)
                    } else {
                        self.fa
                            .ix_inner_region
                            .as_ref()
                            .and_then(|r| match &r.kind {
                                crate::analysis::IxInnerKind::StaticElem(inner) => {
                                    inner.alias_slots.get(slot).copied()
                                }
                                crate::analysis::IxInnerKind::LocalSlot { .. } => None,
                            })
                    };
                    if let Some(disp) = inner_disp {
                        self.iy_addrs.insert(*dst, disp);
                        return Ok(());
                    }
                }
                if self.in_inner_ix_region {
                    let inner_local_slot = self.fa.ix_inner_region.as_ref().and_then(|r| {
                        matches!(r.kind, crate::analysis::IxInnerKind::LocalSlot { .. })
                            .then_some(self.fa.ix_local_slot)
                            .flatten()
                    });
                    let inner_disp = if inner_local_slot == Some(*slot) {
                        Some(0)
                    } else {
                        self.fa
                            .ix_inner_region
                            .as_ref()
                            .and_then(|r| match &r.kind {
                                crate::analysis::IxInnerKind::StaticElem(inner) => {
                                    inner.alias_slots.get(slot).copied()
                                }
                                crate::analysis::IxInnerKind::LocalSlot { .. } => None,
                            })
                    };
                    if let Some(disp) = inner_disp {
                        self.record_ix_addr(bb_idx, inst_idx, *dst, disp);
                        return Ok(());
                    }
                    if let Some(disp) = self.fa.outer_ix_alias_slot_disp(*slot) {
                        self.record_outer_ix_addr(*dst, disp);
                        return Ok(());
                    }
                } else if self.fa.is_ix_slot(*slot) {
                    self.record_ix_addr(bb_idx, inst_idx, *dst, 0);
                    return Ok(());
                } else if let Some(disp) = self.fa.ix_alias_slot_disp(*slot) {
                    self.record_ix_addr(bb_idx, inst_idx, *dst, disp);
                    return Ok(());
                }
                if self.iy_target_matches(*dst) {
                    self.clear_hl_tracking();
                    if let Some(RegLoc::BC) = self.fa.reg_alloc.slot_reg(*slot) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                    } else if let Some(RegLoc::DE) = self.fa.reg_alloc.slot_reg(*slot) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                    } else if let Some(&(gid, off)) = self.fa.remat_global_slots.get(slot) {
                        let g = &self.program.globals[gid as usize];
                        let ga = self.layout.global_addrs[&gid].wrapping_add(off);
                        let is_u = g.fixed_addr.is_none() && g.space.is_none();
                        let sa_mem = self.fmt_addr_mem(ga, is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                    } else {
                        let sa_mem =
                            self.fmt_ram_mem(self.layout.slot_addrs[&(self.func.id, *slot)]);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                    }
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                    self.iy_addrs.insert(*dst, 0);
                    if self.iy_bb_ptr_target == Some(*dst) {
                        self.iy_bb_ptr_target = None;
                    }
                    return Ok(());
                }
                if let Some(reg) = self.fa.reg_alloc.slot_reg(*slot) {
                    if can_alias_reg_load(
                        self.program,
                        self.func,
                        &self.fa.reg_alloc,
                        &self.analysis.fn_clobbers,
                        (bb_idx, inst_idx),
                        *dst,
                        reg,
                    ) {
                        self.val_in_reg.insert(*dst, reg);
                        return Ok(());
                    }
                    let da = self.val_addr(*dst);
                    let da_mem = self.fmt_dst_mem(*dst);
                    match reg {
                        RegLoc::C | RegLoc::B | RegLoc::D | RegLoc::E => {
                            self.invalidate_hl_ram(da, 1);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&reg.reg8_name()))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                        }
                        RegLoc::BC => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        }
                        RegLoc::DE => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::E)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        }
                    }
                    return Ok(());
                }
                if bb_idx == 0
                    && let Some(&ep_reg) = self.fa.entry_direct_params.get(slot)
                {
                    match ep_reg {
                        crate::analysis::EntryParamReg::A => {
                            self.entry_a_val = Some(*dst);
                        }
                        crate::analysis::EntryParamReg::Reg(reg) => {
                            self.val_in_reg.insert(*dst, reg);
                        }
                    }
                    return Ok(());
                }
                if let Some(&(gid, off)) = self.fa.remat_global_slots.get(slot) {
                    let g = &self.program.globals[gid as usize];
                    let ga = self.layout.global_addrs[&gid].wrapping_add(off);
                    let is_u = g.fixed_addr.is_none() && g.space.is_none();
                    let src = ConstAddrSrc::Global(gid);
                    if !self.fa.direct_reg_dsts.contains_key(dst)
                        && can_alias_const_addr_load(
                            self.program,
                            self.func,
                            bb_idx,
                            inst_idx,
                            *dst,
                            src,
                        )
                    {
                        self.const_addr_loads.insert(*dst, (ga, is_u));
                        self.const_addr_srcs.insert(*dst, src);
                        return Ok(());
                    }
                    let da = self.val_addr(*dst);
                    let sa_mem = self.fmt_addr_mem(ga, is_u);
                    let da_mem = self.fmt_dst_mem(*dst);
                    match self.program.type_size(ty) {
                        1 => {
                            self.invalidate_hl_ram(da, 1);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                        }
                        2 => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        }
                        4 => {
                            self.clear_hl_tracking();
                            if matches!(ty, IrType::Slice { .. } | IrType::ConstSlice(_))
                                && slice_val_only_uses_ptr(self.func, *dst)
                            {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem))
                                    .unwrap();
                                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL))
                                    .unwrap();
                            } else {
                                self.emit_copy32(ga, is_u, da, true);
                            }
                        }
                        _ => {}
                    }
                    return Ok(());
                }
                let sa = self.layout.slot_addrs[&(self.func.id, *slot)];
                if can_alias_local_load(self.func, bb_idx, inst_idx, *dst, *slot) {
                    self.val_aliases.insert(*dst, sa);
                    self.val_from_local.insert(*dst, *slot);
                    return Ok(());
                }
                let da = self.val_addr(*dst);
                let sa_mem = self.fmt_ram_mem(sa);
                let da_mem = self.fmt_dst_mem(*dst);
                match self.program.type_size(ty) {
                    1 => {
                        self.invalidate_hl_ram(da, 1);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&sa_mem)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                    }
                    2 => {
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    }
                    4 => {
                        self.clear_hl_tracking();
                        if matches!(ty, IrType::Slice { .. } | IrType::ConstSlice(_))
                            && slice_val_only_uses_ptr(self.func, *dst)
                        {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        } else {
                            self.emit_copy32(sa, true, da, true);
                        }
                    }
                    _ => {}
                }
            }
            IrInst::StoreLocal { slot, val, ty } => {
                if self.fused_de_store == Some((bb_idx, inst_idx)) {
                    self.fused_de_store = None;
                    return Ok(());
                }
                if self.fa.is_ix_alias_slot(*slot)
                    || self.fa.is_iy_alias_slot(*slot)
                    || self.fa.iy_local_slot.is_some_and(|(s, _)| s == *slot)
                    || self.fa.remat_global_slots.contains_key(slot)
                {
                    return Ok(());
                }
                if self.fa.is_ix_local_slot(*slot) || self.fa.is_iy_stepped_slot(*slot) {
                    let use_iy =
                        self.fa.is_iy_stepped_slot(*slot) || self.fa.uses_iy_inner_region();
                    if !use_iy
                        && let Some(ref reg) = self.fa.ix_inner_region
                        && matches!(
                            reg.kind,
                            crate::analysis::IxInnerKind::LocalSlot { init_inst_idx }
                                if reg.pre_bb_idx == bb_idx && init_inst_idx == inst_idx
                        )
                    {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                        if reg.spill_outer_ix
                            && let Some(sa) = self.outer_ix_spill_addr
                        {
                            let sa_mem = self.fmt_ram_mem(sa);
                            emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::IX)).unwrap();
                        }
                    }
                    let idx_reg = if use_iy { "iy" } else { "ix" };
                    let emit_idx_add = |asm: &mut LirEmission, k: i16| match k {
                        0 => {}
                        1 => {
                            emit_inst!(asm, Inc, b::arg(&idx_reg)).unwrap();
                        }
                        2 => {
                            emit_inst!(asm, Inc, b::arg(&idx_reg)).unwrap();
                            emit_inst!(asm, Inc, b::arg(&idx_reg)).unwrap();
                        }
                        -1 => {
                            emit_inst!(asm, Dec, b::arg(&idx_reg)).unwrap();
                        }
                        -2 => {
                            emit_inst!(asm, Dec, b::arg(&idx_reg)).unwrap();
                            emit_inst!(asm, Dec, b::arg(&idx_reg)).unwrap();
                        }
                        _ => {
                            emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&(k as u16))).unwrap();
                            emit_inst!(asm, Add, b::arg(&idx_reg), b::r16(Reg16::DE)).unwrap();
                        }
                    };
                    let self_disp = if use_iy {
                        self.iy_addrs.get(val).copied()
                    } else {
                        self.ix_addrs.get(val).copied()
                    };
                    if let Some(&k) = self.fused_ix_step.get(val) {
                        emit_idx_add(self.asm, k);
                    } else if let Some(&(addr, is_u)) = self.const_addrs.get(val) {
                        let imm = self.fmt_addr_imm(addr, is_u);
                        emit_inst!(self.asm, Ld, b::arg(&idx_reg), b::arg(&imm)).unwrap();
                    } else if let Some((sym, off)) = self.rom_addrs.get(val) {
                        if *off == 0 {
                            emit_inst!(self.asm, Ld, b::arg(&idx_reg), b::arg(&sym)).unwrap();
                        } else {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::arg(&idx_reg),
                                b::offset_arg(b::arg(&sym), b::arg(&off), false)
                            )
                            .unwrap();
                        }
                    } else if let Some(&c) = self.const_vals.get(val) {
                        emit_inst!(self.asm, Ld, b::arg(&idx_reg), b::arg(&(c as u16))).unwrap();
                    } else if let Some(disp) = self_disp {
                        emit_idx_add(self.asm, disp as i16);
                    } else if self.val_in_reg.get(val) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                        emit_inst!(self.asm, Pop, b::arg(&idx_reg)).unwrap();
                    } else if self.val_in_reg.get(val) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Pop, b::arg(&idx_reg)).unwrap();
                    } else {
                        self.emit_load_hl_from(*val);
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Pop, b::arg(&idx_reg)).unwrap();
                    }
                    if use_iy {
                        self.iy_addrs.clear();
                    } else {
                        self.ix_addrs.clear();
                        self.ix_val_loads.clear();
                        self.index_cse.retain(|(b, _, _), _| !b.starts_with("ix:"));
                    }
                    return Ok(());
                }
                if !self.fused_reg_step.contains_key(val)
                    && self.fa.direct_reg_dsts.get(val)
                        == self.fa.reg_alloc.slot_reg(*slot).as_ref()
                    && self.fa.direct_reg_dsts.contains_key(val)
                {
                    return Ok(());
                }
                if let Some(reg) = self.fa.reg_alloc.slot_reg(*slot) {
                    if matches!(self.hl_ptr, Some((HlBase::BcReg, _)))
                        && reg.mask().intersects(RegMask::BC)
                    {
                        self.hl_ptr = None;
                    }
                    if let Some(&k) = self.fused_reg_step.get(val) {
                        match reg {
                            RegLoc::BC => {
                                let mnem = if k > 0 {
                                    b::build(b::Opcode::Inc, vec![b::r16(Reg16::BC)])
                                } else {
                                    b::build(b::Opcode::Dec, vec![b::r16(Reg16::BC)])
                                };
                                for _ in 0..k.abs() {
                                    self.asm.emit_instruction((mnem).clone()).unwrap();
                                }
                            }
                            RegLoc::DE => {
                                let mnem = if k > 0 {
                                    b::build(b::Opcode::Inc, vec![b::r16(Reg16::DE)])
                                } else {
                                    b::build(b::Opcode::Dec, vec![b::r16(Reg16::DE)])
                                };
                                for _ in 0..k.abs() {
                                    self.asm.emit_instruction((mnem).clone()).unwrap();
                                }
                            }
                            RegLoc::B | RegLoc::C | RegLoc::D | RegLoc::E => {
                                let r = reg.reg8_name();
                                let mnem = if k > 0 {
                                    b::Opcode::Inc
                                } else {
                                    b::Opcode::Dec
                                };
                                for _ in 0..k.abs() {
                                    self.asm
                                        .emit_instruction(b::build(mnem, vec![b::arg(&r)]))
                                        .unwrap();
                                }
                            }
                        }
                        self.val_in_reg
                            .retain(|_, &mut vr| !vr.mask().intersects(reg.mask()));
                        return Ok(());
                    }
                    match reg {
                        RegLoc::C | RegLoc::B | RegLoc::D | RegLoc::E => {
                            let r = reg.reg8_name();
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&((c & 0xFF) as u8)))
                                    .unwrap();
                            } else if let Some(&src_r) = self.val_in_reg.get(val) {
                                if src_r != reg {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::arg(&r),
                                        b::arg(&src_r.reg8_name())
                                    )
                                    .unwrap();
                                }
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(val) {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::arg(&r),
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                                )
                                .unwrap();
                            } else {
                                self.emit_load_a_from(*val);
                                emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                            }
                        }
                        RegLoc::BC => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(c as u16)))
                                    .unwrap();
                            } else if self.val_in_reg.get(val) == Some(&RegLoc::BC) {
                                // already in BC
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(val) {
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
                                    b::index_arg(
                                        crate::lir::IndexReg::IX,
                                        b::arg(&(disp + 1)),
                                        false,
                                    )
                                )
                                .unwrap();
                            } else {
                                self.emit_load_hl_from(*val);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::L)).unwrap();
                            }
                        }
                        RegLoc::DE => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&(c as u16)))
                                    .unwrap();
                            } else if self.val_in_reg.get(val) == Some(&RegLoc::DE) {
                                // already in DE
                            } else if let Some(&(disp, _)) = self.ix_val_loads.get(val) {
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
                            } else {
                                self.emit_load_hl_from(*val);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                            }
                        }
                    }
                    self.val_in_reg
                        .retain(|_, &mut vr| !vr.mask().intersects(reg.mask()));
                    return Ok(());
                }
                let sa = self.layout.slot_addrs[&(self.func.id, *slot)];
                let sa_mem = self.fmt_ram_mem(sa);
                let sz = self.program.type_size(ty);
                self.invalidate_hl_ram(sa, sz);
                if let Some(&c) = self.const_vals.get(val) {
                    match sz {
                        1 => {
                            let b = (c & 0xFF) as u8;
                            if b == 0 {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r8(Reg8::A)).unwrap();
                        }
                        2 => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(c as u16)))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::HL)).unwrap();
                        }
                        4 => self.emit_const32_to(sa, true, c),
                        _ => {}
                    }
                } else {
                    match sz {
                        1 => {
                            self.emit_load_a_from(*val);
                            emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r8(Reg8::A)).unwrap();
                        }
                        2 => {
                            self.emit_load_hl_from(*val);
                            emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::HL)).unwrap();
                            self.hl_ptr = Some((HlBase::RamPtr(sa), 0));
                            self.hl_val = Some(*val);
                        }
                        4 => {
                            self.clear_hl_tracking();
                            if let Some(&(ptr, len)) = self.const_slices.get(val) {
                                let sa_lo = self.fmt_ram_mem(sa);
                                let sa_hi = self.fmt_ram_mem(sa.wrapping_add(2));
                                self.emit_load_hl_from(ptr);
                                emit_inst!(self.asm, Ld, b::arg(&sa_lo), b::r16(Reg16::HL))
                                    .unwrap();
                                self.emit_load_hl_from(len);
                                emit_inst!(self.asm, Ld, b::arg(&sa_hi), b::r16(Reg16::HL))
                                    .unwrap();
                                self.clear_hl_tracking();
                            } else {
                                self.emit_copy32_from_val(*val, sa, true);
                            }
                        }
                        _ => {}
                    }
                }
            }
            IrInst::AddrLocal { dst, slot } => {
                if self.fa.iy_param_slot == Some(*slot)
                    || self.fa.iy_local_slot.is_some_and(|(s, _)| s == *slot)
                {
                    self.iy_param_addr_vals.insert(*dst, 0);
                    return Ok(());
                }
                if let Some(disp) = self.fa.iy_alias_slot_disp(*slot) {
                    self.iy_param_addr_vals.insert(*dst, disp);
                    return Ok(());
                }
                if self.in_inner_ix_region {
                    let inner_local_slot = self.fa.ix_inner_region.as_ref().and_then(|r| {
                        matches!(r.kind, crate::analysis::IxInnerKind::LocalSlot { .. })
                            .then_some(self.fa.ix_local_slot)
                            .flatten()
                    });
                    let inner_disp = if inner_local_slot == Some(*slot) {
                        Some(0)
                    } else {
                        self.fa
                            .ix_inner_region
                            .as_ref()
                            .and_then(|r| match &r.kind {
                                crate::analysis::IxInnerKind::StaticElem(inner) => {
                                    inner.alias_slots.get(slot).copied()
                                }
                                crate::analysis::IxInnerKind::LocalSlot { .. } => None,
                            })
                    };
                    if let Some(disp) = inner_disp {
                        self.ix_param_addr_vals.insert(*dst, disp);
                        return Ok(());
                    }
                    if let Some(disp) = self.fa.outer_ix_alias_slot_disp(*slot) {
                        self.outer_ix_param_addr_vals.insert(*dst, disp);
                        return Ok(());
                    }
                } else if self.fa.is_ix_slot(*slot) {
                    self.ix_param_addr_vals.insert(*dst, 0);
                    return Ok(());
                } else if let Some(disp) = self.fa.ix_alias_slot_disp(*slot) {
                    self.ix_param_addr_vals.insert(*dst, disp);
                    if self.fa.outer_ix_alias_slot_disp(*slot).is_some() {
                        self.outer_ix_param_addr_vals.insert(*dst, disp);
                    }
                    return Ok(());
                }
                let sa = self.layout.slot_addrs[&(self.func.id, *slot)];
                self.const_addrs.insert(*dst, (sa, true));
                self.const_addr_srcs
                    .insert(*dst, ConstAddrSrc::Local(*slot));
                if is_const_addr_always_folded(self.program, self.func, *dst, self.fused_skip_insts)
                {
                    return Ok(());
                }
                let sa_imm = self.fmt_ram_imm(sa);
                let da_mem = self.fmt_dst_mem(*dst);
                self.clear_hl_tracking();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_imm)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                self.hl_val = Some(*dst);
            }
            IrInst::AddrGlobal { dst, global } => {
                let g = &self.program.globals[*global as usize];
                if g.in_rom || g.is_extern {
                    self.rom_addrs.insert(*dst, (g.name.clone(), 0));
                    if is_const_addr_always_folded(
                        self.program,
                        self.func,
                        *dst,
                        self.fused_skip_insts,
                    ) {
                        return Ok(());
                    }
                    self.clear_hl_tracking();
                    let da_mem = self.fmt_dst_mem(*dst);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&g.name)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    self.hl_val = Some(*dst);
                } else {
                    let ga = self.layout.global_addrs[global];
                    let is_u = g.fixed_addr.is_none() && g.space.is_none();
                    self.const_addrs.insert(*dst, (ga, is_u));
                    self.const_addr_srcs
                        .insert(*dst, ConstAddrSrc::Global(*global));
                    if is_const_addr_always_folded(
                        self.program,
                        self.func,
                        *dst,
                        self.fused_skip_insts,
                    ) {
                        return Ok(());
                    }
                    self.clear_hl_tracking();
                    let da_mem = self.fmt_dst_mem(*dst);
                    let ga_imm = self.fmt_addr_imm(ga, is_u);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&ga_imm)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    self.hl_val = Some(*dst);
                }
            }
            IrInst::AddrFn { dst, target } => {
                let sym = match target {
                    IrFnTarget::Fn(fid) => z80_sym(&self.program.functions[*fid as usize].name),
                    IrFnTarget::Extern(eid) => self.program.externs[*eid as usize].name.clone(),
                };
                self.rom_addrs.insert(*dst, (sym.clone(), 0));
                if is_const_addr_always_folded(self.program, self.func, *dst, self.fused_skip_insts)
                {
                    return Ok(());
                }
                self.clear_hl_tracking();
                let da_mem = self.fmt_dst_mem(*dst);
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sym)).unwrap();
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                self.hl_val = Some(*dst);
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                if let Some(&disp) = self.ix_addrs.get(base)
                    && let Some(new_disp) = (disp as i32)
                        .checked_add(*byte_offset as i32)
                        .filter(|&d| (-128..=125).contains(&d))
                {
                    self.record_ix_addr(bb_idx, inst_idx, *dst, new_disp as i8);
                    return Ok(());
                }
                if let Some(&disp) = self.iy_addrs.get(base)
                    && let Some(new_disp) = (disp as i32)
                        .checked_add(*byte_offset as i32)
                        .filter(|&d| (0..=125).contains(&d))
                {
                    self.iy_addrs.insert(*dst, new_disp as i8);
                    return Ok(());
                }
                if self.in_inner_ix_region
                    && let Some(&disp) = self.outer_ix_addrs.get(base)
                    && let Some(new_disp) = (disp as i32)
                        .checked_add(*byte_offset as i32)
                        .filter(|&d| (-128..=125).contains(&d))
                {
                    self.record_outer_ix_addr(*dst, new_disp as i8);
                    return Ok(());
                }
                if let Some(&(baddr, is_u)) = self.const_addrs.get(base) {
                    let folded = baddr.wrapping_add(*byte_offset);
                    self.const_addrs.insert(*dst, (folded, is_u));
                    if let Some(&src) = self.const_addr_srcs.get(base) {
                        self.const_addr_srcs.insert(*dst, src);
                    }
                    if is_const_addr_always_folded(
                        self.program,
                        self.func,
                        *dst,
                        self.fused_skip_insts,
                    ) {
                        return Ok(());
                    }
                    self.clear_hl_tracking();
                    let da_mem = self.fmt_dst_mem(*dst);
                    let folded_imm = self.fmt_addr_imm(folded, is_u);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&folded_imm)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    self.hl_val = Some(*dst);
                } else if let Some((sym, off)) = self.rom_addrs.get(base).cloned() {
                    let new_off = off.wrapping_add(*byte_offset);
                    self.rom_addrs.insert(*dst, (sym.clone(), new_off));
                    if is_const_addr_always_folded(
                        self.program,
                        self.func,
                        *dst,
                        self.fused_skip_insts,
                    ) {
                        return Ok(());
                    }
                    self.clear_hl_tracking();
                    let da_mem = self.fmt_dst_mem(*dst);
                    if new_off == 0 {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sym)).unwrap();
                    } else {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::HL),
                            b::offset_arg(b::arg(&sym), b::arg(&new_off), false)
                        )
                        .unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    self.hl_val = Some(*dst);
                } else {
                    let base_key = if self.val_in_reg.get(base) == Some(&RegLoc::BC) {
                        Some(HlBase::BcReg)
                    } else if let Some(&(fixed_addr, true)) = self.const_addr_loads.get(base)
                        && matches!(
                            self.const_addr_srcs.get(base),
                            Some(&ConstAddrSrc::Local(_))
                        )
                    {
                        Some(HlBase::RamPtr(fixed_addr))
                    } else if !self.const_vals.contains_key(base)
                        && self.lookup_const_addr_load(*base).is_none()
                        && !self.ix_val_loads.contains_key(base)
                        && !self.ix_addrs.contains_key(base)
                        && !self.iy_addrs.contains_key(base)
                        && !self.outer_ix_addrs.contains_key(base)
                    {
                        self.val_aliases
                            .get(base)
                            .copied()
                            .or_else(|| self.try_val_addr(*base))
                            .map(HlBase::RamPtr)
                    } else {
                        None
                    };
                    let target_off = *byte_offset as i32;
                    let walked = if let (Some(bk), Some((cur_bk, cur_off))) =
                        (base_key, self.hl_ptr)
                        && bk == cur_bk
                    {
                        let delta = target_off - cur_off;
                        let walk_bytes = delta.abs();
                        let reload_base_bytes = if matches!(bk, HlBase::BcReg) { 2 } else { 3 };
                        let reload_off_bytes = if target_off == 0 {
                            0
                        } else if target_off <= 3 {
                            target_off
                        } else {
                            4
                        };
                        let reload_bytes = reload_base_bytes + reload_off_bytes;
                        if walk_bytes <= 4 && (walk_bytes <= 2 || walk_bytes < reload_bytes) {
                            let step = if delta > 0 {
                                b::build(b::Opcode::Inc, vec![b::r16(Reg16::HL)])
                            } else {
                                b::build(b::Opcode::Dec, vec![b::r16(Reg16::HL)])
                            };
                            for _ in 0..walk_bytes {
                                self.asm.emit_instruction((step).clone()).unwrap();
                            }
                            true
                        } else if delta != 0 && 4 < reload_bytes {
                            // #816: Walking `HL` by a strided delta (`ld de, delta; add hl, de` = 4 B)
                            // beats reloading `base` + adding `target_off` (6–7 B) and lets dead-store
                            // DCE eliminate the `base` RAM spill altogether.
                            let d16 = (delta as i16) as u16;
                            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&d16)).unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            true
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !walked {
                        self.emit_load_hl_from(*base);
                        if (1..=3).contains(byte_offset) {
                            for _ in 0..*byte_offset {
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            }
                        } else if *byte_offset > 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&byte_offset))
                                .unwrap();
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                        }
                    }
                    if self.iy_target_matches(*dst) {
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                        self.iy_addrs.insert(*dst, 0);
                        if self.iy_bb_ptr_target == Some(*dst) {
                            self.iy_bb_ptr_target = None;
                        }
                        return Ok(());
                    }
                    let da = self.val_addr(*dst);
                    let da_mem = self.fmt_dst_mem(*dst);
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    let da_clobbers_base = matches!(
                        base_key,
                        Some(HlBase::RamPtr(pa)) if ranges_overlap(pa, 2, da, 2)
                    );
                    self.invalidate_hl_ram(da, 2);
                    self.hl_ptr = if da_clobbers_base {
                        None
                    } else {
                        base_key.map(|bk| (bk, target_off))
                    };
                    self.hl_val = Some(*dst);
                }
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                site_id,
            } => {
                let is_inner_static =
                    self.in_inner_ix_region && self.fa.is_inner_ix_static_val(*dst);
                let is_iy_inner_static = self.fa.uses_iy_inner_region()
                    && self
                        .fa
                        .ix_inner_region
                        .as_ref()
                        .is_some_and(|r| r.inner_bbs.contains(&self.func.blocks[bb_idx].id))
                    && self.fa.is_inner_ix_static_val(*dst);
                let is_outer_static = self
                    .fa
                    .ix_static_elem
                    .as_ref()
                    .is_some_and(|ise| ise.index_vals.contains(dst));
                let outer_hoisted = is_outer_static
                    && self.fa.ix_static_elem.as_ref().is_some_and(|ise| {
                        ise.hoist_param.is_some() && (!self.opts.check_bounds || ise.len == 0)
                    });
                if outer_hoisted {
                    if self.in_inner_ix_region {
                        self.record_outer_ix_addr(*dst, 0);
                    } else {
                        self.record_ix_addr(bb_idx, inst_idx, *dst, 0);
                    }
                    return Ok(());
                }
                let is_ix_static_elem =
                    is_inner_static || (is_outer_static && !self.in_inner_ix_region);
                let is_outer_static_in_inner = is_outer_static
                    && self.in_inner_ix_region
                    && self.outer_ix_spill_addr.is_some();
                let (eff_index, idx_size) = if let Some(&u8_v) = self.fused_index_u8_cast.get(index)
                {
                    (u8_v, 1u16)
                } else {
                    (*index, val_sizes.get(index).copied().unwrap_or(1))
                };
                // Constant-index folding: `base[CONST]` -> direct `const_addrs` / `rom_addrs` / `ix_addrs`!
                if let Some(&c_idx) = self.const_vals.get(&eff_index)
                    && (!self.opts.check_bounds
                        || *len == 0
                        || (c_idx >= 0 && (c_idx as u32) < *len))
                    && let Some(byte_off) = u16::try_from(c_idx)
                        .ok()
                        .and_then(|i| i.checked_mul(*elem_size))
                {
                    if let Some(&disp) = self.ix_addrs.get(base)
                        && let Some(new_disp) = (disp as i32)
                            .checked_add(byte_off as i32)
                            .filter(|&d| (-128..=125).contains(&d))
                    {
                        let same_ix_epoch = if self.fa.ix_local_slot.is_some() {
                            let mut epoch_ok = true;
                            let mut seen_store = false;
                            for (bi, b) in self.func.blocks.iter().enumerate() {
                                if bi != bb_idx {
                                    if b.insts.iter().any(|u| u.uses_val(*dst))
                                        || matches!(
                                            b.term,
                                            Terminator::Return(Some(v))
                                                | Terminator::Branch { cond: v, .. }
                                                if v == *dst
                                        )
                                    {
                                        epoch_ok = false;
                                        break;
                                    }
                                    continue;
                                }
                                for u in b.insts.iter().skip(inst_idx + 1) {
                                    if u.uses_val(*dst) && seen_store {
                                        epoch_ok = false;
                                        break;
                                    }
                                    if matches!(u, IrInst::StoreLocal { slot, .. } if self.fa.is_ix_local_slot(*slot))
                                    {
                                        seen_store = true;
                                    }
                                }
                                if !epoch_ok {
                                    break;
                                }
                            }
                            epoch_ok
                        } else {
                            true
                        };
                        let all_ix_folded = same_ix_epoch
                            && self.func.blocks.iter().all(|b| {
                                b.insts.iter().all(|u| {
                                    !u.uses_val(*dst)
                                        || matches!(u, IrInst::FieldAddr { base: ub, .. } if *ub == *dst)
                                        || matches!(u, IrInst::IndexAddr { base: ub, index: ui, .. } if *ub == *dst && *ui != *dst)
                                        || matches!(u, IrInst::LoadPtr { addr: ua, .. } if *ua == *dst)
                                        || matches!(u, IrInst::StorePtr { addr: ua, val: uv, .. } if *ua == *dst && *uv != *dst)
                                }) && !matches!(
                                    b.term,
                                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == *dst
                                )
                            });
                        if all_ix_folded {
                            self.record_ix_addr(bb_idx, inst_idx, *dst, new_disp as i8);
                            return Ok(());
                        }
                    }
                    if let Some(&(baddr, is_u)) = self.const_addrs.get(base) {
                        let folded = baddr.wrapping_add(byte_off);
                        self.const_addrs.insert(*dst, (folded, is_u));
                        if let Some(&src) = self.const_addr_srcs.get(base) {
                            self.const_addr_srcs.insert(*dst, src);
                        }
                        if is_const_addr_always_folded(
                            self.program,
                            self.func,
                            *dst,
                            self.fused_skip_insts,
                        ) {
                            return Ok(());
                        }
                        let folded_imm = self.fmt_addr_imm(folded, is_u);
                        let da_mem = self.fmt_dst_mem(*dst);
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&folded_imm)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        self.hl_val = Some(*dst);
                        return Ok(());
                    }
                    if let Some((sym, off)) = self.rom_addrs.get(base).cloned() {
                        let new_off = off.wrapping_add(byte_off);
                        self.rom_addrs.insert(*dst, (sym.clone(), new_off));
                        if is_const_addr_always_folded(
                            self.program,
                            self.func,
                            *dst,
                            self.fused_skip_insts,
                        ) {
                            return Ok(());
                        }
                        self.clear_hl_tracking();
                        let da_mem = self.fmt_dst_mem(*dst);
                        if new_off == 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sym)).unwrap();
                        } else {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::HL),
                                b::offset_arg(b::arg(&sym), b::arg(&new_off), false)
                            )
                            .unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                        self.hl_val = Some(*dst);
                        return Ok(());
                    }
                }
                // Same-BB `IndexAddr` CSE: reuse already-computed `base + index * elem_size`!
                let cse_base_key = if let Some(&disp) = self.ix_addrs.get(base) {
                    Some(format!("ix:{disp}"))
                } else if let Some(&(baddr, is_u)) = self.const_addrs.get(base) {
                    let kind = if is_u { "ram" } else { "fix" };
                    Some(format!("{kind}:{baddr:04X}"))
                } else if let Some((sym, off)) = self.rom_addrs.get(base) {
                    Some(format!("rom:{sym}:{off}"))
                } else {
                    None
                };
                let reg_idx = self
                    .val_in_reg
                    .get(&eff_index)
                    .copied()
                    .filter(|r| r.byte_size() == 1);
                let idx_key = if let Some(&c_idx) = self.const_vals.get(&eff_index) {
                    Some(IndexKey::Const(c_idx))
                } else if idx_size == 1
                    && let Some(r) = reg_idx
                {
                    Some(IndexKey::Reg(r))
                } else if !self.ix_val_loads.contains_key(&eff_index)
                    && self.lookup_const_addr_load(eff_index).is_none()
                {
                    self.val_aliases
                        .get(&eff_index)
                        .copied()
                        .or_else(|| self.try_val_addr(eff_index))
                        .map(|ia| IndexKey::Mem(ia, idx_size.clamp(1, 2)))
                } else {
                    None
                };
                if let (Some(bkey), Some(ik)) = (cse_base_key.as_ref(), idx_key)
                    && !is_ix_static_elem
                    && !is_outer_static_in_inner
                    && !is_iy_inner_static
                    && !self.iy_target_matches(*dst)
                    && let Some(&prev_da) = self.index_cse.get(&(bkey.clone(), ik, *elem_size))
                {
                    let da = self.val_addr(*dst);
                    let da_mem = self.fmt_dst_mem(*dst);
                    let pda_mem = self.fmt_ram_mem(prev_da);
                    self.clear_hl_tracking();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&pda_mem)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    self.hl_ptr = Some((HlBase::RamPtr(da), 0));
                    self.hl_val = Some(*dst);
                    return Ok(());
                }
                let small_u8_mul = is_small_u8_array_mul(*len as u16, *elem_size);
                let need_bounds_check = self.opts.check_bounds && *len > 0;
                // #583: When the index is proven in `0..=1` (e.g. `u8 in 0..=1`, `tick & 1`, or
                // unchecked 2-element array), select `&A[0]` vs `&A[1]` directly instead of
                // emitting a multi-instruction shift-add multiply (`idx * N`).
                let idx_is_01 =
                    self.possible_bits(eff_index) <= 1 || (*len == 2 && !need_bounds_check);
                let two_elem_select = *elem_size >= 3
                    && idx_is_01
                    && (!need_bounds_check || (*len >= 2 && self.possible_bits(eff_index) <= 1))
                    && (self.const_addrs.contains_key(base)
                        || self.rom_addrs.contains_key(base)
                        || !elem_size.is_power_of_two());
                let use_mul_a = idx_size == 1
                    && !need_bounds_check
                    && !small_u8_mul
                    && !two_elem_select
                    && self.shared_muls.contains(elem_size);
                // Compact 8-bit indexing into an IX struct array field (`ix + disp + u8`) when
                // bounds checks are disabled and `disp + len - 1 <= 255` fits in 8 bits without carry.
                let compact_ix_byte = idx_size == 1
                    && *elem_size == 1
                    && *len > 0
                    && !need_bounds_check
                    && self
                        .ix_addrs
                        .get(base)
                        .is_some_and(|&d| d > 0 && (d as u32) + (*len - 1) <= 255);
                let aligned256_fixed_byte = idx_size == 1
                    && *elem_size == 1
                    && !need_bounds_check
                    && self.const_addrs.get(base).is_some_and(|&(baddr, is_u)| {
                        if is_u && self.opts.relocatable_ram {
                            return false;
                        }
                        let lo = (baddr & 0xFF) as u32;
                        lo == 0 || (*len > 0 && lo + *len <= 256)
                    });
                let preserve_de_u8_static = idx_size == 1
                    && *elem_size == 1
                    && self.const_addrs.contains_key(base)
                    && self
                        .fa
                        .reg_alloc
                        .slot_regs
                        .values()
                        .any(|r| r.mask().intersects(crate::regalloc::RegMask::DE))
                    && !self.func.blocks.iter().any(|b| {
                        b.insts.iter().any(|i| {
                            matches!(
                                i,
                                IrInst::Call { .. }
                                    | IrInst::CallIndirect { .. }
                                    | IrInst::ExternCall { .. }
                                    | IrInst::StateDispatch { .. }
                                    | IrInst::StateTransition { .. }
                            )
                        })
                    });
                let de_clean_carry_u8_byte = !aligned256_fixed_byte
                    && preserve_de_u8_static
                    && !need_bounds_check
                    && self
                        .const_addrs
                        .get(base)
                        .is_some_and(|&(_, is_u)| !(is_u && self.opts.relocatable_ram));
                let aligned256_sym_expr: Option<crate::lir::SymExpr> = if !aligned256_fixed_byte
                    && idx_size == 1
                    && *elem_size == 1
                    && !need_bounds_check
                    && let Some((sym, off)) = self.rom_addrs.get(base)
                    && (*off & 0xFF) == 0
                    && self.program.globals.iter().any(|g| {
                        g.in_rom
                            && !g.is_extern
                            && g.name == *sym
                            && g.align >= 256
                            && g.align.is_multiple_of(256)
                    }) {
                    if *off == 0 {
                        Some(crate::lir::SymExpr::Sym(sym.clone()))
                    } else {
                        i16::try_from(*off)
                            .ok()
                            .map(|o| crate::lir::SymExpr::SymOffset(sym.clone(), o))
                    }
                } else {
                    None
                };
                let aligned256_sym_byte = aligned256_sym_expr.is_some();
                if (aligned256_fixed_byte || aligned256_sym_byte)
                    && !is_ix_static_elem
                    && !is_outer_static_in_inner
                    && !is_iy_inner_static
                    && !self.iy_target_matches(*dst)
                    && can_defer_aligned256(
                        self.program,
                        self.func,
                        bb_idx,
                        inst_idx,
                        *dst,
                        eff_index,
                        &self.const_vals,
                        &self.val_in_reg,
                        &self.val_from_local,
                        &self.ix_val_loads,
                        self.fa,
                        &self.fa.reg_alloc,
                        &self.analysis.fn_clobbers,
                        &self.fa.escaped_locals,
                    )
                {
                    let base_info = if let Some(sym) = aligned256_sym_expr {
                        crate::codegen::Aligned256Base::SymHi(sym)
                    } else {
                        let baddr = self.const_addrs[base].0;
                        crate::codegen::Aligned256Base::Fixed {
                            hi: (baddr >> 8) as u8,
                            lo: (baddr & 0xFF) as u8,
                        }
                    };
                    self.aligned256_addrs.insert(*dst, (base_info, eff_index));
                    return Ok(());
                }
                if compact_ix_byte {
                    let disp = self.ix_addrs[base] as u8;
                    self.emit_load_a_from(eff_index);
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&disp)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                } else if aligned256_fixed_byte {
                    let baddr = self.const_addrs[base].0;
                    let hi = (baddr >> 8) as u8;
                    let lo = (baddr & 0xFF) as u8;
                    if lo == 0 {
                        if let Some(r) = reg_idx {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&r.reg8_name()))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(eff_index);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        }
                    } else {
                        if let Some(r) = reg_idx {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r.reg8_name()))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(eff_index);
                        }
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&lo)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                } else if de_clean_carry_u8_byte {
                    let baddr = self.const_addrs[base].0;
                    let hi = (baddr >> 8) as u8;
                    let lo = (baddr & 0xFF) as u8;
                    if let Some(r) = reg_idx {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r.reg8_name())).unwrap();
                    } else {
                        self.emit_load_a_from(eff_index);
                    }
                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&lo)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::arg(&hi)).unwrap();
                    emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    self.last_a_val = None;
                } else if let Some(sym) = aligned256_sym_expr {
                    if let Some(r) = reg_idx {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&r.reg8_name())).unwrap();
                    } else {
                        self.emit_load_a_from(eff_index);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    }
                    self.asm
                        .emit_item(crate::lir::LirItem::Inst(crate::lir::LirInst::Ld8SymHi {
                            dst: Reg8::H,
                            sym,
                        }))
                        .unwrap();
                } else if two_elem_select {
                    // Load the 0/1 index into `A`.
                    if idx_size == 1 {
                        if let Some(r) = reg_idx {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r.reg8_name()))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(eff_index);
                        }
                    } else if self.val_in_reg.get(&eff_index) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                    } else if self.val_in_reg.get(&eff_index) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                    } else {
                        self.emit_load_a_from(eff_index);
                    }
                    let done_lbl = self.fresh_label("idx2");
                    if let Some(&(baddr, is_u)) = self.const_addrs.get(base) {
                        let b0 = self.fmt_addr_imm(baddr, is_u);
                        let b1 = self.fmt_addr_imm(baddr.wrapping_add(*elem_size), is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&b0)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&b1)).unwrap();
                    } else if let Some((sym, off)) = self.rom_addrs.get(base).cloned() {
                        if off == 0 {
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sym)).unwrap();
                        } else {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r16(Reg16::HL),
                                b::offset_arg(b::arg(&sym), b::arg(&off), false)
                            )
                            .unwrap();
                        }
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl))
                            .unwrap();
                        let off1 = off.wrapping_add(*elem_size);
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::HL),
                            b::offset_arg(b::arg(&sym), b::arg(&off1), false)
                        )
                        .unwrap();
                    } else {
                        // Dynamic base: load base into HL (preserving A), then add elem_size if A != 0.
                        if let Some(&disp) = self.ix_addrs.get(base) {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            if disp != 0 {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r16(Reg16::DE),
                                    b::arg(&((disp as i16) as u16))
                                )
                                .unwrap();
                                emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                    .unwrap();
                            }
                        } else if self.val_in_reg.get(base) == Some(&RegLoc::BC) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::B)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                        } else {
                            self.emit_load_hl_from(*base);
                        }
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&done_lbl))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(elem_size)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(done_lbl))
                        .unwrap();
                    self.clear_hl_tracking();
                    self.last_a_val = None;
                } else if small_u8_mul && !need_bounds_check {
                    if idx_size == 1 {
                        if let Some(r) = reg_idx {
                            let rname = r.reg8_name();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&rname)).unwrap();
                            emit_mul_u8_const(*elem_size, rname, self.asm);
                        } else {
                            self.emit_load_a_from(eff_index);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            emit_mul_u8_const(*elem_size, "l", self.asm);
                        }
                    } else if self.val_in_reg.get(&eff_index) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                        emit_mul_u8_const(*elem_size, "c", self.asm);
                    } else if self.val_in_reg.get(&eff_index) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                        emit_mul_u8_const(*elem_size, "e", self.asm);
                    } else {
                        self.emit_load_a_from(eff_index);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_mul_u8_const(*elem_size, "l", self.asm);
                    }
                } else if use_mul_a {
                    if let Some(r) = reg_idx {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r.reg8_name())).unwrap();
                    } else {
                        self.emit_load_a_from(eff_index);
                    }
                    emit_inst!(
                        self.asm,
                        Call,
                        b::symbol(format!("__aun_mul_a_{}", elem_size))
                    )
                    .unwrap();
                } else {
                    if idx_size == 1 {
                        if let Some(r) = reg_idx {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&r.reg8_name()))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(eff_index);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                    } else {
                        self.emit_load_hl_from(eff_index);
                    }

                    // Bounds check: index < len (eliminated in Release!)
                    if need_bounds_check {
                        if idx_size == 1 && *len >= 256 {
                            // Any unsigned `u8` index is strictly less than `len >= 256`.
                        } else if idx_size == 1 && *len <= 255 {
                            self.runtime_needs.panic_stub = true;
                            let ok_lbl = self.fresh_label("idx_ok");
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Cp, b::arg(&(*len as u8))).unwrap();
                            emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&ok_lbl)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::arg(&(PanicCode::Bounds as u8))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                            emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string()))
                                .unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                                .unwrap();
                        } else {
                            self.runtime_needs.panic_stub = true;
                            let ok_lbl = self.fresh_label("idx_ok");
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&len)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE))
                                .unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&ok_lbl)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::arg(&(PanicCode::Bounds as u8))
                            )
                            .unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                            emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string()))
                                .unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                                .unwrap();
                        }
                    }

                    // Multiply HL by constant elem_size (use 8-bit inline for small arrays,
                    // outline repeated non-pow2 sizes into `__aun_mul_hl_<k>`)
                    if small_u8_mul {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                        emit_mul_u8_const(*elem_size, "l", self.asm);
                    } else if self.shared_muls.contains(elem_size) {
                        emit_inst!(
                            self.asm,
                            Call,
                            b::symbol(format!("__aun_mul_hl_{}", elem_size))
                        )
                        .unwrap();
                    } else {
                        emit_mul_hl_const(*elem_size, self.asm);
                    }
                }

                // Add base address (already added for `compact_ix_byte` / `aligned256_*` / `de_clean_carry_u8_byte` / `two_elem_select`)
                if compact_ix_byte
                    || aligned256_fixed_byte
                    || de_clean_carry_u8_byte
                    || aligned256_sym_byte
                    || two_elem_select
                {
                } else if let Some(&disp) = self.ix_addrs.get(base) {
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    if disp != 0 {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::DE),
                            b::arg(&((disp as i16) as u16))
                        )
                        .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                } else if let Some(&(baddr, is_u)) = self.const_addrs.get(base) {
                    let hi = (baddr >> 8) as u8;
                    let mut h_possible_mask = 0xFFu8;
                    if *len > 0 {
                        let max_off = (*len - 1).saturating_mul(u32::from(*elem_size));
                        if max_off <= 0xFFFF {
                            h_possible_mask &=
                                aun_ir::known_bits::mask_up_to((max_off >> 8) as u16) as u8;
                        }
                    }
                    if idx_size == 1 {
                        let max_off = 255u32.saturating_mul(u32::from(*elem_size));
                        if max_off <= 0xFFFF {
                            h_possible_mask &=
                                aun_ir::known_bits::mask_up_to((max_off >> 8) as u16) as u8;
                        }
                    }
                    if *elem_size == 1 {
                        let pb = self.possible_bits(eff_index);
                        h_possible_mask &= (pb >> 8) as u8;
                    }
                    // #858/#945: Page-aligned fixed base lowers to `set b, h` when H's possible 1-bits
                    // are disjoint from `hi` (preserving A, DE, BC, F and saving 5+ T-states).
                    // For 2-bit bases (like 0xC000), keep `ld de, imm; add hl, de` only when the
                    // same `(base, index)` pair is reused within the *same* basic block so
                    // intra-BB `reg_cache` can CSE `base + idx` (#682).
                    let idx_reused_in_index_addr = hi.count_ones() > 1
                        && self.func.blocks[bb_idx]
                            .insts
                            .iter()
                            .filter(|inst| {
                                matches!(
                                    inst,
                                    aun_ir::IrInst::IndexAddr { index: ix, .. }
                                        if *ix == eff_index || *ix == *index
                                )
                            })
                            .count()
                            > 1;
                    if !is_u
                        && (baddr & 0x00FF) == 0
                        && hi != 0
                        && (h_possible_mask & hi) == 0
                        && (hi.count_ones() == 1
                            || (hi.count_ones() == 2 && !idx_reused_in_index_addr))
                    {
                        for bit in (0u8..8u8).rev() {
                            if (hi & (1u8 << bit)) != 0 {
                                emit_inst!(self.asm, Set, b::imm(u16::from(bit)), b::r8(Reg8::H))
                                    .unwrap();
                            }
                        }
                    } else if !is_u
                        && (baddr & 0x00FF) == 0
                        && !idx_reused_in_index_addr
                        && matches!(hi, 1 | 2 | 0xFE | 0xFF)
                    {
                        let (is_inc, reps) = match hi {
                            1 => (true, 1),
                            2 => (true, 2),
                            0xFF => (false, 1),
                            _ => (false, 2),
                        };
                        for _ in 0..reps {
                            if is_inc {
                                emit_inst!(self.asm, Inc, b::r8(Reg8::H)).unwrap();
                            } else {
                                emit_inst!(self.asm, Dec, b::r8(Reg8::H)).unwrap();
                            }
                        }
                    } else if !is_u
                        && (baddr & 0x00FF) == 0
                        && hi != 0
                        && !idx_reused_in_index_addr
                        && self.entry_a_val.is_none()
                    {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::imm(u16::from(hi))).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        self.last_a_val = None;
                    } else if preserve_de_u8_static && !(is_u && self.opts.relocatable_ram) {
                        let lo = (baddr & 0xFF) as u8;
                        if lo == 0 || (*len > 0 && (lo as u32) + *len <= 256) {
                            if lo != 0 {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&lo)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&lo)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Adc, b::r8(Reg8::A), b::arg(&hi)).unwrap();
                            emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        }
                        self.last_a_val = None;
                    } else {
                        let b_imm = self.fmt_addr_imm(baddr, is_u);
                        if preserve_de_u8_static {
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&b_imm)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        if preserve_de_u8_static {
                            emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        }
                    }
                } else if let Some((sym, off)) = self.rom_addrs.get(base) {
                    if *off == 0 {
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&sym)).unwrap();
                    } else {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::DE),
                            b::offset_arg(b::arg(&sym), b::arg(&off), false)
                        )
                        .unwrap();
                    }
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                } else if self.val_in_reg.get(base) == Some(&RegLoc::BC) {
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::BC)).unwrap();
                } else {
                    self.emit_load_de_from(*base);
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                }
                if is_ix_static_elem {
                    self.clear_hl_tracking();
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    self.record_ix_addr(bb_idx, inst_idx, *dst, 0);
                    return Ok(());
                }
                if is_outer_static_in_inner && let Some(sa) = self.outer_ix_spill_addr {
                    let sa_mem = self.fmt_ram_mem(sa);
                    self.clear_hl_tracking();
                    emit_inst!(self.asm, Ld, b::arg(&sa_mem), b::r16(Reg16::HL)).unwrap();
                    self.record_outer_ix_addr(*dst, 0);
                    return Ok(());
                }
                if is_iy_inner_static || self.iy_target_matches(*dst) {
                    self.clear_hl_tracking();
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                    self.iy_addrs.insert(*dst, 0);
                    if self.iy_bb_ptr_target == Some(*dst) {
                        self.iy_bb_ptr_target = None;
                    }
                    return Ok(());
                }
                let da = self.val_addr(*dst);
                let da_mem = self.fmt_dst_mem(*dst);
                emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                self.hl_ptr = Some((HlBase::RamPtr(da), 0));
                self.hl_val = Some(*dst);
                if let (Some(bkey), Some(ik)) = (cse_base_key, idx_key) {
                    let no_self_overlap = match ik {
                        IndexKey::Reg(_) | IndexKey::Const(_) => true,
                        IndexKey::Mem(ia_m, isz) => !ranges_overlap(da, 2, ia_m, isz),
                    };
                    if no_self_overlap {
                        self.index_cse.insert((bkey, ik, *elem_size), da);
                    }
                }
            }
            _ => unreachable!("unexpected instruction in emit_inst_local_addr"),
        }
        Ok(())
    }
}
