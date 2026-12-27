use super::super::{EmitCtx, HlBase, IndexKey};
use crate::analysis::{
    ConstAddrSrc, can_alias_const_addr_load, can_alias_ix_load, can_alias_local_load,
    is_const_addr_always_folded, is_signed_ty,
};
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;

use super::*;

impl<'a> EmitCtx<'a> {
    pub(super) fn emit_inst_mem_scalar(
        &mut self,
        bb_idx: usize,
        inst_idx: usize,
        inst: &IrInst,
    ) -> Result<(), String> {
        let fused_cmp_dsts = &self.fa.fused_cmp_dsts;
        match inst {
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
            } => {
                if self.fa.remat_dead_loads.contains(dst) {
                    return Ok(());
                }
                // If reading an IY-promoted param/alias pointer itself, `dst` IS `IY + disp`!
                if !*volatile && let Some(&disp) = self.iy_param_addr_vals.get(addr) {
                    self.iy_addrs.insert(*dst, disp);
                    return Ok(());
                }
                // If reading an IX-promoted param/alias pointer itself, `dst` IS `IX + disp`!
                if !*volatile && let Some(&disp) = self.ix_param_addr_vals.get(addr) {
                    if let Some(&reg) = self.fa.direct_reg_dsts.get(dst) {
                        if disp == 0 && matches!(reg, RegLoc::BC | RegLoc::DE) {
                            let r16 = if reg == RegLoc::BC {
                                Reg16::BC
                            } else {
                                Reg16::DE
                            };
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(r16)).unwrap();
                            if matches!(self.hl_ptr, Some((HlBase::BcReg, _))) && reg == RegLoc::BC
                            {
                                self.hl_ptr = None;
                            }
                            self.val_in_reg
                                .retain(|_, &mut vr| !reg.mask().intersects(vr.mask()));
                            self.index_cse.retain(|(_, ik, _), _| match *ik {
                                IndexKey::Reg(rk) => !rk.mask().intersects(reg.mask()),
                                IndexKey::Mem(..) | IndexKey::Const(_) => true,
                            });
                        } else {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            crate::codegen::emit_add_hl_disp_preserve_de(self.asm, disp);
                            self.emit_store_dst_hl(*dst);
                        }
                        return Ok(());
                    }
                    self.record_ix_addr(bb_idx, inst_idx, *dst, disp);
                    return Ok(());
                }
                if !*volatile
                    && self.in_inner_ix_region
                    && let Some(&disp) = self.outer_ix_param_addr_vals.get(addr)
                {
                    if self.fa.direct_reg_dsts.contains_key(dst)
                        && let Some(sa) = self.outer_ix_spill_addr
                    {
                        self.clear_hl_tracking();
                        let sa_mem = self.fmt_ram_mem(sa);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                        crate::codegen::emit_add_hl_disp_preserve_de(self.asm, disp);
                        self.emit_store_dst_hl(*dst);
                        return Ok(());
                    }
                    self.record_outer_ix_addr(*dst, disp);
                    return Ok(());
                }
                if !*volatile
                    && !self.iy_target_matches(*dst)
                    && !self.fa.direct_reg_dsts.contains_key(dst)
                    && let Some(disp) = self.ix_addrs.get(addr).copied().or_else(|| {
                        (self.program.type_size(ty) == 1)
                            .then(|| self.static_ix_disp(*addr))
                            .flatten()
                    })
                    && matches!(self.program.type_size(ty), 1 | 2 | 4)
                    && crate::codegen::index_disp_fits(disp, self.program.type_size(ty))
                    && can_alias_ix_load(
                        self.program,
                        self.func,
                        bb_idx,
                        inst_idx,
                        *dst,
                        fused_cmp_dsts,
                        self.fa,
                    )
                {
                    let sz = self.program.type_size(ty);
                    self.ix_val_loads.insert(*dst, (disp, sz));
                    if sz == 2 && self.block_nonneg_ix == Some(disp) {
                        self.nonneg_vals.insert(*dst);
                    }
                    return Ok(());
                }
                if !*volatile
                    && !self.iy_target_matches(*dst)
                    && !self.fa.direct_reg_dsts.contains_key(dst)
                    && matches!(self.program.type_size(ty), 1 | 2 | 4)
                    && let Some(&(fixed_addr, is_u)) = self.const_addrs.get(addr)
                    && let Some(&src) = self.const_addr_srcs.get(addr)
                    && can_alias_const_addr_load(
                        self.program,
                        self.func,
                        bb_idx,
                        inst_idx,
                        *dst,
                        src,
                    )
                {
                    self.const_addr_loads.insert(*dst, (fixed_addr, is_u));
                    self.const_addr_srcs.insert(*dst, src);
                    return Ok(());
                }
                let sz = self.program.type_size(ty);
                let slice_ptr_only = !*volatile
                    && matches!(ty, IrType::Slice { .. } | IrType::ConstSlice(_))
                    && slice_val_only_uses_ptr(self.func, *dst);
                let eff_sz = if slice_ptr_only { 2 } else { sz };
                let mut end_volatile = *volatile;
                let narrow_volatile_hl = *volatile
                    && eff_sz == 1
                    && !self.aligned256_addrs.contains_key(addr)
                    && !self.const_addrs.contains_key(addr)
                    && !self.ix_addrs.contains_key(addr)
                    && !self.iy_addrs.contains_key(addr);
                if *volatile && !narrow_volatile_hl {
                    self.asm
                        .emit_region(crate::lir::LirRegion::VolatileBegin)
                        .unwrap();
                }
                if let Some((base_info, idx_v)) = self.aligned256_addrs.get(addr).cloned() {
                    match base_info {
                        crate::codegen::Aligned256Base::Fixed { hi, lo } => {
                            if let Some(&c_idx) = self.const_vals.get(&idx_v) {
                                let fixed = ((hi as u16) << 8)
                                    | (lo.wrapping_add((c_idx & 0xFF) as u8) as u16);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::arg(&fixed)))
                                    .unwrap();
                            } else if lo == 0
                                && let Some(&reg_idx) =
                                    self.val_in_reg.get(&idx_v).filter(|r| r.byte_size() == 1)
                            {
                                self.clear_hl_tracking();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::r8(Reg8::L),
                                    b::arg(&reg_idx.reg8_name())
                                )
                                .unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                            } else {
                                self.clear_hl_tracking();
                                if let Some(&reg_idx) =
                                    self.val_in_reg.get(&idx_v).filter(|r| r.byte_size() == 1)
                                {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r8(Reg8::A),
                                        b::arg(&reg_idx.reg8_name())
                                    )
                                    .unwrap();
                                } else {
                                    self.emit_load_a_from(idx_v);
                                }
                                if lo != 0 {
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&lo)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                            }
                        }
                        crate::codegen::Aligned256Base::SymHi(sym) => {
                            if let Some(&c_idx) = self.const_vals.get(&idx_v) {
                                let off = (c_idx & 0xFF) as i16;
                                let eff_sym = match sym {
                                    crate::lir::SymExpr::Sym(s) if off == 0 => {
                                        crate::lir::SymExpr::Sym(s)
                                    }
                                    crate::lir::SymExpr::Sym(s) => {
                                        crate::lir::SymExpr::SymOffset(s, off)
                                    }
                                    crate::lir::SymExpr::SymOffset(s, base_off) => {
                                        crate::lir::SymExpr::SymOffset(
                                            s,
                                            base_off.wrapping_add(off),
                                        )
                                    }
                                    crate::lir::SymExpr::Addr(a) => {
                                        crate::lir::SymExpr::Addr(a.wrapping_add(off as u16))
                                    }
                                };
                                self.asm
                                    .emit_item(crate::lir::LirItem::Inst(
                                        crate::lir::LirInst::LdMem8 {
                                            dst: Reg8::A,
                                            addr: eff_sym,
                                        },
                                    ))
                                    .unwrap();
                            } else {
                                self.clear_hl_tracking();
                                if let Some(&reg_idx) =
                                    self.val_in_reg.get(&idx_v).filter(|r| r.byte_size() == 1)
                                {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::r8(Reg8::L),
                                        b::arg(&reg_idx.reg8_name())
                                    )
                                    .unwrap();
                                } else {
                                    self.emit_load_a_from(idx_v);
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                }
                                self.asm
                                    .emit_item(crate::lir::LirItem::Inst(
                                        crate::lir::LirInst::Ld8SymHi { dst: Reg8::H, sym },
                                    ))
                                    .unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                            }
                        }
                    }
                    self.emit_store_dst_a(*dst);
                } else if let Some(disp) = self
                    .ix_addrs
                    .get(addr)
                    .copied()
                    .or_else(|| {
                        (sz == 1 && !*volatile)
                            .then(|| self.static_ix_disp(*addr))
                            .flatten()
                    })
                    .filter(|&d| {
                        matches!(sz, 1 | 2 | 4) && crate::codegen::index_disp_fits(d, eff_sz)
                    })
                {
                    match sz {
                        1 => {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                            )
                            .unwrap();
                            self.emit_store_dst_a(*dst);
                        }
                        2 => {
                            self.clear_hl_tracking();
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
                            self.emit_store_dst_hl(*dst);
                            if self.block_nonneg_ix == Some(disp) {
                                self.nonneg_vals.insert(*dst);
                            }
                        }
                        4 if slice_ptr_only => {
                            self.clear_hl_tracking();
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
                            self.emit_store_dst_hl(*dst);
                        }
                        4 => {
                            let da = self.val_addr(*dst);
                            self.clear_hl_tracking();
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
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::arg(&self.fmt_ram_mem(da)),
                                b::r16(Reg16::HL)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::L),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 2)), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::H),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 3)), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::arg(&(self.fmt_ram_mem(da.wrapping_add(2)))),
                                b::r16(Reg16::HL)
                            )
                            .unwrap();
                        }
                        _ => {}
                    }
                } else if let Some((fixed_addr, is_u)) = self
                    .const_addrs
                    .get(addr)
                    .copied()
                    .or_else(|| self.const_vals.get(addr).map(|&c| (c as u16, false)))
                {
                    let f_mem = self.fmt_addr_mem(fixed_addr, is_u);
                    match self.program.type_size(ty) {
                        1 => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&f_mem)).unwrap();
                            self.emit_store_dst_a(*dst);
                        }
                        2 => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&f_mem)).unwrap();
                            // The spill is ordinary compiler storage. End the
                            // volatile access before saving the loaded word.
                            if *volatile {
                                self.asm
                                    .emit_region(crate::lir::LirRegion::VolatileEnd)
                                    .unwrap();
                                end_volatile = false;
                            }
                            self.emit_store_dst_hl(*dst);
                        }
                        4 if slice_ptr_only => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&f_mem)).unwrap();
                            self.emit_store_dst_hl(*dst);
                        }
                        4 => {
                            let da = self.val_addr(*dst);
                            self.emit_copy32(fixed_addr, is_u, da, true);
                        }
                        _ => {}
                    }
                } else if let Some((sym, off)) = self.rom_addrs.get(addr).cloned() {
                    let sym_mem = |byte_off: u16| -> b::Arg {
                        let total = off.wrapping_add(byte_off);
                        if total == 0 {
                            b::mem(b::arg(&sym))
                        } else {
                            b::mem(b::offset_arg(b::arg(&sym), b::arg(&total), false))
                        }
                    };
                    match self.program.type_size(ty) {
                        1 => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), sym_mem(0)).unwrap();
                            self.emit_store_dst_a(*dst);
                        }
                        2 => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), sym_mem(0)).unwrap();
                            // The spill is ordinary compiler storage. End the
                            // volatile access before saving the loaded word.
                            if *volatile {
                                self.asm
                                    .emit_region(crate::lir::LirRegion::VolatileEnd)
                                    .unwrap();
                                end_volatile = false;
                            }
                            self.emit_store_dst_hl(*dst);
                        }
                        4 if slice_ptr_only => {
                            self.clear_hl_tracking();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), sym_mem(0)).unwrap();
                            self.emit_store_dst_hl(*dst);
                        }
                        4 => {
                            self.clear_hl_tracking();
                            let da = self.val_addr(*dst);
                            let da_mem = self.fmt_ram_mem(da);
                            let da2_mem = self.fmt_ram_mem(da.wrapping_add(2));
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), sym_mem(0)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), sym_mem(2)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::HL)).unwrap();
                        }
                        _ => {}
                    }
                } else if let Some(&disp) = self.iy_addrs.get(addr).filter(|&&d| {
                    matches!(sz, 1 | 2 | 4) && crate::codegen::index_disp_fits(d, eff_sz)
                }) {
                    match sz {
                        1 => {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&disp), false,)
                            )
                            .unwrap();
                            self.emit_store_dst_a(*dst);
                        }
                        2 => {
                            self.clear_hl_tracking();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::L),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&disp), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::H),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&(disp + 1)), false,)
                            )
                            .unwrap();
                            self.emit_store_dst_hl(*dst);
                        }
                        4 if slice_ptr_only => {
                            self.clear_hl_tracking();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::L),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&disp), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::H),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&(disp + 1)), false,)
                            )
                            .unwrap();
                            self.emit_store_dst_hl(*dst);
                        }
                        4 => {
                            let da = self.val_addr(*dst);
                            self.clear_hl_tracking();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::L),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&disp), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::H),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&(disp + 1)), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::arg(&self.fmt_ram_mem(da)),
                                b::r16(Reg16::HL)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::L),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&(disp + 2)), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::H),
                                b::index_arg(crate::lir::IndexReg::IY, b::arg(&(disp + 3)), false,)
                            )
                            .unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::arg(&(self.fmt_ram_mem(da.wrapping_add(2)))),
                                b::r16(Reg16::HL)
                            )
                            .unwrap();
                        }
                        _ => {}
                    }
                } else {
                    self.emit_load_hl_from(*addr);
                    self.hl_val = Some(*addr);
                    if self.hl_ptr.is_none() {
                        self.hl_ptr = self.hl_base_for_val(*addr).map(|bk| (bk, 0));
                    }
                    match self.program.type_size(ty) {
                        1 => {
                            if narrow_volatile_hl {
                                self.asm
                                    .emit_region(crate::lir::LirRegion::VolatileBegin)
                                    .unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            if narrow_volatile_hl {
                                self.asm
                                    .emit_region(crate::lir::LirRegion::VolatileEnd)
                                    .unwrap();
                                end_volatile = false;
                            }
                            self.emit_store_dst_a(*dst);
                        }
                        2 => {
                            if self.fa.direct_reg_dsts.get(dst) == Some(&RegLoc::BC) {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                                self.val_in_reg
                                    .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
                                self.index_cse.retain(|(_, ik, _), _| match *ik {
                                    IndexKey::Reg(rk) => !rk.mask().intersects(RegMask::BC),
                                    IndexKey::Mem(..) | IndexKey::Const(_) => true,
                                });
                                self.hl_val = None;
                                if matches!(self.hl_ptr, Some((HlBase::BcReg, _))) {
                                    self.hl_ptr = None;
                                } else if let Some((bk, off)) = self.hl_ptr {
                                    self.hl_ptr = Some((bk, off + 1));
                                }
                            } else if self.fa.direct_reg_dsts.get(dst) == Some(&RegLoc::DE) {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                                self.val_in_reg
                                    .retain(|_, &mut vr| !RegMask::DE.intersects(vr.mask()));
                                self.index_cse.retain(|(_, ik, _), _| match *ik {
                                    IndexKey::Reg(rk) => !rk.mask().intersects(RegMask::DE),
                                    IndexKey::Mem(..) | IndexKey::Const(_) => true,
                                });
                                self.hl_val = None;
                                if let Some((bk, off)) = self.hl_ptr {
                                    self.hl_ptr = Some((bk, off + 1));
                                }
                            } else {
                                let another_field_follows = self.hl_ptr.is_some()
                                    && !self.fa.direct_reg_dsts.contains_key(dst)
                                    && self.func.blocks[bb_idx].insts[inst_idx + 1..]
                                        .iter()
                                        .take_while(|i| {
                                            !matches!(
                                                i,
                                                IrInst::Call { .. }
                                                    | IrInst::CallIndirect { .. }
                                                    | IrInst::ExternCall { .. }
                                                    | IrInst::StateDispatch { .. }
                                                    | IrInst::StateTransition { .. }
                                                    | IrInst::InlineAsm(_)
                                                    | IrInst::MemCopy { .. }
                                                    | IrInst::MemFill { .. }
                                                    | IrInst::MemSet { .. }
                                                    | IrInst::PoolAlloc { .. }
                                                    | IrInst::PoolFree { .. }
                                                    | IrInst::QueuePush { .. }
                                                    | IrInst::QueuePop { .. }
                                            )
                                        })
                                        .any(|i| matches!(i, IrInst::FieldAddr { .. }));
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                                    .unwrap();
                                self.val_in_reg
                                    .retain(|_, &mut vr| !RegMask::DE.intersects(vr.mask()));
                                self.index_cse.retain(|(_, ik, _), _| match *ik {
                                    IndexKey::Reg(rk) => !rk.mask().intersects(RegMask::DE),
                                    IndexKey::Mem(..) | IndexKey::Const(_) => true,
                                });
                                if another_field_follows {
                                    // If the next instruction is a 2-byte RAM `StoreLocal` and
                                    // `*dst` has no other uses, emit `ld (slot), de` directly and
                                    // skip the `StoreLocal` so `HL` stays intact for sequential
                                    // field walking (#638).
                                    let fused_ram_slot_addr = self.func.blocks[bb_idx]
                                        .insts
                                        .get(inst_idx + 1)
                                        .and_then(|next| match next {
                                            IrInst::StoreLocal {
                                                slot,
                                                val,
                                                ty: st_ty,
                                            } if *val == *dst
                                                && self.program.type_size(st_ty) == 2
                                                && !self.fa.is_ix_alias_slot(*slot)
                                                && !self.fa.is_iy_alias_slot(*slot)
                                                && self
                                                    .fa
                                                    .iy_local_slot
                                                    .is_none_or(|(s, _)| s != *slot)
                                                && !self
                                                    .fa
                                                    .remat_global_slots
                                                    .contains_key(slot)
                                                && !self.fa.is_ix_local_slot(*slot)
                                                && !self.fa.is_iy_stepped_slot(*slot)
                                                && self.fa.reg_alloc.slot_reg(*slot).is_none() =>
                                            {
                                                let mut use_count = 0usize;
                                                for bb in &self.func.blocks {
                                                    for i in &bb.insts {
                                                        i.for_each_use(|u| {
                                                            if u == *dst {
                                                                use_count += 1;
                                                            }
                                                        });
                                                    }
                                                    if matches!(
                                                        bb.term,
                                                        Terminator::Return(Some(u))
                                                            | Terminator::Branch { cond: u, .. }
                                                            if u == *dst
                                                    ) {
                                                        use_count += 1;
                                                    }
                                                }
                                                (use_count == 1).then(|| {
                                                    self.layout.slot_addrs[&(self.func.id, *slot)]
                                                })
                                            }
                                            _ => None,
                                        });
                                    let da = if let Some(sa) = fused_ram_slot_addr {
                                        self.fused_de_store = Some((bb_idx, inst_idx + 1));
                                        sa
                                    } else {
                                        self.val_addr(*dst)
                                    };
                                    let da_mem = self.fmt_ram_mem(da);
                                    emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::DE))
                                        .unwrap();
                                    self.invalidate_hl_ram(da, 2);
                                    if let Some((bk, off)) = self.hl_ptr {
                                        self.hl_ptr = Some((bk, off + 1));
                                    }
                                    self.hl_val = None;
                                } else {
                                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL))
                                        .unwrap();
                                    self.emit_store_dst_hl(*dst);
                                }
                            }
                        }
                        4 if slice_ptr_only => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                            self.emit_store_dst_hl(*dst);
                        }
                        4 => {
                            let da = self.val_addr(*dst);
                            let da_mem = self.fmt_ram_mem(da);
                            let da2_mem = self.fmt_ram_mem(da.wrapping_add(2));
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::arg(&da2_mem), b::r16(Reg16::DE)).unwrap();
                            self.invalidate_hl_ram(da, 4);
                            if let Some((bk, off)) = self.hl_ptr {
                                self.hl_ptr = Some((bk, off + 3));
                            }
                            self.hl_val = None;
                        }
                        _ => {}
                    }
                }
                if end_volatile {
                    self.asm
                        .emit_region(crate::lir::LirRegion::VolatileEnd)
                        .unwrap();
                }
            }
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile,
            } => {
                // #861: Skip redundant `__aun_dyn_bank_<group>` store already folded into the
                // immediately preceding outlined `__aun_bank_{enter,exit}_*` helper call.
                if !*volatile
                    && let Some((gid, id)) = self.last_folded_dyn_bank.take()
                    && matches!(
                        self.const_addr_srcs.get(addr),
                        Some(&crate::codegen::ConstAddrSrc::Global(g)) if g == gid
                    )
                    && self.const_vals.get(val) == Some(&(id as i64))
                {
                    return Ok(());
                }
                let sz = self.program.type_size(ty);
                let narrow_volatile_hl_store = *volatile
                    && sz == 1
                    && !self.aligned256_addrs.contains_key(addr)
                    && !self.const_addrs.contains_key(addr)
                    && !self.ix_addrs.contains_key(addr)
                    && !self.iy_addrs.contains_key(addr)
                    && !self.iy_param_addr_vals.contains_key(addr)
                    && !self.ix_param_addr_vals.contains_key(addr)
                    && !self.outer_ix_param_addr_vals.contains_key(addr);
                if *volatile && !narrow_volatile_hl_store {
                    self.asm
                        .emit_region(crate::lir::LirRegion::VolatileBegin)
                        .unwrap();
                }
                if !narrow_volatile_hl_store {
                    self.invalidate_hl_on_store_ptr(*addr, sz);
                }
                if let Some((crate::codegen::Aligned256Base::Fixed { hi, lo }, idx_v)) =
                    self.aligned256_addrs.get(addr).cloned()
                {
                    if let Some(&c_idx) = self.const_vals.get(&idx_v) {
                        let fixed =
                            ((hi as u16) << 8) | (lo.wrapping_add((c_idx & 0xFF) as u8) as u16);
                        if let Some(&c) = self.const_vals.get(val) {
                            let b = (c & 0xFF) as u8;
                            if b == 0 {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                            }
                            emit_inst!(self.asm, Ld, b::mem(b::arg(&fixed)), b::r8(Reg8::A))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(*val);
                            emit_inst!(self.asm, Ld, b::mem(b::arg(&fixed)), b::r8(Reg8::A))
                                .unwrap();
                        }
                    } else if lo == 0
                        && let Some(&reg_idx) =
                            self.val_in_reg.get(&idx_v).filter(|r| r.byte_size() == 1)
                    {
                        self.clear_hl_tracking();
                        if let Some(&c) = self.const_vals.get(val) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&reg_idx.reg8_name()))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::mem(b::r16(Reg16::HL)),
                                b::arg(&((c & 0xFF) as u8))
                            )
                            .unwrap();
                        } else {
                            self.emit_load_a_from(*val);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&reg_idx.reg8_name()))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                .unwrap();
                        }
                    } else {
                        self.clear_hl_tracking();
                        if let Some(&reg_idx) =
                            self.val_in_reg.get(&idx_v).filter(|r| r.byte_size() == 1)
                        {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&reg_idx.reg8_name()))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(idx_v);
                        }
                        if lo != 0 {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&lo)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                        if let Some(&c) = self.const_vals.get(val) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::mem(b::r16(Reg16::HL)),
                                b::arg(&((c & 0xFF) as u8))
                            )
                            .unwrap();
                        } else if let Some(&reg_val) =
                            self.val_in_reg.get(val).filter(|r| r.byte_size() == 1)
                        {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::mem(b::r16(Reg16::HL)),
                                b::arg(&reg_val.reg8_name())
                            )
                            .unwrap();
                        } else if let Some(&(disp, _)) = self.ix_val_loads.get(val) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false)
                            )
                            .unwrap();
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                .unwrap();
                        } else {
                            self.emit_load_a_from(*val);
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                .unwrap();
                        }
                    }
                } else if let Some((idx_reg, disp)) = self
                    .ix_addrs
                    .get(addr)
                    .map(|&d| ("ix", d))
                    .or_else(|| self.iy_addrs.get(addr).map(|&d| ("iy", d)))
                    .or_else(|| {
                        (sz == 1 && !*volatile)
                            .then(|| self.static_ix_disp(*addr).map(|d| ("ix", d)))
                            .flatten()
                    })
                    .filter(|&(_, d)| {
                        matches!(sz, 1 | 2 | 4) && crate::codegen::index_disp_fits(d, sz)
                    })
                {
                    if let Some(&c) = self.const_vals.get(val) {
                        match sz {
                            1 => {
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(b::arg(&idx_reg), b::arg(&disp), false,)),
                                    b::arg(&((c & 0xFF) as u8))
                                )
                                .unwrap();
                            }
                            2 => {
                                let [lo, hi] = (c as u16).to_le_bytes();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(b::arg(&idx_reg), b::arg(&disp), false,)),
                                    b::arg(&lo)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(
                                        b::arg(&idx_reg),
                                        b::arg(&(disp + 1)),
                                        false,
                                    )),
                                    b::arg(&hi)
                                )
                                .unwrap();
                            }
                            4 => {
                                let bytes = (c as u32).to_le_bytes();
                                for (off, b) in bytes.into_iter().enumerate() {
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::mem(b::offset_arg(
                                            b::arg(&idx_reg),
                                            b::arg(&(disp + (off as i8))),
                                            false,
                                        )),
                                        b::arg(&b)
                                    )
                                    .unwrap();
                                }
                            }
                            _ => {}
                        }
                    } else {
                        match sz {
                            1 => {
                                self.emit_load_a_from(*val);
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(b::arg(&idx_reg), b::arg(&disp), false,)),
                                    b::r8(Reg8::A)
                                )
                                .unwrap();
                            }
                            2 => {
                                self.emit_load_hl_from(*val);
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(b::arg(&idx_reg), b::arg(&disp), false,)),
                                    b::r8(Reg8::L)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(
                                        b::arg(&idx_reg),
                                        b::arg(&(disp + 1)),
                                        false,
                                    )),
                                    b::r8(Reg8::H)
                                )
                                .unwrap();
                            }
                            4 => {
                                self.emit_load_hlde_from(*val);
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(b::arg(&idx_reg), b::arg(&disp), false,)),
                                    b::r8(Reg8::E)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(
                                        b::arg(&idx_reg),
                                        b::arg(&(disp + 1)),
                                        false,
                                    )),
                                    b::r8(Reg8::D)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(
                                        b::arg(&idx_reg),
                                        b::arg(&(disp + 2)),
                                        false,
                                    )),
                                    b::r8(Reg8::L)
                                )
                                .unwrap();
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::offset_arg(
                                        b::arg(&idx_reg),
                                        b::arg(&(disp + 3)),
                                        false,
                                    )),
                                    b::r8(Reg8::H)
                                )
                                .unwrap();
                            }
                            _ => {}
                        }
                    }
                } else if let Some((fixed_addr, is_u)) = self
                    .const_addrs
                    .get(addr)
                    .copied()
                    .or_else(|| self.const_vals.get(addr).map(|&c| (c as u16, false)))
                {
                    let f_mem = self.fmt_addr_mem(fixed_addr, is_u);
                    if let Some(&c) = self.const_vals.get(val) {
                        match sz {
                            1 => {
                                let b = (c & 0xFF) as u8;
                                if b == 0 {
                                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::arg(&f_mem), b::r8(Reg8::A)).unwrap();
                            }
                            2 => {
                                self.clear_hl_tracking();
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(c as u16)))
                                    .unwrap();
                                emit_inst!(self.asm, Ld, b::arg(&f_mem), b::r16(Reg16::HL))
                                    .unwrap();
                            }
                            4 => self.emit_const32_to(fixed_addr, is_u, c),
                            _ => {}
                        }
                    } else {
                        match sz {
                            1 => {
                                self.emit_load_a_from(*val);
                                emit_inst!(self.asm, Ld, b::arg(&f_mem), b::r8(Reg8::A)).unwrap();
                            }
                            2 => {
                                self.emit_load_hl_from(*val);
                                emit_inst!(self.asm, Ld, b::arg(&f_mem), b::r16(Reg16::HL))
                                    .unwrap();
                            }
                            4 => self.emit_copy32_from_val(*val, fixed_addr, is_u),
                            _ => {}
                        }
                    }
                } else if let Some((sym, off)) = self.rom_addrs.get(addr).cloned() {
                    let sym_mem = |byte_off: u16| -> b::Arg {
                        let total = off.wrapping_add(byte_off);
                        if total == 0 {
                            b::mem(b::arg(&sym))
                        } else {
                            b::mem(b::offset_arg(b::arg(&sym), b::arg(&total), false))
                        }
                    };
                    if let Some(&c) = self.const_vals.get(val) {
                        match sz {
                            1 => {
                                let b = (c & 0xFF) as u8;
                                if b == 0 {
                                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, sym_mem(0), b::r8(Reg8::A)).unwrap();
                            }
                            2 => {
                                self.clear_hl_tracking();
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&(c as u16)))
                                    .unwrap();
                                emit_inst!(self.asm, Ld, sym_mem(0), b::r16(Reg16::HL)).unwrap();
                            }
                            4 => {
                                self.clear_hl_tracking();
                                let lo = (c as u32 & 0xFFFF) as u16;
                                let hi = ((c as u32) >> 16) as u16;
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&lo)).unwrap();
                                emit_inst!(self.asm, Ld, sym_mem(0), b::r16(Reg16::HL)).unwrap();
                                if hi != lo {
                                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&hi))
                                        .unwrap();
                                }
                                emit_inst!(self.asm, Ld, sym_mem(2), b::r16(Reg16::HL)).unwrap();
                            }
                            _ => {}
                        }
                    } else {
                        match sz {
                            1 => {
                                self.emit_load_a_from(*val);
                                emit_inst!(self.asm, Ld, sym_mem(0), b::r8(Reg8::A)).unwrap();
                            }
                            2 => {
                                self.emit_load_hl_from(*val);
                                emit_inst!(self.asm, Ld, sym_mem(0), b::r16(Reg16::HL)).unwrap();
                            }
                            4 => {
                                self.clear_hl_tracking();
                                self.emit_load_word32(*val, false, "hl", false);
                                emit_inst!(self.asm, Ld, sym_mem(0), b::r16(Reg16::HL)).unwrap();
                                self.emit_load_word32(*val, true, "hl", false);
                                emit_inst!(self.asm, Ld, sym_mem(2), b::r16(Reg16::HL)).unwrap();
                            }
                            _ => {}
                        }
                    }
                } else {
                    match sz {
                        1 => {
                            self.emit_load_hl_from(*addr);
                            if narrow_volatile_hl_store {
                                self.invalidate_hl_on_store_ptr(*addr, sz);
                            }
                            self.hl_val = Some(*addr);
                            if let Some(&c) = self.const_vals.get(val) {
                                if narrow_volatile_hl_store {
                                    self.asm
                                        .emit_region(crate::lir::LirRegion::VolatileBegin)
                                        .unwrap();
                                }
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::r16(Reg16::HL)),
                                    b::arg(&((c & 0xFF) as u8))
                                )
                                .unwrap();
                            } else {
                                self.emit_load_a_from(*val);
                                if narrow_volatile_hl_store {
                                    self.asm
                                        .emit_region(crate::lir::LirRegion::VolatileBegin)
                                        .unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                    .unwrap();
                            }
                        }
                        2 => {
                            if let Some(&c) = self.const_vals.get(val) {
                                let [lo, hi] = (c as u16).to_le_bytes();
                                self.emit_load_hl_from(*addr);
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&lo))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&hi))
                                    .unwrap();
                            } else {
                                self.emit_load_de_from(*val);
                                self.emit_load_hl_from(*addr);
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                    .unwrap();
                            }
                            if let Some((bk, off)) = self.hl_ptr {
                                self.hl_ptr = Some((bk, off + 1));
                            }
                            self.hl_val = None;
                        }
                        4 => {
                            if let Some(&c) = self.const_vals.get(val) {
                                let [b0, b1, b2, b3] = (c as u32).to_le_bytes();
                                self.emit_load_hl_from(*addr);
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
                                self.emit_load_word32(*val, false, "de", false);
                                self.emit_load_hl_from(*addr);
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                self.emit_load_word32(*val, true, "de", false);
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                    .unwrap();
                            }
                            if let Some((bk, off)) = self.hl_ptr {
                                self.hl_ptr = Some((bk, off + 3));
                            }
                            self.hl_val = None;
                        }
                        _ => {}
                    }
                }
                if *volatile {
                    self.asm
                        .emit_region(crate::lir::LirRegion::VolatileEnd)
                        .unwrap();
                }
            }
            IrInst::MemSet { dst_addr, val, len } => {
                if *len == 0 {
                    return Ok(());
                }
                let load_dst_hl = |this: &mut EmitCtx<'_>| {
                    if let Some(&disp) = this.ix_addrs.get(dst_addr) {
                        emit_inst!(this.asm, Push, b::r16(Reg16::IX)).unwrap();
                        emit_inst!(this.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        if disp != 0 {
                            this.emit_add_hl_const(disp as i16 as u16);
                        }
                    } else {
                        this.emit_load_hl_from(*dst_addr);
                    }
                };
                if *len == 1 {
                    load_dst_hl(self);
                    if let Some(&c) = self.const_vals.get(val) {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::mem(b::r16(Reg16::HL)),
                            b::arg(&((c & 0xFF) as u8))
                        )
                        .unwrap();
                    } else {
                        self.emit_load_a_from(*val);
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                            .unwrap();
                    }
                } else if self.use_memzero_helper
                    && self.const_vals.get(val) == Some(&0)
                    && (*len >= 12 || (*len >= 4 && !self.fa.reg_alloc.uses_c()))
                {
                    // OptGoal::Size with shared resident zero-fill helper (#161, #588):
                    // `__aun_memzero8` (5 B after `HL` load for len 4..=256; for len < 12 only
                    // when `C` is not live since `regalloc` treats short MemSet as clobbering `B`
                    // + `DE` only) or `__aun_memzero` (6 B after `HL` load for len > 256).
                    if let Some(&(addr, is_u)) = self.const_addrs.get(dst_addr) {
                        let dst_imm = self.fmt_addr_imm(addr, is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&dst_imm)).unwrap();
                    } else {
                        load_dst_hl(self);
                    }
                    if *len <= 256 {
                        self.runtime_needs.memzero8 = true;
                        let cnt = ((*len - 1) & 0xFF) as u8;
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&cnt)).unwrap();
                        emit_inst!(self.asm, Call, b::symbol("__aun_memzero8".to_string()))
                            .unwrap();
                    } else {
                        self.runtime_needs.memzero = true;
                        emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(*len - 1))).unwrap();
                        emit_inst!(self.asm, Call, b::symbol("__aun_memzero".to_string())).unwrap();
                    }
                    self.val_in_reg
                        .retain(|_, &mut vr| !RegMask::BC.union(RegMask::DE).intersects(vr.mask()));
                } else if *len < 12 {
                    load_dst_hl(self);
                    self.emit_load_a_from(*val);
                    let cnt = (*len & 0xFF) as u8;
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&cnt)).unwrap();
                    let lp = self.fresh_label("memset");
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                    self.val_in_reg
                        .retain(|_, &mut vr| !RegMask::B.intersects(vr.mask()));
                } else {
                    if let Some(&(addr, is_u)) = self.const_addrs.get(dst_addr) {
                        let dst_imm = self.fmt_addr_imm(addr, is_u);
                        let dst1_imm = self.fmt_addr_imm(addr.wrapping_add(1), is_u);
                        emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&dst_imm)).unwrap();
                        if let Some(&c) = self.const_vals.get(val) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::mem(b::r16(Reg16::HL)),
                                b::arg(&((c & 0xFF) as u8))
                            )
                            .unwrap();
                        } else {
                            self.emit_load_a_from(*val);
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                .unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&dst1_imm)).unwrap();
                    } else {
                        load_dst_hl(self);
                        if let Some(&c) = self.const_vals.get(val) {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::mem(b::r16(Reg16::HL)),
                                b::arg(&((c & 0xFF) as u8))
                            )
                            .unwrap();
                        } else {
                            self.emit_load_a_from(*val);
                            emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                .unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(*len - 1))).unwrap();
                    emit_inst!(self.asm, Ldir).unwrap();
                    self.val_in_reg
                        .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
                }
            }
            IrInst::MemCopy {
                dst_addr,
                src_addr,
                len,
            } => {
                if *len == 0 {
                    return Ok(());
                }
                if let (Some(sa), Some(da)) = (
                    self.const_addrs.get(src_addr),
                    self.const_addrs.get(dst_addr),
                ) && sa == da
                {
                    return Ok(());
                }
                if let Some((idx_reg, disp)) = self
                    .ix_addrs
                    .get(src_addr)
                    .map(|&d| (Reg16::IX, d))
                    .or_else(|| self.iy_addrs.get(src_addr).map(|&d| (Reg16::IY, d)))
                {
                    emit_inst!(self.asm, Push, b::r16(idx_reg)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    if (1..=3).contains(&disp) {
                        for _ in 0..disp {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                        }
                    } else if disp != 0 {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::DE),
                            b::arg(&(disp as i16 as u16))
                        )
                        .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                } else {
                    self.emit_load_hl_from(*src_addr);
                }
                if let Some((idx_reg, disp)) = self
                    .ix_addrs
                    .get(dst_addr)
                    .map(|&d| (Reg16::IX, d))
                    .or_else(|| self.iy_addrs.get(dst_addr).map(|&d| (Reg16::IY, d)))
                {
                    if disp == 0 {
                        emit_inst!(self.asm, Push, b::r16(idx_reg)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                    } else if (1..=3).contains(&disp) {
                        emit_inst!(self.asm, Push, b::r16(idx_reg)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                        for _ in 0..disp {
                            emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                        }
                    } else {
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Push, b::r16(idx_reg)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::DE),
                            b::arg(&(disp as i16 as u16))
                        )
                        .unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    }
                } else {
                    self.emit_load_de_from(*dst_addr);
                }
                self.emit_memcopy_body(*len);
                self.val_in_reg
                    .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
            }
            IrInst::MemFill {
                dst_addr,
                elem_size,
                count,
            } => {
                if *count <= 1 || *elem_size == 0 {
                    return Ok(());
                }
                if let Some(&disp) = self.ix_addrs.get(dst_addr) {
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
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                } else {
                    self.emit_load_hl_from(*dst_addr);
                }
                if *elem_size <= 4 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::L)).unwrap();
                    for _ in 0..*elem_size {
                        emit_inst!(self.asm, Inc, b::r16(Reg16::DE)).unwrap();
                    }
                } else {
                    emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&elem_size)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
                let copy_bytes = (*count - 1) * *elem_size;
                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&copy_bytes)).unwrap();
                emit_inst!(self.asm, Ldir).unwrap();
                self.val_in_reg
                    .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
            }
            IrInst::MakeSlice { dst, ptr, len, .. } => {
                let const_ptr =
                    self.rom_addrs.contains_key(ptr) || self.const_addrs.contains_key(ptr);
                let all_direct_uses = const_ptr
                    && self.const_vals.contains_key(len)
                    && self.func.blocks.iter().all(|b| {
                        b.insts.iter().all(|u| {
                            !u.uses_val(*dst)
                                || matches!(u, IrInst::Call { args, .. } if args.contains(dst))
                                || matches!(u, IrInst::StoreLocal { val, .. } if *val == *dst)
                        }) && !matches!(b.term, Terminator::Branch { cond: v, .. } if v == *dst)
                    });
                if all_direct_uses {
                    self.const_slices.insert(*dst, (*ptr, *len));
                    return Ok(());
                }
                let da = self.val_addr(*dst);
                let da_lo = self.fmt_ram_mem(da);
                let da_hi = self.fmt_ram_mem(da.wrapping_add(2));
                if let Some(&disp) = self.ix_addrs.get(ptr) {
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
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
                    }
                } else {
                    self.emit_load_hl_from(*ptr);
                }
                emit_inst!(self.asm, Ld, b::arg(&da_lo), b::r16(Reg16::HL)).unwrap();
                self.emit_load_hl_from(*len);
                emit_inst!(self.asm, Ld, b::arg(&da_hi), b::r16(Reg16::HL)).unwrap();
            }
            IrInst::SlicePtr { dst, slice, .. } => {
                if let Some(&s) = self.val_from_local.get(slice)
                    && can_alias_local_load(self.func, bb_idx, inst_idx, *dst, s)
                {
                    let sa = self.layout.slot_addrs[&(self.func.id, s)];
                    self.val_aliases.insert(*dst, sa);
                    return Ok(());
                }
                if let Some(&(addr, is_u)) = self.const_addr_loads.get(slice) {
                    if is_u
                        && let Some(&ConstAddrSrc::Local(s)) = self.const_addr_srcs.get(slice)
                        && can_alias_local_load(self.func, bb_idx, inst_idx, *dst, s)
                    {
                        self.val_aliases.insert(*dst, addr);
                        return Ok(());
                    }
                    let sa_lo = self.fmt_val_addr_mem(*slice, 0);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_lo)).unwrap();
                    self.emit_store_dst_hl(*dst);
                    return Ok(());
                }
                if let Some(&(disp, _)) = self.ix_val_loads.get(slice) {
                    debug_assert!(crate::codegen::index_disp_fits(disp, 2));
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
                    self.emit_store_dst_hl(*dst);
                    return Ok(());
                }
                let va = self.val_loc(*slice);
                let sa_lo = self.fmt_ram_mem(va);
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_lo)).unwrap();
                self.emit_store_dst_hl(*dst);
            }
            IrInst::SliceLen { dst, slice } => {
                if let Some(&s) = self.val_from_local.get(slice)
                    && can_alias_local_load(self.func, bb_idx, inst_idx, *dst, s)
                {
                    let sa = self.layout.slot_addrs[&(self.func.id, s)];
                    self.val_aliases.insert(*dst, sa.wrapping_add(2));
                    return Ok(());
                }
                if self.const_addr_loads.contains_key(slice) {
                    let sa_hi = self.fmt_val_addr_mem(*slice, 2);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_hi)).unwrap();
                    self.emit_store_dst_hl(*dst);
                    return Ok(());
                }
                if let Some(&(disp, _)) = self.ix_val_loads.get(slice) {
                    debug_assert!(crate::codegen::index_disp_fits(disp, 4));
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::L),
                        b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 2)), false)
                    )
                    .unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::H),
                        b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 3)), false)
                    )
                    .unwrap();
                    self.emit_store_dst_hl(*dst);
                    return Ok(());
                }
                let va = self.val_loc(*slice);
                let sa_hi = self.fmt_ram_mem(va.wrapping_add(2));
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_hi)).unwrap();
                self.emit_store_dst_hl(*dst);
            }
            IrInst::UnOp {
                dst, op, ty, val, ..
            } => match (op, ty, self.program.type_size(ty)) {
                (IrUnOp::Not, IrType::Bool, _) => {
                    self.emit_load_a_from(*val);
                    emit_inst!(self.asm, Xor, b::imm(1)).unwrap();
                    self.emit_store_dst_a(*dst);
                }
                (IrUnOp::Not, _, 1) => {
                    self.emit_load_a_from(*val);
                    emit_inst!(self.asm, Cpl).unwrap();
                    self.emit_store_dst_a(*dst);
                }
                (IrUnOp::Not, _, 2) => {
                    self.emit_load_hl_from(*val);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Cpl).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Cpl).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    self.emit_store_dst_hl(*dst);
                }
                (IrUnOp::Not, _, 4) => {
                    self.emit_load_hlde_from(*val);
                    for r in ["e", "d", "l", "h"] {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&r)).unwrap();
                        emit_inst!(self.asm, Cpl).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                    }
                    self.emit_store_hlde_to(self.val_addr(*dst), true);
                }
                (IrUnOp::Neg, _, 1) => {
                    self.emit_load_a_from(*val);
                    emit_inst!(self.asm, Neg).unwrap();
                    self.emit_store_dst_a(*dst);
                }
                (IrUnOp::Neg, _, 2) => {
                    self.emit_load_hl_from(*val);
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sub, b::r8(Reg8::L)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sub, b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                    self.emit_store_dst_hl(*dst);
                }
                (IrUnOp::Neg, _, 4) => {
                    self.emit_load_hlde_from(*val);
                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Sub, b::r8(Reg8::E)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                    for r in ["d", "l", "h"] {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::arg(&r)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                    }
                    self.emit_store_hlde_to(self.val_addr(*dst), true);
                }
                _ => {}
            },
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } => {
                if let Some(action) = self.bitpack_actions.get(dst).cloned() {
                    self.emit_bitpack_action(*dst, action);
                    return Ok(());
                }
                if let Some(&(a_val, b_val)) = self.fused_u8_avg.get(dst) {
                    // Widened u8 floor average `(((a as u16) +% (b as u16)) >> 1u16) as u8`
                    // -> `add a, b; rra` (Carry holds the 9th bit of `a + b`, #762).
                    if let (Some(&ca), Some(&cb)) =
                        (self.const_vals.get(&a_val), self.const_vals.get(&b_val))
                    {
                        let avg = (((ca as u8 as u16) + (cb as u8 as u16)) >> 1) as u8;
                        if avg == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&avg)).unwrap();
                        }
                    } else if let Some(&cb) = self.const_vals.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        let c = cb as u8;
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&c)).unwrap();
                        emit_inst!(self.asm, Rra).unwrap();
                    } else if let Some(&ca) = self.const_vals.get(&a_val) {
                        self.emit_load_a_from(b_val);
                        let c = ca as u8;
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&c)).unwrap();
                        emit_inst!(self.asm, Rra).unwrap();
                    } else if let Some(&reg) = self.val_in_reg.get(&b_val)
                        && reg.byte_size() == 1
                    {
                        let r = reg.reg8_name();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&r)).unwrap();
                        emit_inst!(self.asm, Rra).unwrap();
                    } else if let Some(&reg) = self.val_in_reg.get(&a_val)
                        && reg.byte_size() == 1
                    {
                        let r = reg.reg8_name();
                        self.emit_load_a_from(b_val);
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::arg(&r)).unwrap();
                        emit_inst!(self.asm, Rra).unwrap();
                    } else if let Some(&(rdisp, _)) = self.ix_val_loads.get(&b_val) {
                        self.emit_load_a_from(a_val);
                        emit_inst!(
                            self.asm,
                            Add,
                            b::r8(Reg8::A),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&rdisp), false,)
                        )
                        .unwrap();
                        emit_inst!(self.asm, Rra).unwrap();
                    } else {
                        self.emit_load_a_from(b_val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        self.emit_load_a_from(a_val);
                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        emit_inst!(self.asm, Rra).unwrap();
                    }
                    self.emit_store_dst_a(*dst);
                    return Ok(());
                }
                if let Some(&(src_v, shift_k, signed)) = self.fused_shr_u8.get(dst) {
                    // Fused `(x >> k) as u8` / `q10_6::int() as u8` without high-byte sign
                    // extension or 16-bit spill (#558).
                    if let Some(&c) = self.const_vals.get(&src_v) {
                        let b = if signed {
                            (((c as i16) >> shift_k) & 0xFF) as u8
                        } else {
                            (((c as u16) >> shift_k) & 0xFF) as u8
                        };
                        if b == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                        }
                    } else if (4..=7).contains(&shift_k) {
                        // Bits `(k+7)..=k` are all below bit 15, so sign extension never enters
                        // the low 8 bits: shift `HL` left by `8 - k` and read `H`.
                        self.emit_load_hl_from(src_v);
                        for _ in 0..(8 - shift_k) {
                            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL))
                                .unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        self.clear_hl_tracking();
                    } else {
                        // `k >= 9`: result depends only on high byte of `src_v`.
                        self.emit_load_hi_byte_a_from(src_v);
                        if shift_k == 15 {
                            if signed {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Rlca).unwrap();
                                emit_inst!(self.asm, And, b::imm(1)).unwrap();
                            }
                        } else if !signed && matches!(shift_k, 10 | 11) {
                            let sh = shift_k - 8;
                            for _ in 0..sh {
                                emit_inst!(self.asm, Rrca).unwrap();
                            }
                            emit_inst!(self.asm, And, b::arg(&(0xFFu8 >> sh))).unwrap();
                        } else {
                            for _ in 0..(shift_k - 8) {
                                if signed {
                                    emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                                }
                            }
                        }
                    }
                    self.emit_store_dst_a(*dst);
                    return Ok(());
                }
                if let Some(&src_v) = self.fused_hi8_u8.get(dst) {
                    if let Some(&c) = self.const_vals.get(&src_v) {
                        let b = ((c >> 8) & 0xFF) as u8;
                        if b == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                        }
                    } else if self.val_in_reg.get(&src_v) == Some(&RegLoc::BC) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                    } else if self.val_in_reg.get(&src_v) == Some(&RegLoc::DE) {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(&src_v)
                        && disp <= 126
                    {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r8(Reg8::A),
                            b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                        )
                        .unwrap();
                    } else {
                        let hi_mem = self.fmt_val_addr_mem(src_v, 1);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&hi_mem)).unwrap();
                    }
                    self.emit_store_dst_a(*dst);
                    return Ok(());
                }
                let from_sz = self.program.type_size(from_ty);
                let to_sz = self.program.type_size(to_ty);
                let fixed_shift: i8 = match (from_ty, to_ty) {
                    (IrType::Int(_), IrType::Fixed { frac_bits, .. }) => *frac_bits as i8,
                    (IrType::Fixed { frac_bits, .. }, IrType::Int(_)) => -(*frac_bits as i8),
                    (IrType::Fixed { frac_bits: f1, .. }, IrType::Fixed { frac_bits: f2, .. }) => {
                        (*f2 as i8) - (*f1 as i8)
                    }
                    _ => 0,
                };
                if fixed_shift > 0 && *to_ty != IrType::Bool {
                    self.clear_hl_tracking();
                    let k = fixed_shift as u8;
                    match to_sz {
                        1 => {
                            self.emit_load_a_from(*val);
                            if k >= 8 {
                                emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                            } else {
                                for _ in 0..k {
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                }
                            }
                            self.emit_store_dst_a(*dst);
                        }
                        2 => {
                            if from_sz == 1 && k == 8 {
                                self.emit_load_a_from(*val);
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::imm(0)).unwrap();
                            } else {
                                if from_sz == 1 {
                                    self.emit_load_a_from(*val);
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    if is_signed_ty(from_ty) {
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0))
                                            .unwrap();
                                    }
                                } else {
                                    self.emit_load_hl_from(*val);
                                }
                                crate::codegen::binop::emit_shift16_hl_const(
                                    self.asm,
                                    IrBinOp::Shl,
                                    is_signed_ty(to_ty),
                                    k,
                                );
                            }
                            self.emit_store_dst_hl(*dst);
                        }
                        4 => {
                            match from_sz {
                                1 => {
                                    self.emit_load_a_from(*val);
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A))
                                        .unwrap();
                                    if is_signed_ty(from_ty) {
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                }
                                2 => {
                                    self.emit_load_de_from(*val);
                                    if is_signed_ty(from_ty) {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D))
                                            .unwrap();
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                }
                                _ => self.emit_load_hlde_from(*val),
                            }
                            if k >= 32 {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::imm(0)).unwrap();
                                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::imm(0)).unwrap();
                            } else if k > 0 {
                                let lp = self.fresh_label("fshl32");
                                emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&k)).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                                    .unwrap();
                                emit_inst!(self.asm, Sla, b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Rl, b::r8(Reg8::H)).unwrap();
                                emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                                emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                            }
                            self.emit_store_hlde_to(self.val_addr(*dst), true);
                        }
                        _ => {}
                    }
                    return Ok(());
                }
                if fixed_shift < 0 && *to_ty != IrType::Bool {
                    self.clear_hl_tracking();
                    let k = (-fixed_shift) as u8;
                    let from_signed = is_signed_ty(from_ty);
                    match from_sz {
                        1 => {
                            self.emit_load_a_from(*val);
                            if k >= 8 {
                                if from_signed {
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                } else {
                                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                }
                            } else {
                                let sinst = if from_signed {
                                    b::build(b::Opcode::Sra, vec![b::r8(Reg8::A)])
                                } else {
                                    b::build(b::Opcode::Srl, vec![b::r8(Reg8::A)])
                                };
                                for _ in 0..k {
                                    self.asm.emit_instruction((sinst).clone()).unwrap();
                                }
                            }
                            match to_sz {
                                1 => self.emit_store_dst_a(*dst),
                                2 => {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    if from_signed {
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0))
                                            .unwrap();
                                    }
                                    self.emit_store_dst_hl(*dst);
                                }
                                4 => {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A))
                                        .unwrap();
                                    if from_signed {
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                    self.emit_store_hlde_to(self.val_addr(*dst), true);
                                }
                                _ => {}
                            }
                        }
                        2 => {
                            self.emit_load_hl_from(*val);
                            crate::codegen::binop::emit_shift16_hl_const(
                                self.asm,
                                IrBinOp::Shr,
                                from_signed,
                                k,
                            );
                            match to_sz {
                                1 => {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L))
                                        .unwrap();
                                    self.emit_store_dst_a(*dst);
                                }
                                2 => self.emit_store_dst_hl(*dst),
                                4 => {
                                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL))
                                        .unwrap();
                                    if from_signed {
                                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D))
                                            .unwrap();
                                        emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                        emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                            .unwrap();
                                    } else {
                                        emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                    }
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A))
                                        .unwrap();
                                    self.emit_store_hlde_to(self.val_addr(*dst), true);
                                }
                                _ => {}
                            }
                        }
                        4 => {
                            self.emit_load_hlde_from(*val);
                            if k >= 32 {
                                if from_signed {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H))
                                        .unwrap();
                                    emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                    emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A))
                                        .unwrap();
                                } else {
                                    emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                                }
                                emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            } else if k > 0 {
                                let lp = self.fresh_label("fshr32");
                                emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&k)).unwrap();
                                self.asm
                                    .emit_item(crate::lir::LirItem::Label(lp.to_string()))
                                    .unwrap();
                                if from_signed {
                                    emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                                } else {
                                    emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                                }
                                emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                                emit_inst!(self.asm, Rr, b::r8(Reg8::D)).unwrap();
                                emit_inst!(self.asm, Rr, b::r8(Reg8::E)).unwrap();
                                emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                                emit_inst!(self.asm, Pop, b::r16(Reg16::BC)).unwrap();
                            }
                            match to_sz {
                                1 => {
                                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E))
                                        .unwrap();
                                    self.emit_store_dst_a(*dst);
                                }
                                2 => {
                                    emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL))
                                        .unwrap();
                                    self.emit_store_dst_hl(*dst);
                                }
                                4 => self.emit_store_hlde_to(self.val_addr(*dst), true),
                                _ => {}
                            }
                        }
                        _ => {}
                    }
                    return Ok(());
                }
                if from_sz == 2 && to_sz == 2 && fixed_shift == 0 {
                    if let Some(&disp) = self.ix_addrs.get(val) {
                        self.record_ix_addr(bb_idx, inst_idx, *dst, disp);
                        return Ok(());
                    }
                    if self.in_inner_ix_region
                        && let Some(&disp) = self.outer_ix_addrs.get(val)
                    {
                        self.record_outer_ix_addr(*dst, disp);
                        return Ok(());
                    }
                    if let Some(&ca) = self.const_addrs.get(val) {
                        self.const_addrs.insert(*dst, ca);
                        if let Some(&src) = self.const_addr_srcs.get(val) {
                            self.const_addr_srcs.insert(*dst, src);
                        }
                        if !self.fa.direct_reg_dsts.contains_key(dst)
                            && is_const_addr_always_folded(
                                self.program,
                                self.func,
                                *dst,
                                self.fused_skip_insts,
                            )
                        {
                            return Ok(());
                        }
                    } else if let Some(ra) = self.rom_addrs.get(val).cloned() {
                        self.rom_addrs.insert(*dst, ra);
                        if !self.fa.direct_reg_dsts.contains_key(dst)
                            && is_const_addr_always_folded(
                                self.program,
                                self.func,
                                *dst,
                                self.fused_skip_insts,
                            )
                        {
                            return Ok(());
                        }
                    }
                }
                // Zero-cost no-op cast propagation for `(ix + d)` loads (e.g. `c.cur_freq as i16`)!
                if fixed_shift == 0
                    && !self.fa.direct_reg_dsts.contains_key(dst)
                    && let Some(&(disp, _)) = self.ix_val_loads.get(val)
                    && ((from_sz == 2 && to_sz == 2)
                        || (from_sz == 1
                            && to_sz == 1
                            && (*to_ty != IrType::Bool || *from_ty == IrType::Bool)))
                    && can_alias_ix_load(
                        self.program,
                        self.func,
                        bb_idx,
                        inst_idx,
                        *dst,
                        fused_cmp_dsts,
                        self.fa,
                    )
                {
                    self.ix_val_loads.insert(*dst, (disp, to_sz));
                    return Ok(());
                }
                match (from_sz, to_sz) {
                    (1, 1) => {
                        self.emit_load_a_from(*val);
                        if *to_ty == IrType::Bool && *from_ty != IrType::Bool {
                            let lbl = self.fresh_label("cast_bool");
                            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&lbl))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                                .unwrap();
                        }
                        self.emit_store_dst_a(*dst);
                    }
                    (1, 2) => {
                        self.clear_hl_tracking();
                        if !is_signed_ty(from_ty)
                            && let Some(&reg) = self.val_in_reg.get(val)
                        {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&reg.reg8_name()))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        } else if !is_signed_ty(from_ty)
                            && let Some(&(disp, _)) = self.ix_val_loads.get(val)
                        {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::L),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
                            )
                            .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        } else {
                            self.emit_load_a_from(*val);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                            if is_signed_ty(from_ty) {
                                emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                            } else {
                                emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                            }
                        }
                        self.emit_store_dst_hl(*dst);
                    }
                    (2, 1) => {
                        if *to_ty == IrType::Bool {
                            let lbl = self.fresh_label("cast_bool");
                            self.emit_load_hl_from(*val);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&lbl))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                                .unwrap();
                            self.emit_store_dst_a(*dst);
                        } else {
                            // Little-endian: low byte is at va / (ix + disp)
                            self.emit_load_a_from(*val);
                            self.emit_store_dst_a(*dst);
                        }
                    }
                    (2, 2) => {
                        if let Some(&ca) = self.const_addrs.get(val)
                            && !self.fa.direct_reg_dsts.contains_key(dst)
                        {
                            self.const_addrs.insert(*dst, ca);
                        } else {
                            self.emit_load_hl_from(*val);
                            self.emit_store_dst_hl(*dst);
                        }
                    }
                    (1, 4) => {
                        self.clear_hl_tracking();
                        self.emit_load_a_from(*val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::r8(Reg8::A)).unwrap();
                        if is_signed_ty(from_ty) {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        self.emit_store_hlde_to(self.val_addr(*dst), true);
                    }
                    (2, 4) => {
                        self.clear_hl_tracking();
                        self.emit_load_de_from(*val);
                        if is_signed_ty(from_ty) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        self.emit_store_hlde_to(self.val_addr(*dst), true);
                    }
                    (4, 1) => {
                        self.clear_hl_tracking();
                        if *to_ty == IrType::Bool {
                            let lbl = self.fresh_label("cast_bool");
                            self.emit_load_hlde_from(*val);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::E)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::D)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::L)).unwrap();
                            emit_inst!(self.asm, Or, b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&lbl))
                                .unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(1)).unwrap();
                            self.asm
                                .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                                .unwrap();
                            self.emit_store_dst_a(*dst);
                        } else {
                            self.emit_load_a_from(*val);
                            self.emit_store_dst_a(*dst);
                        }
                    }
                    (4, 2) => {
                        self.emit_load_hl_from(*val);
                        self.emit_store_dst_hl(*dst);
                    }
                    (4, 4) => {
                        self.emit_copy32_from_val(*val, self.val_addr(*dst), true);
                    }
                    _ => {}
                }
            }
            IrInst::FixedInt {
                dst,
                val,
                base,
                frac_bits,
            } => {
                let da_mem = self.fmt_dst_mem(*dst);
                match (base.byte_size(), *frac_bits) {
                    (4, 0) => {
                        self.emit_copy32_from_val(*val, self.val_addr(*dst), true);
                    }
                    (2, 8) => {
                        // q8_8::int() -> direct high-byte read (0T shift!), sign/zero extended to 16-bit
                        if self.val_in_reg.get(val) == Some(&RegLoc::BC) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::B)).unwrap();
                        } else if self.val_in_reg.get(val) == Some(&RegLoc::DE) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::D)).unwrap();
                        } else if let Some(&(disp, _)) = self.ix_val_loads.get(val)
                            && disp <= 126
                        {
                            emit_inst!(
                                self.asm,
                                Ld,
                                b::r8(Reg8::A),
                                b::index_arg(crate::lir::IndexReg::IX, b::arg(&(disp + 1)), false,)
                            )
                            .unwrap();
                        } else if self.ix_val_loads.contains_key(val) {
                            self.emit_load_hl_from(*val);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                        } else {
                            let va_hi_mem = self.fmt_val_addr_mem(*val, 1);
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&va_hi_mem)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        if base.is_signed() {
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::imm(0)).unwrap();
                        }
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    }
                    (2, 6) => {
                        // q10_6::int() -> exact 16-bit shift right by 6 via 2-bit left shift of A:H:L
                        self.emit_load_hl_from(*val);
                        if base.is_signed() && !self.nonneg_vals.contains(val) {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                            emit_inst!(self.asm, Add, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                            emit_inst!(self.asm, Sbc, b::r8(Reg8::A), b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        }
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Rla).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Rla).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::H)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    }
                    (2, 0) => {
                        self.emit_load_hl_from(*val);
                        self.emit_store_dst_hl(*dst);
                    }
                    (2, fb) => {
                        let lbl = self.fresh_label("fxint");
                        self.emit_load_hl_from(*val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&fb)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                            .unwrap();
                        if base.is_signed() {
                            emit_inst!(self.asm, Sra, b::r8(Reg8::H)).unwrap();
                        } else {
                            emit_inst!(self.asm, Srl, b::r8(Reg8::H)).unwrap();
                        }
                        emit_inst!(self.asm, Rr, b::r8(Reg8::L)).unwrap();
                        emit_inst!(self.asm, Djnz, b::arg(&lbl)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r16(Reg16::HL)).unwrap();
                    }
                    (1, 0) => {
                        self.emit_load_a_from(*val);
                        self.emit_store_dst_a(*dst);
                    }
                    (1, fb) => {
                        let lbl = self.fresh_label("fxint");
                        self.emit_load_a_from(*val);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&fb)).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(lbl.to_string()))
                            .unwrap();
                        if base.is_signed() {
                            emit_inst!(self.asm, Sra, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Srl, b::r8(Reg8::A)).unwrap();
                        }
                        emit_inst!(self.asm, Djnz, b::arg(&lbl)).unwrap();
                        emit_inst!(self.asm, Ld, b::arg(&da_mem), b::r8(Reg8::A)).unwrap();
                    }
                    _ => {}
                }
            }
            IrInst::BinOp {
                dst,
                op,
                mode,
                ty,
                lhs,
                rhs,
                ..
            } => {
                self.emit_binop(*dst, *op, *mode, ty, *lhs, *rhs);
            }
            IrInst::PortOut { port, val } => {
                if let Some(&p) = self.const_vals.get(port) {
                    if let Some(&v) = self.const_vals.get(val) {
                        let b = (v & 0xFF) as u8;
                        if b == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                        }
                    } else {
                        self.emit_load_a_from(*val);
                    }
                    emit_inst!(
                        self.asm,
                        Out,
                        b::mem(b::arg(&((p & 0xFF) as u8))),
                        b::r8(Reg8::A)
                    )
                    .unwrap();
                } else {
                    // Dynamic I/O only clobbers C. In the A/C cycle save C in L
                    // before moving the incoming port from A to C (#671).
                    let value_in_c = self
                        .val_in_reg
                        .get(val)
                        .is_some_and(|r| r.reg8_name() == "c");
                    if self.entry_a_val == Some(*port) && value_in_c && port != val {
                        self.emit_load_a_from(*port);
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::C)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
                    } else if port == val {
                        self.emit_load_a_from(*port);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                    } else if value_in_c || self.entry_a_val == Some(*val) {
                        self.emit_load_a_from(*val);
                        if self.val_in_reg.contains_key(port)
                            || self
                                .adjacent_port_c_delta(*port, bb_idx, inst_idx)
                                .is_some()
                        {
                            self.load_port_c(*port, bb_idx, inst_idx);
                        } else {
                            emit_inst!(self.asm, Push, b::r16(Reg16::AF)).unwrap();
                            self.load_port_c(*port, bb_idx, inst_idx);
                            emit_inst!(self.asm, Pop, b::r16(Reg16::AF)).unwrap();
                        }
                    } else {
                        self.load_port_c(*port, bb_idx, inst_idx);
                        self.emit_load_a_from(*val);
                    }
                    emit_inst!(self.asm, Out, b::mem(b::r8(Reg8::C)), b::r8(Reg8::A)).unwrap();
                }
            }
            IrInst::PortIn { dst, port } => {
                if let Some(&p) = self.const_vals.get(port) {
                    emit_inst!(
                        self.asm,
                        In,
                        b::r8(Reg8::A),
                        b::mem(b::arg(&((p & 0xFF) as u8)))
                    )
                    .unwrap();
                } else {
                    self.load_port_c(*port, bb_idx, inst_idx);
                    emit_inst!(self.asm, In, b::r8(Reg8::A), b::mem(b::r8(Reg8::C))).unwrap();
                }
                self.emit_store_dst_a(*dst);
            }
            IrInst::PortBitIn { .. } | IrInst::PortBitOut { .. } => {
                return Err("io_bit_in/io_bit_out is not supported on Z80 targets".to_string());
            }
            IrInst::Assert {
                cond,
                site_id,
                kind,
            } => {
                let keep = match kind {
                    aun_ir::AssertKind::User => self.opts.check_asserts,
                    aun_ir::AssertKind::Range => self.opts.check_range,
                    aun_ir::AssertKind::Bounds => self.opts.check_bounds,
                };
                if keep {
                    self.clear_hl_tracking();
                    self.runtime_needs.panic_stub = true;
                    let ca_mem = self.fmt_val_mem(*cond);
                    let ok_lbl = self.fresh_label("assert_ok");
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&ca_mem)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&ok_lbl)).unwrap();
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::r8(Reg8::A),
                        b::arg(&(PanicCode::AssertionFailed as u8))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                    emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(ok_lbl.to_string()))
                        .unwrap();
                }
            }
            IrInst::Panic { code, site_id } => {
                self.runtime_needs.panic_stub = true;
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&(*code as u8))).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
            }
            _ => unreachable!("unexpected instruction in emit_inst_mem_scalar"),
        }
        Ok(())
    }
}
