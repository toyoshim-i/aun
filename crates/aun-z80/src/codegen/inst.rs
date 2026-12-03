use super::runtime::{
    emit_bank_switch, emit_mul_hl_const, emit_mul_u8_const, is_small_u8_array_mul, ranges_overlap,
};
use super::{EmitCtx, HlBase, IndexKey};
use crate::analysis::{
    ConstAddrSrc, can_alias_const_addr_load, can_alias_ix_load, can_alias_local_load,
    can_alias_reg_load, is_const_addr_always_folded, is_const_always_folded, is_signed_ty, z80_sym,
};
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::regalloc::{
    FnRegAlloc, RegLoc, RegMask, extern_clobber_mask, inst_internal_clobber_mask,
};
use aun_ir::*;
use std::collections::{HashMap, HashSet};

#[inline]
pub(super) fn mask_up_to(n: u16) -> u16 {
    if n == 0 {
        0
    } else {
        0xFFFFu16 >> n.leading_zeros()
    }
}

#[inline]
pub(super) fn type_possible_mask(program: &IrProgram, ty: &IrType) -> Option<u16> {
    if *ty == IrType::Bool {
        Some(1)
    } else {
        match program.type_size(ty) {
            1 => Some(0x00FF),
            2 => Some(0xFFFF),
            _ => None,
        }
    }
}

pub(super) fn eval_inst_possible_bits(
    program: &IrProgram,
    inst: &IrInst,
    u8_bound_vals: &HashSet<ValueId>,
    get_const: impl Fn(ValueId) -> Option<i64>,
    get_bits: impl Fn(ValueId) -> u16,
    get_slot_bits: impl Fn(SlotId, &IrType) -> Option<u16>,
) -> Option<u16> {
    match inst {
        IrInst::ConstInt { ty, val, .. } => {
            if *ty == IrType::Bool {
                Some(((*val != 0) as u16) & 1)
            } else {
                match program.type_size(ty) {
                    1 => Some((*val as u16) & 0x00FF),
                    2 => Some(*val as u16),
                    _ => None,
                }
            }
        }
        IrInst::ConstBool { val, .. } => Some(if *val { 1 } else { 0 }),
        IrInst::Cast {
            val,
            from_ty,
            to_ty,
            ..
        } => {
            let from_sz = program.type_size(from_ty);
            let to_sz = program.type_size(to_ty);
            if matches!(from_ty, IrType::Fixed { .. }) || matches!(to_ty, IrType::Fixed { .. }) {
                return type_possible_mask(program, to_ty);
            }
            if *to_ty == IrType::Bool {
                Some(1)
            } else if to_sz == 1 {
                Some(get_bits(*val) & 0x00FF)
            } else if to_sz == 2 {
                match from_sz {
                    1 if !is_signed_ty(from_ty) => Some(get_bits(*val) & 0x00FF),
                    1 => {
                        let vb = get_bits(*val) & 0x00FF;
                        Some(if (vb & 0x0080) == 0 { vb } else { 0xFFFF })
                    }
                    2 => Some(get_bits(*val)),
                    4 if u8_bound_vals.contains(val) => Some(0x00FF),
                    _ => Some(0xFFFF),
                }
            } else {
                None
            }
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            let sz = program.type_size(ty);
            if matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) || *ty == IrType::Bool
            {
                Some(1)
            } else if matches!(ty, IrType::Fixed { .. })
                && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div)
            {
                type_possible_mask(program, ty)
            } else if sz == 1 {
                let signed = is_signed_ty(ty);
                let lb = get_bits(*lhs) & 0x00FF;
                let rb = get_bits(*rhs) & 0x00FF;
                let b = match op {
                    IrBinOp::BitAnd => lb & rb,
                    IrBinOp::BitOr | IrBinOp::BitXor => lb | rb,
                    IrBinOp::Shl => match get_const(*rhs) {
                        Some(k) if k >= 8 => 0,
                        Some(k) if k >= 0 => (lb << (k as u32)) & 0x00FF,
                        _ => 0x00FF,
                    },
                    IrBinOp::Shr if !signed || (lb & 0x0080) == 0 => match get_const(*rhs) {
                        Some(k) if k >= 8 => 0,
                        Some(k) if k >= 0 => lb >> (k as u32),
                        _ => 0x00FF,
                    },
                    IrBinOp::Rem if !signed => match get_const(*rhs) {
                        Some(m) if m > 0 => mask_up_to(((m as u64 - 1).min(255)) as u16),
                        _ => 0x00FF,
                    },
                    IrBinOp::Div if !signed => match get_const(*rhs) {
                        Some(d) if d > 0 => mask_up_to(((lb as u64) / (d as u64)).min(255) as u16),
                        _ => 0x00FF,
                    },
                    IrBinOp::Add if !signed => {
                        let sum = (lb as u32) + (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(sum.min(255) as u16)
                        } else if sum <= 255 {
                            mask_up_to(sum as u16)
                        } else {
                            0x00FF
                        }
                    }
                    IrBinOp::Mul if !signed => {
                        let prod = (lb as u32) * (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(prod.min(255) as u16)
                        } else if prod <= 255 {
                            mask_up_to(prod as u16)
                        } else {
                            0x00FF
                        }
                    }
                    _ => 0x00FF,
                };
                Some(b)
            } else if sz == 2 {
                let signed = is_signed_ty(ty);
                let lb = get_bits(*lhs);
                let rb = get_bits(*rhs);
                let b = match op {
                    IrBinOp::BitAnd => lb & rb,
                    IrBinOp::BitOr | IrBinOp::BitXor => lb | rb,
                    IrBinOp::Shl => match get_const(*rhs) {
                        Some(k) if k >= 16 => 0,
                        Some(k) if k >= 0 => lb.wrapping_shl(k as u32),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Shr if !signed || (lb & 0x8000) == 0 => match get_const(*rhs) {
                        Some(k) if k >= 16 => 0,
                        Some(k) if k >= 0 => lb >> (k as u32),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Rem if !signed => match get_const(*rhs) {
                        Some(m) if m > 0 => mask_up_to(((m as u64 - 1).min(0xFFFF)) as u16),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Div if !signed => match get_const(*rhs) {
                        Some(d) if d > 0 => {
                            mask_up_to(((lb as u64) / (d as u64)).min(0xFFFF) as u16)
                        }
                        _ => 0xFFFF,
                    },
                    IrBinOp::Add if !signed => {
                        let sum = (lb as u32) + (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(sum.min(0xFFFF) as u16)
                        } else if sum <= 0xFFFF {
                            mask_up_to(sum as u16)
                        } else {
                            0xFFFF
                        }
                    }
                    _ => 0xFFFF,
                };
                Some(b)
            } else {
                None
            }
        }
        IrInst::LoadLocal { slot, ty, .. } => get_slot_bits(*slot, ty),
        IrInst::Phi { ty, incoming, .. } => {
            if *ty == IrType::Bool {
                Some(1)
            } else {
                let mask = type_possible_mask(program, ty)?;
                let mut acc = 0u16;
                for &(_, v) in incoming {
                    acc |= get_bits(v);
                }
                Some(acc & mask)
            }
        }
        IrInst::LoadPtr { ty, .. } | IrInst::UnOp { ty, .. } => type_possible_mask(program, ty),
        IrInst::FixedInt {
            base, frac_bits, ..
        } => {
            if base.byte_size() == 1 {
                Some(0x00FF)
            } else if base.byte_size() == 2
                && !base.is_signed()
                && *frac_bits > 0
                && *frac_bits < 16
            {
                Some(0xFFFFu16 >> (*frac_bits as u32))
            } else {
                None
            }
        }
        IrInst::Call { func: cid, .. } => {
            type_possible_mask(program, &program.functions[*cid as usize].ret_ty)
        }
        IrInst::ExternCall { extern_fn: eid, .. } => program.externs[*eid as usize]
            .ret
            .as_ref()
            .and_then(|(rty, _)| type_possible_mask(program, rty)),
        IrInst::PortIn { .. } | IrInst::StateTag { .. } => Some(0x00FF),
        IrInst::QueueIsEmpty { .. } => Some(1),
        _ => None,
    }
}

impl<'a> EmitCtx<'a> {
    pub(super) fn clear_hl_tracking(&mut self) {
        self.hl_ptr = None;
        self.hl_val = None;
    }

    fn invalidate_hl_on_store_ptr(&mut self, addr: ValueId, sz: u16) {
        if let Some((HlBase::RamPtr(ptr_addr), _)) = self.hl_ptr {
            if let Some(&(fixed_addr, true)) = self.const_addrs.get(&addr) {
                self.invalidate_hl_ram(fixed_addr, sz);
            } else if self
                .escaped_slot_ranges
                .iter()
                .any(|&(ea, esz)| ranges_overlap(ptr_addr, 2, ea, esz))
            {
                self.hl_ptr = None;
            }
        }
    }

    fn emit_load_ptr_hl(&mut self, ptr: ValueId) {
        if let Some(&disp) = self.ix_addrs.get(&ptr) {
            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
            self.emit_add_hl_const(disp as i16 as u16);
        } else {
            self.emit_load_hl_from(ptr);
        }
    }

    fn emit_add_hl_const(&mut self, off: u16) {
        if (1..=3).contains(&off) {
            for _ in 0..off {
                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
            }
        } else if off > 0 {
            emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&off)).unwrap();
            emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
        }
    }

    fn update_possible_bits(&mut self, inst: &IrInst) {
        if let IrInst::StoreLocal { slot, val, ty } = inst
            && !self.addr_taken_locals.contains(slot)
            && let Some(mask) = type_possible_mask(self.program, ty)
        {
            let b = self.possible_bits(*val) & mask;
            self.local_possible_bits.insert(*slot, b);
            return;
        }
        let bits = eval_inst_possible_bits(
            self.program,
            inst,
            self.u8_bound_vals,
            |v| self.const_vals.get(&v).copied(),
            |v| self.possible_bits(v),
            |slot, ty| {
                let mask = type_possible_mask(self.program, ty)?;
                if let Some(&b) = self.local_possible_bits.get(&slot) {
                    Some(b & mask)
                } else if let Some(&b) = self.fn_slot_possible_bits.get(&slot) {
                    Some(b & mask)
                } else {
                    Some(mask)
                }
            },
        );
        if let (Some(dst), Some(b)) = (inst.dst(), bits) {
            self.possible_bits.insert(dst, b);
        }
    }

    pub(super) fn emit_inst(
        &mut self,
        bb_idx: usize,
        inst_idx: usize,
        inst: &IrInst,
    ) -> Result<(), String> {
        self.update_possible_bits(inst);
        let ix_slot = self.fa.ix_slot();
        let fused_cmp_dsts = &self.fa.fused_cmp_dsts;
        let val_sizes = &self.fa.val_sizes;
        let preserves_hl = matches!(
            inst,
            IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::LoadLocal { .. }
                | IrInst::StoreLocal { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrFn { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::LoadPtr {
                    volatile: false,
                    ..
                }
                | IrInst::StorePtr {
                    volatile: false,
                    ..
                }
                | IrInst::Cast { .. }
                | IrInst::Assert { .. }
        );
        if !preserves_hl {
            self.clear_hl_tracking();
        }

        // Invalidate same-block shift CSE on any scratch write overlapping `prev_da`
        if let Some(d) = inst.dst()
            && let Some(da) = self.try_val_addr(d)
        {
            let dsz = val_sizes.get(&d).copied().unwrap_or(2).clamp(1, 4);
            self.shift_cse
                .retain(|&(src_a, _, _), &mut (_, pda)| pda != da && src_a != da);
            self.index_cse.retain(|(_, ik, _), &mut res_a| {
                let idx_ok = match *ik {
                    IndexKey::Reg(_) | IndexKey::Const(_) => true,
                    IndexKey::Mem(ia, isz) => !ranges_overlap(ia, isz, da, dsz),
                };
                idx_ok && !ranges_overlap(res_a, 2, da, dsz)
            });
        }
        // Invalidate same-block shift CSE, index CSE, and non-negative IX tracking on memory/local mutations
        match inst {
            IrInst::StoreLocal { slot, ty, .. } => {
                if self.fa.ix_local_slot == Some(*slot) {
                    self.index_cse.retain(|(b, _, _), _| !b.starts_with("ix:"));
                } else if let Some(reg) = self.fa.reg_alloc.slot_reg(*slot) {
                    self.index_cse.retain(|(_, ik, _), _| match *ik {
                        IndexKey::Reg(rk) => !rk.mask().intersects(reg.mask()),
                        IndexKey::Mem(..) | IndexKey::Const(_) => true,
                    });
                } else if self.fa.remat_global_slots.contains_key(slot) {
                    // Rematerialized global slot: StoreLocal is elided, no RAM slot written.
                } else {
                    let sa = self.layout.slot_addrs[&(self.func.id, *slot)];
                    let ssz = self.program.type_size(ty).clamp(1, 4);
                    self.shift_cse
                        .retain(|&(src_a, _, _), _| !ranges_overlap(src_a, 2, sa, ssz));
                    self.index_cse.retain(|(_, ik, _), &mut res_a| {
                        let idx_ok = match *ik {
                            IndexKey::Reg(_) | IndexKey::Const(_) => true,
                            IndexKey::Mem(ia, isz) => !ranges_overlap(ia, isz, sa, ssz),
                        };
                        idx_ok && !ranges_overlap(res_a, 2, sa, ssz)
                    });
                }
            }
            IrInst::StorePtr { .. } => {
                self.shift_cse.clear();
                self.block_nonneg_ix = None;
                self.index_cse.retain(|(_, ik, _), _| match *ik {
                    IndexKey::Reg(_) | IndexKey::Const(_) => true,
                    IndexKey::Mem(ia, isz) => !self
                        .escaped_slot_ranges
                        .iter()
                        .any(|&(ea, esz)| ranges_overlap(ia, isz, ea, esz)),
                });
            }
            IrInst::LoadPtr { volatile: true, .. }
            | IrInst::MemSet { .. }
            | IrInst::BcdRight { .. }
            | IrInst::BcdFromInt { .. }
            | IrInst::BcdChain { .. }
            | IrInst::BcdChainConst { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::InlineAsm { .. } => {
                self.shift_cse.clear();
                self.index_cse.clear();
                self.block_nonneg_ix = None;
            }
            _ => {}
        }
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
                            .emit_item(crate::lir::LirItem::Label(format!("{}", ok)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok)))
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
                if self.fa.iy_local_slot.is_some_and(|(s, _)| s == *slot)
                    || self.fa.iy_stepped_slot == Some(*slot)
                {
                    self.iy_addrs.insert(*dst, 0);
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
                } else if ix_slot == Some(*slot) {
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
                        bb_idx,
                        inst_idx,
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
                if self.fa.is_ix_alias_slot(*slot)
                    || self.fa.iy_local_slot.is_some_and(|(s, _)| s == *slot)
                    || self.fa.remat_global_slots.contains_key(slot)
                {
                    return Ok(());
                }
                if self.fa.ix_local_slot == Some(*slot) || self.fa.iy_stepped_slot == Some(*slot) {
                    let use_iy =
                        self.fa.iy_stepped_slot == Some(*slot) || self.fa.uses_iy_inner_region();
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
                } else if ix_slot == Some(*slot) {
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
                        && !self.const_addr_loads.contains_key(base)
                        && !self.ix_val_loads.contains_key(base)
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
                        || (c_idx >= 0 && (c_idx as u16) < *len))
                    && let Some(byte_off) = u16::try_from(c_idx)
                        .ok()
                        .and_then(|i| i.checked_mul(*elem_size))
                {
                    if let Some(&disp) = self.ix_addrs.get(base)
                        && let Some(new_disp) = (disp as i32)
                            .checked_add(byte_off as i32)
                            .filter(|&d| (-128..=125).contains(&d))
                    {
                        let same_ix_epoch = if let Some(cslot) = self.fa.ix_local_slot {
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
                                    if matches!(u, IrInst::StoreLocal { slot, .. } if *slot == cslot)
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
                    && !self.const_addr_loads.contains_key(&eff_index)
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
                let small_u8_mul = is_small_u8_array_mul(*len, *elem_size);
                let need_bounds_check = self.opts.check_bounds && *len > 0;
                let use_mul_a = idx_size == 1
                    && !need_bounds_check
                    && !small_u8_mul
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
                        .is_some_and(|&d| d > 0 && (d as u16) + (*len - 1) <= 255);
                let aligned256_fixed_byte = idx_size == 1
                    && *elem_size == 1
                    && !need_bounds_check
                    && self.const_addrs.get(base).is_some_and(|&(baddr, is_u)| {
                        (!is_u || !self.opts.relocatable_ram) && (baddr & 0xFF) == 0
                    });
                if aligned256_fixed_byte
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
                        self.fa.ix_local_slot,
                        &self.fa.reg_alloc,
                        &self.analysis.fn_clobbers,
                        &self.fa.escaped_locals,
                    )
                {
                    let hi = (self.const_addrs[base].0 >> 8) as u8;
                    self.aligned256_addrs.insert(*dst, (hi, eff_index));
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
                    let hi = (self.const_addrs[base].0 >> 8) as u8;
                    if let Some(r) = reg_idx {
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&r.reg8_name())).unwrap();
                    } else {
                        self.emit_load_a_from(eff_index);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                    }
                    emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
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
                        self.runtime_needs.panic_stub = true;
                        let ok_lbl = self.fresh_label("idx_ok");
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&len)).unwrap();
                        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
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
                        emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", ok_lbl)))
                            .unwrap();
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

                // Add base address (already added for `compact_ix_byte` / `aligned256_fixed_byte`)
                if compact_ix_byte || aligned256_fixed_byte {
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
                    let b_imm = self.fmt_addr_imm(baddr, is_u);
                    emit_inst!(self.asm, Ld, b::r16(Reg16::DE), b::arg(&b_imm)).unwrap();
                    emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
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
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile,
            } => {
                if self.fa.remat_dead_loads.contains(dst) {
                    return Ok(());
                }
                // If reading an IX-promoted param/alias pointer itself, `dst` IS `IX + disp`!
                if !*volatile && let Some(&disp) = self.ix_param_addr_vals.get(addr) {
                    if let Some(&reg) = self.fa.direct_reg_dsts.get(dst) {
                        if disp == 0 && matches!(reg, RegLoc::BC | RegLoc::DE) {
                            let r16 = if reg == RegLoc::BC { Reg16::BC } else { Reg16::DE };
                            emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(r16)).unwrap();
                            if matches!(self.hl_ptr, Some((HlBase::BcReg, _))) && reg == RegLoc::BC {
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
                            super::emit_add_hl_disp_preserve_de(self.asm, disp);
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
                        super::emit_add_hl_disp_preserve_de(self.asm, disp);
                        self.emit_store_dst_hl(*dst);
                        return Ok(());
                    }
                    self.record_outer_ix_addr(*dst, disp);
                    return Ok(());
                }
                if !*volatile
                    && !self.iy_target_matches(*dst)
                    && !self.fa.direct_reg_dsts.contains_key(dst)
                    && let Some(&disp) = self.ix_addrs.get(addr)
                    && matches!(self.program.type_size(ty), 1 | 2 | 4)
                    && super::index_disp_fits(disp, self.program.type_size(ty))
                    && can_alias_ix_load(
                        self.program,
                        self.func,
                        bb_idx,
                        inst_idx,
                        *dst,
                        fused_cmp_dsts,
                        self.fa.ix_local_slot,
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
                if *volatile {
                    self.asm
                        .emit_region(crate::lir::LirRegion::VolatileBegin)
                        .unwrap();
                }
                if let Some(&(hi, idx_v)) = self.aligned256_addrs.get(addr) {
                    if let Some(&c_idx) = self.const_vals.get(&idx_v) {
                        let fixed = ((hi as u16) << 8) | ((c_idx & 0xFF) as u16);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::arg(&fixed))).unwrap();
                    } else if let Some(&reg_idx) =
                        self.val_in_reg.get(&idx_v).filter(|r| r.byte_size() == 1)
                    {
                        self.clear_hl_tracking();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::arg(&reg_idx.reg8_name()))
                            .unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                    } else {
                        self.clear_hl_tracking();
                        self.emit_load_a_from(idx_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                            .unwrap();
                    }
                    self.emit_store_dst_a(*dst);
                } else if let Some(&disp) = self
                    .ix_addrs
                    .get(addr)
                    .filter(|&&d| matches!(sz, 1 | 2 | 4) && super::index_disp_fits(d, eff_sz))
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
                    self.clear_hl_tracking();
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
                    match self.program.type_size(ty) {
                        1 => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            self.emit_store_dst_a(*dst);
                        }
                        2 => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::E), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
                            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                            self.emit_store_dst_hl(*dst);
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
                        }
                        _ => {}
                    }
                } else if let Some(&disp) = self
                    .iy_addrs
                    .get(addr)
                    .filter(|&&d| matches!(sz, 1 | 2 | 4) && super::index_disp_fits(d, eff_sz))
                {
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
                    match self.program.type_size(ty) {
                        1 => {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL)))
                                .unwrap();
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
                                                    | IrInst::InlineAsm { .. }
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
                                if another_field_follows {
                                    let da = self.val_addr(*dst);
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
                if *volatile {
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
                if *volatile {
                    self.asm
                        .emit_region(crate::lir::LirRegion::VolatileBegin)
                        .unwrap();
                }
                let sz = self.program.type_size(ty);
                self.invalidate_hl_on_store_ptr(*addr, sz);
                if let Some(&(hi, idx_v)) = self.aligned256_addrs.get(addr) {
                    if let Some(&c_idx) = self.const_vals.get(&idx_v) {
                        let fixed = ((hi as u16) << 8) | ((c_idx & 0xFF) as u16);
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
                    } else if let Some(&reg_idx) =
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
                    } else if let Some(&c) = self.const_vals.get(val) {
                        self.clear_hl_tracking();
                        self.emit_load_a_from(idx_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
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
                        self.clear_hl_tracking();
                        self.emit_load_a_from(idx_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::mem(b::r16(Reg16::HL)),
                            b::arg(&reg_val.reg8_name())
                        )
                        .unwrap();
                    } else if let Some(&(disp, _)) = self.ix_val_loads.get(val) {
                        self.clear_hl_tracking();
                        self.emit_load_a_from(idx_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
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
                        self.clear_hl_tracking();
                        self.emit_load_a_from(idx_v);
                        emit_inst!(self.asm, Ld, b::r8(Reg8::L), b::r8(Reg8::A)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::H), b::arg(&hi)).unwrap();
                        self.emit_load_a_from(*val);
                        emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                            .unwrap();
                    }
                } else if let Some((idx_reg, disp)) = self
                    .ix_addrs
                    .get(addr)
                    .map(|&d| ("ix", d))
                    .or_else(|| self.iy_addrs.get(addr).map(|&d| ("iy", d)))
                    .filter(|&(_, d)| matches!(sz, 1 | 2 | 4) && super::index_disp_fits(d, sz))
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
                    self.clear_hl_tracking();
                    let emit_ld_hl_sym = |asm: &mut LirEmission| {
                        if off == 0 {
                            emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&sym)).unwrap();
                        } else {
                            emit_inst!(
                                asm,
                                Ld,
                                b::r16(Reg16::HL),
                                b::offset_arg(b::arg(&sym), b::arg(&off), false)
                            )
                            .unwrap();
                        }
                    };
                    match sz {
                        1 => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_ld_hl_sym(self.asm);
                                emit_inst!(
                                    self.asm,
                                    Ld,
                                    b::mem(b::r16(Reg16::HL)),
                                    b::arg(&((c & 0xFF) as u8))
                                )
                                .unwrap();
                            } else {
                                self.emit_load_a_from(*val);
                                emit_ld_hl_sym(self.asm);
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A))
                                    .unwrap();
                            }
                        }
                        2 => {
                            if let Some(&c) = self.const_vals.get(val) {
                                let [lo, hi] = (c as u16).to_le_bytes();
                                emit_ld_hl_sym(self.asm);
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&lo))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::arg(&hi))
                                    .unwrap();
                            } else {
                                self.emit_load_de_from(*val);
                                emit_ld_hl_sym(self.asm);
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::E))
                                    .unwrap();
                                emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                                emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::D))
                                    .unwrap();
                            }
                        }
                        4 => {
                            if let Some(&c) = self.const_vals.get(val) {
                                let [b0, b1, b2, b3] = (c as u32).to_le_bytes();
                                emit_ld_hl_sym(self.asm);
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
                                emit_ld_hl_sym(self.asm);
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
                        }
                        _ => {}
                    }
                } else {
                    match sz {
                        1 => {
                            self.emit_load_hl_from(*addr);
                            self.hl_val = Some(*addr);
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
                } else if *len < 12 {
                    load_dst_hl(self);
                    self.emit_load_a_from(*val);
                    let cnt = (*len & 0xFF) as u8;
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::arg(&cnt)).unwrap();
                    let lp = self.fresh_label("memset");
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
                        .unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Djnz, b::arg(&lp)).unwrap();
                    self.val_in_reg
                        .retain(|_, &mut vr| !RegMask::B.intersects(vr.mask()));
                } else if self.use_memzero_helper && self.const_vals.get(val) == Some(&0) {
                    // OptGoal::Size with multiple zero-fill sites (#161): call shared resident
                    // `__aun_memzero8` (8 B/site for len 12..=256) or `__aun_memzero` (9 B/site).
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
                        emit_inst!(self.asm, Call, b::symbol("__aun_memzero".to_string()))
                            .unwrap();
                    }
                    self.val_in_reg
                        .retain(|_, &mut vr| !RegMask::BC.intersects(vr.mask()));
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
                if let Some(&disp) = self.ix_addrs.get(src_addr) {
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
                    self.emit_load_hl_from(*src_addr);
                }
                if let Some(&disp) = self.ix_addrs.get(dst_addr) {
                    if disp == 0 {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::DE)).unwrap();
                    } else {
                        emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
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
                        emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                    }
                } else {
                    self.emit_load_de_from(*dst_addr);
                }
                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&len)).unwrap();
                emit_inst!(self.asm, Ldir).unwrap();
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
                    debug_assert!(super::index_disp_fits(disp, 2));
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
                    debug_assert!(super::index_disp_fits(disp, 4));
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
                if let Some(&src_v) = self.fused_q10_6_u8.get(dst) {
                    // Fused `q10_6::int() as u8`: `(x >> 6) & 0xFF == ((x << 2) >> 8) & 0xFF`
                    // regardless of sign! Only 3 bytes (`add hl, hl; add hl, hl; ld a, h`).
                    if let Some(&c) = self.const_vals.get(&src_v) {
                        let b = ((c >> 6) & 0xFF) as u8;
                        if b == 0 {
                            emit_inst!(self.asm, Xor, b::r8(Reg8::A)).unwrap();
                        } else {
                            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&b)).unwrap();
                        }
                    } else {
                        self.emit_load_hl_from(src_v);
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Add, b::r16(Reg16::HL), b::r16(Reg16::HL)).unwrap();
                        emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
                    }
                    self.clear_hl_tracking();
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
                        let hi_mem = self.fmt_ram_mem(self.val_loc(src_v).wrapping_add(1));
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
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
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
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", lp)))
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
                        self.fa.ix_local_slot,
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
                                .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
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
                                .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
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
                                .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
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
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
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
                            .emit_item(crate::lir::LirItem::Label(format!("{}", lbl)))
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
                    let pa_mem = self.fmt_val_mem(*port);
                    let va_mem = self.fmt_val_mem(*val);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&pa_mem)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&va_mem)).unwrap();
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
                    let pa_mem = self.fmt_val_mem(*port);
                    emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&pa_mem)).unwrap();
                    emit_inst!(self.asm, Ld, b::r8(Reg8::C), b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, In, b::r8(Reg8::A), b::mem(b::r8(Reg8::C))).unwrap();
                }
                self.emit_store_dst_a(*dst);
            }
            IrInst::Call {
                dst,
                func: callee_id,
                args,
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
                // Write arguments ram_start..N directly into callee's Uchiguri parameter slots
                for (idx, &arg_val) in args.iter().enumerate().skip(ram_start) {
                    if skip_fast_idx_slot == Some(idx as SlotId)
                        || callee_fa.extra_reg_params.iter().any(|&(p, _)| p == idx)
                    {
                        continue;
                    }
                    let slot_info = {
                        let callee = &self.program.functions[cidx];
                        callee.locals.get(idx).map(|p| {
                            (
                                self.layout.slot_addrs[&(callee.id, p.id)],
                                self.program.type_size(&p.ty),
                            )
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
                // Computed extra arguments may live in registers that later arguments
                // overwrite, and `B` / `D` may hold sources of those: evaluate them first and
                // keep them on the stack until arguments 0..3 are in place.
                let mut staged_regs = Vec::new();
                let mut const_regs = Vec::new();
                for &(p, reg) in &callee_fa.extra_reg_params {
                    let Some(&arg) = args.get(p) else {
                        continue;
                    };
                    match crate::analysis::const_value_of(self.func, arg) {
                        Some(c) => const_regs.push((reg, c as u8)),
                        None => staged_regs.push((reg, arg)),
                    }
                }
                let bc_saved_early = need_save_bc && !staged_regs.is_empty();
                if bc_saved_early {
                    emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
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
                }
                // Pass argument 0 in A (1-byte) or HL (2-byte) when not passed in IX
                if ix_reg_slot != Some(0)
                    && skip_fast_idx_slot != Some(0)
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
                    let a0_in_a = ix_reg_slot != Some(0)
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
                // Pass shared-IX argument directly in IX (without clobbering already-loaded A/HL, E/DE, or C/BC)
                let mut caller_saved_ix = false;
                if let Some(p) = ix_reg_slot
                    && let Some(&ix_arg) = args.get(p as usize)
                    && self.ix_addrs.get(&ix_arg) != Some(&0)
                {
                    caller_saved_ix = self.fa.uses_ix();
                    if caller_saved_ix && !ix_arg_parked {
                        emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                    }
                    if ix_arg_parked {
                        // Swapping leaves the caller's `IX` on the stack when it must survive.
                        if caller_saved_ix {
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
                            emit_inst!(self.asm, Ex, b::r16(Reg16::DE), b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        }
                    } else if let Some(&disp) = self.iy_addrs.get(&ix_arg) {
                        if disp == 0 {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else if p == 0 {
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            super::emit_add_hl_disp_preserve_de(self.asm, disp);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Push, b::r16(Reg16::IY)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                            super::emit_add_hl_disp_clobber_de(self.asm, disp);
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
                            super::emit_add_hl_disp_preserve_de(self.asm, disp);
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                        } else {
                            emit_inst!(self.asm, Push, b::r16(Reg16::HL)).unwrap();
                            emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&sa_mem)).unwrap();
                            super::emit_add_hl_disp_clobber_de(self.asm, disp);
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
                let spill_outer_call_ix = use_ix_static_fast_call && self.in_inner_ix_region;
                if spill_outer_call_ix && let Some(sa) = self.outer_ix_spill_addr {
                    let sa_mem = self.fmt_ram_mem(sa);
                    emit_inst!(self.asm, Push, b::r16(Reg16::IX)).unwrap();
                    emit_inst!(self.asm, Ld, b::r16(Reg16::IX), b::arg(&sa_mem)).unwrap();
                }
                // Neither form disturbs the arguments already in place (`HL` is restored).
                for &(reg, _) in staged_regs.iter().rev() {
                    emit_inst!(self.asm, Ex, b::mem(b::r16(Reg16::SP)), b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::arg(&reg.reg8_name()), b::r8(Reg8::H)).unwrap();
                    emit_inst!(self.asm, Pop, b::r16(Reg16::HL)).unwrap();
                }
                for &(reg, c) in &const_regs {
                    emit_inst!(self.asm, Ld, b::arg(&reg.reg8_name()), b::arg(&c)).unwrap();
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
                    match psz(0) {
                        Some(1) => regs.push("a"),
                        Some(2) => regs.extend(["h", "l"]),
                        Some(4) => regs.extend(["h", "l", "d", "e"]),
                        _ => {}
                    }
                    if reg_p1 {
                        match psz(1) {
                            Some(1) => regs.push("e"),
                            Some(_) => regs.extend(["d", "e"]),
                            None => {}
                        }
                    }
                    if reg_p2 {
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
                if use_ix_static_fast_call && !callee_only_fast {
                    self.asm
                        .emit_annotated(
                            b::build(
                                b::Opcode::Call,
                                vec![b::symbol(format!("{}__ix", callee_sym))],
                            ),
                            uses_annot.clone(),
                            None,
                        )
                        .unwrap();
                } else {
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Call, vec![b::arg(&callee_sym)]),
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

                let mut deferred_a: Option<ValueId> = None;
                let mut deferred_hlde: Option<ValueId> = None;
                for ((arg_val, _), (pty, reg)) in args.iter().zip(fsig.params.iter()) {
                    let psz = self.program.type_size(pty);
                    let r = reg.to_ascii_lowercase();
                    if r == "stack" {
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
                            b::build(b::Opcode::Call, vec![b::symbol("__aun_jp_hl".to_string())]),
                            uses_annot,
                            None,
                        )
                        .unwrap();
                } else {
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Call, vec![b::symbol("__aun_jp_iy".to_string())]),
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
                if save_iy {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }
                if let (Some(d), Some((rty, rreg))) = (dst, &fsig.ret) {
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
                // Callee cleans stacked args in SDCC --sdcccall(1), so save live DE/BC underneath them.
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

                // Load non-A arguments first so `ld a, (addr); ld r, a` never clobbers an `in A` argument
                let mut deferred_a: Option<ValueId> = None;
                let mut deferred_hlde: Option<ValueId> = None;
                for (arg_val, i) in args.iter().zip(0..param_count) {
                    let (psz, r) = {
                        let (_, pty, reg) = &self.program.externs[ef_idx].params[i];
                        (self.program.type_size(pty), reg.to_ascii_lowercase())
                    };
                    if r == "stack" {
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
                                    b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false,)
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
                }
                if let Some(av) = deferred_a {
                    self.emit_load_a_from(av);
                }
                let ef = &self.program.externs[ef_idx];
                if !has_stack_args {
                    if need_save_de {
                        emit_inst!(self.asm, Push, b::r16(Reg16::DE)).unwrap();
                    }
                    if need_save_bc {
                        emit_inst!(self.asm, Push, b::r16(Reg16::BC)).unwrap();
                    }
                }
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
                if let (Some(d), Some((rty, rreg))) = (dst, &ef.ret) {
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_lbl)))
                        .unwrap();
                }
            }
            IrInst::Panic { code, site_id } => {
                self.runtime_needs.panic_stub = true;
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::arg(&(*code as u8))).unwrap();
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&site_id)).unwrap();
                emit_inst!(self.asm, Call, b::symbol("__aun_panic".to_string())).unwrap();
            }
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
                        if let Some(param_slot) = callee.locals.get(slot_idx) {
                            let pa = self.layout.slot_addrs[&(callee.id, param_slot.id)];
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
                                    emit_inst!(
                                        self.asm,
                                        Ld,
                                        b::arg(&pa_mem),
                                        b::r16(Reg16::HL)
                                    )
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
                                        emit_inst!(
                                            self.asm,
                                            Ld,
                                            b::arg(&pa_lo),
                                            b::r16(Reg16::HL)
                                        )
                                        .unwrap();
                                        self.emit_load_hl_from(len);
                                        emit_inst!(
                                            self.asm,
                                            Ld,
                                            b::arg(&pa_hi),
                                            b::r16(Reg16::HL)
                                        )
                                        .unwrap();
                                    } else {
                                        self.emit_copy32_from_val(arg_val, pa, true);
                                    }
                                }
                                psz => {
                                    debug_assert!(
                                        false,
                                        "unexpected StateDispatch arg size {psz}"
                                    );
                                }
                            }
                        }
                    }
                }
                if self_dropped {
                    // Self is unused/specialized away on #[smc]: pass remaining args in standard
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
                                        self.emit_copy32(self.val_loc(*vid), true, dst_addr, true);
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
                    let key = super::TrampolineKey {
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_lbl)))
                        .unwrap();
                }

                // 2. Call current state's on_exit chain bottom-up strictly below LCA
                if let Some(from) = from_state {
                    let lca = mdef.lca(*from, *to_state);
                    for anc in mdef.ancestors(*from).into_iter().rev() {
                        let below_lca = lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                        if below_lca && let Some(exit_fn) = mdef.states[anc as usize].on_exit {
                            let ename = super::resolve_fn_target(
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
                                    .emit_item(crate::lir::LirItem::Label(format!("{}", next_lbl)))
                                    .unwrap();
                            }
                        }
                        self.asm
                            .emit_item(crate::lir::LirItem::Label(format!("{}", exit_done)))
                            .unwrap();
                    }
                }

                let need_old_state_for_enter = from_state.is_none()
                    && mdef.states.iter().any(|s| {
                        s.parent.is_some()
                            && (s.on_enter.is_some()
                                || super::runtime::has_zero_state_buffers(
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
                                let va = self.val_loc(*vid);
                                let m0 = self.fmt_ram_mem(va);
                                let m2 = self.fmt_ram_mem(va.wrapping_add(2));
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
                        b::arg(&(*to_state))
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
                    emit_inst!(
                        self.asm,
                        Ld,
                        b::mem(b::r16(Reg16::HL)),
                        b::arg(&(*to_state))
                    )
                    .unwrap();
                    emit_inst!(self.asm, Inc, b::r16(Reg16::HL)).unwrap();
                    emit_inst!(self.asm, Ld, b::mem(b::r16(Reg16::HL)), b::imm(0)).unwrap();
                }

                // 5. If #[smc], patch direct JP target in RAM for each dispatched method
                if mdef.smc {
                    let methods = super::runtime::smc_methods(self.program, mdef);
                    if super::runtime::smc_uses_table_binder(mdef, methods.len(), false) {
                        emit_inst!(
                            self.asm,
                            Ld,
                            b::r16(Reg16::HL),
                            b::arg(&(super::runtime::smc_table_label(mdef, *to_state)))
                        )
                        .unwrap();
                        emit_inst!(
                            self.asm,
                            Call,
                            b::arg(&(super::runtime::smc_bind_label(mdef)))
                        )
                        .unwrap();
                        self.clear_hl_tracking();
                        self.val_in_reg.clear();
                    } else {
                        let st = &mdef.states[*to_state as usize];
                        for method in methods {
                            let target = super::resolve_state_method_target(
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
                    if super::runtime::emit_zero_state_buffers(
                        &mut self.asm,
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
                        if super::runtime::emit_zero_state_buffers(
                            &mut self.asm,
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
                            .emit_item(crate::lir::LirItem::Label(format!("{}", next_lbl)))
                            .unwrap();
                    }
                    // Fallback: outside all ancestors of `to_state`
                    if super::runtime::emit_zero_state_buffers(
                        &mut self.asm,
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", enter_done)))
                        .unwrap();
                } else {
                    if super::runtime::emit_zero_state_buffers(
                        &mut self.asm,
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", scan_lbl)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", found_lbl)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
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
                    .emit_item(crate::lir::LirItem::Label(format!("{}", scan_lbl)))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::C)).unwrap();
                emit_inst!(self.asm, Cp, b::arg(&(*capacity as u8))).unwrap();
                emit_inst!(self.asm, Jr, b::r8(Reg8::C), b::arg(&bit_lbl)).unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::imm(0xFF)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&done_lbl)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!("{}", bit_lbl)))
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
                    .emit_item(crate::lir::LirItem::Label(format!("{}", shift_loop)))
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
                    .emit_item(crate::lir::LirItem::Label(format!("{}", shift_done)))
                    .unwrap();
                emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::mem(b::r16(Reg16::HL))).unwrap();
                emit_inst!(self.asm, And, b::r8(Reg8::B)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&found_lbl)).unwrap();
                emit_inst!(self.asm, Inc, b::r8(Reg8::C)).unwrap();
                emit_inst!(self.asm, Jr, b::arg(&scan_lbl)).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(format!("{}", found_lbl)))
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
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_r)))
                        .unwrap();
                }
                if *capacity > 0 && *capacity <= 8 {
                    emit_inst!(self.asm, Ld, b::r8(Reg8::B), b::imm(1)).unwrap();
                    emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("z".to_string()), b::arg(&sd)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", sl)))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&sl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", sd)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", sl)))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&sl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", sd)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_live)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_rng)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", sl)))
                        .unwrap();
                    emit_inst!(self.asm, Sla, b::r8(Reg8::B)).unwrap();
                    emit_inst!(self.asm, Dec, b::r8(Reg8::A)).unwrap();
                    emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&sl)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(format!("{}", sd)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_live)))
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
                if *needs_di {
                    emit_inst!(self.asm, Di).unwrap();
                }
                emit_bank_switch(self.program, group, banks, self.asm);
            }
            IrInst::BankExit {
                group,
                restore_banks,
                restore_ei,
            } => {
                emit_bank_switch(self.program, group, restore_banks, self.asm);
                if *restore_ei {
                    emit_inst!(self.asm, Ei).unwrap();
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_lbl)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_lbl)))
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
                            let va_imm = self.fmt_ram_imm(self.val_loc(*val));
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
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_lbl)))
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
                        .emit_item(crate::lir::LirItem::Label(format!("{}", ok_lbl)))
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
                            .filter(|&&d| super::index_disp_fits(d, 2))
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
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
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
                    .emit_item(crate::lir::LirItem::Label(format!("{}", done_lbl)))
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
            IrInst::InlineAsm {
                template,
                inputs,
                outputs,
                ..
            } => {
                // 1. Load register inputs (deferred: HL before A, A last so A can be scratch).
                let mut deferred_a: Option<ValueId> = None;
                let mut deferred_hl: Option<ValueId> = None;
                let mut deferred_hlde: Option<(ValueId, bool)> = None;
                for (reg, val, ty) in inputs {
                    let r = reg.to_ascii_lowercase();
                    let sz = self.program.type_size(ty);
                    match (sz, r.as_str()) {
                        (1, "a") => deferred_a = Some(*val),
                        (1, "b" | "c" | "d" | "e" | "h" | "l") => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&((c & 0xFF) as u8)))
                                    .unwrap();
                            } else if let Some(&vr) = self.val_in_reg.get(val) {
                                emit_inst!(self.asm, Ld, b::arg(&r), b::arg(&vr.reg8_name()))
                                    .unwrap();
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
                        (2, "hl") => deferred_hl = Some(*val),
                        (2, "de") => self.emit_load_de_from(*val),
                        (2, "bc") => {
                            if let Some(&c) = self.const_vals.get(val) {
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&(c as u16)))
                                    .unwrap();
                            } else if let Some(&(addr_c, is_u)) = self.const_addrs.get(val) {
                                let imm = self.fmt_addr_imm(addr_c, is_u);
                                emit_inst!(self.asm, Ld, b::r16(Reg16::BC), b::arg(&imm)).unwrap();
                            } else if self.val_in_reg.get(val) == Some(&RegLoc::BC) {
                                // already in BC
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
                self.asm
                    .emit_region(crate::lir::LirRegion::AsmBegin)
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

                // 3. Store register outputs (`a` first, then 16/32-bit pairs, then 8-bit non-A).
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
                self.val_in_reg.clear();
            }
            IrInst::Phi { .. } => {
                return Err("unexpected Phi in Z80 codegen (run destruct_ssa first)".to_string());
            }
        }
        Ok(())
    }

    pub(super) fn expand_inline_asm_template(&mut self, template: &str) -> String {
        let uid = self.label_counter;
        self.label_counter += 1;
        let fn_sym = z80_sym(&self.func.name);
        expand_asm_template_for_program(self.program, &fn_sym, uid, template)
    }
}

pub(crate) fn expand_asm_template_for_program(
    program: &IrProgram,
    scope_sym: &str,
    uid: u32,
    template: &str,
) -> String {
    // Pass 1: expand `@aun_sym(name)` placeholders to Z80 symbol names.
    let mut pass1 = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(pos) = rest.find("@aun_sym(") {
        pass1.push_str(&rest[..pos]);
        let after = &rest[pos + "@aun_sym(".len()..];
        if let Some(end) = after.find(')') {
            let name = after[..end].trim();
            let resolved = resolve_z80_asm_symbol(program, name);
            pass1.push_str(&resolved);
            rest = &after[end + 1..];
        } else {
            pass1.push_str("@aun_sym(");
            rest = after;
        }
    }
    pass1.push_str(rest);

    // Pass 2: mangle local labels (`1$`, `.Lfoo`) per expansion site, skipping comments & strings.
    let mut out = String::with_capacity(pass1.len() + 32);
    let prefix = format!("__aun_asm_{scope_sym}_{uid}_");
    for (line_idx, line) in pass1.split('\n').enumerate() {
        if line_idx > 0 {
            out.push('\n');
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        let mut in_str = false;
        while i < bytes.len() {
            let b = bytes[i];
            if in_str {
                out.push(b as char);
                if b == b'"' {
                    in_str = false;
                }
                i += 1;
                continue;
            }
            if b == b'"' {
                in_str = true;
                out.push('"');
                i += 1;
                continue;
            }
            if b == b';' {
                out.push_str(&line[i..]);
                break;
            }
            let prev_is_ident = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'.');
            // Numeric local label: `1$` (not preceded by ident char or `0x` / `#`)
            if !prev_is_ident && b.is_ascii_digit() {
                let mut j = i;
                while j < bytes.len() && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'$' {
                    let next_is_ident = j + 1 < bytes.len()
                        && (bytes[j + 1].is_ascii_alphanumeric() || bytes[j + 1] == b'_');
                    if !next_is_ident {
                        out.push_str(&prefix);
                        out.push('L');
                        out.push_str(&line[i..j]);
                        i = j + 1;
                        continue;
                    }
                }
            }
            // Dot-local label: `.L<ident>`
            if !prev_is_ident
                && b == b'.'
                && i + 2 < bytes.len()
                && bytes[i + 1] == b'L'
                && (bytes[i + 2].is_ascii_alphanumeric() || bytes[i + 2] == b'_')
            {
                let mut j = i + 2;
                while j < bytes.len()
                    && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_')
                {
                    j += 1;
                }
                out.push_str(&prefix);
                out.push_str(&line[i + 1..j]);
                i = j;
                continue;
            }
            let ch = line[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn resolve_z80_asm_symbol(program: &IrProgram, name: &str) -> String {
    if let Some(g) = program.globals.iter().find(|g| g.name == name) {
        return g
            .export_name
            .clone()
            .unwrap_or_else(|| z80_sym(&g.name));
    }
    if let Some(f) = program.functions.iter().find(|f| f.name == name) {
        return f
            .export_name
            .clone()
            .unwrap_or_else(|| z80_sym(&f.name));
    }
    if let Some(e) = program.externs.iter().find(|e| e.name == name) {
        return e.name.clone();
    }
    z80_sym(name)
}

fn slice_val_only_uses_ptr(func: &IrFunction, v: ValueId) -> bool {
    let mut has_ptr_use = false;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if inst.uses_val(v) {
                if matches!(inst, IrInst::SlicePtr { slice, .. } if *slice == v) {
                    has_ptr_use = true;
                } else {
                    return false;
                }
            }
        }
        if matches!(
            bb.term,
            Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == v
        ) {
            return false;
        }
    }
    has_ptr_use
}

#[allow(clippy::too_many_arguments)]
fn can_defer_aligned256(
    program: &IrProgram,
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    eff_index: ValueId,
    const_vals: &HashMap<ValueId, i64>,
    val_in_reg: &HashMap<ValueId, RegLoc>,
    val_from_local: &HashMap<ValueId, SlotId>,
    ix_val_loads: &HashMap<ValueId, (i8, u16)>,
    ix_local_slot: Option<SlotId>,
    reg_alloc: &FnRegAlloc,
    fn_clobbers: &[RegMask],
    escaped_locals: &[bool],
) -> bool {
    for (bi, b) in func.blocks.iter().enumerate() {
        if bi != bb_idx
            && (b.insts.iter().any(|u| u.uses_val(dst))
                || matches!(
                    b.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == dst
                ))
        {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    if matches!(
        bb.term,
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == dst
    ) {
        return false;
    }
    let mut last_use: Option<usize> = None;
    for (j, u) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if !u.uses_val(dst) {
            continue;
        }
        let ok = match u {
            IrInst::LoadPtr { addr, ty, .. } => *addr == dst && program.type_size(ty) == 1,
            IrInst::StorePtr { addr, val, ty, .. } => {
                *addr == dst && *val != dst && program.type_size(ty) == 1
            }
            _ => false,
        };
        if !ok {
            return false;
        }
        last_use = Some(j);
    }
    let Some(lu) = last_use else {
        return true;
    };
    if const_vals.contains_key(&eff_index) {
        return true;
    }
    if let Some(&reg) = val_in_reg.get(&eff_index) {
        for inst in &bb.insts[inst_idx + 1..lu] {
            match inst {
                IrInst::StoreLocal { slot, .. }
                    if reg_alloc
                        .slot_reg(*slot)
                        .is_some_and(|r| r.mask().intersects(reg.mask())) =>
                {
                    return false;
                }
                IrInst::Call { func: cid, .. }
                    if fn_clobbers
                        .get(*cid as usize)
                        .copied()
                        .unwrap_or(RegMask::BC)
                        .intersects(reg.mask()) =>
                {
                    return false;
                }
                IrInst::CallIndirect { .. } => return false,
                IrInst::ExternCall { extern_fn, .. }
                    if extern_clobber_mask(&program.externs[*extern_fn as usize])
                        .intersects(reg.mask()) =>
                {
                    return false;
                }
                other
                    if inst_internal_clobber_mask(program, other, const_vals)
                        .intersects(reg.mask()) =>
                {
                    return false;
                }
                _ => {}
            }
        }
        return true;
    }
    if let Some(&slot) = val_from_local.get(&eff_index) {
        let is_escaped = escaped_locals.get(slot as usize).copied().unwrap_or(true);
        for inst in &bb.insts[inst_idx + 1..lu] {
            match inst {
                IrInst::StoreLocal { slot: s, .. } if *s == slot => return false,
                IrInst::StorePtr { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm { .. }
                    if is_escaped =>
                {
                    return false;
                }
                _ => {}
            }
        }
        return true;
    }
    if ix_val_loads.contains_key(&eff_index) {
        for inst in &bb.insts[inst_idx + 1..lu] {
            match inst {
                IrInst::StoreLocal { slot, .. } if ix_local_slot == Some(*slot) => return false,
                IrInst::StorePtr { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::BankEnter { .. }
                | IrInst::BankExit { .. }
                | IrInst::CriticalEnter
                | IrInst::CriticalExit
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm { .. } => return false,
                _ => {}
            }
        }
        return true;
    }
    false
}
