//! Z80 single-bit runtime `bool` RMW lowering (#962).
//!
//! Recognizes single-bit read-modify-write sequences storing a runtime `bool` into a
//! non-volatile 1-byte target (`*addr = (*addr & !(1 << k)) | ((cond as u8) << k)`):
//! - Fixed/static RAM address (`k in 0..=7`):
//!   `ld hl, addr; res k, (hl); or a; jr z, L; set k, (hl); L:` (10 B, zero extra temps,
//!   leaves `HL = addr` for subsequent bit ops on the same global).
//! - Indexed `(ix + d)` / `(iy + d)` (`k >= 2`, where branchless shifts exceed 11 B):
//!   `res k, (ix+d); or a; jr z, L; set k, (ix+d); L:` (11 B, zero scratch registers).

use super::super::EmitCtx;
use crate::lir::builder as b;
use crate::lir::{Cond, IndexReg, LirInst, LirItem, Op8, Reg8, Reg16};
use aun_ir::*;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy)]
enum BitRmwTarget {
    Fixed(u16, bool),
    Ix(i8),
    Iy(i8),
}

pub(super) struct BoolBitRmwPlan {
    store_idx: usize,
    addr_val: ValueId,
    bool_v: ValueId,
    bit: u8,
    target: BitRmwTarget,
}

pub(super) struct BlockBitRmwPlans {
    pub(super) skip_insts: HashSet<usize>,
    pub(super) emit_at_store: HashMap<usize, BoolBitRmwPlan>,
}

fn is_mem_or_effect_barrier(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::StorePtr { .. }
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::InlineAsm(_)
            | IrInst::MemCopy { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemFill { .. }
            | IrInst::StateTransition { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::PortOut { .. }
            | IrInst::PortBitOut { .. }
            | IrInst::DelayCycles { .. }
    )
}

impl<'a> EmitCtx<'a> {
    pub(super) fn detect_block_bool_bit_rmws(
        &self,
        bb_idx: usize,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
        externally_skipped: &HashSet<usize>,
    ) -> BlockBitRmwPlans {
        let mut skip_insts: HashSet<usize> = HashSet::new();
        let mut emit_at_store: HashMap<usize, BoolBitRmwPlan> = HashMap::new();
        let mut def_idx: HashMap<ValueId, usize> = HashMap::with_capacity(insts.len());
        let mut local_consts: HashMap<ValueId, i64> = HashMap::new();
        let mut local_const_addrs: HashMap<ValueId, (u16, bool)> = HashMap::new();
        let mut local_ix_addrs: HashMap<ValueId, i8> = HashMap::new();
        let mut local_iy_addrs: HashMap<ValueId, i8> = HashMap::new();
        let mut local_ix_param_slots: HashSet<ValueId> = HashSet::new();
        let mut local_iy_param_slots: HashSet<ValueId> = HashSet::new();
        let ix_param_slot = self
            .fa
            .ix_param_slot
            .filter(|_| self.fa.ix_inner_region.is_none());
        let iy_param_slot = self
            .fa
            .iy_param_slot
            .filter(|_| !self.fa.uses_iy_inner_region());

        for (ii, inst) in insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_idx.insert(d, ii);
            }
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    local_consts.insert(*dst, *val);
                }
                IrInst::AddrLocal { dst, slot } => {
                    if ix_param_slot == Some(*slot) {
                        local_ix_param_slots.insert(*dst);
                    }
                    if iy_param_slot == Some(*slot) {
                        local_iy_param_slots.insert(*dst);
                    }
                }
                IrInst::LoadPtr { dst, addr, .. } => {
                    if local_ix_param_slots.contains(addr) {
                        local_ix_addrs.insert(*dst, 0);
                    }
                    if local_iy_param_slots.contains(addr) {
                        local_iy_addrs.insert(*dst, 0);
                    }
                }
                IrInst::AddrGlobal { dst, global } => {
                    let g = &self.program.globals[*global as usize];
                    if !g.in_rom
                        && !g.is_extern
                        && let Some(&ga) = self.layout.global_addrs.get(global)
                    {
                        let is_u = g.fixed_addr.is_none() && g.space.is_none();
                        local_const_addrs.insert(*dst, (ga, is_u));
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    if ix_param_slot == Some(*slot) {
                        local_ix_addrs.insert(*dst, 0);
                    }
                    if iy_param_slot == Some(*slot) {
                        local_iy_addrs.insert(*dst, 0);
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(ga, is_u)) = local_const_addrs
                        .get(base)
                        .or_else(|| self.const_addrs.get(base))
                    {
                        local_const_addrs.insert(*dst, (ga.wrapping_add(*byte_offset), is_u));
                    }
                    if let Some(&d) = local_ix_addrs.get(base).or_else(|| self.ix_addrs.get(base))
                        && let Some(nd) = i16::from(d)
                            .checked_add(*byte_offset as i16)
                            .and_then(|v| i8::try_from(v).ok())
                    {
                        local_ix_addrs.insert(*dst, nd);
                    }
                    if let Some(&d) = local_iy_addrs.get(base).or_else(|| self.iy_addrs.get(base))
                        && let Some(nd) = i16::from(d)
                            .checked_add(*byte_offset as i16)
                            .and_then(|v| i8::try_from(v).ok())
                    {
                        local_iy_addrs.insert(*dst, nd);
                    }
                }
                _ => {}
            }
        }

        let const_of = |v: &ValueId| -> Option<i64> {
            local_consts
                .get(v)
                .copied()
                .or_else(|| self.const_vals.get(v).copied())
        };
        let same_target = |a1: ValueId, a2: ValueId| -> Option<BitRmwTarget> {
            if self.aligned256_addrs.contains_key(&a1) || self.aligned256_addrs.contains_key(&a2) {
                return None;
            }
            let ix1 = self
                .ix_param_addr_vals
                .get(&a1)
                .or_else(|| local_ix_addrs.get(&a1))
                .or_else(|| self.ix_addrs.get(&a1));
            let ix2 = self
                .ix_param_addr_vals
                .get(&a2)
                .or_else(|| local_ix_addrs.get(&a2))
                .or_else(|| self.ix_addrs.get(&a2));
            if let (Some(&d1), Some(&d2)) = (ix1, ix2)
                && d1 == d2
            {
                return Some(BitRmwTarget::Ix(d1));
            }
            let iy1 = self
                .iy_param_addr_vals
                .get(&a1)
                .or_else(|| local_iy_addrs.get(&a1))
                .or_else(|| self.iy_addrs.get(&a1));
            let iy2 = self
                .iy_param_addr_vals
                .get(&a2)
                .or_else(|| local_iy_addrs.get(&a2))
                .or_else(|| self.iy_addrs.get(&a2));
            if let (Some(&d1), Some(&d2)) = (iy1, iy2)
                && d1 == d2
            {
                return Some(BitRmwTarget::Iy(d1));
            }
            let c1 = local_const_addrs
                .get(&a1)
                .or_else(|| self.const_addrs.get(&a1));
            let c2 = local_const_addrs
                .get(&a2)
                .or_else(|| self.const_addrs.get(&a2));
            if let (Some(&(fa1, u1)), Some(&(fa2, u2))) = (c1, c2)
                && fa1 == fa2
                && u1 == u2
            {
                return Some(BitRmwTarget::Fixed(fa1, u1));
            }
            None
        };

        for (st_idx, inst) in insts.iter().enumerate() {
            if externally_skipped.contains(&st_idx)
                || self.fused_skip_insts.contains(&(bb_idx, st_idx))
            {
                continue;
            }
            let IrInst::StorePtr {
                addr: st_addr,
                val: mrg_v,
                ty,
                volatile: false,
            } = inst
            else {
                continue;
            };
            if self.program.type_size(ty) != 1 || total_uses.get(mrg_v).copied() != Some(1) {
                continue;
            }
            let Some(&or_idx) = def_idx.get(mrg_v) else {
                continue;
            };
            let IrInst::BinOp {
                op: IrBinOp::BitOr,
                ty: IrType::Int(IntType::U8),
                lhs: or_lhs,
                rhs: or_rhs,
                ..
            } = &insts[or_idx]
            else {
                continue;
            };

            let mut matched = None;
            for &(cand_clr, cand_pack) in &[(*or_lhs, *or_rhs), (*or_rhs, *or_lhs)] {
                if total_uses.get(&cand_clr).copied() != Some(1) {
                    continue;
                }
                let Some(&and_idx) = def_idx.get(&cand_clr) else {
                    continue;
                };
                let IrInst::BinOp {
                    op: IrBinOp::BitAnd,
                    ty: IrType::Int(IntType::U8),
                    lhs: a_lhs,
                    rhs: a_rhs,
                    ..
                } = &insts[and_idx]
                else {
                    continue;
                };
                let Some((cur_v, clear_mask)) = const_of(a_rhs)
                    .map(|c| (*a_lhs, (c & 0xFF) as u8))
                    .or_else(|| const_of(a_lhs).map(|c| (*a_rhs, (c & 0xFF) as u8)))
                else {
                    continue;
                };
                if (!clear_mask).count_ones() != 1 || total_uses.get(&cur_v).copied() != Some(1) {
                    continue;
                }
                let bit = (!clear_mask).trailing_zeros() as u8;
                let Some(&ld_idx) = def_idx.get(&cur_v) else {
                    continue;
                };
                let IrInst::LoadPtr {
                    addr: ld_addr,
                    ty: ld_ty,
                    volatile: false,
                    ..
                } = &insts[ld_idx]
                else {
                    continue;
                };
                if self.program.type_size(ld_ty) != 1 {
                    continue;
                }
                let Some(target) = same_target(*ld_addr, *st_addr) else {
                    continue;
                };
                // On `(ix+d)`/`(iy+d)`, `res`+`set` are 4 B each (11 B total), so only beat
                // branchless shifts for `bit >= 2`. On fixed addresses `ld hl, nn; res; or a;
                // jr z; set` is 10 B and beats branchless for all `bit in 0..=7`.
                if matches!(target, BitRmwTarget::Ix(_) | BitRmwTarget::Iy(_)) && bit < 2 {
                    continue;
                }

                // Match `cand_pack`: either `Cast(bool_v -> u8)` (for bit 0) or
                // `BinOp(Shl, Cast(bool_v -> u8), bit)` (for bit > 0).
                let (bool_v, shl_idx_opt, cast_idx_opt) = if bit == 0 {
                    let Some(&c_idx) = def_idx.get(&cand_pack) else {
                        continue;
                    };
                    let IrInst::Cast {
                        val: bv,
                        from_ty: IrType::Bool,
                        to_ty: IrType::Int(IntType::U8),
                        ..
                    } = &insts[c_idx]
                    else {
                        continue;
                    };
                    (
                        *bv,
                        None,
                        (total_uses.get(&cand_pack).copied() == Some(1)).then_some(c_idx),
                    )
                } else {
                    if total_uses.get(&cand_pack).copied() != Some(1) {
                        continue;
                    }
                    let Some(&s_idx) = def_idx.get(&cand_pack) else {
                        continue;
                    };
                    let IrInst::BinOp {
                        op: IrBinOp::Shl,
                        ty: IrType::Int(IntType::U8),
                        lhs: s_lhs,
                        rhs: s_rhs,
                        ..
                    } = &insts[s_idx]
                    else {
                        continue;
                    };
                    if const_of(s_rhs) != Some(i64::from(bit)) {
                        continue;
                    }
                    let Some(&c_idx) = def_idx.get(s_lhs) else {
                        continue;
                    };
                    let IrInst::Cast {
                        val: bv,
                        from_ty: IrType::Bool,
                        to_ty: IrType::Int(IntType::U8),
                        ..
                    } = &insts[c_idx]
                    else {
                        continue;
                    };
                    (
                        *bv,
                        Some(s_idx),
                        (total_uses.get(s_lhs).copied() == Some(1)).then_some(c_idx),
                    )
                };

                if const_of(&bool_v).is_some() {
                    continue;
                }
                // Ensure no aliasing store/call/barrier occurs between `ld_idx` and `st_idx`.
                if insts[ld_idx + 1..st_idx]
                    .iter()
                    .any(is_mem_or_effect_barrier)
                {
                    continue;
                }
                let mut to_skip = vec![ld_idx, and_idx, or_idx];
                if let Some(si) = shl_idx_opt {
                    to_skip.push(si);
                }
                if let Some(ci) = cast_idx_opt {
                    to_skip.push(ci);
                }
                if to_skip.iter().any(|&idx| {
                    externally_skipped.contains(&idx)
                        || skip_insts.contains(&idx)
                        || self.fused_skip_insts.contains(&(bb_idx, idx))
                }) {
                    continue;
                }
                matched = Some((bool_v, bit, target, to_skip));
                break;
            }

            if let Some((bool_v, bit, target, to_skip)) = matched {
                for idx in to_skip {
                    skip_insts.insert(idx);
                }
                emit_at_store.insert(
                    st_idx,
                    BoolBitRmwPlan {
                        store_idx: st_idx,
                        addr_val: *st_addr,
                        bool_v,
                        bit,
                        target,
                    },
                );
            }
        }

        BlockBitRmwPlans {
            skip_insts,
            emit_at_store,
        }
    }

    pub(super) fn emit_bool_bit_rmw(&mut self, plan: &BoolBitRmwPlan) {
        let _ = plan.store_idx;
        self.emit_load_a_from(plan.bool_v);
        let target_op = match plan.target {
            BitRmwTarget::Fixed(fixed_addr, is_u) => {
                self.clear_hl_tracking();
                let imm = self.fmt_addr_imm(fixed_addr, is_u);
                emit_inst!(self.asm, Ld, b::r16(Reg16::HL), b::arg(&imm)).unwrap();
                Op8::HlInd
            }
            BitRmwTarget::Ix(d) => {
                self.invalidate_hl_on_store_ptr(plan.addr_val, 1);
                Op8::Indexed(IndexReg::IX, d)
            }
            BitRmwTarget::Iy(d) => {
                self.invalidate_hl_on_store_ptr(plan.addr_val, 1);
                Op8::Indexed(IndexReg::IY, d)
            }
        };
        let skip_lbl = self.fresh_label("brmw");
        self.asm
            .emit_item(LirItem::Inst(LirInst::Res {
                bit: plan.bit,
                target: target_op,
            }))
            .unwrap();
        emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
        self.asm
            .emit_item(LirItem::Inst(LirInst::Jr {
                cond: Some(Cond::Z),
                target: skip_lbl.clone(),
            }))
            .unwrap();
        self.asm
            .emit_item(LirItem::Inst(LirInst::Set {
                bit: plan.bit,
                target: target_op,
            }))
            .unwrap();
        self.asm.emit_item(LirItem::Label(skip_lbl)).unwrap();
        self.entry_a_val = None;
        self.last_a_val = None;
    }
}
