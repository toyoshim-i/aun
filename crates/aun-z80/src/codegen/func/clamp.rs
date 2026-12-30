//! Legacy instruction emission for clamp and absolute difference.
use super::super::{EmitCtx, fmt_uchiguri_mem};
use super::prepass::ret_live_annot;
use crate::analysis::FnAnalysis;
use crate::analysis::clamp::{Clamp16Plan, Clamp16Sink};
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};
use crate::regalloc::RegMask;
use aun_ir::*;
use std::collections::{HashMap, HashSet};
impl<'a> EmitCtx<'a> {
    /// Emits the compact `H == 0` fast-path + 8-bit `cp` saturating clamp (#609).
    pub(super) fn emit_clamp16_to_u8(
        &mut self,
        plan: &Clamp16Plan,
        fname: &str,
        next_bb_id: Option<BlockId>,
        fn_clobber_mask: RegMask,
        save_iy: bool,
        in_inner_ix_region: bool,
    ) {
        self.emit_load_hl_from(plan.val);
        self.last_a_val = None;
        self.entry_a_val = None;

        let lo = plan.lo;
        let hi = plan.hi;

        let emit_ld_a_imm = |ctx: &mut Self, v: u8| {
            if v == 0 {
                emit_inst!(ctx.asm, Xor, b::r8(Reg8::A)).unwrap();
            } else {
                emit_inst!(ctx.asm, Ld, b::r8(Reg8::A), b::arg(&v)).unwrap();
            }
        };

        if lo == hi {
            emit_ld_a_imm(self, lo);
        } else if plan.signed {
            // Signed i16 -> u8 in lo..=hi (0 <= lo < hi <= 255).
            let lbl_out = self.fresh_label("clamp16_out");
            let lbl_lo = self.fresh_label("clamp16_lo");
            let lbl_done = self.fresh_label("clamp16_done");

            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lbl_out)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            if lo > 0 {
                emit_inst!(self.asm, Cp, b::arg(&lo)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("c".to_string()), b::arg(&lbl_lo)).unwrap();
            }
            if hi < 255 {
                let hi_plus_1 = hi + 1;
                emit_inst!(self.asm, Cp, b::arg(&hi_plus_1)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("c".to_string()), b::arg(&lbl_done)).unwrap();
                emit_ld_a_imm(self, hi);
            }
            emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();

            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_out))
                .unwrap();
            emit_inst!(self.asm, Rlca).unwrap();
            debug_assert!(hi > 0);
            emit_ld_a_imm(self, hi);
            emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done)).unwrap();

            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_lo))
                .unwrap();
            emit_ld_a_imm(self, lo);

            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_done))
                .unwrap();
        } else {
            // Unsigned u16 -> u8 in lo..=hi (0 <= lo < hi <= 255): H != 0 always clamps to `hi`.
            let lbl_hi = self.fresh_label("clamp16_hi");
            let lbl_done = self.fresh_label("clamp16_done");

            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::H)).unwrap();
            emit_inst!(self.asm, Or, b::r8(Reg8::A)).unwrap();
            emit_inst!(self.asm, Jr, b::symbol("nz".to_string()), b::arg(&lbl_hi)).unwrap();
            emit_inst!(self.asm, Ld, b::r8(Reg8::A), b::r8(Reg8::L)).unwrap();
            if lo > 0 {
                emit_inst!(self.asm, Cp, b::arg(&lo)).unwrap();
                if hi < 255 {
                    let lbl_chk_hi = self.fresh_label("clamp16_chk");
                    emit_inst!(
                        self.asm,
                        Jr,
                        b::symbol("nc".to_string()),
                        b::arg(&lbl_chk_hi)
                    )
                    .unwrap();
                    emit_ld_a_imm(self, lo);
                    emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lbl_chk_hi))
                        .unwrap();
                } else {
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done))
                        .unwrap();
                    emit_ld_a_imm(self, lo);
                    emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();
                }
            }
            if hi < 255 {
                let hi_plus_1 = hi + 1;
                emit_inst!(self.asm, Cp, b::arg(&hi_plus_1)).unwrap();
                emit_inst!(self.asm, Jr, b::symbol("c".to_string()), b::arg(&lbl_done)).unwrap();
            } else if lo == 0 {
                emit_inst!(self.asm, Jr, b::arg(&lbl_done)).unwrap();
            }
            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_hi))
                .unwrap();
            emit_ld_a_imm(self, hi);
            self.asm
                .emit_item(crate::lir::LirItem::Label(lbl_done))
                .unwrap();
        }

        match plan.sink {
            Clamp16Sink::Return => {
                if save_iy {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                }
                if in_inner_ix_region {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                if self.body_save_ix {
                    emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                }
                self.asm
                    .emit_annotated(
                        b::build(b::Opcode::Ret, vec![]),
                        None,
                        ret_live_annot(1, fn_clobber_mask),
                    )
                    .unwrap();
            }
            Clamp16Sink::StoreLocal { slot, join_bb } => {
                if let Some(reg) = self.fa.reg_alloc.slot_reg(slot) {
                    let r = reg.reg8_name();
                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                    self.val_in_reg
                        .retain(|_, &mut vr| !vr.mask().intersects(reg.mask()));
                } else {
                    let mem = fmt_uchiguri_mem(
                        self.layout.ram_base,
                        self.layout.slot_addrs[&(self.func.id, slot)],
                    );
                    emit_inst!(self.asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
                }
                if next_bb_id != Some(join_bb) {
                    emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, join_bb)))
                        .unwrap();
                }
            }
        }
    }
}

/// Fused `u8` absolute-difference diamond (`a >= b ? a -% b : b -% a` or `a < b` mirror) (#801),
/// lowered directly to `sub <rhs>; jr nc, done; neg` (or `sub <rhs>; ret nc; neg; ret`).
#[derive(Debug, Clone)]
pub(super) struct AbsDiffU8Plan {
    pub(super) skip_head_insts: HashSet<usize>,
    pub(super) skip_blocks: HashSet<BlockId>,
    pub(super) lhs: ValueId,
    pub(super) rhs: ValueId,
    pub(super) sink: Clamp16Sink,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn detect_abs_diff_u8(
    func: &IrFunction,
    fa: &FnAnalysis,
    bb_preds: &HashMap<BlockId, Vec<BlockId>>,
    forbidden_bbs: &HashSet<BlockId>,
) -> HashMap<BlockId, AbsDiffU8Plan> {
    let mut plans: HashMap<BlockId, AbsDiffU8Plan> = HashMap::new();
    let mut claimed: HashSet<BlockId> = HashSet::new();
    let bb_by_id: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut val_use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *val_use_counts.entry(v).or_insert(0) += 1);
        }
        match &bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *val_use_counts.entry(*v).or_insert(0) += 1;
            }
            _ => {}
        }
    }
    let inner_reg = fa.ix_inner_region.as_ref().filter(|r| !r.use_iy);
    let block_ok = |id: BlockId, head_in_inner: bool, claimed: &HashSet<BlockId>| -> bool {
        if forbidden_bbs.contains(&id) || claimed.contains(&id) {
            return false;
        }
        if let Some(reg) = inner_reg
            && (reg.inner_bbs.contains(&id) != head_in_inner
                || reg.pure_exit_bbs.contains(&id)
                || reg.mixed_exit_bbs.contains(&id)
                || reg.pre_branch_skip_bb == Some(id)
                || func.blocks[reg.pre_bb_idx].id == id)
        {
            return false;
        }
        true
    };
    let entry_id = func.blocks.first().map(|b| b.id);
    let single_pred_from = |id: BlockId, expected_pred: BlockId| -> bool {
        Some(id) != entry_id
            && bb_preds
                .get(&id)
                .is_some_and(|ps| ps.len() == 1 && ps[0] == expected_pred)
    };

    // Map values loaded from non-escaping local slots in the same head block so arms that reload
    // the same slot still match.
    let parse_sub_arm = |arm_bb: &BasicBlock,
                         exp_a: ValueId,
                         exp_a_slot: Option<SlotId>,
                         exp_b: ValueId,
                         exp_b_slot: Option<SlotId>|
     -> Option<Clamp16Sink> {
        let mut arm_loads: HashMap<ValueId, SlotId> = HashMap::new();
        let mut sub_dst: Option<ValueId> = None;
        let mut store_slot: Option<SlotId> = None;
        for inst in &arm_bb.insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. }
                    if Some(*slot) == exp_a_slot || Some(*slot) == exp_b_slot =>
                {
                    arm_loads.insert(*dst, *slot);
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Sub,
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } if sub_dst.is_none() => {
                    let a_ok = *lhs == exp_a
                        || (exp_a_slot.is_some() && arm_loads.get(lhs).copied() == exp_a_slot);
                    let b_ok = *rhs == exp_b
                        || (exp_b_slot.is_some() && arm_loads.get(rhs).copied() == exp_b_slot);
                    if !a_ok || !b_ok {
                        return None;
                    }
                    sub_dst = Some(*dst);
                }
                IrInst::StoreLocal {
                    slot,
                    val,
                    ty: IrType::Int(IntType::U8),
                } if sub_dst == Some(*val) && store_slot.is_none() => {
                    store_slot = Some(*slot);
                }
                _ => return None,
            }
        }
        let d = sub_dst?;
        if val_use_counts.get(&d).copied().unwrap_or(0) != 1 {
            return None;
        }
        match arm_bb.term {
            Terminator::Return(Some(rv)) if rv == d && store_slot.is_none() => {
                Some(Clamp16Sink::Return)
            }
            Terminator::Goto(join_bb) => {
                store_slot.map(|slot| Clamp16Sink::StoreLocal { slot, join_bb })
            }
            _ => None,
        }
    };

    for bb in &func.blocks {
        let head_in_inner = inner_reg.is_some_and(|r| r.inner_bbs.contains(&bb.id));
        if !block_ok(bb.id, head_in_inner, &claimed) {
            continue;
        }
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        else {
            continue;
        };
        if then_bb == else_bb || val_use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            continue;
        }
        let Some((cmp_ii, op, lhs, rhs)) = bb.insts.iter().enumerate().find_map(|(ii, inst)| {
            if let IrInst::BinOp {
                dst,
                op,
                ty: IrType::Int(IntType::U8),
                lhs,
                rhs,
                ..
            } = inst
                && *dst == cond
                && matches!(op, IrBinOp::Ge | IrBinOp::Gt | IrBinOp::Lt | IrBinOp::Le)
            {
                Some((ii, *op, *lhs, *rhs))
            } else {
                None
            }
        }) else {
            continue;
        };
        // Ensure no instruction after `cmp_ii` in `head_bb` has side effects.
        if bb.insts[cmp_ii + 1..]
            .iter()
            .any(|i| !matches!(i, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }))
        {
            continue;
        }
        let (ge_bb_id, lt_bb_id) = match op {
            IrBinOp::Ge | IrBinOp::Gt => (then_bb, else_bb),
            IrBinOp::Lt | IrBinOp::Le => (else_bb, then_bb),
            _ => unreachable!(),
        };
        if !block_ok(ge_bb_id, head_in_inner, &claimed)
            || !block_ok(lt_bb_id, head_in_inner, &claimed)
            || !single_pred_from(ge_bb_id, bb.id)
            || !single_pred_from(lt_bb_id, bb.id)
        {
            continue;
        }
        let (Some(&ge_bi), Some(&lt_bi)) = (bb_by_id.get(&ge_bb_id), bb_by_id.get(&lt_bb_id))
        else {
            continue;
        };
        let slot_of = |v: ValueId| -> Option<SlotId> {
            bb.insts.iter().find_map(|i| match i {
                IrInst::LoadLocal { dst, slot, .. } if *dst == v => Some(*slot),
                _ => None,
            })
        };
        let a_slot = slot_of(lhs);
        let b_slot = slot_of(rhs);
        let Some(sink_ge) = parse_sub_arm(&func.blocks[ge_bi], lhs, a_slot, rhs, b_slot) else {
            continue;
        };
        let Some(sink_lt) = parse_sub_arm(&func.blocks[lt_bi], rhs, b_slot, lhs, a_slot) else {
            continue;
        };
        if !crate::analysis::clamp::sinks_match(&sink_ge, &sink_lt) {
            continue;
        }
        if let Clamp16Sink::StoreLocal { slot, .. } = sink_ge
            && (fa.is_ix_slot(slot)
                || fa.is_ix_alias_slot(slot)
                || fa.iy_param_slot == Some(slot)
                || fa.is_iy_alias_slot(slot)
                || fa.iy_local_slot.is_some_and(|(s, _)| s == slot)
                || fa.is_iy_stepped_slot(slot)
                || fa.remat_global_slots.contains_key(&slot))
        {
            continue;
        }
        let skip_blocks = HashSet::from([ge_bb_id, lt_bb_id]);
        claimed.insert(bb.id);
        claimed.extend(skip_blocks.iter().copied());
        plans.insert(
            bb.id,
            AbsDiffU8Plan {
                skip_head_insts: HashSet::from([cmp_ii]),
                skip_blocks,
                lhs,
                rhs,
                sink: sink_ge,
            },
        );
    }
    plans
}

impl<'a> EmitCtx<'a> {
    pub(super) fn emit_abs_diff_u8(
        &mut self,
        plan: &AbsDiffU8Plan,
        fname: &str,
        next_bb_id: Option<BlockId>,
        fn_clobber_mask: RegMask,
        save_iy: bool,
        in_inner_ix_region: bool,
    ) {
        let direct_sub_arg = |ctx: &Self, v: ValueId| -> Option<b::Arg> {
            if let Some(&c) = ctx.const_vals.get(&v) {
                return Some(b::imm((c as u8) as u16));
            }
            if let Some(&reg) = ctx.val_in_reg.get(&v) {
                return Some(b::arg(&reg.reg8_name()));
            }
            if let Some(&(disp, _)) = ctx.ix_val_loads.get(&v) {
                return Some(b::index_arg(crate::lir::IndexReg::IX, b::arg(&disp), false));
            }
            None
        };
        let (a_val, b_arg) = if let Some(ba) = direct_sub_arg(self, plan.rhs) {
            (plan.lhs, Some(ba))
        } else if let Some(aa) = direct_sub_arg(self, plan.lhs) {
            (plan.rhs, Some(aa))
        } else {
            (plan.lhs, None)
        };
        if let Some(ba) = b_arg {
            self.emit_load_a_from(a_val);
            emit_inst!(self.asm, Sub, ba).unwrap();
        } else {
            self.emit_load_a_from(plan.rhs);
            emit_inst!(self.asm, Ld, b::r8(Reg8::D), b::r8(Reg8::A)).unwrap();
            self.val_in_reg
                .retain(|_, &mut vr| !vr.mask().intersects(RegMask::D));
            self.emit_load_a_from(plan.lhs);
            emit_inst!(self.asm, Sub, b::r8(Reg8::D)).unwrap();
        }
        self.last_a_val = None;

        match plan.sink {
            Clamp16Sink::Return => {
                let plain_ret = !save_iy
                    && !in_inner_ix_region
                    && !self.body_save_ix
                    && self.func.interrupt_source.is_none();
                if plain_ret {
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![b::symbol("nc".to_string())]),
                            None,
                            ret_live_annot(1, fn_clobber_mask),
                        )
                        .unwrap();
                    emit_inst!(self.asm, Neg).unwrap();
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![]),
                            None,
                            ret_live_annot(1, fn_clobber_mask),
                        )
                        .unwrap();
                } else {
                    let lbl_done = self.fresh_label("absdiff");
                    emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done))
                        .unwrap();
                    emit_inst!(self.asm, Neg).unwrap();
                    self.asm
                        .emit_item(crate::lir::LirItem::Label(lbl_done))
                        .unwrap();
                    if save_iy {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IY)).unwrap();
                    }
                    if in_inner_ix_region {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    if self.body_save_ix {
                        emit_inst!(self.asm, Pop, b::r16(Reg16::IX)).unwrap();
                    }
                    self.asm
                        .emit_annotated(
                            b::build(b::Opcode::Ret, vec![]),
                            None,
                            ret_live_annot(1, fn_clobber_mask),
                        )
                        .unwrap();
                }
            }
            Clamp16Sink::StoreLocal { slot, join_bb } => {
                let lbl_done = self.fresh_label("absdiff");
                emit_inst!(self.asm, Jr, b::symbol("nc".to_string()), b::arg(&lbl_done)).unwrap();
                emit_inst!(self.asm, Neg).unwrap();
                self.asm
                    .emit_item(crate::lir::LirItem::Label(lbl_done))
                    .unwrap();
                if let Some(reg) = self.fa.reg_alloc.slot_reg(slot) {
                    let r = reg.reg8_name();
                    emit_inst!(self.asm, Ld, b::arg(&r), b::r8(Reg8::A)).unwrap();
                    self.val_in_reg
                        .retain(|_, &mut vr| !vr.mask().intersects(reg.mask()));
                } else {
                    let mem = fmt_uchiguri_mem(
                        self.layout.ram_base,
                        self.layout.slot_addrs[&(self.func.id, slot)],
                    );
                    emit_inst!(self.asm, Ld, b::arg(&mem), b::r8(Reg8::A)).unwrap();
                }
                if next_bb_id != Some(join_bb) {
                    emit_inst!(self.asm, Jp, b::symbol(format!("{}_bb{}", fname, join_bb)))
                        .unwrap();
                }
            }
        }
    }
}
