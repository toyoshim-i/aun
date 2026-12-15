//! Loop-body register coalescing and `r0`/`r1` intra-block pool eligibility (#631).
//!
//! 1. [`compute_direct_slot_coalesce`]: when a block-local 32-bit SSA value `v` is computed
//!    and later written by `StoreLocal { slot, val: v }` to a promoted cross-block register
//!    `fn_slot_regs[slot]` whose previous value is already dead, retarget `v`'s definition
//!    directly into `fn_slot_regs[slot]` and alias subsequent uses of `v` to that register.
//!    This eliminates back-edge `[r9]` spills and copy-back `mov`s in multi-recurrence loops.
//! 2. [`bb_supports_r0_r1_intra`]: identifies straight-line basic blocks whose emitted
//!    instructions only ever touch `r0`/`r1` as scratch fallbacks through `read_val_reg` /
//!    `read_val_reg_raw` / `alloc_dst_reg`, allowing `r1` and `r0` to serve as extra
//!    intra-block temporary registers under high register pressure (giving all 12 GP regs
//!    `r0..r8, r10..r12` with zero `[r9]` spills).

use super::le16::CoalescedLe16;
use super::reg::{ARM_R0_IDX, ARM_R1_IDX, ARM_REG_POOL, SharedPtrPlan};
use super::sat::SatClampEmit;
use super::{Codegen, PhiCopyMap, ValueId};
use crate::layout::type_size;
use aun_ir::{BasicBlock, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator};
use std::collections::{HashMap, HashSet};

impl<'a> Codegen<'a> {
    /// Initializes direct-to-slot coalescing and `r0`/`r1` intra-block pool availability for `blk` (#631).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn init_bb_loop_reg_opts(
        &mut self,
        func: &IrFunction,
        blk: &BasicBlock,
        emit_end: usize,
        fid: u32,
        bb_cb_entry_mask: u16,
        all_frame_in_r9: bool,
        phi_copies: &PhiCopyMap,
        le16_skip: &HashSet<usize>,
        sat_skip: &HashSet<usize>,
        shared_ptr_plan: &SharedPtrPlan,
        deferred_off_addrs: &HashMap<ValueId, (ValueId, u32)>,
        deferred_rsb_shifts: &HashMap<ValueId, (ValueId, &'static str, u32)>,
        deferred_rhs_shifts: &HashMap<ValueId, (ValueId, &'static str, u32)>,
        deferred_index_addrs: &HashMap<ValueId, (ValueId, ValueId, u32)>,
        sat_emit: &HashMap<usize, SatClampEmit>,
        le16_emit: &HashMap<usize, CoalescedLe16>,
    ) {
        let mut skipped_insts: HashSet<usize> = le16_skip.iter().copied().collect();
        skipped_insts.extend(sat_skip.iter().copied());
        skipped_insts.extend(shared_ptr_plan.skip_insts.iter().copied());
        let mut deferred_vals: HashSet<ValueId> = deferred_off_addrs.keys().copied().collect();
        deferred_vals.extend(deferred_rsb_shifts.keys().copied());
        deferred_vals.extend(deferred_rhs_shifts.keys().copied());
        deferred_vals.extend(deferred_index_addrs.keys().copied());

        self.reg.direct_slot_regs = compute_direct_slot_coalesce(
            self.program,
            func,
            blk,
            emit_end,
            fid,
            bb_cb_entry_mask,
            &self.fn_slot_regs,
            &self.fn_val_regs,
            &self.reg.local_rem,
            &self.layout.val_sizes,
            phi_copies,
            &skipped_insts,
            &deferred_vals,
            sat_emit,
            &self.reg.val_use_pos,
        );
        self.reg.r0_r1_intra_avail = bb_supports_r0_r1_intra(
            self.program,
            blk,
            emit_end,
            all_frame_in_r9,
            &self.fn_consts,
            &self.fn_slot_regs,
            &skipped_insts,
            &deferred_vals,
            sat_emit,
            le16_emit,
            shared_ptr_plan,
            deferred_index_addrs,
        );
    }

    pub(super) fn flush_r0_r1_before_term(&mut self, fid: u32) {
        if self.reg.r0_r1_intra_avail {
            self.reg.flush_pending_frees();
            self.evict_reg_if_live(fid, ARM_R1_IDX, None);
            self.evict_reg_if_live(fid, ARM_R0_IDX, None);
            self.reg.r0_r1_intra_avail = false;
        }
    }
}

/// Computes block-local 32-bit SSA values that can write directly into their destination
/// `fn_slot_regs` register at their defining instruction (#631).
#[allow(clippy::too_many_arguments)]
pub(super) fn compute_direct_slot_coalesce(
    program: &IrProgram,
    func: &IrFunction,
    blk: &BasicBlock,
    emit_end: usize,
    fid: u32,
    bb_cb_entry_mask: u16,
    fn_slot_regs: &HashMap<SlotId, &'static str>,
    fn_val_regs: &HashMap<ValueId, &'static str>,
    local_rem: &HashMap<ValueId, usize>,
    val_sizes: &HashMap<(u32, ValueId), u16>,
    phi_copies: &PhiCopyMap,
    skipped_insts: &HashSet<usize>,
    deferred_vals: &HashSet<ValueId>,
    sat_emit: &HashMap<usize, SatClampEmit>,
    val_use_pos: &HashMap<ValueId, Vec<usize>>,
) -> HashMap<ValueId, &'static str> {
    let mut out: HashMap<ValueId, &'static str> = HashMap::new();
    if fn_slot_regs.is_empty() || emit_end < 2 {
        return out;
    }

    let reg_pool_idx = |r: &str| -> Option<usize> { ARM_REG_POOL.iter().position(|&p| p == r) };

    // Map each SSA value defined in `blk` to its instruction index.
    let mut def_idx: HashMap<ValueId, usize> = HashMap::new();
    let mut load_local_slot: HashMap<ValueId, (usize, SlotId)> = HashMap::new();
    for (ii, inst) in blk.insts[..emit_end].iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_idx.insert(d, ii);
        }
        if let IrInst::LoadLocal { dst, slot, .. } = inst {
            load_local_slot.insert(*dst, (ii, *slot));
        }
    }

    // Track claimed `[def_i, last_use_i]` ranges per physical register so two coalesced
    // values never overlap on the same register.
    let mut claimed: HashMap<&'static str, Vec<(usize, usize)>> = HashMap::new();

    for (store_i, inst) in blk.insts[..emit_end].iter().enumerate() {
        let IrInst::StoreLocal {
            slot: s,
            val: v,
            ty,
        } = inst
        else {
            continue;
        };
        let (s, v) = (*s, *v);
        let Some(&r_slot) = fn_slot_regs.get(&s) else {
            continue;
        };
        // Require `r_slot` to already be reserved as a cross-block reg at BB entry so it
        // cannot be borrowed by an intra-block temporary prior to `store_i`.
        let Some(pidx) = reg_pool_idx(r_slot) else {
            continue;
        };
        if (bb_cb_entry_mask & (1u16 << pidx)) == 0 {
            continue;
        }
        if type_size(program, ty) != 4
            || val_sizes.get(&(fid, v)).copied() != Some(4)
            || type_size(program, &func.locals[s as usize].ty) != 4
        {
            continue;
        }
        if !local_rem.contains_key(&v)
            || fn_val_regs.contains_key(&v)
            || deferred_vals.contains(&v)
            || out.contains_key(&v)
        {
            continue;
        }
        let Some(&def_i) = def_idx.get(&v) else {
            continue;
        };
        if def_i >= store_i || skipped_insts.contains(&def_i) {
            continue;
        }
        // Only retarget single-instruction 3-operand ARM emitters that read all sources
        // before writing their destination register.
        let def_ok = sat_emit.contains_key(&def_i)
            || matches!(
                &blk.insts[def_i],
                IrInst::BinOp {
                    op: IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                        | IrBinOp::Shl
                        | IrBinOp::Shr
                        | IrBinOp::Mul,
                    ty: bty,
                    ..
                } if type_size(program, bty) == 4 && !matches!(bty, IrType::Fixed { .. })
            );
        if !def_ok {
            continue;
        }

        // Compute last use position of `v` in this block (including deferred consumers and
        // terminator/phi uses recorded in `val_use_pos`).
        let last_use_i = val_use_pos
            .get(&v)
            .and_then(|pos| pos.iter().copied().max())
            .unwrap_or(store_i)
            .max(store_i);

        // Check overlap with previously claimed ranges on `r_slot`.
        if claimed
            .get(r_slot)
            .is_some_and(|ranges| ranges.iter().any(|&(a, b)| def_i <= b && a <= last_use_i))
        {
            continue;
        }

        // Helper: returns true if `u` may hold an earlier value resident in `r_slot`.
        let uses_old_r_slot = |u: ValueId| -> bool {
            if u == v {
                return false;
            }
            if fn_val_regs.get(&u) == Some(&r_slot) {
                return true;
            }
            if let Some(&(load_i, ls)) = load_local_slot.get(&u)
                && load_i < store_i
                && fn_slot_regs.get(&ls) == Some(&r_slot)
            {
                return true;
            }
            false
        };

        let is_barrier = |ins: &IrInst| -> bool {
            matches!(
                ins,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::Assert { .. }
                    | IrInst::Check { .. }
                    | IrInst::Panic { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::MemFill { .. }
            )
        };

        let mut safe = true;
        for (k, mid) in blk.insts.iter().enumerate().skip(def_i + 1) {
            if k < store_i {
                if is_barrier(mid) {
                    safe = false;
                    break;
                }
                match mid {
                    IrInst::LoadLocal { slot: s2, .. } if fn_slot_regs.get(s2) == Some(&r_slot) => {
                        safe = false;
                        break;
                    }
                    IrInst::StoreLocal { slot: s2, .. }
                        if fn_slot_regs.get(s2) == Some(&r_slot) =>
                    {
                        safe = false;
                        break;
                    }
                    _ => {}
                }
                if mid
                    .dst()
                    .is_some_and(|d| fn_val_regs.get(&d) == Some(&r_slot))
                {
                    safe = false;
                    break;
                }
            } else if k > store_i && k <= last_use_i {
                if r_slot == "r12" && is_barrier(mid) {
                    safe = false;
                    break;
                }
                if let IrInst::StoreLocal { slot: s2, .. } = mid
                    && fn_slot_regs.get(s2) == Some(&r_slot)
                {
                    safe = false;
                    break;
                }
                if mid
                    .dst()
                    .is_some_and(|d| fn_val_regs.get(&d) == Some(&r_slot))
                {
                    safe = false;
                    break;
                }
            }
            // Reject any read of an old value living in `r_slot` after `def_i` (including
            // after `store_i`, e.g., an old `LoadLocal` or `fn_val_regs` alias still read later).
            if k != store_i {
                mid.for_each_use(|u| {
                    if uses_old_r_slot(u) {
                        safe = false;
                    }
                });
                if !safe {
                    break;
                }
            }
            if k > store_i
                && let IrInst::LoadLocal { slot: s2, .. } = mid
                && *s2 != s
                && fn_slot_regs.get(s2) == Some(&r_slot)
            {
                safe = false;
                break;
            }
        }
        if !safe {
            continue;
        }

        // Check terminator and outgoing Phi copies for reads of an old value in `r_slot`.
        match blk.term {
            Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) => {
                if uses_old_r_slot(cond) {
                    continue;
                }
            }
            Terminator::Goto(target) => {
                if let Some(copies) = phi_copies.get(&(blk.id, target))
                    && copies.iter().any(|&(_, src_v, _)| uses_old_r_slot(src_v))
                {
                    continue;
                }
            }
            _ => {}
        }

        out.insert(v, r_slot);
        claimed.entry(r_slot).or_default().push((def_i, last_use_i));
    }

    out
}

/// Returns `true` when every instruction emitted in `blk.insts[..emit_end]` only touches
/// `r0`/`r1` through `read_val_reg` / `read_val_reg_raw` / `alloc_dst_reg`, allowing `r1` and
/// `r0` to be used as intra-block temporary pool registers (#631).
#[allow(clippy::too_many_arguments)]
pub(super) fn bb_supports_r0_r1_intra(
    program: &IrProgram,
    blk: &BasicBlock,
    emit_end: usize,
    all_frame_in_r9: bool,
    fn_consts: &HashMap<ValueId, (u32, u16)>,
    fn_slot_regs: &HashMap<SlotId, &'static str>,
    skipped_insts: &HashSet<usize>,
    deferred_vals: &HashSet<ValueId>,
    sat_emit: &HashMap<usize, SatClampEmit>,
    le16_emit: &HashMap<usize, super::le16::CoalescedLe16>,
    shared_ptr_plan: &SharedPtrPlan,
    deferred_index_addrs: &HashMap<ValueId, (ValueId, ValueId, u32)>,
) -> bool {
    if !all_frame_in_r9 || emit_end < 6 {
        return false;
    }
    if !matches!(blk.term, Terminator::Goto(_) | Terminator::Branch { .. }) {
        return false;
    }
    for (ii, inst) in blk.insts[..emit_end].iter().enumerate() {
        if skipped_insts.contains(&ii) || sat_emit.contains_key(&ii) {
            continue;
        }
        if inst.dst().is_some_and(|d| deferred_vals.contains(&d)) {
            continue;
        }
        if le16_emit.contains_key(&ii) || shared_ptr_plan.mem_ops.contains_key(&ii) {
            return false;
        }
        let ok = match inst {
            IrInst::Phi { .. } => true,
            IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                fn_consts.contains_key(dst)
            }
            IrInst::LoadLocal { slot, ty, .. } | IrInst::StoreLocal { slot, ty, .. } => {
                fn_slot_regs.contains_key(slot) && matches!(type_size(program, ty), 1 | 2 | 4)
            }
            IrInst::Cast { from_ty, to_ty, .. } => {
                !matches!(from_ty, IrType::Fixed { .. })
                    && !matches!(to_ty, IrType::Fixed { .. })
                    && type_size(program, from_ty) == 4
                    && type_size(program, to_ty) == 4
            }
            IrInst::BinOp { op, ty, rhs, .. } => {
                type_size(program, ty) == 4
                    && !matches!(ty, IrType::Fixed { .. })
                    && (matches!(
                        op,
                        IrBinOp::Add
                            | IrBinOp::Sub
                            | IrBinOp::BitAnd
                            | IrBinOp::BitOr
                            | IrBinOp::BitXor
                            | IrBinOp::Mul
                    ) || (matches!(op, IrBinOp::Shl | IrBinOp::Shr)
                        && fn_consts.contains_key(rhs)))
            }
            IrInst::FieldAddr { byte_offset, .. } => *byte_offset <= 4095,
            IrInst::LoadPtr { addr, ty, .. } | IrInst::StorePtr { addr, ty, .. } => {
                matches!(type_size(program, ty), 1 | 2 | 4)
                    && !deferred_index_addrs.contains_key(addr)
            }
            _ => false,
        };
        if !ok {
            return false;
        }
    }
    true
}
