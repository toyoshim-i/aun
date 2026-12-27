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
use super::reg::{
    ARM_CALLEE_SAVED_COUNT, ARM_R0_IDX, ARM_R1_IDX, ARM_R2_IDX, ARM_R3_IDX, ARM_R12_IDX,
    ARM_REG_POOL, BlockRegState, SharedPtrBase, SharedPtrPlan,
};
use super::sat::SatClampEmit;
use super::{Codegen, PhiCopyMap, ValueId};
use crate::layout::{GlobalLoc, type_size};
use aun_ir::{BasicBlock, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator};
use std::collections::{HashMap, HashSet};

pub(super) enum FusedSelect {
    Compare(IrBinOp, IrType, ValueId, ValueId),
    Abs(ValueId),
}
pub(super) type FusedSelectCmpMap = HashMap<usize, FusedSelect>;

impl BlockRegState {
    /// Returns `true` when `vid` is a block-local SSA value whose every use in the current
    /// basic block (including deferred, fused, cluster, terminator, and phi uses) occurs
    /// strictly before `cur_idx` (#647). Such values must never be spilled into `[r9]` slots
    /// that `frame_alloc` may already have reused for later live values.
    pub(super) fn is_local_dead_at(&self, vid: ValueId, cur_idx: usize) -> bool {
        self.local_rem.contains_key(&vid)
            && !self
                .val_use_pos
                .get(&vid)
                .is_some_and(|pos| pos.iter().any(|&p| p >= cur_idx))
    }

    /// Releases any pool register holding a block-local value that has already passed its
    /// last use (e.g. because its sole consumer was skipped by `shared_ptr_plan` or `sat_skip`)
    /// without spilling to RAM (#647).
    pub(super) fn free_dead_local_regs(&mut self, cur_idx: usize) {
        for idx in 0..ARM_REG_POOL.len() {
            if let Some(vid) = self.reg_owner[idx]
                && self.is_local_dead_at(vid, cur_idx)
            {
                self.free_reg(idx as u8);
            }
        }
    }
}

impl<'a> Codegen<'a> {
    /// Prepares a scratch register for `read_val_reg` / `read_val_reg_raw`, evicting any live
    /// intra-block value held in `r2`/`r3`/`r12` (always) or `r0`/`r1` (when `r0_r1_intra_avail`)
    /// and pinning it in `inst_read_mask` (#631, #646).
    pub(super) fn prepare_scratch_reg(
        &mut self,
        fid: u32,
        preferred: &'static str,
    ) -> &'static str {
        if let Some(pidx) = match preferred {
            "r2" => Some(ARM_R2_IDX),
            "r3" => Some(ARM_R3_IDX),
            "r12" => Some(ARM_R12_IDX),
            _ => None,
        } {
            debug_assert_eq!(self.reg.cluster_pin_mask & (1 << pidx), 0);
            self.evict_reg_if_live(fid, pidx, None);
            self.reg.inst_read_mask |= 1 << pidx;
            return ARM_REG_POOL[pidx];
        }
        if !self.reg.r0_r1_intra_avail {
            return preferred;
        }
        let pidx = match preferred {
            "r1" => ARM_R1_IDX,
            "r0" => ARM_R0_IDX,
            _ => return preferred,
        };
        let chosen = if (self.reg.inst_read_mask & (1 << pidx)) == 0 {
            pidx
        } else {
            let alt = if pidx == ARM_R0_IDX {
                ARM_R1_IDX
            } else {
                ARM_R0_IDX
            };
            if (self.reg.inst_read_mask & (1 << alt)) == 0 {
                alt
            } else {
                pidx
            }
        };
        self.evict_reg_if_live(fid, chosen, None);
        self.reg.inst_read_mask |= 1 << chosen;
        ARM_REG_POOL[chosen]
    }

    /// Initializes direct-to-slot coalescing and `r0`/`r1` intra-block pool availability for `blk` (#631).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn init_bb_loop_reg_opts(
        &mut self,
        func: &IrFunction,
        blk: &BasicBlock,
        emit_end: usize,
        fid: u32,
        bb_cb_entry_mask: u16,
        bb_deact_mask: u16,
        all_frame_in_r9: bool,
        total_uses: &HashMap<ValueId, usize>,
        phi_copies: &PhiCopyMap,
        le16_skip: &HashSet<usize>,
        sat_skip: &HashSet<usize>,
        shared_ptr_plan: &mut SharedPtrPlan,
        deferred_off_addrs: &HashMap<ValueId, (ValueId, u32)>,
        deferred_rsb_shifts: &HashMap<ValueId, (ValueId, &'static str, u32)>,
        deferred_rhs_shifts: &HashMap<ValueId, (ValueId, &'static str, u32)>,
        deferred_index_addrs: &HashMap<ValueId, (ValueId, ValueId, u32)>,
        sat_emit: &HashMap<usize, SatClampEmit>,
        le16_emit: &HashMap<usize, CoalescedLe16>,
    ) -> (HashSet<usize>, FusedSelectCmpMap) {
        // Record late operand read positions for fused/deferred/clustered consumers so
        // `is_local_dead_at` never prematurely drops a live value (#647).
        let mut record_use = |v: ValueId, pos: usize| {
            let uses = self.reg.val_use_pos.entry(v).or_default();
            uses.push(pos);
            uses.sort_unstable();
        };
        if emit_end < blk.insts.len() {
            let term_pos = blk.insts.len();
            blk.insts[emit_end].for_each_use(|v| record_use(v, term_pos));
        }
        for (&emit_i, le) in le16_emit {
            record_use(le.base, emit_i);
            if le.byte_offset.is_none() {
                record_use(le.index, emit_i);
            }
        }
        for (&emit_i, sc) in sat_emit {
            record_use(sc.src, emit_i);
        }
        let mut cluster_first_mem: HashMap<u32, usize> = HashMap::new();
        for (&mi, &(cid, _)) in shared_ptr_plan
            .mem_ops
            .iter()
            .chain(shared_ptr_plan.le16_ops.iter())
        {
            cluster_first_mem
                .entry(cid)
                .and_modify(|cur| *cur = (*cur).min(mi))
                .or_insert(mi);
        }
        let mut cluster_kept_bases: HashSet<ValueId> = HashSet::new();
        for (cid, cl) in shared_ptr_plan.clusters.iter().enumerate() {
            if let Some(&first_mem) = cluster_first_mem.get(&(cid as u32)) {
                record_use(cl.index, first_mem);
                match cl.base {
                    SharedPtrBase::StaticAddr { base_val, .. } => {
                        cluster_kept_bases.insert(base_val);
                        record_use(base_val, first_mem);
                    }
                    SharedPtrBase::Val(bv) => {
                        cluster_kept_bases.insert(bv);
                        record_use(bv, first_mem);
                    }
                }
            }
        }
        // Skip `AddrGlobal` instructions in Pattern A clusters whose sole uses across the
        // function were absorbed into `shared_ptr_plan.skip_insts` (#647).
        if !shared_ptr_plan.skip_insts.is_empty() {
            let mut skipped_use_counts: HashMap<ValueId, usize> = HashMap::new();
            for &si in &shared_ptr_plan.skip_insts {
                blk.insts[si].for_each_use(|u| {
                    *skipped_use_counts.entry(u).or_default() += 1;
                });
            }
            for (ii, inst) in blk.insts[..emit_end].iter().enumerate() {
                if let IrInst::AddrGlobal { dst, .. } = inst
                    && !cluster_kept_bases.contains(dst)
                    && let Some(&tot) = total_uses.get(dst)
                    && tot > 0
                    && skipped_use_counts.get(dst).copied() == Some(tot)
                {
                    shared_ptr_plan.skip_insts.insert(ii);
                }
            }
        }

        let (sel_cmp_skip, fused_sel_cmps) = self.compute_fused_select_cmps(
            fid,
            &blk.insts[..emit_end],
            total_uses,
            sat_skip,
            sat_emit,
        );
        let mut skipped_insts: HashSet<usize> = le16_skip.iter().copied().collect();
        skipped_insts.extend(sat_skip.iter().copied());
        skipped_insts.extend(sel_cmp_skip.iter().copied());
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
            bb_deact_mask,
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
            &self.fn_proven_i16,
            &skipped_insts,
            &deferred_vals,
            sat_emit,
            le16_emit,
            shared_ptr_plan,
            deferred_index_addrs,
        );
        (sel_cmp_skip, fused_sel_cmps)
    }

    pub(super) fn flush_r0_r1_before_term(&mut self, fid: u32) {
        if self.reg.r0_r1_intra_avail {
            self.reg.flush_pending_frees();
            self.evict_reg_if_live(fid, ARM_R1_IDX, None);
            self.evict_reg_if_live(fid, ARM_R0_IDX, None);
            self.reg.r0_r1_intra_avail = false;
        }
    }

    /// Detects single-use block-local comparisons feeding an `IrInst::Select` in the same BB
    /// so codegen skips materializing a 0/1 boolean and lowers directly to `cmp` + `it`/`ite`
    /// (#634). Updates `val_use_pos` so `lhs`/`rhs` stay pinned until the `Select` instruction.
    pub(super) fn compute_fused_select_cmps(
        &mut self,
        fid: u32,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
        sat_skip: &HashSet<usize>,
        sat_emit: &HashMap<usize, SatClampEmit>,
    ) -> (HashSet<usize>, FusedSelectCmpMap) {
        let mut skip = HashSet::new();
        let mut fused = HashMap::new();
        let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
        let mut load_slot_of: HashMap<ValueId, SlotId> = HashMap::new();
        for (ii, inst) in insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_pos.insert(d, ii);
            }
            if let IrInst::LoadLocal { dst, slot, .. } = inst {
                load_slot_of.insert(*dst, *slot);
            }
        }

        for (si, inst) in insts.iter().enumerate() {
            if sat_skip.contains(&si) || sat_emit.contains_key(&si) {
                continue;
            }
            let IrInst::Select { cond, .. } = inst else {
                continue;
            };
            let Some(&di) = def_pos.get(cond) else {
                continue;
            };
            if di >= si || sat_skip.contains(&di) || sat_emit.contains_key(&di) {
                continue;
            }
            if total_uses.get(cond).copied().unwrap_or(0) != 1 {
                continue;
            }
            let IrInst::BinOp {
                op, ty, lhs, rhs, ..
            } = &insts[di]
            else {
                continue;
            };
            if !matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) || !matches!(type_size(self.program, ty), 1 | 2 | 4)
            {
                continue;
            }
            let mut clobbered = false;
            for op_v in [*lhs, *rhs] {
                if self.fn_consts.contains_key(&op_v) {
                    continue;
                }
                if self.is_val_clobbered_between(fid, insts, op_v, di + 1, si) {
                    clobbered = true;
                    break;
                }
            }
            if clobbered {
                continue;
            }
            skip.insert(di);
            // Fuse the single-use wrapping negate into the IT block. The
            // original input already stays live through the false arm (#915).
            let selection = if let IrInst::Select {
                true_val,
                false_val,
                ty: sel_ty,
                ..
            } = inst
                && *op == IrBinOp::Lt
                && ty == sel_ty
                && matches!(ty, IrType::Int(aun_ir::IntType::I32))
                && self.fn_consts.get(rhs) == Some(&(0, 4))
                && false_val == lhs
                && total_uses.get(true_val) == Some(&1)
                && let Some(&neg) = def_pos.get(true_val)
                && neg < si
                && !sat_skip.contains(&neg)
                && !sat_emit.contains_key(&neg)
                && let IrInst::BinOp {
                    op: IrBinOp::Sub,
                    mode: aun_ir::ArithMode::Wrapping,
                    lhs: zero,
                    rhs: x,
                    ..
                } = &insts[neg]
                && x == lhs
                && self.fn_consts.get(zero) == Some(&(0, 4))
            {
                skip.insert(neg);
                FusedSelect::Abs(*lhs)
            } else {
                FusedSelect::Compare(*op, ty.clone(), *lhs, *rhs)
            };
            fused.insert(si, selection);
            for op_v in [*lhs, *rhs] {
                let uses = self.reg.val_use_pos.entry(op_v).or_default();
                uses.push(si);
                uses.sort_unstable();
            }
        }
        (skip, fused)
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
    bb_deact_mask: u16,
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
    let mut derived_base: HashMap<ValueId, ValueId> = HashMap::new();
    for (ii, inst) in blk.insts[..emit_end].iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_idx.insert(d, ii);
        }
        match inst {
            IrInst::LoadLocal { dst, slot, .. } => {
                load_local_slot.insert(*dst, (ii, *slot));
            }
            IrInst::FieldAddr { dst, base, .. } => {
                derived_base.insert(*dst, *base);
            }
            _ => {}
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
                IrInst::Select { ty: sty, .. }
                    if type_size(program, sty) == 4 && !matches!(sty, IrType::Fixed { .. })
            )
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

        // Helper: returns true if `u` (or its `FieldAddr` root) may hold an earlier value
        // resident in `r_slot`.
        let uses_old_r_slot = |mut u: ValueId| -> bool {
            for _ in 0..8 {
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
                if let Some(&b) = derived_base.get(&u) {
                    u = b;
                } else {
                    break;
                }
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

        // Coalesce unrolled recurrence chains (`v0 = LoadLocal(s) -> v1 = v0 + d -> v2 = v1 + d
        // -> StoreLocal(s, v2)`) backwards into `r_slot` whenever `r_slot` stays reserved across
        // the block (not deactivated by `#772` dead-gap release), so intermediate unrolled
        // updates execute in-place without pinning scratch registers or spilling temporaries.
        if (bb_deact_mask & (1u16 << pidx)) != 0 {
            continue;
        }
        let mut cur_def_i = def_i;
        for _ in 0..16 {
            let (cand_lhs, cand_rhs) = match &blk.insts[cur_def_i] {
                IrInst::BinOp {
                    op:
                        IrBinOp::Add | IrBinOp::Sub | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor,
                    lhs,
                    rhs,
                    ..
                } => (*lhs, *rhs),
                IrInst::Select {
                    true_val,
                    false_val,
                    ..
                } => (*true_val, *false_val),
                _ => break,
            };
            let mut prev_match: Option<(ValueId, usize)> = None;
            for cand_v in [cand_lhs, cand_rhs] {
                if !local_rem.contains_key(&cand_v)
                    || fn_val_regs.contains_key(&cand_v)
                    || deferred_vals.contains(&cand_v)
                    || out.contains_key(&cand_v)
                    || val_sizes.get(&(fid, cand_v)).copied() != Some(4)
                {
                    continue;
                }
                let Some(&p_def_i) = def_idx.get(&cand_v) else {
                    continue;
                };
                if p_def_i >= cur_def_i || skipped_insts.contains(&p_def_i) {
                    continue;
                }
                let p_def_ok = matches!(
                    &blk.insts[p_def_i],
                    IrInst::Select { ty: sty, .. }
                        if type_size(program, sty) == 4 && !matches!(sty, IrType::Fixed { .. })
                ) || matches!(
                    &blk.insts[p_def_i],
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
                if !p_def_ok {
                    continue;
                }
                let p_last_use = val_use_pos
                    .get(&cand_v)
                    .and_then(|pos| pos.iter().copied().max())
                    .unwrap_or(cur_def_i);
                if p_last_use > cur_def_i {
                    continue;
                }
                if claimed
                    .get(r_slot)
                    .is_some_and(|ranges| ranges.iter().any(|&(a, b)| p_def_i < b && a < cur_def_i))
                {
                    continue;
                }
                // Ensure no old value in `r_slot` (including deferred shifts/addrs recorded in
                // `val_use_pos`) is still read after `p_def_i`.
                let old_used_after_p = val_use_pos.iter().any(|(&u, positions)| {
                    uses_old_r_slot(u) && positions.iter().any(|&pos| pos > p_def_i)
                });
                if old_used_after_p {
                    continue;
                }
                let mut p_safe = true;
                for mid in blk.insts.iter().take(cur_def_i).skip(p_def_i + 1) {
                    if is_barrier(mid) {
                        p_safe = false;
                        break;
                    }
                    match mid {
                        IrInst::LoadLocal { slot: s2, .. }
                        | IrInst::StoreLocal { slot: s2, .. }
                            if fn_slot_regs.get(s2) == Some(&r_slot) =>
                        {
                            p_safe = false;
                            break;
                        }
                        _ => {}
                    }
                    if mid
                        .dst()
                        .is_some_and(|d| fn_val_regs.get(&d) == Some(&r_slot))
                    {
                        p_safe = false;
                        break;
                    }
                    mid.for_each_use(|u| {
                        if uses_old_r_slot(u) {
                            p_safe = false;
                        }
                    });
                    if !p_safe {
                        break;
                    }
                }
                // Also ensure `blk.insts[cur_def_i]` itself doesn't read an old value of `r_slot`.
                if p_safe {
                    blk.insts[cur_def_i].for_each_use(|u| {
                        if u != cand_v && uses_old_r_slot(u) {
                            p_safe = false;
                        }
                    });
                }
                if p_safe {
                    prev_match = Some((cand_v, p_def_i));
                    break;
                }
            }
            let Some((prev_v, prev_def_i)) = prev_match else {
                break;
            };
            out.insert(prev_v, r_slot);
            claimed
                .entry(r_slot)
                .or_default()
                .push((prev_def_i, cur_def_i));
            cur_def_i = prev_def_i;
        }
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
    fn_proven_i16: &HashSet<ValueId>,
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
            IrInst::LoadLocal { ty, .. } | IrInst::StoreLocal { ty, .. } => {
                matches!(type_size(program, ty), 1 | 2 | 4)
            }
            IrInst::Cast { from_ty, to_ty, .. } => {
                let raw_fixed_noop = matches!(
                    (from_ty, to_ty),
                    (
                        IrType::Int(aun_ir::IntType::I32),
                        IrType::Fixed {
                            base: aun_ir::IntType::I32,
                            ..
                        }
                    ) | (
                        IrType::Fixed {
                            base: aun_ir::IntType::I32,
                            ..
                        },
                        IrType::Int(aun_ir::IntType::I32)
                    )
                );
                raw_fixed_noop
                    || (!matches!(from_ty, IrType::Fixed { .. })
                        && !matches!(to_ty, IrType::Fixed { .. })
                        && matches!(type_size(program, from_ty), 1 | 2 | 4)
                        && matches!(type_size(program, to_ty), 1 | 2 | 4))
            }
            IrInst::BinOp {
                op, ty, lhs, rhs, ..
            } => {
                let fixed_smulwb = *op == IrBinOp::Mul
                    && matches!(
                        ty,
                        IrType::Fixed {
                            base: aun_ir::IntType::I32,
                            frac_bits: 16,
                        }
                    )
                    && (fn_proven_i16.contains(rhs) || fn_proven_i16.contains(lhs));
                let fixed_const_smmul = *op == IrBinOp::Mul
                    && matches!(
                        ty,
                        IrType::Fixed {
                            base: aun_ir::IntType::I32,
                            frac_bits: 1..=31,
                        }
                    )
                    && if let IrType::Fixed { frac_bits, .. } = *ty {
                        let sh = 32u32 - u32::from(frac_bits);
                        [lhs, rhs].into_iter().any(|v| {
                            fn_consts.get(v).is_some_and(|&(c, _)| {
                                i32::try_from(i64::from(c as i32) << sh).is_ok()
                            })
                        })
                    } else {
                        false
                    };
                fixed_smulwb
                    || fixed_const_smmul
                    || (type_size(program, ty) == 4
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
                            && fn_consts.contains_key(rhs))))
            }
            IrInst::Select { ty, .. } => {
                !matches!(ty, IrType::Fixed { .. }) && matches!(type_size(program, ty), 1 | 2 | 4)
            }
            IrInst::FieldAddr { byte_offset, .. } => *byte_offset <= 4095,
            IrInst::LoadPtr { ty, .. } => matches!(type_size(program, ty), 1 | 2 | 4),
            IrInst::StorePtr { addr, ty, .. } => {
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

/// Builds the cross-block register pool (`r4..r8, r10..r11`, plus `r12` and optionally `r3`
/// in pure scalar leaf functions, #289, #667, #768) and returns `(avail, callee_saved, caller_saved)`.
pub(super) fn build_cb_reg_pool(
    program: &IrProgram,
    func: &IrFunction,
    pool_len: usize,
    asm_clob_mask: u8,
    is_isr: bool,
    all_frame_in_r9: bool,
) -> (Vec<usize>, u8, u8) {
    let mut avail: Vec<usize> = (0..pool_len)
        .filter(|&i| (asm_clob_mask & (1 << i)) == 0)
        .collect();
    let callee_saved = avail.len() as u8;
    let caller_saved = if !is_isr && all_frame_in_r9 {
        avail.push(ARM_R12_IDX);
        if fn_allows_r3_cb(program, func) {
            avail.push(ARM_R3_IDX);
            2
        } else {
            1
        }
    } else {
        0
    };
    (avail, callee_saved, caller_saved)
}

/// Returns `true` when `r3` (`ARM_R3_IDX`) can safely join `r12` as a second caller-saved
/// cross-block register in `cb_alloc` (leaf functions with no aggregate copies, inline asm,
/// or 4-operand `Select` instructions needing more than 3 scratch registers, #768).
pub(super) fn fn_allows_r3_cb(program: &IrProgram, func: &IrFunction) -> bool {
    let mut small_consts: HashSet<ValueId> = HashSet::new();
    let mut cmp_defs: HashMap<ValueId, (ValueId, ValueId, u16)> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } if (0..=255).contains(val) => {
                    small_consts.insert(*dst);
                }
                IrInst::BinOp {
                    dst,
                    op:
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ty,
                    lhs,
                    rhs,
                    ..
                } => {
                    cmp_defs.insert(*dst, (*lhs, *rhs, type_size(program, ty)));
                }
                _ => {}
            }
        }
    }
    func.blocks.iter().all(|b| {
        b.insts.iter().all(|inst| match inst {
            IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateTransition { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::InlineAsm { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemFill { .. } => false,
            IrInst::Select {
                ty,
                cond,
                true_val,
                false_val,
                ..
            } => {
                let sz = type_size(program, ty);
                if sz > 4 {
                    return false;
                }
                let mut regs: Vec<ValueId> = Vec::with_capacity(4);
                let mut add = |v: ValueId, dedup: bool| {
                    if !small_consts.contains(&v) && (!dedup || !regs.contains(&v)) {
                        regs.push(v);
                    }
                };
                let dedup = if let Some(&(lhs, rhs, c_sz)) = cmp_defs.get(cond) {
                    add(lhs, true);
                    add(rhs, true);
                    sz == 4 && c_sz == 4
                } else {
                    add(*cond, true);
                    false
                };
                add(*true_val, dedup);
                add(*false_val, dedup);
                regs.len() <= 3
            }
            IrInst::LoadPtr { ty, .. } | IrInst::StorePtr { ty, .. } => type_size(program, ty) <= 4,
            IrInst::BinOp {
                op: IrBinOp::Div,
                ty: IrType::Fixed { base, frac_bits },
                ..
            } if *frac_bits > 0 && base.byte_size() == 4 => false,
            _ => true,
        })
    })
}

impl<'a> Codegen<'a> {
    /// Allocates cross-block registers while excluding nearby entry-block `AddrGlobal(Ram)`
    /// followers (`0 <= off <= 4095` from a cluster anchor, used solely as scalar `LoadPtr`/
    /// `StorePtr` addresses) so they fold onto `[rAnchor, #off]` via `compute_fn_deferred_off_addrs`
    /// instead of stealing a callee-saved register from loop variables (#667).
    pub(super) fn alloc_cb_regs_with_nearby_ram_folding(
        &self,
        func: &IrFunction,
        fn_val_sizes: &HashMap<ValueId, u16>,
        callee_saved_regs: u8,
        caller_saved_regs: u8,
    ) -> aun_ir::regalloc::CrossBlockRegAlloc {
        let mut entry_ram_globals: Vec<(u32, ValueId, usize)> = Vec::new();
        let mut min_bb0_use: HashMap<ValueId, usize> = HashMap::new();
        if let Some(entry_blk) = func.blocks.first() {
            for (ii, inst) in entry_blk.insts.iter().enumerate() {
                if let IrInst::AddrGlobal { dst, global } = inst
                    && fn_val_sizes.contains_key(dst)
                    && let Some(&crate::layout::GlobalLoc::Ram(addr)) =
                        self.layout.global_locs.get(&(*global as usize))
                {
                    entry_ram_globals.push((addr, *dst, ii));
                }
                inst.for_each_use(|u| {
                    min_bb0_use.entry(u).or_insert(ii);
                });
            }
        }
        entry_ram_globals.sort_unstable();

        // Also collect scalar-only `FieldAddr(base, 0..=4095)` instructions so derived struct
        // field pointers fold onto `[rBase, #off]` via `compute_fn_deferred_off_addrs` instead
        // of stealing callee-saved registers or spilling to `[r9]` (#750).
        let mut field_cands: Vec<(ValueId, ValueId)> = Vec::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                if let IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } = inst
                    && *byte_offset <= 4095
                    && fn_val_sizes.contains_key(dst)
                {
                    field_cands.push((*base, *dst));
                }
            }
        }

        // Determine which entry-block RAM globals and FieldAddrs are used strictly as scalar
        // LoadPtr/StorePtr address operands across the whole function.
        let mut scalar_addr_only: HashSet<ValueId> = entry_ram_globals
            .iter()
            .map(|&(_, v, _)| v)
            .chain(field_cands.iter().map(|&(_, d)| d))
            .collect();
        if !scalar_addr_only.is_empty() {
            for blk in &func.blocks {
                for inst in &blk.insts {
                    match inst {
                        IrInst::LoadPtr { addr, ty, .. } => {
                            if scalar_addr_only.contains(addr)
                                && !matches!(type_size(self.program, ty), 1 | 2 | 4)
                            {
                                scalar_addr_only.remove(addr);
                            }
                        }
                        IrInst::StorePtr { addr, val, ty, .. } => {
                            if scalar_addr_only.contains(val) {
                                scalar_addr_only.remove(val);
                            }
                            if scalar_addr_only.contains(addr)
                                && !matches!(type_size(self.program, ty), 1 | 2 | 4)
                            {
                                scalar_addr_only.remove(addr);
                            }
                        }
                        _ => {
                            inst.for_each_use(|v| {
                                scalar_addr_only.remove(&v);
                            });
                        }
                    }
                }
                if let aun_ir::Terminator::Return(Some(v))
                | aun_ir::Terminator::Branch { cond: v, .. } = blk.term
                {
                    scalar_addr_only.remove(&v);
                }
            }
        }

        // Partition sorted entry-block RAM globals into 4 KiB proximity clusters.
        // A follower can only fold onto an anchor defined strictly before its first use in `bb0` (#670).
        let mut clusters: Vec<(ValueId, Vec<ValueId>)> = Vec::new();
        let mut cur_anchor: Option<(u32, ValueId, usize)> = None;
        for (addr, vid, def_idx) in entry_ram_globals {
            if let Some((a_addr, _, a_def_idx)) = cur_anchor
                && addr.saturating_sub(a_addr) <= 4095
                && scalar_addr_only.contains(&vid)
                && min_bb0_use.get(&vid).is_none_or(|&u| u > a_def_idx)
            {
                clusters.last_mut().unwrap().1.push(vid);
            } else {
                cur_anchor = Some((addr, vid, def_idx));
                clusters.push((vid, Vec::new()));
            }
        }
        // Group scalar-only `FieldAddr(base, 0..=4095)` followers by `base` (#750).
        let mut field_by_base: HashMap<ValueId, Vec<ValueId>> = HashMap::new();
        for (base, dst) in field_cands {
            if scalar_addr_only.contains(&dst) {
                field_by_base.entry(base).or_default().push(dst);
            }
        }
        let mut sorted_fields: Vec<(ValueId, Vec<ValueId>)> = field_by_base.into_iter().collect();
        sorted_fields.sort_unstable_by_key(|&(base, _)| base);
        for (base, followers) in sorted_fields {
            clusters.push((base, followers));
        }

        let mut pruned_sizes = fn_val_sizes.clone();
        let mut has_excluded = false;
        for (_, followers) in &clusters {
            for &fv in followers {
                pruned_sizes.remove(&fv);
                has_excluded = true;
            }
        }
        let alloc = aun_ir::regalloc::allocate_cross_block_regs_with_caller_saved(
            self.program,
            func,
            &pruned_sizes,
            4,
            callee_saved_regs,
            caller_saved_regs,
        );
        if !has_excluded {
            return alloc;
        }

        // Verify every cluster whose followers were excluded got a unique-owner color for its
        // anchor (matching `compute_fn_deferred_off_addrs`'s unique-owner requirement). A
        // `LoadLocal(s)` sharing its color with read-only slot `s` (e.g. `&mut self`) is a
        // single logical owner, not two (#750). If any anchor missed, restore its followers and
        // re-allocate once.
        let mut written_slots: HashSet<SlotId> = HashSet::new();
        let mut load_of_slot: HashMap<ValueId, SlotId> = HashMap::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                match inst {
                    IrInst::StoreLocal { slot, .. } => {
                        written_slots.insert(*slot);
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        load_of_slot.insert(*dst, *slot);
                    }
                    _ => {}
                }
            }
        }
        let mut color_owners: HashMap<u8, usize> = HashMap::new();
        for &c in alloc.slot_regs.values() {
            *color_owners.entry(c).or_default() += 1;
        }
        for (&vid, &c) in &alloc.val_regs {
            if let Some(&slot) = load_of_slot.get(&vid)
                && !written_slots.contains(&slot)
                && alloc.slot_regs.get(&slot) == Some(&c)
            {
                continue;
            }
            *color_owners.entry(c).or_default() += 1;
        }
        let mut restored_any = false;
        for (anchor_v, followers) in &clusters {
            if followers.is_empty() {
                continue;
            }
            let anchor_unique = alloc
                .val_regs
                .get(anchor_v)
                .is_some_and(|c| *c < callee_saved_regs && color_owners.get(c).copied() == Some(1));
            if !anchor_unique {
                for &fv in followers {
                    if let Some(&sz) = fn_val_sizes.get(&fv) {
                        pruned_sizes.insert(fv, sz);
                        restored_any = true;
                    }
                }
            }
        }
        if !restored_any {
            return alloc;
        }
        aun_ir::regalloc::allocate_cross_block_regs_with_caller_saved(
            self.program,
            func,
            &pruned_sizes,
            4,
            callee_saved_regs,
            caller_saved_regs,
        )
    }

    /// Cross-block immediate-offset address folding (#314):
    /// Folds `Add(base, imm)`, `FieldAddr(base, imm)`, constant `IndexAddr`, or nearby
    /// `AddrGlobal(Ram)` whose base address is already resident in a unique callee-saved
    /// register (`fn_val_regs`) and whose every use across the function is a scalar
    /// `LoadPtr`/`StorePtr` into direct `[r_base, #imm]` addressing (0 <= imm <= 4095),
    /// eliminating `[r9]` spills and reloads of derived MMIO/static addresses.
    pub(super) fn compute_fn_deferred_off_addrs(
        &self,
        func: &IrFunction,
        must_be_in_ram: &HashSet<ValueId>,
        bb_cb_live_masks: &mut [u16],
    ) -> HashMap<ValueId, (ValueId, u32)> {
        let mut out: HashMap<ValueId, (ValueId, u32)> = HashMap::new();
        if self.fn_val_regs.is_empty() {
            return out;
        }

        // Count how many cross-block vals/slots share each physical register.
        // Only fold onto a base register with a unique owner so it is never clobbered.
        // A `LoadLocal(s)` sharing its register with a read-only slot `s` (e.g. `&mut self`)
        // is the same logical owner, not a conflict (#750).
        let mut written_slots: HashSet<SlotId> = HashSet::new();
        let mut load_of_slot: HashMap<ValueId, SlotId> = HashMap::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                match inst {
                    IrInst::StoreLocal { slot, .. } => {
                        written_slots.insert(*slot);
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        load_of_slot.insert(*dst, *slot);
                    }
                    _ => {}
                }
            }
        }
        let mut reg_owners: HashMap<&'static str, usize> = HashMap::new();
        for &r in self.fn_slot_regs.values() {
            *reg_owners.entry(r).or_default() += 1;
        }
        for (&vid, &r) in &self.fn_val_regs {
            if let Some(&slot) = load_of_slot.get(&vid)
                && !written_slots.contains(&slot)
                && self.fn_slot_regs.get(&slot) == Some(&r)
            {
                continue;
            }
            *reg_owners.entry(r).or_default() += 1;
        }
        let is_unique_base_reg = |v: ValueId| -> Option<(&'static str, usize)> {
            let &r = self.fn_val_regs.get(&v)?;
            if reg_owners.get(r).copied() != Some(1) {
                return None;
            }
            let pool_idx = ARM_REG_POOL.iter().position(|&p| p == r)?;
            Some((r, pool_idx))
        };

        // Collect unique-owner callee-saved RAM `AddrGlobal` values defined in entry block `bb0`
        // along with their instruction index in `bb0` (so uses in `bb0` before `base_idx` never
        // fold onto an uninitialized base register, #670).
        let mut reg_ram_globals: Vec<(ValueId, u32, usize, usize)> = Vec::new();
        let mut min_bb0_use: HashMap<ValueId, usize> = HashMap::new();
        if let Some(entry_blk) = func.blocks.first() {
            for (ii, inst) in entry_blk.insts.iter().enumerate() {
                if let IrInst::AddrGlobal { dst, global } = inst
                    && let Some((_, pool_idx)) = is_unique_base_reg(*dst)
                    && pool_idx < ARM_CALLEE_SAVED_COUNT
                    && let Some(&GlobalLoc::Ram(addr)) =
                        self.layout.global_locs.get(&(*global as usize))
                {
                    reg_ram_globals.push((*dst, addr, pool_idx, ii));
                }
                inst.for_each_use(|u| {
                    min_bb0_use.entry(u).or_insert(ii);
                });
            }
        }

        // Candidate derived addresses: `dst -> (base_val, offset, base_pool_idx)`.
        let mut cands: HashMap<ValueId, (ValueId, u32, usize)> = HashMap::new();
        for blk in &func.blocks {
            for inst in &blk.insts {
                let Some(dst) = inst.dst() else { continue };
                if self.fn_val_regs.contains_key(&dst) || must_be_in_ram.contains(&dst) {
                    continue;
                }
                let matched: Option<(ValueId, u32, usize)> = match inst {
                    IrInst::FieldAddr {
                        base, byte_offset, ..
                    } if *byte_offset <= 4095 => is_unique_base_reg(*base)
                        .map(|(_, pidx)| (*base, u32::from(*byte_offset), pidx)),
                    IrInst::IndexAddr {
                        base,
                        index,
                        elem_size,
                        ..
                    } => is_unique_base_reg(*base).and_then(|(_, pidx)| {
                        self.fn_consts
                            .get(index)
                            .and_then(|&(k, _)| k.checked_mul(u32::from(*elem_size)))
                            .filter(|&off| off <= 4095)
                            .map(|off| (*base, off, pidx))
                    }),
                    IrInst::BinOp {
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } => {
                        if let Some(&(off, _)) = self.fn_consts.get(rhs)
                            && off <= 4095
                            && let Some((_, pidx)) = is_unique_base_reg(*lhs)
                        {
                            Some((*lhs, off, pidx))
                        } else if let Some(&(off, _)) = self.fn_consts.get(lhs)
                            && off <= 4095
                            && let Some((_, pidx)) = is_unique_base_reg(*rhs)
                        {
                            Some((*rhs, off, pidx))
                        } else {
                            None
                        }
                    }
                    IrInst::AddrGlobal { global, .. } => {
                        let first_bb0_use = min_bb0_use.get(&dst).copied();
                        self.layout.global_locs.get(&(*global as usize)).and_then(
                            |loc| match *loc {
                                GlobalLoc::Ram(addr) => reg_ram_globals.iter().find_map(
                                    |&(base_v, base_addr, pidx, base_idx)| {
                                        if first_bb0_use.is_some_and(|u| u <= base_idx) {
                                            return None;
                                        }
                                        addr.checked_sub(base_addr)
                                            .filter(|&off| off <= 4095)
                                            .map(|off| (base_v, off, pidx))
                                    },
                                ),
                                GlobalLoc::Rom(_) => None,
                            },
                        )
                    }
                    _ => None,
                };
                if let Some(m) = matched {
                    cands.insert(dst, m);
                }
            }
        }
        if cands.is_empty() {
            return out;
        }

        // Verify every use of each candidate across the entire function is a scalar LoadPtr/StorePtr
        // address operand, and record which BBs use each candidate so we keep `base_pool_idx` live.
        let mut bad: HashSet<ValueId> = HashSet::new();
        let mut use_bbs: HashMap<ValueId, Vec<usize>> = HashMap::new();
        for (bi, blk) in func.blocks.iter().enumerate() {
            for inst in &blk.insts {
                match inst {
                    IrInst::LoadPtr { addr, ty, .. }
                        if cands.contains_key(addr)
                            && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        use_bbs.entry(*addr).or_default().push(bi);
                    }
                    IrInst::StorePtr { addr, val, ty, .. }
                        if cands.contains_key(addr)
                            && *val != *addr
                            && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        use_bbs.entry(*addr).or_default().push(bi);
                    }
                    other => {
                        other.for_each_use(|u| {
                            if cands.contains_key(&u) {
                                bad.insert(u);
                            }
                        });
                    }
                }
            }
            match blk.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if cands.contains_key(&v) {
                        bad.insert(v);
                    }
                }
                _ => {}
            }
        }

        // Build CFG predecessors so deferred bases only mark `bb_cb_live_masks` on blocks
        // reachable backward from `use_bbs` to `base`'s defining block (#346), leaving
        // unused callee-saved registers free for intra-block allocation in other blocks.
        let n_bbs = func.blocks.len();
        let id_to_idx: HashMap<u32, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
        for (bi, blk) in func.blocks.iter().enumerate() {
            match blk.term {
                Terminator::Goto(t) => {
                    if let Some(&ti) = id_to_idx.get(&t) {
                        preds[ti].push(bi);
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if let Some(&ti) = id_to_idx.get(&then_bb) {
                        preds[ti].push(bi);
                    }
                    if else_bb != then_bb
                        && let Some(&ei) = id_to_idx.get(&else_bb)
                    {
                        preds[ei].push(bi);
                    }
                }
                _ => {}
            }
        }
        let mut val_def_bb: HashMap<ValueId, usize> = HashMap::new();
        for (bi, blk) in func.blocks.iter().enumerate() {
            for inst in &blk.insts {
                if let Some(d) = inst.dst() {
                    val_def_bb.insert(d, bi);
                }
            }
        }

        let mut sorted_cands: Vec<(ValueId, (ValueId, u32, usize))> = cands.into_iter().collect();
        sorted_cands.sort_unstable_by_key(|&(dst, _)| dst);
        for (dst, (base, off, base_pidx)) in sorted_cands {
            if bad.contains(&dst) {
                continue;
            }
            let Some(bbs) = use_bbs.get(&dst) else {
                continue;
            };
            if bbs.is_empty() {
                continue;
            }
            let def_bb = val_def_bb.get(&base).copied();
            let mut visited = vec![false; n_bbs];
            let mut stack: Vec<usize> = Vec::new();
            for &ub in bbs {
                if !visited[ub] {
                    visited[ub] = true;
                    bb_cb_live_masks[ub] |= 1u16 << base_pidx;
                    if def_bb != Some(ub) {
                        stack.push(ub);
                    }
                }
            }
            while let Some(b) = stack.pop() {
                for &p in &preds[b] {
                    if !visited[p] {
                        visited[p] = true;
                        bb_cb_live_masks[p] |= 1u16 << base_pidx;
                        if def_bb != Some(p) {
                            stack.push(p);
                        }
                    }
                }
            }
            out.insert(dst, (base, off));
        }
        out
    }

    /// Identifies cross-block `LoadLocal { dst, slot, ty }` instructions where BOTH `slot` and `dst`
    /// are spilled to frame memory, `dst` is not used in its defining block, and `slot` cannot be
    /// overwritten while `dst` is live (#923).
    ///
    /// Aliasing `val_loc(fid, dst)` to `slot_loc(fid, slot)` eliminates the redundant hot-block
    /// slot-to-slot copy (`ldr r0, [r9, #slot]; str r0, [r9, #copy]`) on every loop iteration.
    pub(super) fn compute_aliased_spilled_loads(
        &self,
        func: &IrFunction,
    ) -> HashMap<ValueId, SlotId> {
        let mut out = HashMap::new();
        let n_bbs = func.blocks.len();
        if n_bbs < 2 {
            return out;
        }
        let mut addr_taken: HashSet<SlotId> = HashSet::new();
        let mut candidates: Vec<(usize, usize, ValueId, SlotId)> = Vec::new();
        for (bi, blk) in func.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                match inst {
                    IrInst::AddrLocal { slot, .. } => {
                        addr_taken.insert(*slot);
                    }
                    IrInst::LoadLocal { dst, slot, ty } => {
                        let sz = type_size(self.program, ty);
                        let slot_sz = func
                            .locals
                            .get(*slot as usize)
                            .map_or(0, |l| type_size(self.program, &l.ty));
                        if matches!(sz, 1 | 2 | 4)
                            && sz == slot_sz
                            && !self.fn_slot_regs.contains_key(slot)
                            && !self.fn_val_regs.contains_key(dst)
                            && !self.fn_consts.contains_key(dst)
                        {
                            candidates.push((bi, ii, *dst, *slot));
                        }
                    }
                    _ => {}
                }
            }
        }
        if candidates.is_empty() {
            return out;
        }

        let bid_to_bi: HashMap<aun_ir::BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
        for (bi, blk) in func.blocks.iter().enumerate() {
            match &blk.term {
                Terminator::Goto(t) => {
                    if let Some(&ti) = bid_to_bi.get(t) {
                        succs[bi].push(ti);
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if let Some(&ti) = bid_to_bi.get(then_bb) {
                        succs[bi].push(ti);
                    }
                    if let Some(&ei) = bid_to_bi.get(else_bb)
                        && !succs[bi].contains(&ei)
                    {
                        succs[bi].push(ei);
                    }
                }
                Terminator::Return(_) | Terminator::Unreachable => {}
            }
        }

        for (def_bi, def_ii, dst, slot) in candidates {
            if addr_taken.contains(&slot) {
                continue;
            }
            // Only alias when `dst` has no uses in `def_bi` and at least one use in another BB.
            let mut used_in_def_bb = false;
            let mut has_other_bb_use = false;
            let mut has_phi_use = false;
            let mut bb_last_use: Vec<Option<usize>> = vec![None; n_bbs];
            for (bi, blk) in func.blocks.iter().enumerate() {
                for (ii, inst) in blk.insts.iter().enumerate() {
                    let mut used = false;
                    inst.for_each_use(|v| {
                        if v == dst {
                            used = true;
                        }
                    });
                    if used {
                        if matches!(inst, IrInst::Phi { .. }) {
                            has_phi_use = true;
                        }
                        if bi == def_bi {
                            used_in_def_bb = true;
                        } else {
                            has_other_bb_use = true;
                        }
                        bb_last_use[bi] = Some(ii);
                    }
                }
                let term_used = match &blk.term {
                    Terminator::Branch { cond, .. } => *cond == dst,
                    Terminator::Return(Some(v)) => *v == dst,
                    _ => false,
                };
                if term_used {
                    if bi == def_bi {
                        used_in_def_bb = true;
                    } else {
                        has_other_bb_use = true;
                    }
                    bb_last_use[bi] = Some(blk.insts.len());
                }
            }
            if used_in_def_bb || !has_other_bb_use || has_phi_use {
                continue;
            }

            // Compute exact backward liveness of `dst` across blocks.
            let mut live_in = vec![false; n_bbs];
            let mut live_out = vec![false; n_bbs];
            let mut changed = true;
            while changed {
                changed = false;
                for bi in (0..n_bbs).rev() {
                    let lo = succs[bi].iter().any(|&s| live_in[s]);
                    let li = if bi == def_bi {
                        false
                    } else {
                        bb_last_use[bi].is_some() || lo
                    };
                    if lo != live_out[bi] || li != live_in[bi] {
                        live_out[bi] = lo;
                        live_in[bi] = li;
                        changed = true;
                    }
                }
            }

            // The frame allocator can recycle a local immediately after
            // LoadLocal. Check physical writes, including partially overlapping
            // SSA spills and the last consumer's destination (#926).
            let start = self.layout.slot_addrs[func.id as usize][slot as usize];
            let end = start + self.program.type_size_u32(&func.locals[slot as usize].ty);
            let mut clobbered = false;
            for (bi, blk) in func.blocks.iter().enumerate() {
                let (check_start, check_end) = if bi == def_bi {
                    if live_out[bi] {
                        (def_ii + 1, blk.insts.len())
                    } else {
                        continue;
                    }
                } else if live_in[bi] {
                    if live_out[bi] {
                        (0, blk.insts.len())
                    } else if let Some(lu) = bb_last_use[bi] {
                        (0, (lu + 1).min(blk.insts.len()))
                    } else {
                        continue;
                    }
                } else {
                    continue;
                };
                for inst in &blk.insts[check_start..check_end] {
                    let (addr, size) = if let IrInst::StoreLocal { slot: s, .. } = inst {
                        (
                            self.layout.slot_addrs[func.id as usize][*s as usize],
                            self.program.type_size_u32(&func.locals[*s as usize].ty),
                        )
                    } else if let Some((v, size)) = self.program.inst_dst_and_size(inst) {
                        (self.layout.val_addrs[&(func.id, v)], u32::from(size))
                    } else {
                        continue;
                    };
                    if addr < end && start < addr + size {
                        clobbered = true;
                        break;
                    }
                }
                if clobbered {
                    break;
                }
            }
            if !clobbered {
                out.insert(dst, slot);
            }
        }
        out
    }
}

#[test]
fn issue926_cross_block_load_survives_frame_reuse() {
    use aun_ir::{IntType, LocalSlot};
    let p = aun_front::compile_str(
        0,
        r#"
        target pico2 : arm(cortex_m33) {
            space XipFlash @ 0x10000000..0x103FFFFF;
            space SramCode @ 0x20000000..0x2003FFFF;
            space SramData @ 0x20040000..0x2007FFFF;
            stack Msp @ 0x20081000..0x20081FFF;
        }
        pub fn main() {}
    "#,
    )
    .unwrap();
    let mut prepared = super::reg::prepare_arm_mir(&p, &super::CompileOptions::release());
    let f = &mut prepared.as_program_mut().functions[0];
    let ty = IrType::Int(IntType::U32);
    f.locals = vec![LocalSlot {
        id: 0,
        name: "offset".into(),
        ty: ty.clone(),
        mutable: true,
    }];
    f.next_val = 3;
    f.ret_ty = ty.clone();
    f.blocks = vec![
        BasicBlock {
            id: 0,
            insts: vec![
                IrInst::ConstInt {
                    dst: 0,
                    ty: ty.clone(),
                    val: 7,
                },
                IrInst::StoreLocal {
                    slot: 0,
                    val: 0,
                    ty: ty.clone(),
                },
                IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: ty.clone(),
                },
            ],
            term: Terminator::Goto(1),
        },
        BasicBlock {
            id: 1,
            insts: vec![IrInst::ConstInt {
                dst: 2,
                ty,
                val: 99,
            }],
            term: Terminator::Goto(2),
        },
        BasicBlock {
            id: 2,
            insts: vec![],
            term: Terminator::Return(Some(1)),
        },
    ];
    let mut layout = super::compute_layout(&prepared).unwrap();
    let slot = layout.slot_addrs[0][0];
    let f = &prepared.functions[0];
    for (offset, safe) in [(0, false), (2, false), (4, true)] {
        layout.val_addrs.insert((0, 2), slot + offset);
        let cg = Codegen::new(&prepared, &layout);
        assert_eq!(cg.compute_aliased_spilled_loads(f).contains_key(&1), safe);
    }
}
