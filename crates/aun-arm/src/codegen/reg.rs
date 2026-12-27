use super::{Codegen, GlobalLoc, PhiCopyMap, ValueId};
use crate::layout::type_size;
use aun_ir::{IrBinOp, IrFunction, IrInst, IrType, SlotId};
use std::collections::{HashMap, HashSet};

/// Pool of registers available for register allocation:
/// - `0..7` (`r4..r8, r10, r11`): callee-saved, eligible for both cross-block (`cb_alloc`)
///   and intra-block allocation; pushed/popped in prologue/epilogue when used.
/// - `7..9` (`r3`, `r2`): caller-saved intra-block temporaries (#278), zero prologue cost,
///   flushed to `[r9]` before calls/asm/byte-copy loops (and `r2` evicted before `r2`-using ops).
pub(super) const ARM_CALLEE_SAVED_COUNT: usize = 7;
pub(super) const ARM_R3_IDX: usize = 7;
pub(super) const ARM_R2_IDX: usize = 8;
pub(super) const ARM_R12_IDX: usize = 9;
pub(super) const ARM_R1_IDX: usize = 10;
pub(super) const ARM_R0_IDX: usize = 11;
pub(super) const ARM_REG_POOL: [&str; 12] = [
    "r4", "r5", "r6", "r7", "r8", "r10", "r11", "r3", "r2", "r12", "r1", "r0",
];

pub(super) use aun_ir::codegen_util::ValExt;

pub(super) fn is_low_arm_reg(r: &str) -> bool {
    matches!(r, "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7")
}

#[derive(Clone, Copy)]
pub(super) struct CachedVal {
    pub(super) reg_idx: u8,
    pub(super) sz: u16,
    pub(super) in_ram: bool,
    pub(super) ext: ValExt,
}

#[derive(Clone, Copy)]
pub(super) struct DstTarget {
    pub(super) reg: &'static str,
    pub(super) reg_idx: Option<u8>,
    pub(super) needs_ram: bool,
}

#[derive(Default)]
pub(super) struct BlockRegState {
    /// Remaining uses in the current block for block-local scalar SSA values.
    pub(super) local_rem: HashMap<ValueId, usize>,
    /// Total uses in the current block for all values (for read-through caching).
    pub(super) bb_uses: HashMap<ValueId, usize>,
    /// Currently cached ValueId -> register slot.
    pub(super) val_to_reg: HashMap<ValueId, CachedVal>,
    /// Zero-instruction aliases from a block-local `LoadLocal` dst directly to the
    /// callee-saved register holding its `LocalSlot` (#270).
    pub(super) alias_to_fn_reg: HashMap<ValueId, &'static str>,
    /// Function-scoped zero-copy aliases from a spilled cross-block `LoadLocal` dst directly
    /// to its spilled `LocalSlot` frame location when `slot` is unmodified while `dst` is live (#923).
    pub(super) aliased_spilled_loads: HashMap<ValueId, SlotId>,
    /// Currently held ValueId per pool register (0..7 callee-saved, 7..9 r3/r2, 9 r12, 10..12 r1/r0).
    pub(super) reg_owner: [Option<ValueId>; 12],
    /// Direct-to-slot-register coalesced block-local values (`v -> fn_slot_regs[s]`, #631).
    pub(super) direct_slot_regs: HashMap<ValueId, &'static str>,
    /// True when `r1` and `r0` are available as extra intra-block temporaries in the current BB (#631).
    pub(super) r0_r1_intra_avail: bool,
    /// Active callee-saved pool size (4 for ISR using already-saved r4-r7; 7 for normal functions).
    pub(super) pool_len: usize,
    /// Bitmask of callee-saved pool indices (0..7) currently reserved for cross-block regalloc (#270, #349).
    pub(super) cb_pool_mask: u16,
    /// Block-wide union of `cb_pool_mask` across all instructions in the current BB (used for
    /// shared-pointer clusters and `r12` global-base caching so they don't collide with late defs) (#349).
    pub(super) bb_cb_any_mask: u16,
    /// Per-pool-register first activation instruction index in the current BB (`usize::MAX` if
    /// never activated mid-block), used for best-fit reuse of late-defined callee-saved regs (#358).
    pub(super) next_cb_def: [usize; 10],
    /// Bitmask of callee-saved pool registers (0..7) used anywhere in the current function.
    pub(super) fn_used_mask: u16,
    /// True when `r12` is available as a caller-saved intra-block temporary in the current BB (#293).
    pub(super) r12_intra_avail: bool,
    /// Current function ID and instruction index for Belady furthest-next-use eviction (#296).
    pub(super) cur_fid: u32,
    pub(super) cur_inst_idx: usize,
    /// Per-BB sorted instruction indices where each ValueId is used (#296).
    pub(super) val_use_pos: HashMap<ValueId, Vec<usize>>,
    /// Bitmask of pool registers currently holding source operands of `cur_inst_idx` (#304).
    pub(super) inst_read_mask: u16,
    /// Bitmask of pool registers whose last use occurred in `cur_inst_idx`; freed only after
    /// all operands of `cur_inst_idx` have been read (#304).
    pub(super) pending_free_mask: u16,
    /// Bitmask of pool registers pinned by active shared-pointer clusters in the current BB (#305).
    pub(super) cluster_pin_mask: u16,
}

impl BlockRegState {
    pub(super) fn reset_block(&mut self) {
        self.local_rem.clear();
        self.bb_uses.clear();
        self.val_to_reg.clear();
        self.alias_to_fn_reg.clear();
        self.direct_slot_regs.clear();
        self.reg_owner = [None; 12];
        self.r12_intra_avail = false;
        self.r0_r1_intra_avail = false;
        self.cur_inst_idx = 0;
        self.val_use_pos.clear();
        self.inst_read_mask = 0;
        self.pending_free_mask = 0;
        self.cluster_pin_mask = 0;
    }

    /// Frees any pool registers whose last use occurred in the current instruction (#304).
    pub(super) fn flush_pending_frees(&mut self) {
        let mut mask = self.pending_free_mask;
        self.pending_free_mask = 0;
        while mask != 0 {
            let idx = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            self.free_reg(idx);
        }
    }

    /// Advances to a new instruction in the current basic block, releasing any deferred
    /// last-use registers from the previous instruction and clearing operand pins (#304).
    pub(super) fn begin_inst(&mut self, idx: usize) {
        self.flush_pending_frees();
        self.inst_read_mask = 0;
        self.cur_inst_idx = idx;
        self.free_dead_local_regs(idx);
    }

    /// Returns the earliest instruction index strictly after `idx` where `vid` is used,
    /// or `usize::MAX` if no later use exists in the current block.
    pub(super) fn next_use_after(&self, vid: ValueId, idx: usize) -> usize {
        self.val_use_pos
            .get(&vid)
            .and_then(|pos| pos.iter().copied().find(|&p| p > idx))
            .unwrap_or(usize::MAX)
    }

    /// Belady furthest-next-use eviction (#296): when all intra-block pool registers are
    /// occupied by dirty values, pick a register whose value is not used at `cur_inst_idx`
    /// and whose next use is strictly further than `new_dst`'s next use.
    pub(super) fn pick_belady_victim(&self, new_dst: ValueId) -> Option<u8> {
        let new_next = self.next_use_after(new_dst, self.cur_inst_idx);
        if new_next == usize::MAX {
            return None;
        }
        let mut best: Option<(u8, usize)> = None;
        let pinned = self.inst_read_mask | self.pending_free_mask | self.cluster_pin_mask;
        let mut consider = |idx: usize| {
            if (pinned & (1 << idx)) != 0 {
                return;
            }
            let Some(vid) = self.reg_owner[idx] else {
                return;
            };
            if self
                .val_use_pos
                .get(&vid)
                .is_some_and(|pos| pos.contains(&self.cur_inst_idx))
            {
                return;
            }
            let next_u = self.next_use_after(vid, self.cur_inst_idx);
            if next_u > new_next && best.is_none_or(|(_, b_u)| next_u > b_u) {
                best = Some((idx as u8, next_u));
            }
        };
        for idx in [ARM_R3_IDX, ARM_R2_IDX] {
            if (self.cb_pool_mask & (1 << idx)) == 0 {
                consider(idx);
            }
        }
        if self.r12_intra_avail {
            consider(ARM_R12_IDX);
        }
        for idx in 0..self.pool_len {
            if (self.cb_pool_mask & (1 << idx)) == 0 {
                consider(idx);
            }
        }
        if self.r0_r1_intra_avail {
            consider(ARM_R1_IDX);
            consider(ARM_R0_IDX);
        }
        best.map(|(idx, _)| idx)
    }

    pub(super) fn free_reg(&mut self, reg_idx: u8) {
        if let Some(vid) = self.reg_owner[reg_idx as usize].take() {
            self.val_to_reg.remove(&vid);
        }
    }

    /// Allocates a pool register to cache a RAM-resident value that has another use later
    /// in the current basic block (#297), returning the register name if cached.
    pub(super) fn try_cache_ram_load(
        &mut self,
        v: ValueId,
        sz: u16,
        signed: bool,
    ) -> Option<&'static str> {
        if !matches!(sz, 1 | 2 | 4) || self.next_use_after(v, self.cur_inst_idx) == usize::MAX {
            return None;
        }
        let avoid = self.inst_read_mask | self.pending_free_mask;
        let reg_idx = self.alloc_reg_avoiding(avoid)?;
        self.fn_used_mask |= 1 << reg_idx;
        self.inst_read_mask |= 1 << reg_idx;
        self.reg_owner[reg_idx as usize] = Some(v);
        self.val_to_reg.insert(
            v,
            CachedVal {
                reg_idx,
                sz,
                in_ram: true,
                ext: ValExt::from_load(sz, signed),
            },
        );
        Some(ARM_REG_POOL[reg_idx as usize])
    }

    pub(super) fn set_bb_cb_masks(&mut self, entry_mask: u16, bb_act: &[(usize, u16)]) {
        self.cb_pool_mask = entry_mask;
        let mut any_act = 0u16;
        self.next_cb_def = [usize::MAX; 10];
        for &(ii, mask) in bb_act {
            any_act |= mask;
            for p in 0..10usize {
                if (mask & (1u16 << p)) != 0 && self.next_cb_def[p] == usize::MAX {
                    self.next_cb_def[p] = ii;
                }
            }
        }
        self.bb_cb_any_mask = entry_mask | any_act;
    }

    pub(super) fn alloc_reg(&mut self) -> Option<u8> {
        self.alloc_reg_avoiding(0)
    }

    /// Allocates a pool register for intra-block SSA value `dst`, preferring already-saved
    /// callee-saved regs (`fn_used_mask`, zero extra push/pop cost) that are dead until at
    /// least `dst`'s last use (best-fit on `next_cb_def`) so values survive `smull`/`smlal`
    /// and caller-saved clobbers without spilling to `[r9]` (#358, #360).
    pub(super) fn alloc_reg_for_dst(&mut self, dst: ValueId) -> Option<u8> {
        let dst_last_use = self
            .val_use_pos
            .get(&dst)
            .and_then(|v| v.last().copied())
            .unwrap_or(0);
        // 1-step temps consumed by the very next instruction (e.g. `add r3, r6, #2; StoreLocal`)
        // cannot cross `smull`/`smlal`/`Call`; keep them in caller-saved `r3`/`r2` so peephole
        // `fold_in_place_phi_add_sub` and post-inc `strh [r6], #2` fire cleanly (#363).
        if dst_last_use <= self.cur_inst_idx.saturating_add(1) {
            return self.alloc_reg_avoiding(0);
        }
        let mut best: Option<(usize, usize)> = None; // (next_def, reg_idx)
        for i in 0..self.pool_len {
            if (self.fn_used_mask & (1 << i)) != 0
                && (self.cluster_pin_mask & (1 << i)) == 0
                && (self.cb_pool_mask & (1 << i)) == 0
                && self.reg_owner[i].is_none()
            {
                let nd = self.next_cb_def[i];
                if nd >= dst_last_use && best.is_none_or(|(b_nd, _)| nd < b_nd) {
                    best = Some((nd, i));
                }
            }
        }
        if let Some((_, i)) = best {
            return Some(i as u8);
        }
        self.alloc_reg_avoiding(0)
    }

    pub(super) fn alloc_reg_avoiding(&mut self, avoid_mask: u16) -> Option<u8> {
        let avoid_mask = avoid_mask | self.cluster_pin_mask;
        // Prefer caller-saved intra-block regs (r3, r2, and r12 when free) first:
        // zero prologue push/pop cost (#278, #293).
        for i in [ARM_R3_IDX, ARM_R2_IDX] {
            if (avoid_mask & (1 << i)) == 0
                && (self.cb_pool_mask & (1 << i)) == 0
                && self.reg_owner[i].is_none()
            {
                return Some(i as u8);
            }
        }
        if self.r12_intra_avail
            && (avoid_mask & (1 << ARM_R12_IDX)) == 0
            && self.reg_owner[ARM_R12_IDX].is_none()
        {
            return Some(ARM_R12_IDX as u8);
        }
        for i in 0..self.pool_len {
            if (avoid_mask & (1 << i)) == 0
                && (self.cb_pool_mask & (1 << i)) == 0
                && self.reg_owner[i].is_none()
            {
                return Some(i as u8);
            }
        }
        if self.r0_r1_intra_avail {
            for i in [ARM_R1_IDX, ARM_R0_IDX] {
                if (avoid_mask & (1 << i)) == 0 && self.reg_owner[i].is_none() {
                    return Some(i as u8);
                }
            }
        }
        // Evict a read-through cached value that already lives in RAM (0-cost eviction).
        for i in [ARM_R3_IDX, ARM_R2_IDX] {
            if (avoid_mask & (1 << i)) == 0
                && (self.cb_pool_mask & (1 << i)) == 0
                && let Some(vid) = self.reg_owner[i]
                && self.val_to_reg.get(&vid).is_some_and(|c| c.in_ram)
            {
                self.free_reg(i as u8);
                return Some(i as u8);
            }
        }
        if self.r12_intra_avail
            && (avoid_mask & (1 << ARM_R12_IDX)) == 0
            && let Some(vid) = self.reg_owner[ARM_R12_IDX]
            && self.val_to_reg.get(&vid).is_some_and(|c| c.in_ram)
        {
            self.free_reg(ARM_R12_IDX as u8);
            return Some(ARM_R12_IDX as u8);
        }
        for i in 0..self.pool_len {
            if (avoid_mask & (1 << i)) == 0
                && (self.cb_pool_mask & (1 << i)) == 0
                && let Some(vid) = self.reg_owner[i]
                && self.val_to_reg.get(&vid).is_some_and(|c| c.in_ram)
            {
                self.free_reg(i as u8);
                return Some(i as u8);
            }
        }
        if self.r0_r1_intra_avail {
            for i in [ARM_R1_IDX, ARM_R0_IDX] {
                if (avoid_mask & (1 << i)) == 0
                    && let Some(vid) = self.reg_owner[i]
                    && self.val_to_reg.get(&vid).is_some_and(|c| c.in_ram)
                {
                    self.free_reg(i as u8);
                    return Some(i as u8);
                }
            }
        }
        None
    }
}

impl<'a> Codegen<'a> {
    pub(super) fn emit_load_val(
        &mut self,
        dst_reg: &str,
        fid: u32,
        v: ValueId,
        sz: u16,
        signed: bool,
    ) {
        use std::fmt::Write;
        if let Some(c) = self.const_val_ext(v, sz, signed) {
            self.emit_mov32(dst_reg, c);
            return;
        }
        if let Some(c) = self.reg.val_to_reg.get(&v).copied() {
            let src = ARM_REG_POOL[c.reg_idx as usize];
            if c.ext.satisfies(sz, signed) {
                if dst_reg != src {
                    let _ = writeln!(self.asm, "    mov {dst_reg}, {src}");
                }
            } else {
                self.emit_ext_into(dst_reg, src, sz, signed);
            }
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.reg.pending_free_mask |= 1 << c.reg_idx;
                }
            }
            return;
        }
        if let Some(&src) = self
            .reg
            .alias_to_fn_reg
            .get(&v)
            .or_else(|| self.fn_val_regs.get(&v))
        {
            let ext_ok = sz >= 4
                || self
                    .fn_val_ext
                    .get(&v)
                    .is_some_and(|e| e.satisfies(sz, signed));
            if ext_ok {
                if dst_reg != src {
                    let _ = writeln!(self.asm, "    mov {dst_reg}, {src}");
                }
            } else {
                self.emit_ext_into(dst_reg, src, sz, signed);
            }
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
            }
            return;
        }
        let addr = self.val_loc(fid, v);
        self.emit_load_reg(dst_reg, addr, sz, signed);
        if let Some(rem) = self.reg.local_rem.get_mut(&v) {
            *rem = rem.saturating_sub(1);
        }
    }

    /// Return a register holding `v` extended to `(sz, signed)`.
    /// Uses `v`'s allocated pool register directly when already properly extended,
    /// avoiding `mov` ping-pong and redundant `uxtb`/`uxth` (#267, #316).
    pub(super) fn read_val_reg(
        &mut self,
        fallback: &'static str,
        fid: u32,
        v: ValueId,
        sz: u16,
        signed: bool,
    ) -> &'static str {
        if let Some(c) = self.const_val_ext(v, sz, signed) {
            let fb = self.prepare_scratch_reg(fid, fallback);
            self.emit_mov32(fb, c);
            return fb;
        }
        if let Some(c) = self.reg.val_to_reg.get(&v).copied() {
            let src = ARM_REG_POOL[c.reg_idx as usize];
            let out_reg = if c.ext.satisfies(sz, signed) {
                self.reg.inst_read_mask |= 1 << c.reg_idx;
                src
            } else {
                let fb = self.prepare_scratch_reg(fid, fallback);
                self.emit_ext_into(fb, src, sz, signed);
                fb
            };
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.reg.pending_free_mask |= 1 << c.reg_idx;
                }
            }
            return out_reg;
        }
        if let Some(&src) = self
            .reg
            .alias_to_fn_reg
            .get(&v)
            .or_else(|| self.fn_val_regs.get(&v))
        {
            let ext_ok = sz >= 4
                || self
                    .fn_val_ext
                    .get(&v)
                    .is_some_and(|e| e.satisfies(sz, signed));
            let out_reg = if ext_ok {
                src
            } else {
                let fb = self.prepare_scratch_reg(fid, fallback);
                self.emit_ext_into(fb, src, sz, signed);
                fb
            };
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
            }
            return out_reg;
        }
        let addr = self.val_loc(fid, v);
        let target = self
            .reg
            .try_cache_ram_load(v, sz, signed)
            .unwrap_or_else(|| self.prepare_scratch_reg(fid, fallback));
        self.emit_load_reg(target, addr, sz, signed);
        if let Some(rem) = self.reg.local_rem.get_mut(&v) {
            *rem = rem.saturating_sub(1);
        }
        target
    }

    /// Return a register holding the low `sz` bytes of `v` without sign/zero extension (#276).
    /// Used by `str`/`strh`/`strb` and `StoreLocal` where upper bits are ignored.
    pub(super) fn read_val_reg_raw(
        &mut self,
        fallback: &'static str,
        fid: u32,
        v: ValueId,
        sz: u16,
    ) -> &'static str {
        if let Some(&(c, _)) = self.fn_consts.get(&v) {
            let fb = self.prepare_scratch_reg(fid, fallback);
            self.emit_mov32(fb, c);
            return fb;
        }
        if let Some(c) = self.reg.val_to_reg.get(&v).copied() {
            let src = ARM_REG_POOL[c.reg_idx as usize];
            self.reg.inst_read_mask |= 1 << c.reg_idx;
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
                if *rem == 0 {
                    self.reg.pending_free_mask |= 1 << c.reg_idx;
                }
            }
            return src;
        }
        if let Some(&src) = self
            .reg
            .alias_to_fn_reg
            .get(&v)
            .or_else(|| self.fn_val_regs.get(&v))
        {
            if let Some(rem) = self.reg.local_rem.get_mut(&v) {
                *rem = rem.saturating_sub(1);
            }
            return src;
        }
        let addr = self.val_loc(fid, v);
        let fb = self.prepare_scratch_reg(fid, fallback);
        self.emit_load_reg(fb, addr, sz, false);
        if let Some(rem) = self.reg.local_rem.get_mut(&v) {
            *rem = rem.saturating_sub(1);
        }
        fb
    }

    pub(super) fn try_alias_identity_cast(&mut self, dst: ValueId, val: ValueId, sz: u16) -> bool {
        if !matches!(sz, 1 | 2 | 4) || !self.reg.local_rem.contains_key(&dst) {
            return false;
        }
        if self.reg.local_rem.get(&val).copied() == Some(1)
            && let Some(c) = self.reg.val_to_reg.remove(&val)
        {
            self.reg.local_rem.remove(&val);
            self.reg.reg_owner[c.reg_idx as usize] = Some(dst);
            self.reg.val_to_reg.insert(
                dst,
                CachedVal {
                    reg_idx: c.reg_idx,
                    sz,
                    in_ram: false,
                    ext: c.ext,
                },
            );
            return true;
        }
        false
    }

    pub(super) fn evict_reg_if_live(
        &mut self,
        fid: u32,
        reg_idx: usize,
        keep_val: Option<ValueId>,
    ) {
        if let Some(vid) = self.reg.reg_owner[reg_idx]
            && Some(vid) != keep_val
        {
            self.reg.reg_owner[reg_idx] = None;
            if let Some(c) = self.reg.val_to_reg.remove(&vid)
                && !c.in_ram
                && !self.reg.is_local_dead_at(vid, self.reg.cur_inst_idx)
            {
                let addr = self.val_loc(fid, vid);
                let src = ARM_REG_POOL[c.reg_idx as usize];
                self.emit_store_reg(src, addr, c.sz);
            }
        }
    }

    pub(super) fn flush_caller_saved_regs(&mut self, fid: u32) {
        self.reg.flush_pending_frees();
        self.evict_reg_if_live(fid, ARM_R3_IDX, None);
        self.evict_reg_if_live(fid, ARM_R2_IDX, None);
        if self.reg.r12_intra_avail {
            self.evict_reg_if_live(fid, ARM_R12_IDX, None);
        }
        if self.reg.r0_r1_intra_avail {
            self.evict_reg_if_live(fid, ARM_R1_IDX, None);
            self.evict_reg_if_live(fid, ARM_R0_IDX, None);
        }
    }

    pub(super) fn flush_regs_to_ram(&mut self, fid: u32) {
        self.reg.flush_pending_frees();
        for i in 0..ARM_REG_POOL.len() {
            if let Some(vid) = self.reg.reg_owner[i].take()
                && let Some(c) = self.reg.val_to_reg.remove(&vid)
                && !c.in_ram
                && !self.reg.is_local_dead_at(vid, self.reg.cur_inst_idx)
            {
                let addr = self.val_loc(fid, vid);
                let src = ARM_REG_POOL[c.reg_idx as usize];
                self.emit_store_reg(src, addr, c.sz);
            }
        }
    }

    /// Returns `true` if `val`'s storage (its `fn_val_regs` register, its aliased `fn_slot_regs`
    /// register when defined by `LoadLocal` in `insts`, or its RAM spill slot) may be clobbered
    /// by any instruction in `insts[start..end]` — including AAPCS caller-saved `r12` clobbers
    /// across calls / inline asm (#681).
    pub(super) fn is_val_clobbered_between(
        &self,
        fid: u32,
        insts: &[IrInst],
        val: ValueId,
        start: usize,
        end: usize,
    ) -> bool {
        let val_reg = self.fn_val_regs.get(&val).copied();
        let val_slot = insts[..start].iter().find_map(|inst| match inst {
            IrInst::LoadLocal { dst, slot, .. } if *dst == val => Some(*slot),
            _ => None,
        });
        let val_slot_reg = val_slot.and_then(|s| self.fn_slot_regs.get(&s).copied());
        let val_addr = self.layout.val_addrs.get(&(fid, val)).copied();
        let val_sz = u32::from(self.val_size(fid, val));
        let uses_r12 = val_reg == Some("r12") || val_slot_reg == Some("r12");

        for mid in &insts[start..end] {
            if uses_r12 && Self::inst_clobbers_r12(mid) {
                return true;
            }
            if let IrInst::StoreLocal { slot: s2, .. } = mid {
                let s2_reg = self.fn_slot_regs.get(s2).copied();
                if Some(*s2) == val_slot
                    || (val_reg.is_some() && s2_reg == val_reg)
                    || (val_slot_reg.is_some() && s2_reg == val_slot_reg)
                {
                    return true;
                }
            }
            if let Some(d) = mid.dst() {
                let d_reg = self.fn_val_regs.get(&d).copied();
                if d_reg.is_some() && (d_reg == val_reg || d_reg == val_slot_reg) {
                    return true;
                }
                if val_reg.is_none()
                    && val_slot_reg.is_none()
                    && let (Some(va), Some(da)) =
                        (val_addr, self.layout.val_addrs.get(&(fid, d)).copied())
                {
                    let dsz = u32::from(self.val_size(fid, d));
                    if da < va + val_sz && va < da + dsz {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn inst_clobbers_r12(inst: &IrInst) -> bool {
        match inst {
            IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateTransition { .. }
            | IrInst::StateDispatch { .. } => true,
            IrInst::BinOp {
                op: IrBinOp::Div,
                ty: IrType::Fixed { base, frac_bits },
                ..
            } if *frac_bits > 0 && base.byte_size() == 4 => true,
            IrInst::InlineAsm(asm) => asm.clobbers.as_ref().is_none_or(|cs| {
                cs.iter()
                    .map(String::as_str)
                    .chain(asm.inputs.iter().map(|(r, _, _)| r.as_str()))
                    .chain(asm.outputs.iter().map(|(r, _, _)| r.as_str()))
                    .chain(asm.dst.iter().map(|(r, _, _)| r.as_str()))
                    .any(|r| r == "r12")
            }),
            _ => false,
        }
    }

    /// Collects single-use block-local constant-offset address computations (`FieldAddr`,
    /// constant `IndexAddr`, or `Add(base, const_off)` with `0 <= off <= 4095`) whose sole
    /// use is a scalar `LoadPtr`/`StorePtr` in the same basic block, so codegen folds them
    /// directly into `ldr*/str* rD, [rBase, #off]` with zero address arithmetic or spills (#299).
    pub(super) fn compute_deferred_off_addrs(
        &self,
        fid: u32,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
    ) -> HashMap<ValueId, (ValueId, u32)> {
        // Pass 1: collect all constant-offset address defs (`FieldAddr`, const `IndexAddr`,
        // `Add(base, const_off)`) and flatten chained offsets (`Add(FieldAddr(r4, 1024), 4)`
        // -> `(r4, 1028)`) within Thumb-2's 12-bit `[rn, #0..4095]` range (#768).
        let mut raw_cands: Vec<(usize, ValueId, ValueId, u32)> = Vec::new();
        let mut flat: HashMap<ValueId, (ValueId, u32, usize)> = HashMap::new();
        for (idx_i, inst) in insts.iter().enumerate() {
            let cand: Option<(ValueId, ValueId, u32)> = match inst {
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } if *byte_offset <= 4095 => Some((*dst, *base, u32::from(*byte_offset))),
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => self
                    .fn_consts
                    .get(index)
                    .and_then(|&(k, _)| k.checked_mul(u32::from(*elem_size)))
                    .filter(|&off| off <= 4095)
                    .map(|off| (*dst, *base, off)),
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    lhs,
                    rhs,
                    ..
                } => {
                    if let Some(&(off, _)) = self.fn_consts.get(rhs)
                        && off <= 4095
                    {
                        Some((*dst, *lhs, off))
                    } else if let Some(&(off, _)) = self.fn_consts.get(lhs)
                        && off <= 4095
                    {
                        Some((*dst, *rhs, off))
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some((dst, base, off)) = cand {
                let (root_base, root_off, root_def_i) = if let Some(&(rb, roff, rdef)) =
                    flat.get(&base)
                    && let Some(sum) = roff.checked_add(off)
                    && sum <= 4095
                {
                    (rb, sum, rdef)
                } else {
                    (base, off, idx_i)
                };
                flat.insert(dst, (root_base, root_off, root_def_i));
                raw_cands.push((idx_i, dst, root_base, root_off));
            }
        }
        // Pass 2 (reverse order so children are deferred before their parent base):
        // allow a parent offset to defer when every use is either a scalar LoadPtr/StorePtr
        // or a child offset that was itself deferred onto the same flattened root.
        let mut out: HashMap<ValueId, (ValueId, u32)> = HashMap::new();
        for &(idx_i, dst, root_base, root_off) in raw_cands.iter().rev() {
            let Some(&tot) = total_uses.get(&dst) else {
                continue;
            };
            if tot == 0 {
                continue;
            }
            let (_, _, root_def_i) = flat[&dst];
            let mut bb_ok_uses = 0usize;
            let mut last_use_idx = idx_i;
            let mut bad = false;
            for (j, later) in insts[idx_i + 1..].iter().enumerate() {
                match later {
                    IrInst::LoadPtr { addr, ty, .. }
                        if *addr == dst && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        bb_ok_uses += 1;
                        last_use_idx = idx_i + 1 + j;
                    }
                    IrInst::StorePtr { addr, val, ty, .. }
                        if *addr == dst
                            && *val != dst
                            && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        bb_ok_uses += 1;
                        last_use_idx = idx_i + 1 + j;
                    }
                    other => {
                        let mut uses_dst = 0usize;
                        other.for_each_use(|u| {
                            if u == dst {
                                uses_dst += 1;
                            }
                        });
                        if uses_dst > 0 {
                            if uses_dst == 1 && other.dst().is_some_and(|cd| out.contains_key(&cd))
                            {
                                bb_ok_uses += 1;
                                last_use_idx = idx_i + 1 + j;
                            } else {
                                bad = true;
                            }
                        }
                    }
                }
            }
            if bad || bb_ok_uses != tot {
                continue;
            }
            let u_i = last_use_idx;
            // Ensure `root_base` is not clobbered between `root_def_i + 1` and `u_i`.
            if !self.is_val_clobbered_between(fid, insts, root_base, root_def_i + 1, u_i) {
                out.insert(dst, (root_base, root_off));
            }
        }
        out
    }

    pub(super) fn compute_deferred_index_addrs(
        &self,
        fid: u32,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
        deferred_off_addrs: &HashMap<ValueId, (ValueId, u32)>,
    ) -> HashMap<ValueId, (ValueId, ValueId, u32)> {
        let mut deferred_index_addrs: HashMap<ValueId, (ValueId, ValueId, u32)> = HashMap::new();
        for (idx_i, inst) in insts.iter().enumerate() {
            if let IrInst::IndexAddr {
                dst: idx_dst,
                base,
                index,
                elem_size,
                ..
            } = inst
                && !deferred_off_addrs.contains_key(idx_dst)
                && matches!(*elem_size, 1 | 2 | 4)
                && let Some(&tot) = total_uses.get(idx_dst)
                && tot >= 1
            {
                let mut bb_mem_uses = 0usize;
                let mut last_use_i = idx_i;
                let mut bad_use = false;
                for (j, later) in insts[idx_i + 1..].iter().enumerate() {
                    let abs_j = idx_i + 1 + j;
                    match later {
                        IrInst::LoadPtr { addr, ty, .. }
                            if *addr == *idx_dst
                                && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                        {
                            bb_mem_uses += 1;
                            last_use_i = abs_j;
                        }
                        IrInst::StorePtr { addr, val, ty, .. }
                            if *addr == *idx_dst
                                && *val != *idx_dst
                                && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                        {
                            bb_mem_uses += 1;
                            last_use_i = abs_j;
                        }
                        other => {
                            other.for_each_use(|u| {
                                if u == *idx_dst {
                                    bad_use = true;
                                }
                            });
                        }
                    }
                }
                if !bad_use && bb_mem_uses == tot {
                    let clobbered =
                        self.is_val_clobbered_between(fid, insts, *base, idx_i + 1, last_use_i)
                            || self.is_val_clobbered_between(
                                fid,
                                insts,
                                *index,
                                idx_i + 1,
                                last_use_i,
                            );
                    if !clobbered {
                        deferred_index_addrs
                            .insert(*idx_dst, (*base, *index, elem_size.trailing_zeros()));
                    }
                }
            }
        }
        deferred_index_addrs
    }

    /// Collects single-use block-local constant shifts (`x << k` / `x >> k`, `1 <= k <= 31`)
    /// whose sole use is as the LHS of a 32-bit `Sub(shift_dst, y)` in the same BB, so codegen
    /// skips the shift and emits a single 1-cycle `rsb rD, rY, rX, lsl/lsr/asr #k` (#300).
    pub(super) fn compute_deferred_rsb_shifts(
        &self,
        fid: u32,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
    ) -> HashMap<ValueId, (ValueId, &'static str, u32)> {
        let mut out = HashMap::new();
        for (idx_i, inst) in insts.iter().enumerate() {
            let IrInst::BinOp {
                dst: sh_dst,
                op: op @ (IrBinOp::Shl | IrBinOp::Shr),
                ty,
                lhs,
                rhs,
                ..
            } = inst
            else {
                continue;
            };
            if type_size(self.program, ty) != 4 {
                continue;
            }
            let Some(&(k, _)) = self.fn_consts.get(rhs) else {
                continue;
            };
            if !(1..=31).contains(&k) {
                continue;
            }
            if total_uses.get(sh_dst).copied().unwrap_or(0) != 1 {
                continue;
            }
            let sh_mn = match (op, ty) {
                (IrBinOp::Shl, _) => "lsl",
                (
                    IrBinOp::Shr,
                    aun_ir::IrType::Int(aun_ir::IntType::I32)
                    | aun_ir::IrType::Fixed {
                        base: aun_ir::IntType::I32,
                        ..
                    },
                ) => "asr",
                (IrBinOp::Shr, _) => "lsr",
                _ => continue,
            };
            let mut sub_idx = None;
            let mut bad = false;
            for (j, later) in insts[idx_i + 1..].iter().enumerate() {
                match later {
                    IrInst::BinOp {
                        op: IrBinOp::Sub,
                        ty: sub_ty,
                        lhs: s_lhs,
                        rhs: s_rhs,
                        ..
                    } if *s_lhs == *sh_dst
                        && *s_rhs != *sh_dst
                        && type_size(self.program, sub_ty) == 4 =>
                    {
                        sub_idx = Some(idx_i + 1 + j);
                    }
                    other => {
                        other.for_each_use(|u| {
                            if u == *sh_dst {
                                bad = true;
                            }
                        });
                    }
                }
            }
            let Some(u_i) = sub_idx else { continue };
            if bad {
                continue;
            }
            // Ensure `lhs` is not clobbered between `idx_i` and `u_i`.
            if !self.is_val_clobbered_between(fid, insts, *lhs, idx_i + 1, u_i) {
                out.insert(*sh_dst, (*lhs, sh_mn, k));
            }
        }
        out
    }

    /// Computes a per-BB bitmask of pool register indices (`0..10`) whose cross-block
    /// assigned `LocalSlot` or `ValueId` is live-in, live-out, or touched in that block (#305).
    ///
    /// Callee-saved registers (and `r12`) assigned to cross-block variables that are dead
    /// throughout a given basic block become available for intra-block allocation in that block
    /// with zero extra prologue/epilogue cost.
    #[allow(clippy::type_complexity)]
    pub(super) fn compute_bb_cb_live_masks(
        &self,
        func: &IrFunction,
        phi_copies: &PhiCopyMap,
    ) -> (Vec<u16>, Vec<Vec<(usize, u16)>>, Vec<Vec<(usize, u16)>>) {
        let reg_to_pool =
            |r: &str| -> Option<u8> { ARM_REG_POOL.iter().position(|&p| p == r).map(|p| p as u8) };
        let slot_pool: HashMap<SlotId, u8> = self
            .fn_slot_regs
            .iter()
            .filter_map(|(&s, &r)| reg_to_pool(r).map(|p| (s, p)))
            .collect();
        let val_pool: HashMap<ValueId, u8> = self
            .fn_val_regs
            .iter()
            .filter_map(|(&v, &r)| reg_to_pool(r).map(|p| (v, p)))
            .collect();
        let ev = aun_ir::regalloc::compute_bb_cb_live_events(
            func,
            phi_copies,
            &slot_pool,
            &val_pool,
            ARM_CALLEE_SAVED_COUNT,
        );
        (ev.entry_masks, ev.activate_at, ev.deactivate_at)
    }

    /// Allocates and pins a pool register for a shared-pointer cluster (#305).
    /// Evicts a non-pinned dirty register if all pool registers are currently busy.
    pub(super) fn alloc_cluster_ptr_reg(&mut self, fid: u32) -> Option<u8> {
        // Never place a cluster pointer in any register reserved by cross-block regalloc
        // anywhere in this BB (`bb_cb_any_mask`), since a later load/def in the cluster can
        // write directly into its `fn_val_regs` home register and clobber the base (#616).
        let avoid = self.reg.inst_read_mask | self.reg.pending_free_mask | self.reg.bb_cb_any_mask;
        if let Some(reg_idx) = self.reg.alloc_reg_avoiding(avoid) {
            self.reg.fn_used_mask |= 1 << reg_idx;
            self.reg.cluster_pin_mask |= 1 << reg_idx;
            return Some(reg_idx);
        }
        // Evict any non-pinned, non-cb pool register to make room for the shared base pointer.
        let pinned = avoid | self.reg.cluster_pin_mask;
        let mut cand: Option<usize> = None;
        for idx in [ARM_R3_IDX, ARM_R2_IDX] {
            if (self.reg.bb_cb_any_mask & (1 << idx)) == 0 && (pinned & (1 << idx)) == 0 {
                cand = Some(idx);
                break;
            }
        }
        if cand.is_none() && self.reg.r12_intra_avail && (pinned & (1 << ARM_R12_IDX)) == 0 {
            cand = Some(ARM_R12_IDX);
        }
        if cand.is_none() {
            for idx in 0..self.reg.pool_len {
                if (self.reg.bb_cb_any_mask & (1 << idx)) == 0 && (pinned & (1 << idx)) == 0 {
                    cand = Some(idx);
                    break;
                }
            }
        }
        if cand.is_none() {
            // `add ptr_r, base_r, idx_r` reads sources before writing `ptr_r`, so spilling
            // and reusing an operand reg is safe when no other non-cluster reg is free.
            for idx in [ARM_R3_IDX, ARM_R2_IDX] {
                if (self.reg.bb_cb_any_mask & (1 << idx)) == 0
                    && (self.reg.cluster_pin_mask & (1 << idx)) == 0
                {
                    cand = Some(idx);
                    break;
                }
            }
        }
        let idx = cand?;
        self.evict_reg_if_live(fid, idx, None);
        self.reg.fn_used_mask |= 1 << idx;
        self.reg.cluster_pin_mask |= 1 << idx;
        Some(idx as u8)
    }

    /// Plans BB-local shared-pointer clusters for (#305):
    /// - Pattern A: contiguous static arrays indexed by the same `(index, shift)` whose
    ///   addresses span `<= 4095` bytes (e.g. `BUS_L[n]`, `BUS_R[n]`, `BUS_M[n]`, `BUS_S[n]`).
    /// - Pattern B: immediate-offset base+disp loads/stores on the same `(base, root_idx, shift)`
    ///   with constant index/byte displacements in `0..=4095` (e.g. `PCM[b0+0..3]`).
    pub(super) fn compute_shared_ptr_clusters(
        &self,
        fid: u32,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
        fn_val_global: &HashMap<ValueId, u32>,
        le16_skip: &HashSet<usize>,
        le16_emit: &HashMap<usize, super::le16::CoalescedLe16>,
    ) -> SharedPtrPlan {
        let mut plan = SharedPtrPlan::default();
        if insts.len() < 3 {
            return plan;
        }
        let is_barrier = |inst: &IrInst| -> bool {
            match inst {
                IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::InlineAsm(_)
                | IrInst::StateTransition { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::BinOp {
                    op: IrBinOp::Rem, ..
                } => true,
                IrInst::BinOp {
                    op: IrBinOp::Div,
                    ty: IrType::Fixed { base, frac_bits },
                    ..
                } if *frac_bits > 0 && base.byte_size() == 4 => true,
                _ => false,
            }
        };

        // Trace 32-bit additive constant offsets within this BB: `v = root + delta`.
        let mut off_map: HashMap<ValueId, (ValueId, u32)> = HashMap::new();
        let mut off_def_inst: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in insts.iter().enumerate() {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } = inst
                && type_size(self.program, ty) == 4
            {
                let pair = if let Some(&(c, _)) = self.fn_consts.get(rhs) {
                    Some((*lhs, c))
                } else if let Some(&(c, _)) = self.fn_consts.get(lhs) {
                    Some((*rhs, c))
                } else {
                    None
                };
                if let Some((src, c)) = pair
                    && self.val_size(fid, src) == 4
                {
                    let (root, prev_c) = off_map.get(&src).copied().unwrap_or((src, 0));
                    if let Some(sum) = prev_c.checked_add(c) {
                        off_map.insert(*dst, (root, sum));
                        off_def_inst.insert(*dst, ii);
                    }
                }
            }
        }

        // Collect all BB-local scalar `IndexAddr` instructions whose sole uses are scalar
        // `LoadPtr`/`StorePtr` in this BB.
        struct IdxInfo {
            inst_idx: usize,
            dst: ValueId,
            base: ValueId,
            index: ValueId,
            elem_size: u16,
            mem_insts: Vec<usize>,
        }
        let mut idx_infos: Vec<IdxInfo> = Vec::new();
        for (ii, inst) in insts.iter().enumerate() {
            if le16_skip.contains(&ii) {
                continue;
            }
            let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } = inst
            else {
                continue;
            };
            if !matches!(*elem_size, 1 | 2 | 4) {
                continue;
            }
            let Some(&tot) = total_uses.get(dst) else {
                continue;
            };
            if tot == 0 {
                continue;
            }
            let mut mem_insts = Vec::new();
            let mut bad = false;
            for (j, later) in insts[ii + 1..].iter().enumerate() {
                let abs_j = ii + 1 + j;
                if le16_skip.contains(&abs_j) {
                    continue;
                }
                match later {
                    IrInst::LoadPtr { addr, ty, .. }
                        if *addr == *dst && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        mem_insts.push(abs_j);
                    }
                    IrInst::StorePtr { addr, val, ty, .. }
                        if *addr == *dst
                            && *val != *dst
                            && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        mem_insts.push(abs_j);
                    }
                    other => {
                        other.for_each_use(|u| {
                            if u == *dst {
                                bad = true;
                            }
                        });
                    }
                }
            }
            if !bad && mem_insts.len() == tot {
                idx_infos.push(IdxInfo {
                    inst_idx: ii,
                    dst: *dst,
                    base: *base,
                    index: *index,
                    elem_size: *elem_size,
                    mem_insts,
                });
            }
        }

        let mut claimed_idx_dsts: HashSet<ValueId> = HashSet::new();

        // Pattern A: Contiguous static arrays sharing `(index, elem_size)` within 4095 bytes.
        let mut static_groups: HashMap<(ValueId, u16), Vec<(usize, u32)>> = HashMap::new();
        for (k, info) in idx_infos.iter().enumerate() {
            if let Some(&gid) = fn_val_global.get(&info.base)
                && let Some(&GlobalLoc::Ram(g_addr)) = self.layout.global_locs.get(&(gid as usize))
            {
                static_groups
                    .entry((info.index, info.elem_size))
                    .or_default()
                    .push((k, g_addr));
            }
        }
        let mut sorted_static_keys: Vec<(ValueId, u16)> = static_groups.keys().copied().collect();
        sorted_static_keys.sort();
        for key in sorted_static_keys {
            let group = &static_groups[&key];
            let mut distinct_addrs: Vec<u32> = group.iter().map(|&(_, a)| a).collect();
            distinct_addrs.sort_unstable();
            distinct_addrs.dedup();
            if distinct_addrs.len() < 2 {
                continue;
            }
            let min_addr = distinct_addrs[0];
            let max_addr = *distinct_addrs.last().unwrap();
            if max_addr - min_addr > 4095 {
                continue;
            }
            let mut first_mem = usize::MAX;
            let mut last_mem = 0usize;
            let mut total_mem_ops = 0usize;
            for &(k, _) in group {
                for &mi in &idx_infos[k].mem_insts {
                    first_mem = first_mem.min(mi);
                    last_mem = last_mem.max(mi);
                    total_mem_ops += 1;
                }
            }
            if first_mem >= last_mem || insts[first_mem..=last_mem].iter().any(is_barrier) {
                continue;
            }
            let min_base_val = group
                .iter()
                .find(|&&(_, a)| a == min_addr)
                .map(|&(k, _)| idx_infos[k].base)
                .unwrap();
            let cid = plan.clusters.len() as u32;
            plan.clusters.push(SharedPtrCluster {
                base: SharedPtrBase::StaticAddr {
                    addr: min_addr,
                    base_val: min_base_val,
                },
                index: key.0,
                shift: key.1.trailing_zeros(),
                total_uses: total_mem_ops,
            });
            for &(k, g_addr) in group {
                let info = &idx_infos[k];
                claimed_idx_dsts.insert(info.dst);
                plan.skip_insts.insert(info.inst_idx);
                let disp = g_addr - min_addr;
                for &mi in &info.mem_insts {
                    plan.mem_ops.insert(mi, (cid, disp));
                }
            }
        }

        // Pattern B: Immediate-offset base+disp clusters `(base, root_idx, elem_size)` (e.g. PCM[b0+0..3]).
        let mut disp_groups: HashMap<(ValueId, ValueId, u16), Vec<(usize, u32)>> = HashMap::new();
        for (k, info) in idx_infos.iter().enumerate() {
            if claimed_idx_dsts.contains(&info.dst) || self.val_size(fid, info.index) != 4 {
                continue;
            }
            let (root_idx, delta) = off_map.get(&info.index).copied().unwrap_or((info.index, 0));
            if let Some(byte_disp) = delta.checked_mul(u32::from(info.elem_size))
                && byte_disp <= 4095
            {
                disp_groups
                    .entry((info.base, root_idx, info.elem_size))
                    .or_default()
                    .push((k, byte_disp));
            }
        }
        let mut sorted_disp_keys: Vec<(ValueId, ValueId, u16)> =
            disp_groups.keys().copied().collect();
        sorted_disp_keys.sort();
        for key in sorted_disp_keys {
            let group = &disp_groups[&key];
            let mut distinct_disps: Vec<u32> = group.iter().map(|&(_, d)| d).collect();
            distinct_disps.sort_unstable();
            distinct_disps.dedup();
            if distinct_disps.len() < 2 {
                continue;
            }
            let mut first_mem = usize::MAX;
            let mut last_mem = 0usize;
            let mut total_mem_ops = 0usize;
            for &(k, _) in group {
                for &mi in &idx_infos[k].mem_insts {
                    first_mem = first_mem.min(mi);
                    last_mem = last_mem.max(mi);
                    total_mem_ops += 1;
                }
            }
            if first_mem >= last_mem || insts[first_mem..=last_mem].iter().any(is_barrier) {
                continue;
            }
            let cid = plan.clusters.len() as u32;
            plan.clusters.push(SharedPtrCluster {
                base: SharedPtrBase::Val(key.0),
                index: key.1,
                shift: key.2.trailing_zeros(),
                total_uses: total_mem_ops,
            });
            for &(k, byte_disp) in group {
                let info = &idx_infos[k];
                claimed_idx_dsts.insert(info.dst);
                plan.skip_insts.insert(info.inst_idx);
                // If `info.index` was a single-use `root_idx + delta` Add in this BB, skip it too.
                if info.index != key.1
                    && total_uses.get(&info.index).copied() == Some(1)
                    && let Some(&add_ii) = off_def_inst.get(&info.index)
                {
                    plan.skip_insts.insert(add_ii);
                }
                for &mi in &info.mem_insts {
                    plan.mem_ops.insert(mi, (cid, byte_disp));
                }
            }
        }

        // Pattern C: Coalesced LE16 loads sharing `(base, root_idx)` with constant byte
        // displacements `<= 4095` (e.g. `ldrsh rX, [r12, #0/#2/#4/#6]`) (#321).
        if le16_emit.len() >= 2 {
            type Le16GroupMap = HashMap<(ValueId, ValueId), Vec<(usize, u32, ValueId)>>;
            let mut le_groups: Le16GroupMap = HashMap::new();
            for (&emit_i, le) in le16_emit {
                if self.val_size(fid, le.index) != 4 {
                    continue;
                }
                let (root_idx, disp) = off_map.get(&le.index).copied().unwrap_or((le.index, 0));
                if disp <= 4095 {
                    le_groups
                        .entry((le.base, root_idx))
                        .or_default()
                        .push((emit_i, disp, le.index));
                }
            }
            let mut sorted_le_keys: Vec<(ValueId, ValueId)> = le_groups.keys().copied().collect();
            sorted_le_keys.sort();
            for key in sorted_le_keys {
                let group = &le_groups[&key];
                if group.len() < 2 {
                    continue;
                }
                let first_emit = group.iter().map(|&(ei, _, _)| ei).min().unwrap();
                let last_emit = group.iter().map(|&(ei, _, _)| ei).max().unwrap();
                if insts[first_emit..=last_emit].iter().any(is_barrier) {
                    continue;
                }
                let cid = plan.clusters.len() as u32;
                plan.clusters.push(SharedPtrCluster {
                    base: SharedPtrBase::Val(key.0),
                    index: key.1,
                    shift: 0,
                    total_uses: group.len(),
                });
                for &(emit_i, disp, orig_idx) in group {
                    plan.le16_ops.insert(emit_i, (cid, disp));
                    if orig_idx != key.1
                        && let Some(&add_ii) = off_def_inst.get(&orig_idx)
                    {
                        // Skip `orig_idx = root + disp` if every use of `orig_idx` across the
                        // entire function is inside `le16_skip` (#326).
                        let tot = total_uses.get(&orig_idx).copied().unwrap_or(0);
                        let mut skipped_uses = 0usize;
                        for (ii_u, u_inst) in insts.iter().enumerate() {
                            if le16_skip.contains(&ii_u) {
                                u_inst.for_each_use(|u| {
                                    if u == orig_idx {
                                        skipped_uses += 1;
                                    }
                                });
                            }
                        }
                        if tot > 0 && skipped_uses == tot {
                            plan.skip_insts.insert(add_ii);
                        }
                    }
                }
            }
        }

        plan
    }
}

pub(super) enum SharedPtrBase {
    StaticAddr { addr: u32, base_val: ValueId },
    Val(ValueId),
}

pub(super) struct SharedPtrCluster {
    pub(super) base: SharedPtrBase,
    pub(super) index: ValueId,
    pub(super) shift: u32,
    pub(super) total_uses: usize,
}

#[derive(Default)]
pub(super) struct SharedPtrPlan {
    pub(super) clusters: Vec<SharedPtrCluster>,
    pub(super) skip_insts: HashSet<usize>,
    pub(super) mem_ops: HashMap<usize, (u32, u32)>,
    pub(super) le16_ops: HashMap<usize, (u32, u32)>,
}

impl<'a> Codegen<'a> {
    fn materialize_cluster_ptr(
        &mut self,
        fid: u32,
        cid: u32,
        plan: &SharedPtrPlan,
        active: &mut HashMap<u32, (u8, usize)>,
    ) -> Option<u8> {
        use std::fmt::Write;
        if let Some(&(r_idx, _)) = active.get(&cid) {
            return Some(r_idx);
        }
        let cluster = &plan.clusters[cid as usize];
        let base_r = match cluster.base {
            SharedPtrBase::StaticAddr { addr, base_val } => {
                if self.reg.val_to_reg.contains_key(&base_val)
                    || self.reg.alias_to_fn_reg.contains_key(&base_val)
                    || self.fn_val_regs.contains_key(&base_val)
                {
                    self.read_val_reg("r1", fid, base_val, 4, false)
                } else {
                    self.emit_mov32("r1", addr);
                    "r1"
                }
            }
            SharedPtrBase::Val(base_val) => {
                let b_sz = self.val_size(fid, base_val);
                self.read_val_reg("r1", fid, base_val, b_sz, false)
            }
        };
        let idx_sz = self.val_size(fid, cluster.index);
        let idx_r = self.read_val_reg("r0", fid, cluster.index, idx_sz, false);
        let reg_idx = self.alloc_cluster_ptr_reg(fid)?;
        let ptr_r = ARM_REG_POOL[reg_idx as usize];
        if cluster.shift == 0 {
            let _ = writeln!(self.asm, "    add {ptr_r}, {base_r}, {idx_r}");
        } else {
            let _ = writeln!(
                self.asm,
                "    add {ptr_r}, {base_r}, {idx_r}, lsl #{}",
                cluster.shift
            );
        }
        self.reg.flush_pending_frees();
        self.reg.inst_read_mask = 0;
        active.insert(cid, (reg_idx, cluster.total_uses));
        Some(reg_idx)
    }

    fn release_cluster_use(&mut self, cid: u32, active: &mut HashMap<u32, (u8, usize)>) {
        if let Some(entry) = active.get_mut(&cid) {
            entry.1 = entry.1.saturating_sub(1);
            if entry.1 == 0 {
                let r_idx = entry.0;
                active.remove(&cid);
                self.reg.cluster_pin_mask &= !(1 << r_idx);
            }
        }
    }

    /// Emits a clustered LE16 `ldrsh`/`ldrh rD, [rPtr, #disp]` (#321).
    pub(super) fn emit_shared_ptr_le16(
        &mut self,
        fid: u32,
        le: super::le16::CoalescedLe16,
        cid: u32,
        disp: u32,
        plan: &SharedPtrPlan,
        active: &mut HashMap<u32, (u8, usize)>,
    ) -> bool {
        use std::fmt::Write;
        let Some(ptr_reg_idx) = self.materialize_cluster_ptr(fid, cid, plan, active) else {
            return false;
        };
        let ptr_r = ARM_REG_POOL[ptr_reg_idx as usize];
        let dst_t = self.alloc_dst_reg(le.dst, le.dst_sz, "r0");
        let dr = dst_t.reg;
        let mn = if le.signed { "ldrsh" } else { "ldrh" };
        let _ = writeln!(self.asm, "    {mn} {dr}, [{ptr_r}, #{disp}]");
        let ext = if le.signed {
            ValExt::Full
        } else {
            ValExt::ZeroExt16
        };
        self.commit_dst_reg(dst_t, fid, le.dst, le.dst_sz, ext);
        self.release_cluster_use(cid, active);
        true
    }

    /// Emits a `LoadPtr`/`StorePtr` belonging to a `SharedPtrPlan` cluster (#305),
    /// materializing the shared base+index pointer into a pinned pool register on first use
    /// and releasing the pin on the cluster's last memory access.
    pub(super) fn emit_shared_ptr_mem_op(
        &mut self,
        fid: u32,
        inst: &IrInst,
        cid: u32,
        disp: u32,
        plan: &SharedPtrPlan,
        active: &mut HashMap<u32, (u8, usize)>,
    ) -> bool {
        use std::fmt::Write;
        let Some(ptr_reg_idx) = self.materialize_cluster_ptr(fid, cid, plan, active) else {
            return false;
        };

        let ptr_r = ARM_REG_POOL[ptr_reg_idx as usize];
        match inst {
            IrInst::LoadPtr { dst, ty, .. } => {
                let sz = type_size(self.program, ty);
                let signed = super::is_signed_ty(ty);
                let dst_t = self.alloc_dst_reg(*dst, sz, "r0");
                let dr = dst_t.reg;
                let mn = match (sz, signed) {
                    (1, true) => "ldrsb",
                    (1, false) => "ldrb",
                    (2, true) => "ldrsh",
                    (2, false) => "ldrh",
                    _ => "ldr",
                };
                let _ = writeln!(self.asm, "    {mn} {dr}, [{ptr_r}, #{disp}]");
                self.commit_dst_reg(dst_t, fid, *dst, sz, ValExt::from_load(sz, signed));
            }
            IrInst::StorePtr { val, ty, .. } => {
                let sz = type_size(self.program, ty);
                let val_r = self.read_val_reg_raw("r0", fid, *val, sz);
                let mn = match sz {
                    1 => "strb",
                    2 => "strh",
                    _ => "str",
                };
                let _ = writeln!(self.asm, "    {mn} {val_r}, [{ptr_r}, #{disp}]");
            }
            _ => return false,
        }

        if let Some(entry) = active.get_mut(&cid) {
            entry.1 = entry.1.saturating_sub(1);
            if entry.1 == 0 {
                let r_idx = entry.0;
                active.remove(&cid);
                self.reg.cluster_pin_mask &= !(1 << r_idx);
            }
        }
        true
    }

    /// Computes function-wide known upper-bit extension facts (`ValExt`) for SSA values so
    /// cross-block register reads (`fn_val_regs` / `alias_to_fn_reg`) and intra-block binops
    /// can elide redundant `uxth`/`uxtb` instructions on values already proven `<= 0xFFFF` or
    /// `<= 0xFF` (including through `ubfx`/`BitAnd`, unsigned `Shr`, small `Add`, and bounded
    /// `u8`/`u16` loop induction `Phi`s) (#316, #319, #334).
    pub(super) fn compute_fn_val_ext(&self, func: &IrFunction) -> HashMap<ValueId, ValExt> {
        aun_ir::regalloc::compute_fn_val_ext(
            self.program,
            func,
            |v| self.fn_consts.get(&v).map(|&(c, _)| c),
            |s| self.fn_slot_regs.contains_key(&s),
        )
    }

    /// Collects single-use block-local constant shifts (`x << k` / `x >> k`, `1 <= k <= 31`)
    /// whose sole use is as the shifted operand of a 32-bit `Sub` (RHS), or `Add`/`BitAnd`/
    /// `BitOr`/`BitXor` (either side) in the same BB, so codegen folds them into a single
    /// 1-cycle `sub/add/and/orr/eor rD, rN, rM, lsl/lsr/asr #k` even across intervening loads (#320).
    pub(super) fn compute_deferred_rhs_shifts(
        &self,
        fid: u32,
        insts: &[IrInst],
        total_uses: &HashMap<ValueId, usize>,
        deferred_rsb_shifts: &HashMap<ValueId, (ValueId, &'static str, u32)>,
    ) -> HashMap<ValueId, (ValueId, &'static str, u32)> {
        let mut out = HashMap::new();
        // A single Thumb-2 ALU instruction can fold at most ONE barrel-shifted operand (#685).
        // Track every consumer instruction index already claimed by `deferred_rsb_shifts` or
        // an earlier deferred shift so we never skip both operands of `Add(sh1, sh2)` / `Sub(sh1, sh2)`.
        let mut claimed_consumers: HashSet<usize> = HashSet::new();
        if !deferred_rsb_shifts.is_empty() {
            for (ci, inst) in insts.iter().enumerate() {
                let mut uses_rsb = false;
                inst.for_each_use(|u| {
                    if deferred_rsb_shifts.contains_key(&u) {
                        uses_rsb = true;
                    }
                });
                if uses_rsb {
                    claimed_consumers.insert(ci);
                }
            }
        }
        for (idx_i, inst) in insts.iter().enumerate() {
            let IrInst::BinOp {
                dst: sh_dst,
                op: op @ (IrBinOp::Shl | IrBinOp::Shr),
                ty,
                lhs,
                rhs,
                ..
            } = inst
            else {
                continue;
            };
            if deferred_rsb_shifts.contains_key(sh_dst) || type_size(self.program, ty) != 4 {
                continue;
            }
            let Some(&(k, _)) = self.fn_consts.get(rhs) else {
                continue;
            };
            if !(1..=31).contains(&k) || total_uses.get(sh_dst).copied().unwrap_or(0) != 1 {
                continue;
            }
            let sh_mn = match (op, ty) {
                (IrBinOp::Shl, _) => "lsl",
                (
                    IrBinOp::Shr,
                    aun_ir::IrType::Int(aun_ir::IntType::I32)
                    | aun_ir::IrType::Fixed {
                        base: aun_ir::IntType::I32,
                        ..
                    },
                ) => "asr",
                (IrBinOp::Shr, _) => "lsr",
                _ => continue,
            };
            let mut use_idx = None;
            let mut bad = false;
            for (j, later) in insts[idx_i + 1..].iter().enumerate() {
                match later {
                    IrInst::BinOp {
                        op: IrBinOp::Sub,
                        ty: d_ty,
                        lhs: d_lhs,
                        rhs: d_rhs,
                        ..
                    } if *d_rhs == *sh_dst
                        && *d_lhs != *sh_dst
                        && type_size(self.program, d_ty) == 4 =>
                    {
                        use_idx = Some(idx_i + 1 + j);
                    }
                    IrInst::BinOp {
                        op: IrBinOp::Add | IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor,
                        ty: d_ty,
                        lhs: d_lhs,
                        rhs: d_rhs,
                        ..
                    } if (*d_rhs == *sh_dst || *d_lhs == *sh_dst)
                        && *d_lhs != *d_rhs
                        && type_size(self.program, d_ty) == 4 =>
                    {
                        use_idx = Some(idx_i + 1 + j);
                    }
                    other => {
                        other.for_each_use(|u| {
                            if u == *sh_dst {
                                bad = true;
                            }
                        });
                    }
                }
            }
            let Some(u_i) = use_idx else { continue };
            if bad || claimed_consumers.contains(&u_i) {
                continue;
            }
            if !self.is_val_clobbered_between(fid, insts, *lhs, idx_i + 1, u_i) {
                claimed_consumers.insert(u_i);
                out.insert(*sh_dst, (*lhs, sh_mn, k));
            }
        }
        out
    }

    /// Commits a scalar `asm!` `dst` output through `alloc_dst_reg` so intra-block values can
    /// reuse dead callee-saved registers instead of unconditionally spilling to `[r9]` (#371).
    pub(super) fn emit_inline_asm_dst(&mut self, reg: &str, fid: u32, dst_v: ValueId, sz: u16) {
        if matches!(sz, 1 | 2 | 4)
            && (self.fn_val_regs.contains_key(&dst_v)
                || self.reg.local_rem.contains_key(&dst_v)
                || self.reg.bb_uses.get(&dst_v).copied().unwrap_or(0) > 0)
        {
            let dst_t = self.alloc_dst_reg(dst_v, sz, "r0");
            if dst_t.reg != reg {
                self.asm
                    .push_str(&format!("    mov {}, {reg}\n", dst_t.reg));
            }
            self.commit_dst_reg(dst_t, fid, dst_v, sz, ValExt::Unknown);
            return;
        }
        self.emit_store_val(reg, fid, dst_v, sz);
    }
}

pub(super) fn prepare_arm_mir(
    program: &aun_ir::IrProgram,
    opts: &super::CompileOptions,
) -> aun_ir::pipeline::PreparedIr {
    let prep = aun_ir::pipeline::PrepareOptions::from_checks(
        opts.release,
        opts.check_overflow,
        opts.check_bounds,
        opts.check_transitions,
        opts.check_bank,
        opts.check_asserts,
        opts.check_range,
    );
    aun_ir::pipeline::prepare(program, aun_ir::TargetArch::Arm, &prep)
}

/// Runs post-layout static cluster OSR and, when adjacent static arrays coalesce into a single
/// pointer IV (freeing pointer-IV budget), re-runs loop index OSR so remaining arrays (such as
/// `VOICE_OSC[n]` in `render_voice_mix_ramp`) also become post-increment pointer IVs (#756).
pub(super) fn run_post_layout_arm_osr(
    prog: &mut aun_ir::IrProgram,
    ram_addrs: &HashMap<u32, u32>,
) -> bool {
    if !aun_ir::cluster_osr::osr_adjacent_static_clusters(
        prog,
        ram_addrs,
        4095,
        aun_ir::IntType::U32,
    ) {
        return false;
    }
    let globals = prog.globals.clone();
    for f in &mut prog.functions {
        aun_ir::loop_opt::reduce_loop_index_addrs_with_config(f, &globals, true, 4, 3, true);
        aun_ir::schedule::hoist_butterfly_pairs(f);
    }
    true
}
