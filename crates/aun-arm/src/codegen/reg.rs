use super::{Codegen, ValueId};
use crate::layout::type_size;
use aun_ir::{IrBinOp, IrInst};
use std::collections::HashMap;

/// Pool of registers available for register allocation:
/// - `0..7` (`r4..r8, r10, r11`): callee-saved, eligible for both cross-block (`cb_alloc`)
///   and intra-block allocation; pushed/popped in prologue/epilogue when used.
/// - `7..9` (`r3`, `r2`): caller-saved intra-block temporaries (#278), zero prologue cost,
///   flushed to `[r9]` before calls/asm/byte-copy loops (and `r2` evicted before `r2`-using ops).
pub(super) const ARM_CALLEE_SAVED_COUNT: usize = 7;
pub(super) const ARM_R3_IDX: usize = 7;
pub(super) const ARM_R2_IDX: usize = 8;
pub(super) const ARM_R12_IDX: usize = 9;
pub(super) const ARM_REG_POOL: [&str; 10] = [
    "r4", "r5", "r6", "r7", "r8", "r10", "r11", "r3", "r2", "r12",
];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ValExt {
    Unknown,
    ZeroExt8,
    SignExt8,
    ZeroExt16,
    SignExt16,
    Full,
}

impl ValExt {
    pub(super) fn from_load(sz: u16, signed: bool) -> Self {
        match (sz, signed) {
            (1, false) => Self::ZeroExt8,
            (1, true) => Self::SignExt8,
            (2, false) => Self::ZeroExt16,
            (2, true) => Self::SignExt16,
            _ => Self::Full,
        }
    }

    pub(super) fn from_const_u32(v: u32, sz: u16) -> Self {
        match sz {
            1 => Self::ZeroExt8,
            2 => Self::ZeroExt16,
            _ => {
                if v <= 0xFF {
                    Self::ZeroExt8
                } else if v <= 0xFFFF {
                    Self::ZeroExt16
                } else {
                    Self::Full
                }
            }
        }
    }

    pub(super) fn satisfies(self, sz: u16, signed: bool) -> bool {
        match (sz, signed) {
            (1, false) => self == Self::ZeroExt8,
            (1, true) => self == Self::SignExt8,
            (2, false) => matches!(self, Self::ZeroExt16 | Self::ZeroExt8),
            (2, true) => matches!(self, Self::SignExt16 | Self::SignExt8 | Self::ZeroExt8),
            _ => true,
        }
    }
}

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
    /// Currently held ValueId per pool register (0..7 callee-saved, 7..9 caller-saved r3/r2, 9 r12).
    pub(super) reg_owner: [Option<ValueId>; 10],
    /// Active callee-saved pool size (4 for ISR using already-saved r4-r7; 7 for normal functions).
    pub(super) pool_len: usize,
    /// Bitmask of callee-saved pool indices (0..7) reserved for function-wide cross-block regalloc (#270).
    pub(super) cb_pool_mask: u16,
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
}

impl BlockRegState {
    pub(super) fn reset_block(&mut self) {
        self.local_rem.clear();
        self.bb_uses.clear();
        self.val_to_reg.clear();
        self.alias_to_fn_reg.clear();
        self.reg_owner = [None; 10];
        self.r12_intra_avail = false;
        self.cur_inst_idx = 0;
        self.val_use_pos.clear();
        self.inst_read_mask = 0;
        self.pending_free_mask = 0;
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
        let pinned = self.inst_read_mask | self.pending_free_mask;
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
            consider(idx);
        }
        if self.r12_intra_avail {
            consider(ARM_R12_IDX);
        }
        for idx in 0..self.pool_len {
            if (self.cb_pool_mask & (1 << idx)) == 0 {
                consider(idx);
            }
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

    pub(super) fn alloc_reg(&mut self) -> Option<u8> {
        self.alloc_reg_avoiding(0)
    }

    pub(super) fn alloc_reg_avoiding(&mut self, avoid_mask: u16) -> Option<u8> {
        // Prefer caller-saved intra-block regs (r3, r2, and r12 when free) first:
        // zero prologue push/pop cost (#278, #293).
        for i in [ARM_R3_IDX, ARM_R2_IDX] {
            if (avoid_mask & (1 << i)) == 0 && self.reg_owner[i].is_none() {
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
        // Evict a read-through cached value that already lives in RAM (0-cost eviction).
        for i in [ARM_R3_IDX, ARM_R2_IDX] {
            if (avoid_mask & (1 << i)) == 0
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
        None
    }
}

impl<'a> Codegen<'a> {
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
            {
                let addr = self.val_addr(fid, vid);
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
    }

    pub(super) fn flush_regs_to_ram(&mut self, fid: u32) {
        self.reg.flush_pending_frees();
        for i in 0..ARM_REG_POOL.len() {
            if let Some(vid) = self.reg.reg_owner[i].take()
                && let Some(c) = self.reg.val_to_reg.remove(&vid)
                && !c.in_ram
            {
                let addr = self.val_addr(fid, vid);
                let src = ARM_REG_POOL[c.reg_idx as usize];
                self.emit_store_reg(src, addr, c.sz);
            }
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
        let mut out = HashMap::new();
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
            let Some((dst, base, off)) = cand else {
                continue;
            };
            if total_uses.get(&dst).copied().unwrap_or(0) != 1 {
                continue;
            }
            let mut use_idx = None;
            let mut bad = false;
            for (j, later) in insts[idx_i + 1..].iter().enumerate() {
                match later {
                    IrInst::LoadPtr { addr, ty, .. }
                        if *addr == dst && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        use_idx = Some(idx_i + 1 + j);
                    }
                    IrInst::StorePtr { addr, val, ty, .. }
                        if *addr == dst
                            && *val != dst
                            && matches!(type_size(self.program, ty), 1 | 2 | 4) =>
                    {
                        use_idx = Some(idx_i + 1 + j);
                    }
                    other => {
                        other.for_each_use(|u| {
                            if u == dst {
                                bad = true;
                            }
                        });
                    }
                }
            }
            let Some(u_i) = use_idx else { continue };
            if bad {
                continue;
            }
            // Ensure `base` is not clobbered between `idx_i` and `u_i`.
            let base_reg = self.fn_val_regs.get(&base).copied();
            let base_addr = self.layout.val_addrs.get(&(fid, base)).copied();
            let base_sz = u32::from(self.val_size(fid, base));
            let mut clobbered = false;
            for mid in &insts[idx_i + 1..u_i] {
                if let Some(d) = mid.dst() {
                    let d_reg = self.fn_val_regs.get(&d).copied();
                    if d_reg.is_some() && d_reg == base_reg {
                        clobbered = true;
                        break;
                    }
                    if base_reg.is_none()
                        && let (Some(ba), Some(da)) =
                            (base_addr, self.layout.val_addrs.get(&(fid, d)).copied())
                    {
                        let dsz = u32::from(self.val_size(fid, d));
                        if da < ba + base_sz && ba < da + dsz {
                            clobbered = true;
                            break;
                        }
                    }
                }
            }
            if !clobbered {
                out.insert(dst, (base, off));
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
                    let base_reg = self.fn_val_regs.get(base).copied();
                    let idx_reg = self.fn_val_regs.get(index).copied();
                    let base_addr = self.layout.val_addrs.get(&(fid, *base)).copied();
                    let idx_addr = self.layout.val_addrs.get(&(fid, *index)).copied();
                    let base_sz = u32::from(self.val_size(fid, *base));
                    let idx_sz = u32::from(self.val_size(fid, *index));
                    let mut clobbered = false;
                    for mid in &insts[idx_i + 1..last_use_i] {
                        if let Some(d) = mid.dst() {
                            let d_reg = self.fn_val_regs.get(&d).copied();
                            if d_reg.is_some() && (d_reg == base_reg || d_reg == idx_reg) {
                                clobbered = true;
                                break;
                            }
                            if let Some(da) = self.layout.val_addrs.get(&(fid, d)).copied() {
                                let dsz = u32::from(self.val_size(fid, d));
                                if base_reg.is_none()
                                    && let Some(ba) = base_addr
                                    && da < ba + base_sz
                                    && ba < da + dsz
                                {
                                    clobbered = true;
                                    break;
                                }
                                if idx_reg.is_none()
                                    && let Some(ia) = idx_addr
                                    && da < ia + idx_sz
                                    && ia < da + dsz
                                {
                                    clobbered = true;
                                    break;
                                }
                            }
                        }
                    }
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
            let lhs_reg = self.fn_val_regs.get(lhs).copied();
            let lhs_addr = self.layout.val_addrs.get(&(fid, *lhs)).copied();
            let lhs_sz = u32::from(self.val_size(fid, *lhs));
            let mut clobbered = false;
            for mid in &insts[idx_i + 1..u_i] {
                if let Some(d) = mid.dst() {
                    let d_reg = self.fn_val_regs.get(&d).copied();
                    if d_reg.is_some() && d_reg == lhs_reg {
                        clobbered = true;
                        break;
                    }
                    if lhs_reg.is_none()
                        && let (Some(la), Some(da)) =
                            (lhs_addr, self.layout.val_addrs.get(&(fid, d)).copied())
                    {
                        let dsz = u32::from(self.val_size(fid, d));
                        if da < la + lhs_sz && la < da + dsz {
                            clobbered = true;
                            break;
                        }
                    }
                }
            }
            if !clobbered {
                out.insert(*sh_dst, (*lhs, sh_mn, k));
            }
        }
        out
    }
}
