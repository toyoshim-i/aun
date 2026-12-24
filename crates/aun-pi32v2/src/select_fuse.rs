//! Fused `Cmp` + `Select` lowering for `pi32v2` (#438, #446, #447):
//! - Signed 32-bit `Cmp + Select` -> `rD = smin(rD, rS)` / `rD = smax(rD, rS)`
//! - Saturating `x as| i16` (`Cmp(i32) + Cast(i32 -> i16) + Select(i16)`, 1-bound or 2-bound) ->
//!   `rD = smin/smax(...)` with zero branches and zero `[r15]` spills
//! - General 1-use `Cmp + Select` -> 0-branch predicated `if/ifs (rL op rR) { rD = rT }`

use crate::codegen::{CodegenPi32v2, is_signed_ty};
use crate::layout::type_size;
use aun_ir::{BasicBlock, IrBinOp, IrInst, IrType, ValueId};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

pub(crate) struct SelectFusionPlan {
    pub(crate) deferred_cmps: HashMap<ValueId, (IrBinOp, IrType, ValueId, ValueId)>,
    pub(crate) cast_i32_to_i16: HashMap<ValueId, (usize, ValueId)>,
    /// #461: Tracks signed 32-bit `smin(x, bound)` / `smax(x, bound)` Select outputs so a
    /// subsequent `Select(x < lo, lo, smin(x, hi))` (with `lo <= hi`) lowers directly to `smax`.
    pub(crate) smin_smax_defs: HashMap<ValueId, (bool, ValueId, i32)>,
    pub(crate) skip: HashSet<usize>,
}

/// #916: Collects block-local `FieldAddr(base, off)` and constant `IndexAddr(base, Const(k), elem_size)`
/// values whose every use in the function is a scalar `LoadPtr`/`StorePtr` in the same basic block
/// (and whose `base` is not clobbered before the last use), so `LoadPtr`/`StorePtr` can address
/// `[rBase + off]` directly without materializing or spilling intermediate element addresses.
pub(crate) fn collect_deferred_off_addrs(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    emit_end: usize,
    le16_skip: &HashSet<usize>,
    le16_emit_keys: &HashSet<usize>,
    total_uses: &HashMap<ValueId, usize>,
) -> HashMap<ValueId, (ValueId, u32)> {
    let fits_imm = |off: u32, sz: u16| match sz {
        1 => off <= 255,
        2 => off <= 510 && off.is_multiple_of(2),
        4 => off <= 1020 && off.is_multiple_of(4),
        _ => false,
    };
    let mut cands: Vec<(usize, ValueId, ValueId, u32)> = Vec::new();
    for (idx, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&idx) || le16_emit_keys.contains(&idx) {
            continue;
        }
        match inst {
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                cands.push((idx, *dst, *base, u32::from(*byte_offset)));
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                if let Some(&(k, _)) = cg.cur_consts.get(index)
                    && let Some(off) = (k as u32).checked_mul(u32::from(*elem_size))
                    && off <= 1020
                {
                    cands.push((idx, *dst, *base, off));
                }
            }
            _ => {}
        }
    }
    let mut out = HashMap::new();
    for (idx, dst, base, off) in cands {
        let tot = total_uses.get(&dst).copied().unwrap_or(0);
        if tot == 0 {
            continue;
        }
        let mut bb_uses = 0usize;
        let mut last_use = idx;
        let mut ok = true;
        for (j, later) in bb.insts[(idx + 1)..emit_end].iter().enumerate() {
            let later_idx = idx + 1 + j;
            if le16_skip.contains(&later_idx) || le16_emit_keys.contains(&later_idx) {
                let mut touched = false;
                later.for_each_use(|u| {
                    if u == dst {
                        touched = true;
                    }
                });
                if touched {
                    ok = false;
                    break;
                }
                continue;
            }
            match later {
                IrInst::LoadPtr { addr, ty, .. } if *addr == dst => {
                    let sz = type_size(cg.program, ty);
                    if !matches!(sz, 1 | 2 | 4) || (tot > 1 && !fits_imm(off, sz)) {
                        ok = false;
                        break;
                    }
                    bb_uses += 1;
                    last_use = later_idx;
                }
                IrInst::StorePtr { addr, val, ty, .. } if *addr == dst || *val == dst => {
                    let sz = type_size(cg.program, ty);
                    if *val == dst || !matches!(sz, 1 | 2 | 4) || (tot > 1 && !fits_imm(off, sz)) {
                        ok = false;
                        break;
                    }
                    bb_uses += 1;
                    last_use = later_idx;
                }
                _ => {
                    later.for_each_use(|u| {
                        if u == dst {
                            ok = false;
                        }
                    });
                    if !ok {
                        break;
                    }
                }
            }
        }
        if ok && bb_uses == tot && !is_val_clobbered_between(cg, fid, bb, idx, last_use, base) {
            out.insert(dst, (base, off));
        }
    }
    out
}

/// Returns `true` if `inst` may clobber `r14` via a large-offset Uchiguri frame load/store
/// (`off > 255 / 510 / 1020`) on its destination, local slot, or any spilled/aliased operand (#539).
fn inst_uses_r14_frame_scratch(cg: &CodegenPi32v2<'_>, fid: u32, inst: &IrInst) -> bool {
    let fits_imm = |off: u32, sz: u16| match sz {
        1 => off <= 255,
        2 => off <= 510 && off.is_multiple_of(2),
        _ => off <= 1020 && off.is_multiple_of(4),
    };
    let slot_needs_r14 = |slot: aun_ir::SlotId, sz: u16| -> bool {
        !cg.cur_slot_regs.contains_key(&slot)
            && !fits_imm(cg.layout.slot_offs[fid as usize][slot as usize], sz)
    };
    let val_needs_r14 = |v: ValueId| -> bool {
        if cg.cur_val_regs.contains_key(&v)
            || cg.cur_consts.contains_key(&v)
            || cg.cur_remat_addrs.contains_key(&v)
        {
            return false;
        }
        if let Some(&(slot, a_sz, _)) = cg.cur_slot_aliases.get(&v) {
            return slot_needs_r14(slot, a_sz);
        }
        if let Some(&off) = cg.layout.val_offs.get(&(fid, v)) {
            let sz = cg.layout.val_sizes.get(&(fid, v)).copied().unwrap_or(4);
            return !fits_imm(off, sz);
        }
        false
    };
    if let Some(d) = inst.dst()
        && val_needs_r14(d)
    {
        return true;
    }
    match inst {
        IrInst::LoadLocal { dst, slot, ty } => {
            if (cg.cur_val_regs.contains_key(dst) || !cg.cur_slot_aliases.contains_key(dst))
                && slot_needs_r14(*slot, type_size(cg.program, ty))
            {
                return true;
            }
        }
        IrInst::StoreLocal { slot, ty, .. } => {
            if slot_needs_r14(*slot, type_size(cg.program, ty)) {
                return true;
            }
        }
        _ => {}
    }
    let mut operand_clobbers = false;
    inst.for_each_use(|u| {
        if val_needs_r14(u) {
            operand_clobbers = true;
        }
    });
    operand_clobbers
}

/// Returns `true` if any instruction in `(start_idx + 1)..end_idx` overwrites the physical
/// register or Uchiguri `[r15+off]` SSA scratch slot holding `vid` (#449).
pub(crate) fn is_val_clobbered_between(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    start_idx: usize,
    end_idx: usize,
    vid: ValueId,
) -> bool {
    if cg.cur_consts.contains_key(&vid) {
        return false;
    }
    let v_reg = cg.cur_val_regs.get(&vid).copied();
    let v_slot = if v_reg.is_none() {
        cg.layout.val_offs.get(&(fid, vid)).copied().map(|off| {
            let sz = u32::from(cg.layout.val_sizes.get(&(fid, vid)).copied().unwrap_or(4));
            (off, sz)
        })
    } else {
        None
    };

    for inst in &bb.insts[(start_idx + 1)..end_idx] {
        if v_reg == Some(3) && crate::regalloc::inst_clobbers_r3(cg.program, inst) {
            return true;
        }
        if v_reg == Some(2) && crate::regalloc::inst_clobbers_r2(cg.program, inst) {
            return true;
        }
        if v_reg == Some(14)
            && (crate::regalloc::inst_clobbers_r14(cg.program, inst)
                || inst_uses_r14_frame_scratch(cg, fid, inst))
        {
            return true;
        }
        if let IrInst::StoreLocal { slot, .. } = inst
            && let Some(vr) = v_reg
            && cg.cur_slot_regs.get(slot).copied() == Some(vr)
        {
            return true;
        }
        if let Some(d) = inst.dst() {
            if cg.cur_consts.contains_key(&d) {
                continue;
            }
            // #501: a `LoadLocal` aliased to its slot's register (#467) emits nothing.
            if let IrInst::LoadLocal { slot, .. } = inst
                && v_reg.is_some()
                && cg.cur_slot_regs.get(slot).copied() == v_reg
            {
                continue;
            }
            if let Some(vr) = v_reg {
                if cg.cur_val_regs.get(&d).copied() == Some(vr) {
                    return true;
                }
            } else if let Some((vo, vsz)) = v_slot
                && !cg.cur_val_regs.contains_key(&d)
                && let Some(&doff) = cg.layout.val_offs.get(&(fid, d))
            {
                let dsz = u32::from(cg.layout.val_sizes.get(&(fid, d)).copied().unwrap_or(4));
                if doff < vo + vsz && vo < doff + dsz {
                    return true;
                }
            }
        }
    }
    false
}

impl SelectFusionPlan {
    pub(crate) fn analyze(
        cg: &CodegenPi32v2<'_>,
        fid: u32,
        bb: &BasicBlock,
        emit_end: usize,
        le16_skip: &HashSet<usize>,
        le16_emit_keys: &HashSet<usize>,
        total_uses: &HashMap<ValueId, usize>,
    ) -> Self {
        let mut select_cond_uses: HashMap<ValueId, Vec<usize>> = HashMap::new();
        let mut select_arm_pos: HashMap<ValueId, usize> = HashMap::new();
        for (idx, inst) in bb.insts[..emit_end].iter().enumerate() {
            if let IrInst::Select {
                cond,
                true_val,
                false_val,
                ..
            } = inst
            {
                if *true_val != *cond && *false_val != *cond {
                    select_cond_uses.entry(*cond).or_default().push(idx);
                }
                select_arm_pos.insert(*true_val, idx);
                select_arm_pos.insert(*false_val, idx);
            }
        }
        let mut deferred_cmps: HashMap<ValueId, (IrBinOp, IrType, ValueId, ValueId)> =
            HashMap::new();
        let mut skip: HashSet<usize> = HashSet::new();
        let mut cast_i32_to_i16: HashMap<ValueId, (usize, ValueId)> = HashMap::new();

        for (idx, inst) in bb.insts[..emit_end].iter().enumerate() {
            if le16_skip.contains(&idx) || le16_emit_keys.contains(&idx) {
                continue;
            }
            if let IrInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
                ..
            } = inst
                && matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                )
                && let Some(&tot) = total_uses.get(dst)
                && tot >= 1
                && let Some(uses) = select_cond_uses.get(dst)
                && uses.len() == tot
                && uses[0] > idx
                && type_size(cg.program, ty) <= 4
                && !is_val_clobbered_between(cg, fid, bb, idx, *uses.last().unwrap(), *lhs)
                && !is_val_clobbered_between(cg, fid, bb, idx, *uses.last().unwrap(), *rhs)
            {
                deferred_cmps.insert(*dst, (*op, ty.clone(), *lhs, *rhs));
                skip.insert(idx);
            } else if let IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } = inst
                && total_uses.get(dst).copied().unwrap_or(0) == 1
                && let Some(&sel_idx) = select_arm_pos.get(dst)
                && sel_idx > idx
                && is_signed_ty(from_ty)
                && type_size(cg.program, from_ty) == 4
                && is_signed_ty(to_ty)
                && type_size(cg.program, to_ty) == 2
                && !is_val_clobbered_between(cg, fid, bb, idx, sel_idx, *val)
            {
                cast_i32_to_i16.insert(*dst, (idx, *val));
            }
        }

        // Only skip a 1-use `Cast(i32 -> i16)` if its consuming `Select` fuses via `smin`/`smax`.
        for inst in &bb.insts[..emit_end] {
            if let IrInst::Select {
                cond,
                true_val,
                false_val,
                ty: sel_ty,
                ..
            } = inst
                && is_signed_ty(sel_ty)
                && type_size(cg.program, sel_ty) == 2
                && let Some(&(cmp_op, ref cmp_ty, lhs, rhs)) = deferred_cmps.get(cond)
                && matches!(
                    cmp_op,
                    IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
                )
                && is_signed_ty(cmp_ty)
                && type_size(cg.program, cmp_ty) == 4
                && let Some((c_idx, c_pair)) = cast_i32_to_i16
                    .get(true_val)
                    .map(|&(idx, v)| (idx, (*true_val, v)))
                    .or_else(|| {
                        cast_i32_to_i16
                            .get(false_val)
                            .map(|&(idx, v)| (idx, (*false_val, v)))
                    })
                && ((cg.vals_match_s32(*true_val, lhs, Some(c_pair))
                    && cg.vals_match_s32(*false_val, rhs, Some(c_pair)))
                    || (cg.vals_match_s32(*true_val, rhs, Some(c_pair))
                        && cg.vals_match_s32(*false_val, lhs, Some(c_pair))))
            {
                skip.insert(c_idx);
            }
        }

        // #461: Record signed 32-bit `smin(x, bound)` / `smax(x, bound)` Select outputs so a
        // subsequent `Select(x < lo, lo, smin(x, hi))` (with `lo <= hi`) lowers directly to `smax`.
        let mut smin_smax_defs: HashMap<ValueId, (bool, ValueId, i32)> = HashMap::new();
        for inst in &bb.insts[..emit_end] {
            if let IrInst::Select {
                dst,
                cond,
                true_val,
                false_val,
                ty: sel_ty,
            } = inst
                && is_signed_ty(sel_ty)
                && type_size(cg.program, sel_ty) == 4
                && let Some(&(cmp_op, ref cmp_ty, lhs, rhs)) = deferred_cmps.get(cond)
                && matches!(
                    cmp_op,
                    IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
                )
                && is_signed_ty(cmp_ty)
                && type_size(cg.program, cmp_ty) == 4
                && ((cg.vals_match_s32(*true_val, lhs, None)
                    && cg.vals_match_s32(*false_val, rhs, None))
                    || (cg.vals_match_s32(*true_val, rhs, None)
                        && cg.vals_match_s32(*false_val, lhs, None)))
            {
                let is_min = matches!(
                    (cmp_op, cg.vals_match_s32(*true_val, lhs, None)),
                    (IrBinOp::Lt | IrBinOp::Le, true) | (IrBinOp::Gt | IrBinOp::Ge, false)
                );
                if let Some(&(c, _)) = cg.cur_consts.get(&rhs) {
                    smin_smax_defs.insert(*dst, (is_min, lhs, c as i32));
                } else if let Some(&(c, _)) = cg.cur_consts.get(&lhs) {
                    smin_smax_defs.insert(*dst, (is_min, rhs, c as i32));
                }
            }
        }

        Self {
            deferred_cmps,
            cast_i32_to_i16,
            smin_smax_defs,
            skip,
        }
    }
}

/// Scans `bb.insts[..emit_end]` for 32-bit RMW accumulate patterns (#453):
///   `[k_ld]  ld = LoadPtr(addr, 4, volatile=false)` (1-use)
///   `...`    side-effect-free RHS evaluation (no stores, calls, inline asm, or `addr` clobber)
///   `[k_add] sum = BinOp::Add(ld, delta, 4)` (1-use)
///   `[k_st]  StorePtr(addr, sum, 4, volatile=false)` (`k_st == k_add + 1`)
///
/// Returns `(rmw_load_skip, rmw_add_map)` where `rmw_load_skip` holds `k_ld` indices to omit
/// and `rmw_add_map[k_add] = (addr, delta)` triggers `[rAddr+0] += rDelta` at `k_add..=k_st`.
pub(crate) fn analyze_rmw_accumulates(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    emit_end: usize,
    le16_skip: &HashSet<usize>,
    select_skip: &HashSet<usize>,
    total_uses: &HashMap<ValueId, usize>,
) -> (HashSet<usize>, HashMap<usize, (ValueId, ValueId)>) {
    let mut load_skip = HashSet::new();
    let mut add_map = HashMap::new();

    for k_ld in 0..emit_end {
        if le16_skip.contains(&k_ld) || select_skip.contains(&k_ld) {
            continue;
        }
        let IrInst::LoadPtr {
            dst: ld_dst,
            addr: ld_addr,
            ty: ld_ty,
            volatile: false,
        } = &bb.insts[k_ld]
        else {
            continue;
        };
        if type_size(cg.program, ld_ty) != 4 || total_uses.get(ld_dst).copied().unwrap_or(0) != 1 {
            continue;
        }
        // Scan forward for the single consuming `BinOp::Add(ld_dst, delta, 4)` followed by `StorePtr`.
        for k_add in (k_ld + 1)..emit_end.saturating_sub(1) {
            if let IrInst::BinOp {
                dst: add_dst,
                op: IrBinOp::Add,
                ty: add_ty,
                lhs,
                rhs,
                ..
            } = &bb.insts[k_add]
                && (*lhs == *ld_dst || *rhs == *ld_dst)
            {
                if type_size(cg.program, add_ty) == 4
                    && total_uses.get(add_dst).copied().unwrap_or(0) == 1
                    && let IrInst::StorePtr {
                        addr: st_addr,
                        val: st_val,
                        ty: st_ty,
                        volatile: false,
                    } = &bb.insts[k_add + 1]
                    && *st_addr == *ld_addr
                    && *st_val == *add_dst
                    && type_size(cg.program, st_ty) == 4
                    && !is_val_clobbered_between(cg, fid, bb, k_ld, k_add + 1, *ld_addr)
                {
                    let delta = if *lhs == *ld_dst { *rhs } else { *lhs };
                    load_skip.insert(k_ld);
                    add_map.insert(k_add, (*ld_addr, delta));
                }
                break;
            }
            if !is_pure_rhs_for_rmw(&bb.insts[k_add]) {
                break;
            }
        }
    }

    (load_skip, add_map)
}

pub(crate) fn is_pure_rhs_for_rmw(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::BinOp { .. }
            | IrInst::UnOp { .. }
            | IrInst::Cast { .. }
            | IrInst::FixedInt { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::LoadPtr {
                volatile: false,
                ..
            }
            | IrInst::Select { .. }
            | IrInst::IndexAddr { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::AddrLocal { .. }
    )
}

/// Shared base+index pointer plan for consecutive `CoalescedLe16` loads (#457):
/// when `>= 2` `le16_emit` entries in a BB share `(base, root_idx)` with even constant
/// offsets `0..=510` (e.g. `b0, b0+2, b0+4, b0+6` in Catmull-Rom) and `r14` is untouched
/// across the span, compute `r14 = rBase + rRootIdx` once and emit `h[r14+off] (s)/(u)`.
pub(crate) struct SharedLe16Plan {
    /// `le16_idx -> (is_first_in_group, root_idx, const_byte_off)`
    pub(crate) overrides: HashMap<usize, (bool, ValueId, u32)>,
    /// 1-use `BinOp::Add(root_idx, const_off)` indices folded into `h[r14+off]` and skipped.
    pub(crate) skip_adds: HashSet<usize>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_shared_le16_bases(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    emit_end: usize,
    le16_skip: &HashSet<usize>,
    le16_emit: &HashMap<usize, crate::regalloc::CoalescedLe16>,
    total_uses: &HashMap<ValueId, usize>,
) -> SharedLe16Plan {
    let mut plan = SharedLe16Plan {
        overrides: HashMap::new(),
        skip_adds: HashSet::new(),
    };
    if le16_emit.len() < 2 {
        return plan;
    }

    // #467: Count uses of each ValueId inside `le16_skip` instructions (e.g. `p = b0 + 2` is
    // used by BOTH `IndexAddr(pcm, p)` and `p + 1` for `pcm[p + 1]`, so `total_uses[p] == 2`
    // even though ALL uses disappear once `le16` coalescing + base sharing fold them!).
    let mut skipped_uses: HashMap<ValueId, usize> = HashMap::new();
    for &si in le16_skip {
        if si < bb.insts.len() {
            bb.insts[si].for_each_use(|v| *skipped_uses.entry(v).or_default() += 1);
        }
    }

    // Map `BinOp::Add(root, const_even_off)` -> `(add_idx, root, off, can_skip)`.
    let mut add_defs: HashMap<ValueId, (usize, ValueId, u32, bool)> = HashMap::new();
    for (idx, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&idx) {
            continue;
        }
        if let IrInst::BinOp {
            dst,
            op: IrBinOp::Add,
            ty,
            lhs,
            rhs,
            ..
        } = inst
            // A displacement cannot reproduce a narrow index wrap (#530).
            && type_size(cg.program, ty) == 4
        {
            let total = total_uses.get(dst).copied().unwrap_or(0);
            let sk = skipped_uses.get(dst).copied().unwrap_or(0);
            let can_skip = total <= sk + 1;
            if let Some(&(c, _)) = cg.cur_consts.get(rhs) {
                let off = c as u32;
                if off <= 510 && off.is_multiple_of(2) {
                    add_defs.insert(*dst, (idx, *lhs, off, can_skip));
                }
            } else if let Some(&(c, _)) = cg.cur_consts.get(lhs) {
                let off = c as u32;
                if off <= 510 && off.is_multiple_of(2) {
                    add_defs.insert(*dst, (idx, *rhs, off, can_skip));
                }
            }
        }
    }

    // Group dynamic `le16_emit` entries by `(base, root_idx)`.
    type Le16Member = (usize, u32, Option<usize>);
    let mut groups: HashMap<(ValueId, ValueId), Vec<Le16Member>> = HashMap::new();
    let mut sorted_keys: Vec<usize> = le16_emit.keys().copied().collect();
    sorted_keys.sort_unstable();
    for ii in sorted_keys {
        let le = le16_emit[&ii];
        if le.byte_offset.is_some() {
            continue;
        }
        if let Some(&(add_idx, root, off, can_skip)) = add_defs.get(&le.index) {
            groups
                .entry((le.base, root))
                .or_default()
                .push((ii, off, can_skip.then_some(add_idx)));
        } else {
            groups
                .entry((le.base, le.index))
                .or_default()
                .push((ii, 0, None));
        }
    }

    // Check that `r14` is never clobbered between the first and last entry of a group
    // (i.e. no calls/selects/inline-asm and every emitted `[r15+off]` spill/reload fits imm).
    let r14_safe_in_span =
        |first_ii: usize, last_ii: usize, group_skip_adds: &HashSet<usize>| -> bool {
            for (idx, inst) in bb.insts.iter().enumerate().take(last_ii + 1).skip(first_ii) {
                if le16_skip.contains(&idx) || group_skip_adds.contains(&idx) {
                    continue;
                }
                if matches!(
                    inst,
                    IrInst::Call { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::InlineAsm { .. }
                        | IrInst::Select { .. }
                        | IrInst::MemCopy { .. }
                        | IrInst::MemSet { .. }
                        | IrInst::MemFill { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::StateDispatch { .. }
                ) {
                    return false;
                }
                if let Some(d) = inst.dst()
                    && idx < last_ii
                    && cg.cur_val_regs.get(&d) == Some(&14)
                {
                    return false;
                }
                if inst_uses_r14_frame_scratch(cg, fid, inst) {
                    return false;
                }
            }
            true
        };

    // Only keep non-overlapping groups (since `r14` holds one shared pointer at a time).
    let mut active_end: Option<usize> = None;
    let mut ordered_groups: Vec<((ValueId, ValueId), Vec<Le16Member>)> = groups
        .into_iter()
        .filter(|(_, entries)| entries.len() >= 2)
        .collect();
    ordered_groups.sort_unstable_by_key(|(_, entries)| entries[0].0);

    for ((_, root_idx), entries) in ordered_groups {
        let first_ii = entries[0].0;
        let last_ii = entries[entries.len() - 1].0;
        if active_end.is_some_and(|e| first_ii <= e) {
            continue;
        }
        let group_skip_adds: HashSet<usize> = entries.iter().filter_map(|e| e.2).collect();
        if !r14_safe_in_span(first_ii, last_ii, &group_skip_adds) {
            continue;
        }
        active_end = Some(last_ii);
        for (pos, &(ii, off, add_idx)) in entries.iter().enumerate() {
            plan.overrides.insert(ii, (pos == 0, root_idx, off));
            if let Some(ai) = add_idx {
                plan.skip_adds.insert(ai);
            }
        }
    }

    plan
}

/// #475: Non-adjacent 1-use `IndexAddr(base, idx, elem_size=1|2|4) + LoadPtr/StorePtr`
/// scaled-indexed addressing fusion (`h[rBase+rIdx<<1]`, `[rBase+rIdx<<2]`, `b[rBase+rIdx]`).
pub(crate) struct ScaledIdxMemPlan {
    pub(crate) skip_addrs: HashSet<usize>,
    /// `mem_ii -> (base_val, idx_val, elem_size)`
    pub(crate) mem_overrides: HashMap<usize, (ValueId, ValueId, u16)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_scaled_idx_mem_ops(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    emit_end: usize,
    le16_skip: &HashSet<usize>,
    le16_emit: &HashMap<usize, crate::regalloc::CoalescedLe16>,
    select_skip: &HashSet<usize>,
    rmw_load_skip: &HashSet<usize>,
    rmw_add_map: &HashMap<usize, (ValueId, ValueId)>,
    const_off_skip: &HashSet<usize>,
    const_off_overrides: &HashMap<usize, (ValueId, u32)>,
    shared_idx_skip: &HashSet<usize>,
    shared_idx_overrides: &HashMap<usize, (bool, ValueId, ValueId, u16, u32)>,
    total_uses: &HashMap<ValueId, usize>,
) -> ScaledIdxMemPlan {
    let mut ia_defs: HashMap<ValueId, (usize, ValueId, ValueId, u16)> = HashMap::new();
    for (ii, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&ii)
            || le16_emit.contains_key(&ii)
            || select_skip.contains(&ii)
            || rmw_load_skip.contains(&ii)
            || rmw_add_map.contains_key(&ii)
            || const_off_skip.contains(&ii)
            || shared_idx_skip.contains(&ii)
        {
            continue;
        }
        if let IrInst::IndexAddr {
            dst,
            base,
            index,
            elem_size,
            ..
        } = inst
            && matches!(*elem_size, 1 | 2 | 4)
            && !cg.cur_consts.contains_key(index)
            && total_uses.get(dst).copied().unwrap_or(0) == 1
        {
            ia_defs.insert(*dst, (ii, *base, *index, *elem_size));
        }
    }

    let mut mem_overrides: HashMap<usize, (ValueId, ValueId, u16)> = HashMap::new();
    let mut skip_addrs: HashSet<usize> = HashSet::new();
    for (ii, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&ii)
            || le16_emit.contains_key(&ii)
            || select_skip.contains(&ii)
            || rmw_load_skip.contains(&ii)
            || rmw_add_map.contains_key(&ii)
            || (ii > 0 && rmw_add_map.contains_key(&(ii - 1)))
            || const_off_overrides.contains_key(&ii)
            || shared_idx_overrides.contains_key(&ii)
        {
            continue;
        }
        let (addr, sz) = match inst {
            IrInst::LoadPtr {
                addr,
                ty,
                volatile: false,
                ..
            } => (*addr, type_size(cg.program, ty)),
            IrInst::StorePtr {
                addr,
                ty,
                volatile: false,
                ..
            } => (*addr, type_size(cg.program, ty)),
            _ => continue,
        };
        if let Some(&(def_ii, base, index, elem_sz)) = ia_defs.get(&addr)
            && def_ii < ii
            && sz == elem_sz
            && !is_val_clobbered_between(cg, fid, bb, def_ii, ii, base)
            && !is_val_clobbered_between(cg, fid, bb, def_ii, ii, index)
        {
            mem_overrides.insert(ii, (base, index, elem_sz));
            skip_addrs.insert(def_ii);
        }
    }

    ScaledIdxMemPlan {
        skip_addrs,
        mem_overrides,
    }
}

impl CodegenPi32v2<'_> {
    pub(crate) fn emit_scaled_idx_mem_override(
        &mut self,
        fid: u32,
        inst: &IrInst,
        base: ValueId,
        index: ValueId,
        elem_size: u16,
    ) -> bool {
        let idx_sz = self.val_size(fid, index);
        let scale = match elem_size {
            1 => "",
            2 => "<<1",
            _ => "<<2",
        };
        match inst {
            IrInst::LoadPtr { dst, ty, .. } => {
                let ext = if is_signed_ty(ty) { "(s)" } else { "(u)" };
                let br = self.load_val_or_reg(0, fid, base, 4, false);
                let ir = self.load_val_or_reg(1, fid, index, idx_sz, false);
                let dr = self.dst_reg_or(*dst, 0);
                match elem_size {
                    1 => {
                        let _ = writeln!(self.asm, "\tr{dr} = b[r{br}+r{ir}] {ext}");
                    }
                    2 => {
                        let _ = writeln!(self.asm, "\tr{dr} = h[r{br}+r{ir}{scale}] {ext}");
                    }
                    _ => {
                        let _ = writeln!(self.asm, "\tr{dr} = [r{br}+r{ir}{scale}]");
                    }
                }
                self.finish_dst(dr, fid, *dst, elem_size);
                true
            }
            IrInst::StorePtr { val, .. } => {
                let br = self.load_val_or_reg(1, fid, base, 4, false);
                let idx_scratch = if br == 2 { 1 } else { 2 };
                let ir = self.load_val_or_reg(idx_scratch, fid, index, idx_sz, false);
                let val_scratch = if br == 0 || ir == 0 { 14 } else { 0 };
                let vr = self.load_val_or_reg(val_scratch, fid, *val, elem_size, false);
                match elem_size {
                    1 => {
                        let _ = writeln!(self.asm, "\tb[r{br}+r{ir}] = r{vr}");
                    }
                    2 => {
                        let _ = writeln!(self.asm, "\th[r{br}+r{ir}{scale}] = r{vr}");
                    }
                    _ => {
                        let _ = writeln!(self.asm, "\t[r{br}+r{ir}{scale}] = r{vr}");
                    }
                }
                true
            }
            _ => false,
        }
    }
}

impl CodegenPi32v2<'_> {
    pub(crate) fn vals_match_s32(
        &self,
        a: ValueId,
        b: ValueId,
        cast: Option<(ValueId, ValueId)>,
    ) -> bool {
        if a == b || cast == Some((a, b)) {
            return true;
        }
        if let (Some(&(va, sza)), Some(&(vb, szb))) =
            (self.cur_consts.get(&a), self.cur_consts.get(&b))
        {
            let sext = |v: u64, sz: u16| -> i32 {
                match sz {
                    1 => (v as u8 as i8) as i32,
                    2 => (v as u16 as i16) as i32,
                    _ => v as i32,
                }
            };
            return sext(va, sza) == sext(vb, szb);
        }
        false
    }

    fn cmp_op_tokens(op: IrBinOp, signed: bool) -> (&'static str, &'static str, &'static str) {
        let kw = if signed && matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
            "ifs"
        } else {
            "if"
        };
        let (pos, inv) = match op {
            IrBinOp::Eq => ("==", "!="),
            IrBinOp::Ne => ("!=", "=="),
            IrBinOp::Lt => ("<", ">="),
            IrBinOp::Le => ("<=", ">"),
            IrBinOp::Gt => (">", "<="),
            IrBinOp::Ge => (">=", "<"),
            _ => unreachable!(),
        };
        (kw, pos, inv)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_fused_cmp_select(
        &mut self,
        fid: u32,
        bb: &BasicBlock,
        ii: usize,
        emit_end: usize,
        sel: (ValueId, ValueId, ValueId, &IrType),
        cmp: (IrBinOp, &IrType, ValueId, ValueId),
        plan: &SelectFusionPlan,
        total_uses: &HashMap<ValueId, usize>,
    ) -> usize {
        let (sel_dst, true_val, false_val, sel_ty) = sel;
        let (cmp_op, cmp_ty, lhs, rhs) = cmp;
        let sel_sz = type_size(self.program, sel_ty);
        let sel_signed = is_signed_ty(sel_ty);
        let cmp_sz = type_size(self.program, cmp_ty);
        let cmp_signed = is_signed_ty(cmp_ty);

        let cast_pair = plan
            .cast_i32_to_i16
            .get(&true_val)
            .map(|&(_, v)| (true_val, v))
            .or_else(|| {
                plan.cast_i32_to_i16
                    .get(&false_val)
                    .map(|&(_, v)| (false_val, v))
            });

        // 1. `smin` / `smax` fusion (#438, #446): signed 32-bit clamp or `x as| i16`.
        if matches!(
            cmp_op,
            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) && cmp_signed
            && cmp_sz == 4
            && sel_signed
            && (sel_sz == 4 || (sel_sz == 2 && cast_pair.is_some()))
            && ((self.vals_match_s32(true_val, lhs, cast_pair)
                && self.vals_match_s32(false_val, rhs, cast_pair))
                || (self.vals_match_s32(true_val, rhs, cast_pair)
                    && self.vals_match_s32(false_val, lhs, cast_pair)))
        {
            let is_min = matches!(
                (cmp_op, self.vals_match_s32(true_val, lhs, cast_pair)),
                (IrBinOp::Lt | IrBinOp::Le, true) | (IrBinOp::Gt | IrBinOp::Ge, false)
            );
            let mn = if is_min { "smin" } else { "smax" };

            // Check for 2-bound `x as| i16` clamp (`s1 = smin/smax(x, hi/lo); s2 = smax/smin(x, lo/hi)`).
            if sel_sz == 2
                && let Some((_, x_i32)) = cast_pair
                && total_uses.get(&sel_dst).copied().unwrap_or(0) == 1
                && let Some((ii2, sel_dst2, is_min2, bound2)) =
                    self.find_paired_i16_clamp(bb, ii + 1, emit_end, sel_dst, x_i32, is_min, plan)
            {
                let dr = self.dst_reg_or(sel_dst2, 0);
                let lr = self.load_val_or_reg(0, fid, lhs, 4, true);
                let rr = self.load_val_or_reg(1, fid, rhs, 4, true);
                if dr == rr && dr != lr {
                    let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{lr})");
                } else {
                    if dr != lr {
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                    }
                    let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{rr})");
                }
                let mn2 = if is_min2 { "smin" } else { "smax" };
                let b2_scratch = if dr == 1 { 0 } else { 1 };
                let b2r = self.load_val_or_reg(b2_scratch, fid, bound2, 4, true);
                let _ = writeln!(self.asm, "\tr{dr} = {mn2}(r{dr}, r{b2r})");
                self.finish_dst(dr, fid, sel_dst2, 2);
                return ii2 + 1;
            }

            // #461: Check for 2-bound 32-bit clamp `s1 = smin(x, hi); s2 = Select(x < lo, lo, s1)`
            // (or symmetric `s1 = smax(x, lo); s2 = Select(x > hi, hi, s1)`) with `lo <= hi`.
            if sel_sz == 4
                && total_uses.get(&sel_dst).copied().unwrap_or(0) == 1
                && let Some(&(is_min1, x_i32, b1_val)) = plan.smin_smax_defs.get(&sel_dst)
                && let Some((ii2, sel_dst2, is_min2, bound2)) = self.find_paired_i32_clamp(
                    bb,
                    ii + 1,
                    emit_end,
                    sel_dst,
                    x_i32,
                    is_min1,
                    b1_val,
                    plan,
                )
            {
                let dr = self.dst_reg_or(sel_dst2, 0);
                let lr = self.load_val_or_reg(0, fid, lhs, 4, true);
                let rr = self.load_val_or_reg(1, fid, rhs, 4, true);
                if dr == rr && dr != lr {
                    let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{lr})");
                } else {
                    if dr != lr {
                        let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                    }
                    let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{rr})");
                }
                let mn2 = if is_min2 { "smin" } else { "smax" };
                let b2_scratch = if dr == 1 { 0 } else { 1 };
                let b2r = self.load_val_or_reg(b2_scratch, fid, bound2, 4, true);
                let _ = writeln!(self.asm, "\tr{dr} = {mn2}(r{dr}, r{b2r})");
                self.finish_dst(dr, fid, sel_dst2, 4);
                return ii2 + 1;
            }

            let dr = self.dst_reg_or(sel_dst, 0);
            let lr = self.load_val_or_reg(0, fid, lhs, 4, true);
            let rr = self.load_val_or_reg(1, fid, rhs, 4, true);
            if dr == rr && dr != lr {
                let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{lr})");
            } else {
                if dr != lr {
                    let _ = writeln!(self.asm, "\tr{dr} = r{lr}");
                }
                let _ = writeln!(self.asm, "\tr{dr} = {mn}(r{dr}, r{rr})");
            }
            if sel_sz == 2 {
                // Single-bound `i16` clamp still needs 16-bit sign-extended truncation.
                let _ = writeln!(self.asm, "\tr{dr} = r{dr}.l (s)");
            }
            self.finish_dst(dr, fid, sel_dst, sel_sz);
            return ii + 1;
        }

        // 1b. #461: Standalone second half of a 2-sided 32-bit clamp:
        // `Select(x < lo, lo, y)` where `y = smin(x, hi)` and `lo <= hi` -> `rD = smax(y, lo)`
        // (and symmetric `Select(x > hi, hi, y)` where `y = smax(x, lo)` and `lo <= hi` -> `rD = smin(y, hi)`).
        if matches!(
            cmp_op,
            IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
        ) && cmp_signed
            && cmp_sz == 4
            && sel_signed
            && sel_sz == 4
            && let Some((y_val, bound_val, is_min2)) =
                self.match_chained_i32_clamp(cmp_op, lhs, rhs, true_val, false_val, plan)
        {
            let mn2 = if is_min2 { "smin" } else { "smax" };
            let dr = self.dst_reg_or(sel_dst, 0);
            let yr = self.load_val_or_reg(0, fid, y_val, 4, true);
            let br = self.load_val_or_reg(1, fid, bound_val, 4, true);
            if dr == br && dr != yr {
                let _ = writeln!(self.asm, "\tr{dr} = {mn2}(r{dr}, r{yr})");
            } else {
                if dr != yr {
                    let _ = writeln!(self.asm, "\tr{dr} = r{yr}");
                }
                let _ = writeln!(self.asm, "\tr{dr} = {mn2}(r{dr}, r{br})");
            }
            self.finish_dst(dr, fid, sel_dst, 4);
            return ii + 1;
        }

        // 2. General 0-branch predicated `Cmp + Select` (#447): `if/ifs (rL op rR) { rD = rT }`.
        let (kw, pos_op, inv_op) = Self::cmp_op_tokens(cmp_op, cmp_signed);
        let dr = self.dst_reg_or(sel_dst, 0);
        let lr = self.load_val_or_reg(0, fid, lhs, cmp_sz, cmp_signed);
        let rr = self.load_val_or_reg(1, fid, rhs, cmp_sz, cmp_signed);

        // #480: Reuse `lr`/`rr` when `true_val`/`false_val` aliases `lhs`/`rhs` (and `sel_sz == cmp_sz`
        // or extension matches), and emit small constants (`0..=15`) directly inside `{ ... }`.
        let same_ext = sel_sz == cmp_sz && sel_signed == cmp_signed;
        let t_imm = self
            .const_val_ext(true_val, sel_sz, sel_signed)
            .filter(|&c| c <= 15);
        let tr = if same_ext && true_val == lhs {
            Some(lr)
        } else if same_ext && true_val == rhs {
            Some(rr)
        } else if t_imm.is_some() {
            None
        } else {
            let t_scratch = [2u8, 0, 1]
                .into_iter()
                .find(|&r| r != lr && r != rr)
                .unwrap_or(2);
            Some(self.load_val_or_reg(t_scratch, fid, true_val, sel_sz, sel_signed))
        };

        let f_imm = self
            .const_val_ext(false_val, sel_sz, sel_signed)
            .filter(|&c| c <= 15);
        let fr = if same_ext && false_val == lhs {
            Some(lr)
        } else if same_ext && false_val == rhs {
            Some(rr)
        } else if f_imm.is_some() {
            None
        } else {
            let f_scratch = [0u8, 1, 2, 14]
                .into_iter()
                .find(|&r| r != lr && r != rr && Some(r) != tr)
                .unwrap_or(14);
            Some(self.load_val_or_reg(f_scratch, fid, false_val, sel_sz, sel_signed))
        };

        let emit_assign =
            |asm: &mut String, indent: &str, dst: u8, reg: Option<u8>, imm: Option<u32>| {
                if let Some(r) = reg {
                    if dst != r {
                        let _ = writeln!(asm, "{indent}r{dst} = r{r}");
                    }
                } else if let Some(c) = imm {
                    let _ = writeln!(asm, "{indent}r{dst} = {c}");
                }
            };

        // #537: In-place zero-move fast paths when `dr` already holds one arm (`dr == fr` or
        // `dr == tr`). Even if `dr == lr` or `dr == rr`, `dr` is only written *inside* the
        // predicated block after the condition is evaluated, avoiding `r14` staging completely.
        if Some(dr) == fr && Some(dr) != tr {
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {pos_op} r{rr}) {{");
            emit_assign(&mut self.asm, "\t\t", dr, tr, t_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else if Some(dr) == tr && Some(dr) != fr {
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {inv_op} r{rr}) {{");
            emit_assign(&mut self.asm, "\t\t", dr, fr, f_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else if dr != lr && dr != rr && Some(dr) != tr {
            emit_assign(&mut self.asm, "\t", dr, fr, f_imm);
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {pos_op} r{rr}) {{");
            emit_assign(&mut self.asm, "\t\t", dr, tr, t_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else if dr != lr && dr != rr && Some(dr) != fr {
            emit_assign(&mut self.asm, "\t", dr, tr, t_imm);
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {inv_op} r{rr}) {{");
            emit_assign(&mut self.asm, "\t\t", dr, fr, f_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else {
            emit_assign(&mut self.asm, "\t", 14, fr, f_imm);
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {pos_op} r{rr}) {{");
            emit_assign(&mut self.asm, "\t\t", 14, tr, t_imm);
            let _ = writeln!(self.asm, "\t}}");
            let _ = writeln!(self.asm, "\tr{dr} = r14");
        }
        self.finish_dst(dr, fid, sel_dst, sel_sz);
        ii + 1
    }

    /// 0-branch predicated lowering for general (non-fused) scalar `IrInst::Select` (#537):
    /// `rD = rF; if (rC != 0) { rD = rT }` (with in-place fast paths when `dr == fr` or `tr`).
    pub(crate) fn emit_predicated_select(
        &mut self,
        fid: u32,
        dst: ValueId,
        cond: ValueId,
        true_val: ValueId,
        false_val: ValueId,
        ty: &IrType,
    ) {
        let sz = type_size(self.program, ty);
        let signed = is_signed_ty(ty);
        let dr = self.dst_reg_or(dst, 0);
        let cr = self.load_val_or_reg(2, fid, cond, 1, false);

        let t_imm = self
            .const_val_ext(true_val, sz, signed)
            .filter(|&c| c <= 15);
        let tr = if t_imm.is_some() {
            None
        } else {
            let t_scratch = if cr == 0 { 1 } else { 0 };
            Some(self.load_val_or_reg(t_scratch, fid, true_val, sz, signed))
        };

        let f_imm = self
            .const_val_ext(false_val, sz, signed)
            .filter(|&c| c <= 15);
        let fr = if f_imm.is_some() {
            None
        } else {
            let f_scratch = [1u8, 0, 14]
                .into_iter()
                .find(|&r| r != cr && Some(r) != tr)
                .unwrap_or(14);
            Some(self.load_val_or_reg(f_scratch, fid, false_val, sz, signed))
        };

        let emit_assign =
            |asm: &mut String, indent: &str, d: u8, reg: Option<u8>, imm: Option<u32>| {
                if let Some(r) = reg {
                    if d != r {
                        let _ = writeln!(asm, "{indent}r{d} = r{r}");
                    }
                } else if let Some(c) = imm {
                    let _ = writeln!(asm, "{indent}r{d} = {c}");
                }
            };

        if Some(dr) == fr && Some(dr) != tr {
            let _ = writeln!(self.asm, "\tif (r{cr} != 0) {{");
            emit_assign(&mut self.asm, "\t\t", dr, tr, t_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else if Some(dr) == tr && Some(dr) != fr {
            let _ = writeln!(self.asm, "\tif (r{cr} == 0) {{");
            emit_assign(&mut self.asm, "\t\t", dr, fr, f_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else if dr != cr && Some(dr) != tr {
            emit_assign(&mut self.asm, "\t", dr, fr, f_imm);
            let _ = writeln!(self.asm, "\tif (r{cr} != 0) {{");
            emit_assign(&mut self.asm, "\t\t", dr, tr, t_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else if dr != cr && Some(dr) != fr {
            emit_assign(&mut self.asm, "\t", dr, tr, t_imm);
            let _ = writeln!(self.asm, "\tif (r{cr} == 0) {{");
            emit_assign(&mut self.asm, "\t\t", dr, fr, f_imm);
            let _ = writeln!(self.asm, "\t}}");
        } else {
            emit_assign(&mut self.asm, "\t", 14, fr, f_imm);
            let _ = writeln!(self.asm, "\tif (r{cr} != 0) {{");
            emit_assign(&mut self.asm, "\t\t", 14, tr, t_imm);
            let _ = writeln!(self.asm, "\t}}");
            let _ = writeln!(self.asm, "\tr{dr} = r14");
        }
        self.finish_dst(dr, fid, dst, sz);
    }

    #[allow(clippy::too_many_arguments)]
    fn find_paired_i16_clamp(
        &self,
        bb: &BasicBlock,
        start: usize,
        emit_end: usize,
        sel1_dst: ValueId,
        x_i32: ValueId,
        is_min1: bool,
        plan: &SelectFusionPlan,
    ) -> Option<(usize, ValueId, bool, ValueId)> {
        let mut k = start;
        while k < emit_end {
            if plan.skip.contains(&k) || matches!(bb.insts[k], IrInst::ConstInt { .. }) {
                k += 1;
                continue;
            }
            let IrInst::Select {
                dst: sel2_dst,
                cond: cond2,
                true_val: tv2,
                false_val: fv2,
                ty: sel2_ty,
            } = &bb.insts[k]
            else {
                return None;
            };
            if !is_signed_ty(sel2_ty) || type_size(self.program, sel2_ty) != 2 {
                return None;
            }
            let &(op2, ref ty2, lhs2, rhs2) = plan.deferred_cmps.get(cond2)?;
            if !matches!(op2, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
                || !is_signed_ty(ty2)
                || type_size(self.program, ty2) != 4
            {
                return None;
            }
            // One side of `cmp2` must be `x_i32`, the other side is `bound2` (must fit in `i16`).
            let (x_on_lhs, bound2) = if lhs2 == x_i32 {
                (true, rhs2)
            } else if rhs2 == x_i32 {
                (false, lhs2)
            } else {
                return None;
            };
            let &(b2_raw, b2_sz) = self.cur_consts.get(&bound2)?;
            let b2_val = if b2_sz == 2 {
                (b2_raw as u16 as i16) as i32
            } else {
                b2_raw as i32
            };
            if !(i32::from(i16::MIN)..=i32::from(i16::MAX)).contains(&b2_val) {
                return None;
            }
            let pair = Some((sel1_dst, x_i32));
            let matched = (self.vals_match_s32(*tv2, lhs2, pair)
                && self.vals_match_s32(*fv2, rhs2, pair))
                || (self.vals_match_s32(*tv2, rhs2, pair) && self.vals_match_s32(*fv2, lhs2, pair));
            if !matched {
                return None;
            }
            let x_is_true = if x_on_lhs {
                *tv2 == sel1_dst
            } else {
                *fv2 == sel1_dst
            };
            let is_min2 = matches!(
                (op2, x_on_lhs, x_is_true),
                (IrBinOp::Lt | IrBinOp::Le, true, true)
                    | (IrBinOp::Gt | IrBinOp::Ge, true, false)
                    | (IrBinOp::Gt | IrBinOp::Ge, false, true)
                    | (IrBinOp::Lt | IrBinOp::Le, false, false)
            );
            if is_min2 == is_min1 {
                return None;
            }
            return Some((k, *sel2_dst, is_min2, bound2));
        }
        None
    }

    /// #461: Matches `Select(x < lo, lo, y)` where `y = smin(x, hi)` and `lo <= hi` (returning
    /// `(y, lo, false)` -> `smax(y, lo)`), or symmetric `Select(x > hi, hi, y)` where
    /// `y = smax(x, lo)` and `lo <= hi` (returning `(y, hi, true)` -> `smin(y, hi)`).
    fn match_chained_i32_clamp(
        &self,
        cmp_op: IrBinOp,
        lhs: ValueId,
        rhs: ValueId,
        true_val: ValueId,
        false_val: ValueId,
        plan: &SelectFusionPlan,
    ) -> Option<(ValueId, ValueId, bool)> {
        let (x_on_lhs, x_val, bound_val, bound_c) = if let Some(&(c, _)) = self.cur_consts.get(&rhs)
        {
            (true, lhs, rhs, c as i32)
        } else if let Some(&(c, _)) = self.cur_consts.get(&lhs) {
            (false, rhs, lhs, c as i32)
        } else {
            return None;
        };
        let (y_val, y_is_true) = if self.vals_match_s32(true_val, bound_val, None) {
            (false_val, false)
        } else if self.vals_match_s32(false_val, bound_val, None) {
            (true_val, true)
        } else {
            return None;
        };
        let &(is_min1, x1, b1) = plan.smin_smax_defs.get(&y_val)?;
        if x1 != x_val {
            return None;
        }
        let is_min2 = matches!(
            (cmp_op, x_on_lhs, y_is_true),
            (IrBinOp::Lt | IrBinOp::Le, true, true)
                | (IrBinOp::Gt | IrBinOp::Ge, true, false)
                | (IrBinOp::Gt | IrBinOp::Ge, false, true)
                | (IrBinOp::Lt | IrBinOp::Le, false, false)
        );
        if is_min2 == is_min1 {
            return None;
        }
        // Require `lo <= hi`: if `s1` is `smin(x, hi)` (`is_min1`), then `bound_c` is `lo <= hi`.
        let valid_bounds = if is_min1 {
            bound_c <= b1
        } else {
            b1 <= bound_c
        };
        valid_bounds.then_some((y_val, bound_val, is_min2))
    }

    #[allow(clippy::too_many_arguments)]
    fn find_paired_i32_clamp(
        &self,
        bb: &BasicBlock,
        start: usize,
        emit_end: usize,
        sel1_dst: ValueId,
        x_i32: ValueId,
        is_min1: bool,
        b1_val: i32,
        plan: &SelectFusionPlan,
    ) -> Option<(usize, ValueId, bool, ValueId)> {
        let mut k = start;
        while k < emit_end {
            if plan.skip.contains(&k) || matches!(bb.insts[k], IrInst::ConstInt { .. }) {
                k += 1;
                continue;
            }
            let IrInst::Select {
                dst: sel2_dst,
                cond: cond2,
                true_val: tv2,
                false_val: fv2,
                ty: sel2_ty,
            } = &bb.insts[k]
            else {
                return None;
            };
            if !is_signed_ty(sel2_ty) || type_size(self.program, sel2_ty) != 4 {
                return None;
            }
            let &(op2, ref ty2, lhs2, rhs2) = plan.deferred_cmps.get(cond2)?;
            if !matches!(op2, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
                || !is_signed_ty(ty2)
                || type_size(self.program, ty2) != 4
            {
                return None;
            }
            let (y_val, bound2, is_min2) =
                self.match_chained_i32_clamp(op2, lhs2, rhs2, *tv2, *fv2, plan)?;
            if y_val != sel1_dst {
                return None;
            }
            let _ = (x_i32, is_min1, b1_val);
            return Some((k, *sel2_dst, is_min2, bound2));
        }
        None
    }

    pub(crate) fn emit_const_off_mem_override(
        &mut self,
        fid: u32,
        inst: &IrInst,
        base_val: ValueId,
        byte_off: u32,
    ) -> bool {
        match inst {
            IrInst::LoadPtr { dst, ty, .. } => {
                let sz = type_size(self.program, ty);
                let br = self.load_val_or_reg(1, fid, base_val, 4, false);
                let dr = self.dst_reg_or(*dst, 0);
                self.emit_load_mem(dr, br, byte_off, sz, is_signed_ty(ty), 14);
                self.finish_dst(dr, fid, *dst, sz);
                true
            }
            IrInst::StorePtr { val, ty, .. } => {
                let sz = type_size(self.program, ty);
                let br = self.load_val_or_reg(1, fid, base_val, 4, false);
                let vr = self.load_val_or_reg(0, fid, *val, sz, false);
                self.emit_store_mem(vr, br, byte_off, sz, 14);
                true
            }
            _ => false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn emit_shared_idx_load_override(
        &mut self,
        fid: u32,
        inst: &IrInst,
        is_first: bool,
        base_val: ValueId,
        root_idx: ValueId,
        elem_sz: u16,
        byte_off: u32,
    ) -> bool {
        let IrInst::LoadPtr { dst, ty, .. } = inst else {
            return false;
        };
        if is_first {
            let br = self.load_val_or_reg(0, fid, base_val, 4, false);
            let idx_sz = self.val_size(fid, root_idx);
            let ir = self.load_val_or_reg(1, fid, root_idx, idx_sz, false);
            match elem_sz {
                1 => {
                    let _ = writeln!(self.asm, "\tr14 = r{br} + r{ir}");
                }
                2 => {
                    let _ = writeln!(self.asm, "\tr14 = r{ir} << 1");
                    let _ = writeln!(self.asm, "\tr14 = r{br} + r14");
                }
                _ => {
                    let _ = writeln!(self.asm, "\tr14 = r{ir} << 2");
                    let _ = writeln!(self.asm, "\tr14 = r{br} + r14");
                }
            }
        }
        let sz = type_size(self.program, ty);
        let dr = self.dst_reg_or(*dst, 0);
        self.emit_load_mem(dr, 14, byte_off, sz, is_signed_ty(ty), 14);
        self.finish_dst(dr, fid, *dst, sz);
        true
    }

    /// #470: Lower `IrInst::MemFill` for scalar elements (`elem_size` in `1|2|4`) to unrolled
    /// direct stores (`count <= 16`, 0 branches) or a single scalar loop, falling back to a
    /// byte-copy loop only for aggregate elements (`elem_size` not in `1|2|4`).
    pub(crate) fn emit_memfill(&mut self, fid: u32, dst_addr: ValueId, elem_size: u16, count: u16) {
        if count <= 1 || elem_size == 0 {
            return;
        }
        if matches!(elem_size, 1 | 2 | 4) {
            let br = self.load_val_or_reg(1, fid, dst_addr, 4, false);
            self.emit_load_mem(0, br, 0, elem_size, false, 14);
            let max_off = u32::from(count - 1) * u32::from(elem_size);
            let fits_unroll = count <= 16
                && match elem_size {
                    1 => max_off <= 255,
                    2 => max_off <= 510,
                    _ => max_off <= 1020,
                };
            if fits_unroll {
                for k in 1..count {
                    let off = u32::from(k) * u32::from(elem_size);
                    self.emit_store_mem(0, br, off, elem_size, 14);
                }
                return;
            }
            let lp = self.fresh_lbl("memfill_s");
            if br != 1 {
                let _ = writeln!(self.asm, "\tr1 = r{br}");
            }
            let _ = writeln!(self.asm, "\tr1 += {elem_size}");
            self.emit_mov_u32(2, u32::from(count - 1));
            let _ = writeln!(self.asm, "{lp}:");
            match elem_size {
                1 => {
                    let _ = writeln!(self.asm, "\tb[r1++=1] = r0");
                }
                2 => {
                    let _ = writeln!(self.asm, "\th[r1+0] = r0");
                    let _ = writeln!(self.asm, "\tr1 += 2");
                }
                _ => {
                    let _ = writeln!(self.asm, "\t[r1+0] = r0");
                    let _ = writeln!(self.asm, "\tr1 += 4");
                }
            }
            let _ = writeln!(self.asm, "\tif (--r2 != 0) goto {lp}");
            return;
        }

        let outer = self.fresh_lbl("memfill_o");
        let inner = self.fresh_lbl("memfill_i");
        self.emit_load_val(1, fid, dst_addr, 4, false);
        self.emit_add_imm(0, 1, u32::from(elem_size), 2);
        self.emit_mov_u32(2, u32::from(count - 1));
        let _ = writeln!(self.asm, "{outer}:");
        self.emit_mov_u32(3, 0);
        let _ = writeln!(self.asm, "{inner}:");
        let _ = writeln!(self.asm, "\tr14 = b[r1+r3] (u)");
        let _ = writeln!(self.asm, "\tb[r0++=1] = r14");
        let _ = writeln!(self.asm, "\tr3 += 1");
        self.emit_mov_u32(14, u32::from(elem_size));
        let _ = writeln!(self.asm, "\tif (r3 < r14) goto {inner}");
        let _ = writeln!(self.asm, "\tif (--r2 != 0) goto {outer}");
    }

    pub(crate) fn emit_rodata_and_state(&mut self) {
        use crate::StateModel;
        use crate::layout::GlobalLoc;

        let mut ro_globals: Vec<usize> = self
            .layout
            .global_locs
            .iter()
            .filter_map(|(&idx, &loc)| match loc {
                GlobalLoc::Rom(_) => Some(idx),
                GlobalLoc::Ram(_) => None,
            })
            .collect();
        ro_globals.sort_unstable();

        if !ro_globals.is_empty()
            || (self.opts.state_model == StateModel::Context && !self.layout.ram_inits.is_empty())
        {
            let _ = writeln!(self.asm, "\t.section\t.rodata,\"a\",@progbits");
            for idx in ro_globals {
                let g = &self.program.globals[idx];
                let sz = self.program.type_size_u32(&g.ty).max(1) as usize;
                let mut raw = vec![0u8; sz];
                let n = g.init.len().min(sz);
                raw[..n].copy_from_slice(&g.init[..n]);
                let _ = writeln!(self.asm, "\t.p2align\t2");
                let _ = writeln!(self.asm, "\t.type\t__aun_ro_{idx},@object");
                let _ = writeln!(self.asm, "__aun_ro_{idx}:");
                Self::emit_byte_lines(&mut self.asm, &raw);
                let _ = writeln!(self.asm, "\t.size\t__aun_ro_{idx}, {sz}\n");
            }
            if self.opts.state_model == StateModel::Context {
                for (i, (_off, bytes)) in self.layout.ram_inits.iter().enumerate() {
                    let _ = writeln!(self.asm, "\t.p2align\t2");
                    let _ = writeln!(self.asm, "__aun_init_{i}:");
                    Self::emit_byte_lines(&mut self.asm, bytes);
                    let _ = writeln!(self.asm, "\t.size\t__aun_init_{i}, {}\n", bytes.len());
                }
            }
        }

        if self.opts.state_model == StateModel::StaticBss {
            let total = self.layout.total_state_size as usize;
            if self.layout.ram_inits.is_empty() {
                let _ = writeln!(self.asm, "\t.bss");
                let _ = writeln!(self.asm, "\t.p2align\t2");
                let _ = writeln!(self.asm, "\t.type\t__aun_ram,@object");
                let _ = writeln!(self.asm, "__aun_ram:");
                let _ = writeln!(self.asm, "\t.zero\t{total}");
                let _ = writeln!(self.asm, "\t.size\t__aun_ram, {total}");
            } else {
                let mut img = vec![0u8; total];
                for (off, bytes) in &self.layout.ram_inits {
                    let start = *off as usize;
                    let end = (start + bytes.len()).min(total);
                    img[start..end].copy_from_slice(&bytes[..end - start]);
                }
                let _ = writeln!(self.asm, "\t.data");
                let _ = writeln!(self.asm, "\t.p2align\t2");
                let _ = writeln!(self.asm, "\t.type\t__aun_ram,@object");
                let _ = writeln!(self.asm, "__aun_ram:");
                Self::emit_byte_lines(&mut self.asm, &img);
                let _ = writeln!(self.asm, "\t.size\t__aun_ram, {total}");
            }
        }
    }
}

/// #464 / #450: Non-adjacent & multi-use constant-offset memory folding plan.
/// Maps `LoadPtr`/`StorePtr` instruction indices to `(base_val, byte_off)`, and records
/// `FieldAddr`/`IndexAddr`/`Add` indices whose uses are ALL folded so they can be skipped.
pub(crate) struct ConstOffMemPlan {
    pub(crate) skip_addrs: HashSet<usize>,
    pub(crate) mem_overrides: HashMap<usize, (ValueId, u32)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_const_off_mem_ops(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    emit_end: usize,
    le16_skip: &HashSet<usize>,
    le16_emit: &HashMap<usize, crate::regalloc::CoalescedLe16>,
    select_skip: &HashSet<usize>,
    rmw_load_skip: &HashSet<usize>,
    rmw_add_map: &HashMap<usize, (ValueId, ValueId)>,
    total_uses: &HashMap<ValueId, usize>,
) -> ConstOffMemPlan {
    let fits_imm = |sz: u16, off: u32| -> bool {
        match sz {
            1 => off <= 255,
            2 => off <= 510 && off.is_multiple_of(2),
            4 => off <= 1020 && off.is_multiple_of(4),
            _ => false,
        }
    };

    // 1. Collect all constant-offset address definitions in this BB.
    let mut addr_defs: HashMap<ValueId, (usize, ValueId, u32)> = HashMap::new();
    for (ii, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&ii)
            || le16_emit.contains_key(&ii)
            || select_skip.contains(&ii)
            || rmw_load_skip.contains(&ii)
            || rmw_add_map.contains_key(&ii)
        {
            continue;
        }
        let candidate = match inst {
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
                ..
            } => Some((*dst, *base, u32::from(*byte_offset))),
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => cg
                .cur_consts
                .get(index)
                .and_then(|&(c, _)| (c as u32).checked_mul(u32::from(*elem_size)))
                .map(|off| (*dst, *base, off)),
            IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } if type_size(cg.program, ty) == 4 => {
                if let Some(&(c, _)) = cg.cur_consts.get(rhs)
                    && (c as u32) <= 1020
                {
                    Some((*dst, *lhs, c as u32))
                } else if let Some(&(c, _)) = cg.cur_consts.get(lhs)
                    && (c as u32) <= 1020
                {
                    Some((*dst, *rhs, c as u32))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((dst, base, off)) = candidate {
            addr_defs.insert(dst, (ii, base, off));
        }
    }

    // 2. Match non-volatile scalar `LoadPtr`/`StorePtr` instructions using those addresses
    //    (and #488: fused 32-bit RMWs in `rmw_add_map`).
    let mut mem_overrides: HashMap<usize, (ValueId, u32)> = HashMap::new();
    let mut folded_uses: HashMap<ValueId, usize> = HashMap::new();
    for (ii, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&ii) || le16_emit.contains_key(&ii) || select_skip.contains(&ii) {
            continue;
        }
        if let Some(&(ld_addr, _)) = rmw_add_map.get(&ii) {
            if let Some(&(def_ii, base, off)) = addr_defs.get(&ld_addr)
                && def_ii < ii
                && off <= 4095
                && off.is_multiple_of(4)
                && !is_val_clobbered_between(cg, fid, bb, def_ii, ii + 1, base)
            {
                mem_overrides.insert(ii, (base, off));
                *folded_uses.entry(ld_addr).or_default() += 2;
            }
            continue;
        }
        if rmw_load_skip.contains(&ii) || (ii > 0 && rmw_add_map.contains_key(&(ii - 1))) {
            continue;
        }
        let (addr, sz) = match inst {
            IrInst::LoadPtr {
                addr,
                ty,
                volatile: false,
                ..
            } => (*addr, type_size(cg.program, ty)),
            IrInst::StorePtr {
                addr,
                ty,
                volatile: false,
                ..
            } => (*addr, type_size(cg.program, ty)),
            _ => continue,
        };
        if let Some(&(def_ii, base, off)) = addr_defs.get(&addr)
            && def_ii < ii
            && fits_imm(sz, off)
            && !is_val_clobbered_between(cg, fid, bb, def_ii, ii, base)
        {
            mem_overrides.insert(ii, (base, off));
            *folded_uses.entry(addr).or_default() += 1;
        }
    }

    // 3. Skip any address-computation instruction whose uses were ALL folded.
    let mut skip_addrs: HashSet<usize> = HashSet::new();
    for (addr, (def_ii, _, _)) in addr_defs {
        let total = total_uses.get(&addr).copied().unwrap_or(0);
        if total > 0 && folded_uses.get(&addr).copied().unwrap_or(0) == total {
            skip_addrs.insert(def_ii);
        }
    }

    ConstOffMemPlan {
        skip_addrs,
        mem_overrides,
    }
}

/// #463: Shares a single `r14 = rBase + rRootIdx` (or `rBase + (rRootIdx << k)`) base pointer
/// across `>= 2` direct indexed scalar `LoadPtr` instructions at `root_idx + const_off`
/// (e.g. Catmull-Rom 4-tap `h[r4+(b0+0/+2/+4/+6)]`).
pub(crate) struct SharedIndexedLoadPlan {
    pub(crate) skip_insts: HashSet<usize>,
    /// `load_ii -> (is_first, base, root_idx, elem_size, byte_off)`.
    pub(crate) overrides: HashMap<usize, (bool, ValueId, ValueId, u16, u32)>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn analyze_shared_indexed_loads(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    emit_end: usize,
    le16_skip: &HashSet<usize>,
    le16_emit: &HashMap<usize, crate::regalloc::CoalescedLe16>,
    const_off_skip: &HashSet<usize>,
    const_off_overrides: &HashMap<usize, (ValueId, u32)>,
    shared_le16: &SharedLe16Plan,
    total_uses: &HashMap<ValueId, usize>,
) -> SharedIndexedLoadPlan {
    let mut plan = SharedIndexedLoadPlan {
        skip_insts: HashSet::new(),
        overrides: HashMap::new(),
    };
    if !shared_le16.overrides.is_empty() {
        // Avoid conflicting `r14` ownership if `shared_le16` is already active in this BB.
        return plan;
    }

    let fits_imm = |sz: u16, off: u32| -> bool {
        match sz {
            1 => off <= 255,
            2 => off <= 510 && off.is_multiple_of(2),
            4 => off <= 1020 && off.is_multiple_of(4),
            _ => false,
        }
    };

    // 1. Collect `idx_k = BinOp::Add(root_idx, const_off)` definitions (`can_skip` iff 1-use).
    let mut add_defs: HashMap<ValueId, (usize, ValueId, u32, bool)> = HashMap::new();
    for (ii, inst) in bb.insts[..emit_end].iter().enumerate() {
        if let IrInst::BinOp {
            dst,
            op: IrBinOp::Add,
            ty,
            lhs,
            rhs,
            ..
        } = inst
            // A displacement cannot reproduce a narrow index wrap (#530).
            && type_size(cg.program, ty) == 4
        {
            let can_skip = total_uses.get(dst).copied().unwrap_or(0) == 1;
            if let Some(&(c, _)) = cg.cur_consts.get(rhs)
                && (c as u32) <= 1020
            {
                add_defs.insert(*dst, (ii, *lhs, c as u32, can_skip));
            } else if let Some(&(c, _)) = cg.cur_consts.get(lhs)
                && (c as u32) <= 1020
            {
                add_defs.insert(*dst, (ii, *rhs, c as u32, can_skip));
            }
        }
    }

    // 2. Collect 1-use `IndexAddr(base, idx, elem_size)` or 32-bit `BinOp::Add(base, idx)`.
    let mut ia_defs: HashMap<ValueId, (usize, ValueId, ValueId, u16)> = HashMap::new();
    for (ii, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&ii) || le16_emit.contains_key(&ii) || const_off_skip.contains(&ii) {
            continue;
        }
        match inst {
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } if matches!(*elem_size, 1 | 2 | 4)
                && total_uses.get(dst).copied().unwrap_or(0) == 1
                && !cg.cur_consts.contains_key(index) =>
            {
                ia_defs.insert(*dst, (ii, *base, *index, *elem_size));
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } if type_size(cg.program, ty) == 4
                && total_uses.get(dst).copied().unwrap_or(0) == 1
                && !cg.cur_consts.contains_key(lhs)
                && !cg.cur_consts.contains_key(rhs) =>
            {
                if add_defs.contains_key(rhs) {
                    ia_defs.insert(*dst, (ii, *lhs, *rhs, 1));
                } else if add_defs.contains_key(lhs) {
                    ia_defs.insert(*dst, (ii, *rhs, *lhs, 1));
                }
            }
            _ => {}
        }
    }

    // 3. Group `LoadPtr` uses of `ia_defs` by `(base, root_idx, elem_size)`.
    type IdxMember = (usize, usize, Option<usize>, u32);
    let mut groups: HashMap<(ValueId, ValueId, u16), Vec<IdxMember>> = HashMap::new();
    for (ii, inst) in bb.insts[..emit_end].iter().enumerate() {
        if le16_skip.contains(&ii)
            || le16_emit.contains_key(&ii)
            || const_off_overrides.contains_key(&ii)
        {
            continue;
        }
        let IrInst::LoadPtr {
            addr,
            ty,
            volatile: false,
            ..
        } = inst
        else {
            continue;
        };
        let sz = type_size(cg.program, ty);
        if !matches!(sz, 1 | 2 | 4) {
            continue;
        }
        let Some(&(ia_ii, base, idx_val, elem_sz)) = ia_defs.get(addr) else {
            continue;
        };
        if ia_ii >= ii {
            continue;
        }
        let (root_idx, add_ii_opt, byte_off) =
            if let Some(&(add_ii, root, off, can_skip)) = add_defs.get(&idx_val) {
                let Some(bo) = off.checked_mul(u32::from(elem_sz)) else {
                    continue;
                };
                (root, can_skip.then_some(add_ii), bo)
            } else {
                (idx_val, None, 0)
            };
        if !fits_imm(sz, byte_off) {
            continue;
        }
        groups
            .entry((base, root_idx, elem_sz))
            .or_default()
            .push((ii, ia_ii, add_ii_opt, byte_off));
    }

    let r14_safe_in_span = |first_ii: usize, last_ii: usize, group_skip: &HashSet<usize>| -> bool {
        for (idx, inst) in bb.insts.iter().enumerate().take(last_ii + 1).skip(first_ii) {
            if group_skip.contains(&idx) {
                continue;
            }
            if matches!(
                inst,
                IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::Select { .. }
                    | IrInst::MemCopy { .. }
                    | IrInst::MemSet { .. }
                    | IrInst::MemFill { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::StateDispatch { .. }
            ) {
                return false;
            }
            if let Some(d) = inst.dst()
                && idx < last_ii
                && cg.cur_val_regs.get(&d) == Some(&14)
            {
                return false;
            }
            if inst_uses_r14_frame_scratch(cg, fid, inst) {
                return false;
            }
        }
        true
    };

    let mut ordered: Vec<((ValueId, ValueId, u16), Vec<IdxMember>)> = groups
        .into_iter()
        .filter(|(_, entries)| entries.len() >= 2)
        .collect();
    ordered.sort_unstable_by_key(|(_, entries)| entries[0].0);

    let mut active_end: Option<usize> = None;
    for ((base, root_idx, elem_sz), entries) in ordered {
        let first_ii = entries[0].0;
        let last_ii = entries[entries.len() - 1].0;
        if active_end.is_some_and(|e| first_ii <= e) {
            continue;
        }
        let mut group_skip = HashSet::new();
        for &(_, ia_ii, add_ii_opt, _) in &entries {
            group_skip.insert(ia_ii);
            if let Some(add_ii) = add_ii_opt {
                group_skip.insert(add_ii);
            }
        }
        if !r14_safe_in_span(first_ii, last_ii, &group_skip) {
            continue;
        }
        for (pos, &(load_ii, ia_ii, add_ii_opt, byte_off)) in entries.iter().enumerate() {
            plan.overrides
                .insert(load_ii, (pos == 0, base, root_idx, elem_sz, byte_off));
            plan.skip_insts.insert(ia_ii);
            if let Some(add_ii) = add_ii_opt {
                plan.skip_insts.insert(add_ii);
            }
        }
        active_end = Some(last_ii);
    }

    plan
}

impl CodegenPi32v2<'_> {
    pub(crate) fn emit_byte_lines(out: &mut String, bytes: &[u8]) {
        for chunk in bytes.chunks(16) {
            let _ = write!(out, "\t.byte\t");
            for (i, b) in chunk.iter().enumerate() {
                if i > 0 {
                    let _ = write!(out, ", ");
                }
                let _ = write!(out, "0x{b:02X}");
            }
            let _ = writeln!(out);
        }
    }
}

pub(crate) fn collect_phi_copies(
    program: &aun_ir::IrProgram,
    func: &aun_ir::IrFunction,
) -> crate::codegen::PhiCopyMap {
    let mut map = crate::codegen::PhiCopyMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::Phi { dst, ty, incoming } = inst {
                let sz = type_size(program, ty);
                for &(pred_bb, val) in incoming {
                    map.entry((pred_bb, bb.id))
                        .or_default()
                        .push((*dst, val, sz));
                }
            }
        }
    }
    map
}

impl CodegenPi32v2<'_> {
    pub(crate) fn emit_div_fixed_helpers(&mut self) {
        if self.helpers.need_div_fixed_u32 {
            // #522: Exact 64-by-32 unsigned fixed-point division using hardware `rD = rA / rB (u)`:
            //   r0 = ((u64::from(r0) << r2) / u64::from(r1)) as u32.
            // Uses a 1-divide fast path when `hi == 0`, a 2-divide fast path when `d < 65536`,
            // and 16-bit-digit Knuth Algorithm D (2 hardware divides + <=2 corrections/digit)
            // instead of a 32-iteration restoring loop.
            let _ = writeln!(self.asm, "\t.p2align\t1");
            let _ = writeln!(self.asm, "\t.type\t__aun_div_fixed_u32,@function");
            let _ = writeln!(self.asm, "__aun_div_fixed_u32:");
            let _ = writeln!(self.asm, "\t[--sp] = {{rets, r10-r4}}");
            // r6 = d = r1, r4 = lo = r0 << r2, r5 = hi = (r0 >> (32 - r2)) % d
            let _ = writeln!(self.asm, "\tr6 = r1");
            let _ = writeln!(self.asm, "\tr4 = r0 << r2");
            let _ = writeln!(self.asm, "\tr3 = 32");
            let _ = writeln!(self.asm, "\tr3 = r3 - r2");
            let _ = writeln!(self.asm, "\tr5 = r0 >> r3");
            let _ = writeln!(self.asm, "\tr3 = r5 / r6 (u)");
            let _ = writeln!(self.asm, "\tr3 = r3 * r6");
            let _ = writeln!(self.asm, "\tr5 = r5 - r3");
            // Fast path 1: hi == 0 -> single 32/32 hardware divide.
            let _ = writeln!(self.asm, "\tif (r5 != 0) goto .L_dfu_wide");
            let _ = writeln!(self.asm, "\tr0 = r4 / r6 (u)");
            let _ = writeln!(self.asm, "\t{{pc, r10-r4}} = [sp++]");
            // Fast path 2: d < 65536 -> two 32/32 hardware divides (no normalization needed).
            let _ = writeln!(self.asm, ".L_dfu_wide:");
            let _ = writeln!(self.asm, "\tr3 = r6 >> 16");
            let _ = writeln!(self.asm, "\tif (r3 != 0) goto .L_dfu_knuth");
            let _ = writeln!(self.asm, "\tr0 = r5 << 16");
            let _ = writeln!(self.asm, "\tr1 = r4 >> 16");
            let _ = writeln!(self.asm, "\tr0 = r0 | r1");
            let _ = writeln!(self.asm, "\tr7 = r0 / r6 (u)");
            let _ = writeln!(self.asm, "\tr1 = r7 * r6");
            let _ = writeln!(self.asm, "\tr0 = r0 - r1");
            let _ = writeln!(self.asm, "\tr0 = r0 << 16");
            let _ = writeln!(self.asm, "\tr1 = r4.l (u)");
            let _ = writeln!(self.asm, "\tr0 = r0 | r1");
            let _ = writeln!(self.asm, "\tr1 = r0 / r6 (u)");
            let _ = writeln!(self.asm, "\tr0 = r7 << 16");
            let _ = writeln!(self.asm, "\tr0 = r0 | r1");
            let _ = writeln!(self.asm, "\t{{pc, r10-r4}} = [sp++]");
            // General Knuth Algorithm D (base 2^16, d >= 65536, hi < d).
            // 4-step binary search for s = clz(d) in 0..=15 in r2, normalizing r6 = v = d << s.
            let _ = writeln!(self.asm, ".L_dfu_knuth:");
            let _ = writeln!(self.asm, "\tr2 = 0");
            let _ = writeln!(self.asm, "\tr3 = r6 >> 24");
            let _ = writeln!(self.asm, "\tif (r3 != 0) goto .L_dfu_c8");
            let _ = writeln!(self.asm, "\tr6 = r6 << 8");
            let _ = writeln!(self.asm, "\tr2 += 8");
            let _ = writeln!(self.asm, ".L_dfu_c8:");
            let _ = writeln!(self.asm, "\tr3 = r6 >> 28");
            let _ = writeln!(self.asm, "\tif (r3 != 0) goto .L_dfu_c4");
            let _ = writeln!(self.asm, "\tr6 = r6 << 4");
            let _ = writeln!(self.asm, "\tr2 += 4");
            let _ = writeln!(self.asm, ".L_dfu_c4:");
            let _ = writeln!(self.asm, "\tr3 = r6 >> 30");
            let _ = writeln!(self.asm, "\tif (r3 != 0) goto .L_dfu_c2");
            let _ = writeln!(self.asm, "\tr6 = r6 << 2");
            let _ = writeln!(self.asm, "\tr2 += 2");
            let _ = writeln!(self.asm, ".L_dfu_c2:");
            let _ = writeln!(self.asm, "\tr3 = r6 >> 31");
            let _ = writeln!(self.asm, "\tif (r3 != 0) goto .L_dfu_c1");
            let _ = writeln!(self.asm, "\tr6 = r6 << 1");
            let _ = writeln!(self.asm, "\tr2 += 1");
            let _ = writeln!(self.asm, ".L_dfu_c1:");
            let _ = writeln!(self.asm, "\tif (r2 == 0) goto .L_dfu_norm");
            let _ = writeln!(self.asm, "\tr5 = r5 << r2");
            let _ = writeln!(self.asm, "\tr3 = 32");
            let _ = writeln!(self.asm, "\tr3 = r3 - r2");
            let _ = writeln!(self.asm, "\tr0 = r4 >> r3");
            let _ = writeln!(self.asm, "\tr5 = r5 | r0");
            let _ = writeln!(self.asm, "\tr4 = r4 << r2");
            let _ = writeln!(self.asm, ".L_dfu_norm:");
            // r7 = v1 (top 16 bits >= 32768), r8 = v0 (low 16 bits), r9 = 65536 (base B)
            let _ = writeln!(self.asm, "\tr7 = r6 >> 16");
            let _ = writeln!(self.asm, "\tr8 = r6.l (u)");
            let _ = writeln!(self.asm, "\tr9 = 65536");
            // High 16-bit quotient digit q1 in r0, rhat in r1, un1 in r2
            let _ = writeln!(self.asm, "\tr2 = r4 >> 16");
            let _ = writeln!(self.asm, "\tr0 = r5 / r7 (u)");
            let _ = writeln!(self.asm, "\tr3 = r0 * r7");
            let _ = writeln!(self.asm, "\tr1 = r5 - r3");
            let _ = writeln!(self.asm, ".L_dfu_q1_chk:");
            let _ = writeln!(self.asm, "\tif (r0 >= r9) goto .L_dfu_q1_dec");
            let _ = writeln!(self.asm, "\tif (r1 >= r9) goto .L_dfu_q1_ok");
            let _ = writeln!(self.asm, "\tr3 = r0 * r8");
            let _ = writeln!(self.asm, "\tr10 = r1 << 16");
            let _ = writeln!(self.asm, "\tr10 = r10 | r2");
            let _ = writeln!(self.asm, "\tif (r3 <= r10) goto .L_dfu_q1_ok");
            let _ = writeln!(self.asm, ".L_dfu_q1_dec:");
            let _ = writeln!(self.asm, "\tr0 += -1");
            let _ = writeln!(self.asm, "\tr1 = r1 + r7");
            let _ = writeln!(self.asm, "\tgoto .L_dfu_q1_chk");
            let _ = writeln!(self.asm, ".L_dfu_q1_ok:");
            // un21 = ((un32 << 16) | un1) - q1 * v
            let _ = writeln!(self.asm, "\tr5 = r5 << 16");
            let _ = writeln!(self.asm, "\tr5 = r5 | r2");
            let _ = writeln!(self.asm, "\tr3 = r0 * r6");
            let _ = writeln!(self.asm, "\tr5 = r5 - r3");
            let _ = writeln!(self.asm, "\tr4 = r4.l (u)");
            let _ = writeln!(self.asm, "\tr2 = r0");
            // Low 16-bit quotient digit q0 in r0, rhat in r1, un0 in r4
            let _ = writeln!(self.asm, "\tr0 = r5 / r7 (u)");
            let _ = writeln!(self.asm, "\tr3 = r0 * r7");
            let _ = writeln!(self.asm, "\tr1 = r5 - r3");
            let _ = writeln!(self.asm, ".L_dfu_q0_chk:");
            let _ = writeln!(self.asm, "\tif (r0 >= r9) goto .L_dfu_q0_dec");
            let _ = writeln!(self.asm, "\tif (r1 >= r9) goto .L_dfu_q0_ok");
            let _ = writeln!(self.asm, "\tr3 = r0 * r8");
            let _ = writeln!(self.asm, "\tr10 = r1 << 16");
            let _ = writeln!(self.asm, "\tr10 = r10 | r4");
            let _ = writeln!(self.asm, "\tif (r3 <= r10) goto .L_dfu_q0_ok");
            let _ = writeln!(self.asm, ".L_dfu_q0_dec:");
            let _ = writeln!(self.asm, "\tr0 += -1");
            let _ = writeln!(self.asm, "\tr1 = r1 + r7");
            let _ = writeln!(self.asm, "\tgoto .L_dfu_q0_chk");
            let _ = writeln!(self.asm, ".L_dfu_q0_ok:");
            let _ = writeln!(self.asm, "\tr2 = r2 << 16");
            let _ = writeln!(self.asm, "\tr0 = r2 | r0");
            let _ = writeln!(self.asm, "\t{{pc, r10-r4}} = [sp++]");
            let _ = writeln!(
                self.asm,
                "\t.size\t__aun_div_fixed_u32, .-__aun_div_fixed_u32\n"
            );
        }
        if self.helpers.need_div_fixed_s32 {
            // 64-by-32 signed fixed-point division via __aun_div_fixed_u32.
            let _ = writeln!(self.asm, "\t.p2align\t1");
            let _ = writeln!(self.asm, "\t.type\t__aun_div_fixed_s32,@function");
            let _ = writeln!(self.asm, "__aun_div_fixed_s32:");
            let _ = writeln!(self.asm, "\t[--sp] = {{rets, r4}}");
            let _ = writeln!(self.asm, "\tr4 = r0 ^ r1");
            let _ = writeln!(self.asm, "\tr3 = 0");
            let _ = writeln!(self.asm, "\tifs (r0 >= r3) goto .L_dfs_a");
            let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
            let _ = writeln!(self.asm, ".L_dfs_a:");
            let _ = writeln!(self.asm, "\tifs (r1 >= r3) goto .L_dfs_b");
            let _ = writeln!(self.asm, "\tr1 = 0x0 - r1");
            let _ = writeln!(self.asm, ".L_dfs_b:");
            let _ = writeln!(self.asm, "\tcall __aun_div_fixed_u32");
            let _ = writeln!(self.asm, "\tr3 = 0");
            let _ = writeln!(self.asm, "\tifs (r4 >= r3) goto .L_dfs_dn");
            let _ = writeln!(self.asm, "\tr0 = 0x0 - r0");
            let _ = writeln!(self.asm, ".L_dfs_dn:");
            let _ = writeln!(self.asm, "\t{{pc, r4}} = [sp++]");
            let _ = writeln!(
                self.asm,
                "\t.size\t__aun_div_fixed_s32, .-__aun_div_fixed_s32\n"
            );
        }
    }
}
