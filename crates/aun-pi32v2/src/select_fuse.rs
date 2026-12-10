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
    pub(crate) skip: HashSet<usize>,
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
        let mut select_cond_pos: HashMap<ValueId, usize> = HashMap::new();
        let mut select_arm_pos: HashMap<ValueId, usize> = HashMap::new();
        for (idx, inst) in bb.insts[..emit_end].iter().enumerate() {
            if let IrInst::Select {
                cond,
                true_val,
                false_val,
                ..
            } = inst
            {
                select_cond_pos.insert(*cond, idx);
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
                && total_uses.get(dst).copied().unwrap_or(0) == 1
                && let Some(&sel_idx) = select_cond_pos.get(dst)
                && sel_idx > idx
                && type_size(cg.program, ty) <= 4
                && !is_val_clobbered_between(cg, fid, bb, idx, sel_idx, *lhs)
                && !is_val_clobbered_between(cg, fid, bb, idx, sel_idx, *rhs)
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

        Self {
            deferred_cmps,
            cast_i32_to_i16,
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

fn is_pure_rhs_for_rmw(inst: &IrInst) -> bool {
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

pub(crate) fn analyze_shared_le16_bases(
    cg: &CodegenPi32v2<'_>,
    fid: u32,
    bb: &BasicBlock,
    emit_end: usize,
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

    // Map 1-use `BinOp::Add(root, const_even_off)` -> `(add_idx, root, off)`.
    let mut add_defs: HashMap<ValueId, (usize, ValueId, u32)> = HashMap::new();
    for (idx, inst) in bb.insts[..emit_end].iter().enumerate() {
        if let IrInst::BinOp {
            dst,
            op: IrBinOp::Add,
            lhs,
            rhs,
            ..
        } = inst
            && total_uses.get(dst).copied().unwrap_or(0) == 1
        {
            if let Some(&(c, _)) = cg.cur_consts.get(rhs) {
                let off = c as u32;
                if off <= 510 && off.is_multiple_of(2) {
                    add_defs.insert(*dst, (idx, *lhs, off));
                }
            } else if let Some(&(c, _)) = cg.cur_consts.get(lhs) {
                let off = c as u32;
                if off <= 510 && off.is_multiple_of(2) {
                    add_defs.insert(*dst, (idx, *rhs, off));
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
        if let Some(&(add_idx, root, off)) = add_defs.get(&le.index) {
            groups
                .entry((le.base, root))
                .or_default()
                .push((ii, off, Some(add_idx)));
        } else {
            groups
                .entry((le.base, le.index))
                .or_default()
                .push((ii, 0, None));
        }
    }

    // Check that `r14` is never clobbered between the first and last entry of a group
    // (i.e. no calls/selects/inline-asm and every `[r15+off]` spill/reload fits immediate offset).
    let r14_safe_in_span = |first_ii: usize, last_ii: usize| -> bool {
        for inst in &bb.insts[first_ii..=last_ii] {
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
                && !cg.cur_val_regs.contains_key(&d)
                && !cg.cur_consts.contains_key(&d)
                && let Some(&off) = cg.layout.val_offs.get(&(fid, d))
            {
                let sz = cg.layout.val_sizes.get(&(fid, d)).copied().unwrap_or(4);
                let fits = match sz {
                    1 => off <= 255,
                    2 => off <= 510 && off.is_multiple_of(2),
                    _ => off <= 1020 && off.is_multiple_of(4),
                };
                if !fits {
                    return false;
                }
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
        if !r14_safe_in_span(first_ii, last_ii) {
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

        // 2. General 0-branch predicated `Cmp + Select` (#447): `if/ifs (rL op rR) { rD = rT }`.
        let (kw, pos_op, inv_op) = Self::cmp_op_tokens(cmp_op, cmp_signed);
        let dr = self.dst_reg_or(sel_dst, 0);
        let lr = self.load_val_or_reg(0, fid, lhs, cmp_sz, cmp_signed);
        let rr = self.load_val_or_reg(1, fid, rhs, cmp_sz, cmp_signed);
        let t_scratch = [2u8, 0, 1]
            .into_iter()
            .find(|&r| r != lr && r != rr)
            .unwrap_or(2);
        let tr = self.load_val_or_reg(t_scratch, fid, true_val, sel_sz, sel_signed);
        let f_scratch = [0u8, 1, 2, 14]
            .into_iter()
            .find(|&r| r != lr && r != rr && r != tr)
            .unwrap_or(14);
        let fr = self.load_val_or_reg(f_scratch, fid, false_val, sel_sz, sel_signed);

        if dr != lr && dr != rr && dr != tr {
            if dr != fr {
                let _ = writeln!(self.asm, "\tr{dr} = r{fr}");
            }
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {pos_op} r{rr}) {{");
            let _ = writeln!(self.asm, "\t\tr{dr} = r{tr}");
            let _ = writeln!(self.asm, "\t}}");
        } else if dr != lr && dr != rr && dr != fr {
            if dr != tr {
                let _ = writeln!(self.asm, "\tr{dr} = r{tr}");
            }
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {inv_op} r{rr}) {{");
            let _ = writeln!(self.asm, "\t\tr{dr} = r{fr}");
            let _ = writeln!(self.asm, "\t}}");
        } else {
            if fr != 14 {
                let _ = writeln!(self.asm, "\tr14 = r{fr}");
            }
            let _ = writeln!(self.asm, "\t{kw} (r{lr} {pos_op} r{rr}) {{");
            let _ = writeln!(self.asm, "\t\tr14 = r{tr}");
            let _ = writeln!(self.asm, "\t}}");
            let _ = writeln!(self.asm, "\tr{dr} = r14");
        }
        self.finish_dst(dr, fid, sel_dst, sel_sz);
        ii + 1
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

    /// #450: Fold 1-use constant-offset pointer arithmetic (`FieldAddr`, `IndexAddr` with const
    /// index, or 32-bit `BinOp::Add(base, const_imm)`) + scalar `LoadPtr`/`StorePtr` directly
    /// into `[rBase+imm]` / `h[rBase+imm]` / `b[rBase+imm]`.
    pub(crate) fn try_emit_const_offset_mem_op(
        &mut self,
        fid: u32,
        bb: &BasicBlock,
        ii: usize,
        total_uses: &HashMap<ValueId, usize>,
    ) -> bool {
        let Some((addr_dst, base_val, byte_off)) = (match &bb.insts[ii] {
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
            } => self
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
            } if type_size(self.program, ty) == 4 => {
                if let Some(&(c, _)) = self.cur_consts.get(rhs)
                    && (c as u32) <= 1020
                {
                    Some((*dst, *lhs, c as u32))
                } else if let Some(&(c, _)) = self.cur_consts.get(lhs)
                    && (c as u32) <= 1020
                {
                    Some((*dst, *rhs, c as u32))
                } else {
                    None
                }
            }
            _ => None,
        }) else {
            return false;
        };
        if total_uses.get(&addr_dst).copied().unwrap_or(0) != 1 {
            return false;
        }
        let fits_imm = |sz: u16, off: u32| -> bool {
            match sz {
                1 => off <= 255,
                2 => off <= 510 && off.is_multiple_of(2),
                4 => off <= 1020 && off.is_multiple_of(4),
                _ => false,
            }
        };
        match &bb.insts[ii + 1] {
            IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile: false,
            } if *addr == addr_dst && fits_imm(type_size(self.program, ty), byte_off) => {
                let sz = type_size(self.program, ty);
                let br = self.load_val_or_reg(1, fid, base_val, 4, false);
                let dr = self.dst_reg_or(*dst, 0);
                self.emit_load_mem(dr, br, byte_off, sz, is_signed_ty(ty), 14);
                self.finish_dst(dr, fid, *dst, sz);
                true
            }
            IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile: false,
            } if *addr == addr_dst && fits_imm(type_size(self.program, ty), byte_off) => {
                let sz = type_size(self.program, ty);
                let br = self.load_val_or_reg(1, fid, base_val, 4, false);
                let vr = self.load_val_or_reg(0, fid, *val, sz, false);
                self.emit_store_mem(vr, br, byte_off, sz, 14);
                true
            }
            _ => false,
        }
    }
}
