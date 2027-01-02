//! Branch-compare and `DJNZ` countdown-latch fusion for MIR -> VMIR lowering.

use super::*;

/// Policy for lowering general signed 16-bit ordered comparisons via `__aun_cmp_s16` (#546).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CmpS16Mode {
    Inline,
    ColdBlocksOnly,
    AllBlocks,
}

impl CmpS16Mode {
    pub(super) fn uses_helper(self, in_loop: bool) -> bool {
        match self {
            Self::Inline => false,
            Self::ColdBlocksOnly => !in_loop,
            Self::AllBlocks => true,
        }
    }
}

pub(super) fn count_fn_general_signed_i16_cmps(
    program: &IrProgram,
    func: &IrFunction,
    loop_bbs: &HashSet<BlockId>,
) -> (usize, usize) {
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
        }
    }
    let mut total_cmps = 0usize;
    let mut non_loop_cmps = 0usize;
    for bb in &func.blocks {
        let in_loop = loop_bbs.contains(&bb.id);
        for inst in &bb.insts {
            let IrInst::BinOp {
                op, ty, lhs, rhs, ..
            } = inst
            else {
                continue;
            };
            if !matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
                || program.type_size(ty) != 2
                || !is_signed_int(ty)
            {
                continue;
            }
            let is_hi_aligned = if let Some(&c) = consts.get(rhs) {
                let c16 = c as i16;
                match op {
                    IrBinOp::Lt | IrBinOp::Ge => {
                        (c16 as u16) & 0x00FF == 0
                            || (c16 > i16::MIN
                                && (c16 - 1) != 0
                                && ((c16 - 1) as u16) & 0x00FF == 0)
                    }
                    IrBinOp::Le | IrBinOp::Gt => {
                        (c16 != 0 && (c16 as u16) & 0x00FF == 0)
                            || (c16 < i16::MAX && ((c16 + 1) as u16) & 0x00FF == 0)
                    }
                    _ => false,
                }
            } else if let Some(&c) = consts.get(lhs) {
                let c16 = c as i16;
                match op {
                    IrBinOp::Gt | IrBinOp::Le => {
                        (c16 as u16) & 0x00FF == 0
                            || (c16 > i16::MIN
                                && (c16 - 1) != 0
                                && ((c16 - 1) as u16) & 0x00FF == 0)
                    }
                    IrBinOp::Ge | IrBinOp::Lt => {
                        (c16 != 0 && (c16 as u16) & 0x00FF == 0)
                            || (c16 < i16::MAX && ((c16 + 1) as u16) & 0x00FF == 0)
                    }
                    _ => false,
                }
            } else {
                false
            };
            if !is_hi_aligned {
                total_cmps += 1;
                if !in_loop {
                    non_loop_cmps += 1;
                }
            }
        }
    }
    (total_cmps, non_loop_cmps)
}

pub(super) fn compute_cmp_s16_mode(
    program: &IrProgram,
    func: &IrFunction,
    fa: &FnAnalysis,
    total_cmps: usize,
) -> CmpS16Mode {
    if func.cycle_budget.is_some() || func.is_hot {
        return CmpS16Mode::Inline;
    }
    if program.fn_opt_goal(func.id) == OptGoal::Size {
        return CmpS16Mode::AllBlocks;
    }
    let is_overlay = func.overlay_state.is_some() || func.owner_state.is_some();
    if total_cmps >= 10 {
        CmpS16Mode::AllBlocks
    } else if !fa.is_loop_hot || is_overlay || total_cmps >= 6 {
        CmpS16Mode::ColdBlocksOnly
    } else {
        CmpS16Mode::Inline
    }
}

/// Returns true if `program` has at least 3 helper-eligible signed 16-bit comparisons across all
/// non-test functions, amortizing the 7-byte `__aun_cmp_s16` resident helper (#546).
pub(crate) fn program_uses_cmp_s16_helper(program: &IrProgram, all_fns: &[FnAnalysis]) -> bool {
    let mut count = 0usize;
    for (fi, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        let Some(fa) = all_fns.get(fi) else {
            continue;
        };
        let cfg = aun_ir::cfg::Cfg::build(f);
        let mut loop_bbs = HashSet::new();
        for lp in cfg.natural_loops() {
            loop_bbs.extend(lp.body.iter().copied());
        }
        let (total, non_loop) = count_fn_general_signed_i16_cmps(program, f, &loop_bbs);
        if total == 0 {
            continue;
        }
        match compute_cmp_s16_mode(program, f, fa, total) {
            CmpS16Mode::Inline => {}
            CmpS16Mode::ColdBlocksOnly => count += non_loop,
            CmpS16Mode::AllBlocks => count += total,
        }
        if count >= 3 {
            return true;
        }
    }
    false
}

fn flip_cmp_op(op: IrBinOp) -> IrBinOp {
    match op {
        IrBinOp::Eq => IrBinOp::Eq,
        IrBinOp::Ne => IrBinOp::Ne,
        IrBinOp::Lt => IrBinOp::Gt,
        IrBinOp::Le => IrBinOp::Ge,
        IrBinOp::Gt => IrBinOp::Lt,
        IrBinOp::Ge => IrBinOp::Le,
        other => other,
    }
}

fn eval_const_cmp8(op: IrBinOp, signed: bool, a: u8, b: u8) -> Option<bool> {
    if signed {
        let (sa, sb) = (a as i8, b as i8);
        Some(match op {
            IrBinOp::Eq => sa == sb,
            IrBinOp::Ne => sa != sb,
            IrBinOp::Lt => sa < sb,
            IrBinOp::Le => sa <= sb,
            IrBinOp::Gt => sa > sb,
            IrBinOp::Ge => sa >= sb,
            _ => return None,
        })
    } else {
        Some(match op {
            IrBinOp::Eq => a == b,
            IrBinOp::Ne => a != b,
            IrBinOp::Lt => a < b,
            IrBinOp::Le => a <= b,
            IrBinOp::Gt => a > b,
            IrBinOp::Ge => a >= b,
            _ => return None,
        })
    }
}

fn eval_const_cmp16(op: IrBinOp, signed: bool, a: u16, b: u16) -> Option<bool> {
    if signed {
        let (sa, sb) = (a as i16, b as i16);
        Some(match op {
            IrBinOp::Eq => sa == sb,
            IrBinOp::Ne => sa != sb,
            IrBinOp::Lt => sa < sb,
            IrBinOp::Le => sa <= sb,
            IrBinOp::Gt => sa > sb,
            IrBinOp::Ge => sa >= sb,
            _ => return None,
        })
    } else {
        Some(match op {
            IrBinOp::Eq => a == b,
            IrBinOp::Ne => a != b,
            IrBinOp::Lt => a < b,
            IrBinOp::Le => a <= b,
            IrBinOp::Gt => a > b,
            IrBinOp::Ge => a >= b,
            _ => return None,
        })
    }
}

#[derive(Clone, Copy)]
enum BitAndCmpKind<T> {
    Zero(Cond),
    EqSingleBit { mask: T, cond_if_nonzero: Cond },
}

struct MatchedBitAnd<T> {
    and_idx: usize,
    xval: ValueId,
    mask: T,
    cond: Cond,
}

impl<'a> IselCtx<'a> {
    fn ctl_cur_mir_block(&self) -> &'a BasicBlock {
        &self.func.blocks[self.cur_mir_bb_idx]
    }

    fn ctl_const_u8_val(&self, vid: ValueId) -> Option<u8> {
        match self.vals.get(&vid) {
            Some(ValBinding::Const8(b)) => Some(*b),
            _ => None,
        }
    }

    fn ctl_const_u16_val(&self, vid: ValueId) -> Option<u16> {
        match self.vals.get(&vid) {
            Some(ValBinding::Const16(w)) => Some(*w),
            _ => None,
        }
    }

    fn ctl_const_u16_in_bb(&self, bb: &BasicBlock, vid: ValueId) -> Option<u16> {
        if let Some(ValBinding::Const16(w)) = self.vals.get(&vid) {
            return Some(*w);
        }
        bb.insts.iter().find_map(|i| match i {
            IrInst::ConstInt { dst, ty, val }
                if *dst == vid && is_scalar_1_or_2(self.program, ty) == Some(VRegWidth::W16) =>
            {
                Some(*val as u16)
            }
            _ => None,
        })
    }

    fn can_sink_bitand_to_cmp(
        bb: &BasicBlock,
        and_idx: usize,
        cmp_idx: usize,
        mask_vid: ValueId,
    ) -> bool {
        let no_store_between = !bb.insts[and_idx + 1..cmp_idx]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { .. }));
        if no_store_between {
            return true;
        }
        // `isel/mod.rs` already propagates transitive `last_use` through `BinOp` whenever an
        // operand is a `ConstInt` (preventing `direct_load_vals` aliasing across `StoreLocal`).
        bb.insts[..and_idx]
            .iter()
            .any(|i| matches!(i, IrInst::ConstInt { dst, .. } if *dst == mask_vid))
    }

    fn match_fused_bitand_8(
        &self,
        bb: &BasicBlock,
        cmp_idx: usize,
        check_sink: bool,
    ) -> Option<MatchedBitAnd<u8>> {
        let IrInst::BinOp {
            op,
            ref ty,
            lhs,
            rhs,
            ..
        } = bb.insts[cmp_idx]
        else {
            return None;
        };
        if !matches!(ty, IrType::Int(IntType::U8 | IntType::I8)) {
            return None;
        }
        let signed = is_signed_int(ty);
        let (and_v, x_op, k) = match (self.const_u8_in_bb(bb, lhs), self.const_u8_in_bb(bb, rhs)) {
            (_, Some(k)) => (lhs, op, k),
            (Some(k), _) => (rhs, flip_cmp_op(op), k),
            (None, None) => return None,
        };
        if self.use_counts.get(&and_v).copied().unwrap_or(0) != 1 {
            return None;
        }
        let kind = match (x_op, k, signed) {
            (IrBinOp::Eq, 0, _) | (IrBinOp::Le, 0, false) | (IrBinOp::Lt, 1, false) => {
                BitAndCmpKind::Zero(Cond::Z)
            }
            (IrBinOp::Ne, 0, _) | (IrBinOp::Gt, 0, false) | (IrBinOp::Ge, 1, false) => {
                BitAndCmpKind::Zero(Cond::NZ)
            }
            (IrBinOp::Eq, m, _) if m.is_power_of_two() => BitAndCmpKind::EqSingleBit {
                mask: m,
                cond_if_nonzero: Cond::NZ,
            },
            (IrBinOp::Ne, m, _) if m.is_power_of_two() => BitAndCmpKind::EqSingleBit {
                mask: m,
                cond_if_nonzero: Cond::Z,
            },
            _ => return None,
        };
        for (ai, ainst) in bb.insts[..cmp_idx].iter().enumerate().rev() {
            if let IrInst::BinOp {
                dst: ad,
                op: IrBinOp::BitAnd,
                ty: IrType::Int(IntType::U8 | IntType::I8),
                lhs: al,
                rhs: ar,
                ..
            } = ainst
                && *ad == and_v
            {
                let cl = self.const_u8_in_bb(bb, *al);
                let cr = self.const_u8_in_bb(bb, *ar);
                let ok_sink = |mask_vid| {
                    !check_sink || Self::can_sink_bitand_to_cmp(bb, ai, cmp_idx, mask_vid)
                };
                let hit = match kind {
                    BitAndCmpKind::Zero(cond) => {
                        if let Some(m) = cr
                            && ok_sink(*ar)
                        {
                            Some((*al, m, cond))
                        } else if let Some(m) = cl
                            && ok_sink(*al)
                        {
                            Some((*ar, m, cond))
                        } else {
                            None
                        }
                    }
                    BitAndCmpKind::EqSingleBit {
                        mask: want_m,
                        cond_if_nonzero,
                    } => {
                        if cr == Some(want_m) && ok_sink(*ar) {
                            Some((*al, want_m, cond_if_nonzero))
                        } else if cl == Some(want_m) && ok_sink(*al) {
                            Some((*ar, want_m, cond_if_nonzero))
                        } else {
                            None
                        }
                    }
                };
                if let Some((xval, mask, cond)) = hit {
                    return Some(MatchedBitAnd {
                        and_idx: ai,
                        xval,
                        mask,
                        cond,
                    });
                }
                break;
            }
        }
        None
    }

    fn match_fused_bitand_16(
        &self,
        bb: &BasicBlock,
        cmp_idx: usize,
        check_sink: bool,
    ) -> Option<MatchedBitAnd<u16>> {
        let IrInst::BinOp {
            op,
            ref ty,
            lhs,
            rhs,
            ..
        } = bb.insts[cmp_idx]
        else {
            return None;
        };
        if is_scalar_1_or_2(self.program, ty) != Some(VRegWidth::W16) {
            return None;
        }
        let signed = is_signed_int(ty);
        let (and_v, x_op, k) = match (
            self.ctl_const_u16_in_bb(bb, lhs),
            self.ctl_const_u16_in_bb(bb, rhs),
        ) {
            (_, Some(k)) => (lhs, op, k),
            (Some(k), _) => (rhs, flip_cmp_op(op), k),
            (None, None) => return None,
        };
        if self.use_counts.get(&and_v).copied().unwrap_or(0) != 1 {
            return None;
        }
        let kind = match (x_op, k, signed) {
            (IrBinOp::Eq, 0, _) | (IrBinOp::Le, 0, false) | (IrBinOp::Lt, 1, false) => {
                BitAndCmpKind::Zero(Cond::Z)
            }
            (IrBinOp::Ne, 0, _) | (IrBinOp::Gt, 0, false) | (IrBinOp::Ge, 1, false) => {
                BitAndCmpKind::Zero(Cond::NZ)
            }
            (IrBinOp::Eq, m, _) if m.is_power_of_two() => BitAndCmpKind::EqSingleBit {
                mask: m,
                cond_if_nonzero: Cond::NZ,
            },
            (IrBinOp::Ne, m, _) if m.is_power_of_two() => BitAndCmpKind::EqSingleBit {
                mask: m,
                cond_if_nonzero: Cond::Z,
            },
            _ => return None,
        };
        for (ai, ainst) in bb.insts[..cmp_idx].iter().enumerate().rev() {
            if let IrInst::BinOp {
                dst: ad,
                op: IrBinOp::BitAnd,
                ty: aty,
                lhs: al,
                rhs: ar,
                ..
            } = ainst
                && *ad == and_v
                && is_scalar_1_or_2(self.program, aty) == Some(VRegWidth::W16)
            {
                let cl = self.ctl_const_u16_in_bb(bb, *al);
                let cr = self.ctl_const_u16_in_bb(bb, *ar);
                let ok_sink = |mask_vid| {
                    !check_sink || Self::can_sink_bitand_to_cmp(bb, ai, cmp_idx, mask_vid)
                };
                let hit = match kind {
                    BitAndCmpKind::Zero(cond) => {
                        if let Some(m) = cr
                            && ok_sink(*ar)
                        {
                            Some((*al, m, cond))
                        } else if let Some(m) = cl
                            && ok_sink(*al)
                        {
                            Some((*ar, m, cond))
                        } else {
                            None
                        }
                    }
                    BitAndCmpKind::EqSingleBit {
                        mask: want_m,
                        cond_if_nonzero,
                    } => {
                        if cr == Some(want_m) && ok_sink(*ar) {
                            Some((*al, want_m, cond_if_nonzero))
                        } else if cl == Some(want_m) && ok_sink(*al) {
                            Some((*ar, want_m, cond_if_nonzero))
                        } else {
                            None
                        }
                    }
                };
                if let Some((xval, mask, cond)) = hit {
                    return Some(MatchedBitAnd {
                        and_idx: ai,
                        xval,
                        mask,
                        cond,
                    });
                }
                break;
            }
        }
        None
    }

    pub(super) fn detect_fused_branch_cmp(&self, bb: &BasicBlock) -> Option<FusedBranchCmp> {
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        else {
            return None;
        };
        if self.use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            return None;
        }
        // Only fuse if the compare is the last non-const instruction before the terminator
        // (so no intervening instruction overwrites Z80 flags!).
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            match inst {
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => continue,
                IrInst::BinOp {
                    dst,
                    op:
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                } if *dst == cond => {
                    // Detect `(x & imm) == 0 / != 0` (and single-bit `== imm / != imm`) for both
                    // 8-bit and 16-bit operands so the `BitAnd` is skipped and lowered directly
                    // into `bit k, r` / single-byte `and imm8` / zero-test branches.
                    let mut bit_and_idx = None;
                    let mut bit_test = None;
                    if let Some(m8) = self.match_fused_bitand_8(bb, ii, true) {
                        bit_and_idx = Some(m8.and_idx);
                        if m8.mask.is_power_of_two() && self.const_u8_in_bb(bb, m8.xval).is_none() {
                            bit_test = Some((m8.xval, m8.mask.trailing_zeros() as u8, m8.cond));
                        }
                    } else if let Some(m16) = self.match_fused_bitand_16(bb, ii, true) {
                        // Leave `bit_test = None` for 16-bit so `emit_fused_branch_cmp` splits
                        // the pair and emits `bit k, lo/hi` or single-byte `and imm8`.
                        bit_and_idx = Some(m16.and_idx);
                    }
                    return Some(FusedBranchCmp {
                        cmp_idx: ii,
                        bit_and_idx,
                        bit_test,
                        then_bb,
                        else_bb,
                    });
                }
                _ => return None,
            }
        }
        None
    }

    /// Detects the canonical `u8` countdown loop latch (`cnt = cnt - 1; branch(cnt != 0)`),
    /// returning the instructions to fuse directly into `VmirTerm::Djnz`.
    pub(super) fn detect_fused_djnz(&self, bb: &BasicBlock) -> Option<FusedDjnz> {
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = bb.term
        else {
            return None;
        };
        if self.use_counts.get(&cond).copied().unwrap_or(0) != 1 {
            return None;
        }
        // Scan backward from end of block: Cmp -> StoreLocal -> BinOp(Sub 1 / Add -1) -> LoadLocal.
        let n = bb.insts.len();
        if n < 4 {
            return None;
        }
        let cmp_idx = n - 1;
        let IrInst::BinOp {
            dst: cmp_dst,
            op: cmp_op,
            ty: cmp_ty,
            lhs: cmp_lhs,
            rhs: cmp_rhs,
            ..
        } = &bb.insts[cmp_idx]
        else {
            return None;
        };
        if *cmp_dst != cond || !matches!(cmp_ty, IrType::Int(IntType::U8)) {
            return None;
        }
        let is_zero = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(0)))
                || bb
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::ConstInt { dst, val: 0, .. } if *dst == vid))
        };
        let (cmp_val, target_bb, fallthrough_bb) = match cmp_op {
            IrBinOp::Ne if is_zero(*cmp_rhs) => (*cmp_lhs, then_bb, else_bb),
            IrBinOp::Gt if is_zero(*cmp_rhs) => (*cmp_lhs, then_bb, else_bb),
            IrBinOp::Eq if is_zero(*cmp_rhs) => (*cmp_lhs, else_bb, then_bb),
            _ => return None,
        };
        // Accept either direct `dec_val` in `Cmp` OR an immediate reload `cmp_val = LoadLocal(slot)`
        // right after `StoreLocal(slot, dec_val)`.
        let mut search_end = cmp_idx;
        let mut reload_idx: Option<usize> = None;
        let mut expected_slot: Option<SlotId> = None;
        let mut dec_val = cmp_val;
        for ii in (0..cmp_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::LoadLocal { dst, slot, ty }
                    if *dst == cmp_val
                        && matches!(ty, IrType::Int(IntType::U8))
                        && self.use_counts.get(&cmp_val).copied().unwrap_or(0) == 1
                        && self.slot_vreg.contains_key(slot)
                        && !self.slot_frame.contains_key(slot) =>
                {
                    reload_idx = Some(ii);
                    expected_slot = Some(*slot);
                    search_end = ii;
                    break;
                }
                _ => break,
            }
        }
        // Find StoreLocal of `dec_val` right before `search_end` (skipping ConstInt).
        let mut store_idx = None;
        for ii in (0..search_end).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::StoreLocal { slot, val, ty }
                    if matches!(ty, IrType::Int(IntType::U8))
                        && self.slot_vreg.contains_key(slot)
                        && !self.slot_frame.contains_key(slot)
                        && match expected_slot {
                            Some(es) => *slot == es,
                            None => *val == dec_val,
                        } =>
                {
                    dec_val = *val;
                    store_idx = Some((ii, *slot));
                    break;
                }
                _ => return None,
            }
        }
        let (store_idx, slot) = store_idx?;
        let expected_dec_uses = if reload_idx.is_some() { 1 } else { 2 };
        if self.use_counts.get(&dec_val).copied().unwrap_or(0) != expected_dec_uses {
            return None;
        }
        // Find Sub(load_val, 1) or Add(load_val, 255 / -1) right before `store_idx`.
        let mut dec_idx = None;
        let is_one = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(1)))
                || bb
                    .insts
                    .iter()
                    .any(|i| matches!(i, IrInst::ConstInt { dst, val: 1, .. } if *dst == vid))
        };
        let is_neg_one = |vid: ValueId| -> bool {
            matches!(self.vals.get(&vid), Some(ValBinding::Const8(255)))
                || bb.insts.iter().any(|i| {
                    matches!(i, IrInst::ConstInt { dst, val, .. } if *dst == vid && (*val == -1 || *val == 255))
                })
        };
        for ii in (0..store_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    lhs,
                    rhs,
                    ..
                } if *dst == dec_val && *mode != ArithMode::Saturating => {
                    if (*op == IrBinOp::Sub && is_one(*rhs))
                        || (*op == IrBinOp::Add && is_neg_one(*rhs))
                    {
                        dec_idx = Some((ii, *lhs));
                    }
                    break;
                }
                _ => return None,
            }
        }
        let (dec_idx, load_val) = dec_idx?;
        if self.use_counts.get(&load_val).copied().unwrap_or(0) != 1 {
            return None;
        }
        let mut load_idx = None;
        for ii in (0..dec_idx).rev() {
            match &bb.insts[ii] {
                IrInst::ConstInt { .. } => continue,
                IrInst::LoadLocal { dst, slot: ls, .. } if *dst == load_val && *ls == slot => {
                    load_idx = Some(ii);
                    break;
                }
                _ => return None,
            }
        }
        let load_idx = load_idx?;
        let mut skip_insts = vec![load_idx, dec_idx, store_idx, cmp_idx];
        if let Some(ri) = reload_idx {
            skip_insts.push(ri);
        }
        Some(FusedDjnz {
            slot,
            target_bb,
            fallthrough_bb,
            skip_insts,
        })
    }

    fn ctl_split_pair16(&mut self, src: VReg, insts: &mut Vec<VmirInst>) -> (VReg, VReg) {
        let hi = self.vmir.new_vreg(RegClass::Gpr8);
        let lo = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::PairSplit { hi, lo, src });
        (hi, lo)
    }

    fn ctl_mov8_acc(&mut self, src: VReg, insts: &mut Vec<VmirInst>) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Mov8 { dst, src });
        dst
    }

    fn ctl_alu8_acc(
        &mut self,
        op: AluOp8,
        lhs: VReg,
        rhs: VOp8,
        insts: &mut Vec<VmirInst>,
    ) -> VReg {
        let dst = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op,
            dst: Some(dst),
            lhs,
            rhs,
        });
        dst
    }

    fn ctl_cp_acc(&self, lhs: VReg, rhs: VOp8, insts: &mut Vec<VmirInst>) {
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Cp,
            dst: None,
            lhs,
            rhs,
        });
    }

    fn ctl_byte_zero_test(&mut self, byte: VReg, insts: &mut Vec<VmirInst>) {
        let a = self.ctl_mov8_acc(byte, insts);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Or,
            dst: None,
            lhs: a,
            rhs: VOp8::VReg(a),
        });
    }

    /// Emits `ld a, hi; or lo` setting `Z` iff 16-bit `vx == 0` (non-destructive, works on any
    /// GPR16 pair without touching `DE` or running `sbc hl, de`).
    fn ctl_zero_test_16(&mut self, vx: VReg, insts: &mut Vec<VmirInst>) {
        let (hi, lo) = self.ctl_split_pair16(vx, insts);
        let a0 = self.ctl_mov8_acc(hi, insts);
        let _ = self.ctl_alu8_acc(AluOp8::Or, a0, VOp8::VReg(lo), insts);
    }

    fn ctl_materialize_reg16(
        &mut self,
        vid: ValueId,
        cls: RegClass,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VReg> {
        if let Some(ValBinding::Const16(k)) = self.vals.get(&vid) {
            let dst = self.vmir.new_vreg(cls);
            insts.push(VmirInst::Const16 {
                dst,
                val: SymExpr::Addr(*k),
            });
            return Some(dst);
        }
        let v = self.materialize_vreg(vid, insts)?;
        let dst = self.vmir.new_vreg(cls);
        insts.push(VmirInst::Mov16 { dst, src: v });
        Some(dst)
    }

    fn ctl_sbc_hl_const_branch(
        &mut self,
        hl: VReg,
        rhs_const: u16,
        cond: Cond,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> VmirTerm {
        let de = self.vmir.new_vreg(RegClass::BcDe16);
        insts.push(VmirInst::Const16 {
            dst: de,
            val: SymExpr::Addr(rhs_const),
        });
        let diff = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::ClearCarry);
        insts.push(VmirInst::SbcHl {
            dst: diff,
            lhs: hl,
            rhs: de,
        });
        VmirTerm::CondJump {
            cond,
            then_bb: v_then,
            else_bb: v_else,
        }
    }

    fn emit_fused_bitand_branch_8(
        &mut self,
        m8: MatchedBitAnd<u8>,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        if let Some(cx) = self.ctl_const_u8_val(m8.xval) {
            let is_zero = (cx & m8.mask) == 0;
            let taken = if m8.cond == Cond::Z {
                is_zero
            } else {
                !is_zero
            };
            return Some(VmirTerm::Jump(if taken { v_then } else { v_else }));
        }
        if m8.mask == 0 {
            return Some(VmirTerm::Jump(if m8.cond == Cond::Z {
                v_then
            } else {
                v_else
            }));
        }
        if m8.mask.is_power_of_two() {
            let vx = self.materialize_vreg(m8.xval, insts)?;
            insts.push(VmirInst::Bit {
                bit: m8.mask.trailing_zeros() as u8,
                target: VOp8::VReg(vx),
            });
            return Some(VmirTerm::CondJump {
                cond: m8.cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }
        let a0 = self.materialize_acc8(m8.xval, insts)?;
        if m8.mask == 0xFF {
            insts.push(VmirInst::Alu8 {
                op: AluOp8::Or,
                dst: None,
                lhs: a0,
                rhs: VOp8::VReg(a0),
            });
        } else {
            let _ = self.ctl_alu8_acc(AluOp8::And, a0, VOp8::Imm(m8.mask), insts);
        }
        Some(VmirTerm::CondJump {
            cond: m8.cond,
            then_bb: v_then,
            else_bb: v_else,
        })
    }

    fn emit_fused_bitand_branch_16(
        &mut self,
        m16: MatchedBitAnd<u16>,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        if let Some(cx) = self.ctl_const_u16_val(m16.xval) {
            let is_zero = (cx & m16.mask) == 0;
            let taken = if m16.cond == Cond::Z {
                is_zero
            } else {
                !is_zero
            };
            return Some(VmirTerm::Jump(if taken { v_then } else { v_else }));
        }
        if m16.mask == 0 {
            return Some(VmirTerm::Jump(if m16.cond == Cond::Z {
                v_then
            } else {
                v_else
            }));
        }
        let vx = self.materialize_vreg(m16.xval, insts)?;
        if m16.mask == 0xFFFF {
            self.ctl_zero_test_16(vx, insts);
            return Some(VmirTerm::CondJump {
                cond: m16.cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }
        let (hi, lo) = self.ctl_split_pair16(vx, insts);
        // Single-bit mask `1 << k`: `bit k, lo` (k < 8) or `bit (k - 8), hi` (k >= 8), 0 A clobber.
        if m16.mask.is_power_of_two() {
            let k = m16.mask.trailing_zeros() as u8;
            let (byte, bit) = if k < 8 { (lo, k) } else { (hi, k - 8) };
            insts.push(VmirInst::Bit {
                bit,
                target: VOp8::VReg(byte),
            });
            return Some(VmirTerm::CondJump {
                cond: m16.cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }
        let lo_m = (m16.mask & 0xFF) as u8;
        let hi_m = (m16.mask >> 8) as u8;
        // Single-byte mask: test only the non-zero byte (`ld a, lo/hi; and imm8` or `or a`).
        if hi_m == 0 || lo_m == 0 {
            let (byte, mask8) = if hi_m == 0 { (lo, lo_m) } else { (hi, hi_m) };
            if mask8 == 0xFF {
                self.ctl_byte_zero_test(byte, insts);
            } else {
                let a0 = self.ctl_mov8_acc(byte, insts);
                let _ = self.ctl_alu8_acc(AluOp8::And, a0, VOp8::Imm(mask8), insts);
            }
            return Some(VmirTerm::CondJump {
                cond: m16.cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }
        // Two-byte mask: `((hi & hi_m) | (lo & lo_m)) == 0`, skipping `PairJoin` materialization.
        if lo_m == 0xFF {
            let a0 = self.ctl_mov8_acc(hi, insts);
            let a1 = self.ctl_alu8_acc(AluOp8::And, a0, VOp8::Imm(hi_m), insts);
            let _ = self.ctl_alu8_acc(AluOp8::Or, a1, VOp8::VReg(lo), insts);
        } else if hi_m == 0xFF {
            let a0 = self.ctl_mov8_acc(lo, insts);
            let a1 = self.ctl_alu8_acc(AluOp8::And, a0, VOp8::Imm(lo_m), insts);
            let _ = self.ctl_alu8_acc(AluOp8::Or, a1, VOp8::VReg(hi), insts);
        } else {
            let a0 = self.ctl_mov8_acc(lo, insts);
            let a1 = self.ctl_alu8_acc(AluOp8::And, a0, VOp8::Imm(lo_m), insts);
            let tmp = self.vmir.new_vreg(RegClass::Gpr8);
            insts.push(VmirInst::Mov8 { dst: tmp, src: a1 });
            let a2 = self.ctl_mov8_acc(hi, insts);
            let a3 = self.ctl_alu8_acc(AluOp8::And, a2, VOp8::Imm(hi_m), insts);
            let _ = self.ctl_alu8_acc(AluOp8::Or, a3, VOp8::VReg(tmp), insts);
        }
        Some(VmirTerm::CondJump {
            cond: m16.cond,
            then_bb: v_then,
            else_bb: v_else,
        })
    }

    pub(super) fn emit_fused_branch_cmp(
        &mut self,
        cmp_inst: &IrInst,
        then_bb: BlockId,
        else_bb: BlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        let IrInst::BinOp {
            dst: cmp_dst,
            op,
            ref ty,
            lhs,
            rhs,
            ..
        } = *cmp_inst
        else {
            return None;
        };
        let v_then = self.bb_map[&then_bb];
        let v_else = self.bb_map[&else_bb];
        // Carry-wrap branch immediately after fused `rrca`/`rlca` (#827).
        if let Some(&want_c) = self.rot1_carry_branch.get(&cmp_dst) {
            return Some(VmirTerm::CondJump {
                cond: if want_c { Cond::C } else { Cond::NC },
                then_bb: v_then,
                else_bb: v_else,
            });
        }
        if is_scalar_32(self.program, ty) {
            return self.emit_fused_branch_cmp_32(
                op,
                is_signed_int(ty),
                lhs,
                rhs,
                v_then,
                v_else,
                insts,
            );
        }
        let w = is_scalar_1_or_2(self.program, ty)?;
        let signed = is_signed_int(ty);

        // If `detect_fused_branch_cmp` skipped a single-use `BitAnd` operand (`bit_and_idx`),
        // lower the fused bit-test / masked-zero branch directly from that `BitAnd`.
        if !self.vals.contains_key(&lhs) || !self.vals.contains_key(&rhs) {
            let cur_bb = self.ctl_cur_mir_block();
            let cmp_idx = cur_bb
                .insts
                .iter()
                .rposition(|i| i.dst() == Some(cmp_dst))?;
            return match w {
                VRegWidth::W8 => {
                    let m8 = self.match_fused_bitand_8(cur_bb, cmp_idx, false)?;
                    self.emit_fused_bitand_branch_8(m8, v_then, v_else, insts)
                }
                VRegWidth::W16 => {
                    let m16 = self.match_fused_bitand_16(cur_bb, cmp_idx, false)?;
                    self.emit_fused_bitand_branch_16(m16, v_then, v_else, insts)
                }
            };
        }

        if lhs == rhs {
            let taken = matches!(op, IrBinOp::Eq | IrBinOp::Le | IrBinOp::Ge);
            return Some(VmirTerm::Jump(if taken { v_then } else { v_else }));
        }

        match w {
            VRegWidth::W8 => {
                self.emit_fused_branch_cmp_8(op, signed, lhs, rhs, v_then, v_else, insts)
            }
            VRegWidth::W16 => {
                self.emit_fused_branch_cmp_16(op, signed, lhs, rhs, v_then, v_else, insts)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fused_branch_cmp_8(
        &mut self,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        if let (Some(cl), Some(cr)) = (self.ctl_const_u8_val(lhs), self.ctl_const_u8_val(rhs)) {
            let taken = eval_const_cmp8(op, signed, cl, cr)?;
            return Some(VmirTerm::Jump(if taken { v_then } else { v_else }));
        }

        // Normalize single 8-bit constant onto RHS so `cp imm8` / zero-tests / sign-bit
        // fast paths fire symmetrically regardless of operand order.
        let const_norm = match (self.ctl_const_u8_val(lhs), self.ctl_const_u8_val(rhs)) {
            (_, Some(k)) => Some((lhs, op, k)),
            (Some(k), _) => Some((rhs, flip_cmp_op(op), k)),
            (None, None) => None,
        };
        if let Some((var_v, x_op, k)) = const_norm {
            if !signed {
                match (x_op, k) {
                    (IrBinOp::Lt, 0) | (IrBinOp::Gt, 0xFF) => return Some(VmirTerm::Jump(v_else)),
                    (IrBinOp::Ge, 0) | (IrBinOp::Le, 0xFF) => return Some(VmirTerm::Jump(v_then)),
                    _ => {}
                }
            } else {
                match (x_op, k as i8) {
                    (IrBinOp::Lt, i8::MIN) | (IrBinOp::Gt, i8::MAX) => {
                        return Some(VmirTerm::Jump(v_else));
                    }
                    (IrBinOp::Ge, i8::MIN) | (IrBinOp::Le, i8::MAX) => {
                        return Some(VmirTerm::Jump(v_then));
                    }
                    _ => {}
                }
            }

            let zero_cond = match (x_op, k, signed) {
                (IrBinOp::Eq, 0, _) | (IrBinOp::Le, 0, false) | (IrBinOp::Lt, 1, false) => {
                    Some(Cond::Z)
                }
                (IrBinOp::Ne, 0, _) | (IrBinOp::Gt, 0, false) | (IrBinOp::Ge, 1, false) => {
                    Some(Cond::NZ)
                }
                _ => None,
            };
            if let Some(cond) = zero_cond {
                let a = self.materialize_acc8(var_v, insts)?;
                insts.push(VmirInst::Alu8 {
                    op: AluOp8::Or,
                    dst: None,
                    lhs: a,
                    rhs: VOp8::VReg(a),
                });
                return Some(VmirTerm::CondJump {
                    cond,
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }

            if signed && !matches!(x_op, IrBinOp::Eq | IrBinOp::Ne) {
                let ks = k as i8;
                match (x_op, ks) {
                    (IrBinOp::Lt, 0) | (IrBinOp::Le, -1) | (IrBinOp::Ge, 0) | (IrBinOp::Gt, -1) => {
                        let vx = self.materialize_vreg(var_v, insts)?;
                        insts.push(VmirInst::Bit {
                            bit: 7,
                            target: VOp8::VReg(vx),
                        });
                        let want_neg = matches!(x_op, IrBinOp::Lt | IrBinOp::Le);
                        return Some(VmirTerm::CondJump {
                            cond: if want_neg { Cond::NZ } else { Cond::Z },
                            then_bb: v_then,
                            else_bb: v_else,
                        });
                    }
                    (IrBinOp::Gt, 0) | (IrBinOp::Ge, 1) | (IrBinOp::Le, 0) | (IrBinOp::Lt, 1) => {
                        let a0 = self.materialize_acc8(var_v, insts)?;
                        let a1 = self.vmir.new_vreg(RegClass::Acc8);
                        insts.push(VmirInst::Dec8 { dst: a1, src: a0 });
                        self.ctl_cp_acc(a1, VOp8::Imm(0x7F), insts);
                        let want_gt = matches!(x_op, IrBinOp::Gt | IrBinOp::Ge);
                        return Some(VmirTerm::CondJump {
                            cond: if want_gt { Cond::C } else { Cond::NC },
                            then_bb: v_then,
                            else_bb: v_else,
                        });
                    }
                    _ => {}
                }
                let (bound, want_lt) = match x_op {
                    IrBinOp::Lt => (ks, true),
                    IrBinOp::Ge => (ks, false),
                    IrBinOp::Le => (ks + 1, true),
                    IrBinOp::Gt => (ks + 1, false),
                    _ => unreachable!(),
                };
                let aa = self.materialize_acc8(var_v, insts)?;
                let ax = self.ctl_alu8_acc(AluOp8::Xor, aa, VOp8::Imm(0x80), insts);
                self.ctl_cp_acc(ax, VOp8::Imm((bound as u8) ^ 0x80), insts);
                return Some(VmirTerm::CondJump {
                    cond: if want_lt { Cond::C } else { Cond::NC },
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }

            let (imm, cond) = match x_op {
                IrBinOp::Eq => (k, Cond::Z),
                IrBinOp::Ne => (k, Cond::NZ),
                IrBinOp::Lt => (k, Cond::C),
                IrBinOp::Ge => (k, Cond::NC),
                IrBinOp::Le => (k + 1, Cond::C),
                IrBinOp::Gt => (k + 1, Cond::NC),
                _ => return None,
            };
            let a = self.materialize_acc8(var_v, insts)?;
            self.ctl_cp_acc(a, VOp8::Imm(imm), insts);
            return Some(VmirTerm::CondJump {
                cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        if signed && !matches!(op, IrBinOp::Eq | IrBinOp::Ne) {
            let (a_val, b_val, cond) = match op {
                IrBinOp::Lt => (lhs, rhs, Cond::C),
                IrBinOp::Ge => (lhs, rhs, Cond::NC),
                IrBinOp::Gt => (rhs, lhs, Cond::C),
                IrBinOp::Le => (rhs, lhs, Cond::NC),
                _ => unreachable!(),
            };
            let ba = self.materialize_acc8(b_val, insts)?;
            let bx = self.ctl_alu8_acc(AluOp8::Xor, ba, VOp8::Imm(0x80), insts);
            let bg = self.vmir.new_vreg(RegClass::Gpr8);
            insts.push(VmirInst::Mov8 { dst: bg, src: bx });
            let aa = self.materialize_acc8(a_val, insts)?;
            let ax = self.ctl_alu8_acc(AluOp8::Xor, aa, VOp8::Imm(0x80), insts);
            self.ctl_cp_acc(ax, VOp8::VReg(bg), insts);
            return Some(VmirTerm::CondJump {
                cond,
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        let (a_val, b_val, cond) = match op {
            IrBinOp::Eq => (lhs, rhs, Cond::Z),
            IrBinOp::Ne => (lhs, rhs, Cond::NZ),
            IrBinOp::Lt => (lhs, rhs, Cond::C),
            IrBinOp::Ge => (lhs, rhs, Cond::NC),
            IrBinOp::Gt => (rhs, lhs, Cond::C),
            IrBinOp::Le => (rhs, lhs, Cond::NC),
            _ => return None,
        };
        let a = self.materialize_acc8(a_val, insts)?;
        let b = self.materialize_vop8(b_val)?;
        self.ctl_cp_acc(a, b, insts);
        Some(VmirTerm::CondJump {
            cond,
            then_bb: v_then,
            else_bb: v_else,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_signed_const_branch_16(
        &mut self,
        var_v: ValueId,
        x_op: IrBinOp,
        ks: i16,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        // Sign-bit tests against 0 (`x < 0` / `x <= -1` / `x >= 0` / `x > -1`) -> `bit 7, hi`.
        match (x_op, ks) {
            (IrBinOp::Lt, 0) | (IrBinOp::Le, -1) | (IrBinOp::Ge, 0) | (IrBinOp::Gt, -1) => {
                let vx = self.materialize_vreg(var_v, insts)?;
                let (hi, _) = self.ctl_split_pair16(vx, insts);
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(hi),
                });
                let want_neg = matches!(x_op, IrBinOp::Lt | IrBinOp::Le);
                return Some(VmirTerm::CondJump {
                    cond: if want_neg { Cond::NZ } else { Cond::Z },
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }
            // `x > 0` / `x >= 1` / `x <= 0` / `x < 1`: zero test + `bit 7, hi` without `xor 0x80`.
            (IrBinOp::Gt, 0) | (IrBinOp::Ge, 1) | (IrBinOp::Le, 0) | (IrBinOp::Lt, 1) => {
                let want_gt = matches!(x_op, IrBinOp::Gt | IrBinOp::Ge);
                let vx = self.materialize_vreg(var_v, insts)?;
                let (hi, lo) = self.ctl_split_pair16(vx, insts);
                let a0 = self.ctl_mov8_acc(hi, insts);
                let _ = self.ctl_alu8_acc(AluOp8::Or, a0, VOp8::VReg(lo), insts);
                let le_bb = if want_gt { v_else } else { v_then };
                let check_sign_bb = self.alloc_vbid();
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: le_bb,
                        else_bb: check_sign_bb,
                    },
                    check_sign_bb,
                );
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(hi),
                });
                return Some(VmirTerm::CondJump {
                    cond: if want_gt { Cond::Z } else { Cond::NZ },
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }
            _ => {}
        }

        // Canonical half-open signed bound (`x < bound` or `x >= bound`, in `i16::MIN+1..=i16::MAX`).
        let (bound, want_lt) = match x_op {
            IrBinOp::Lt => (ks, true),
            IrBinOp::Ge => (ks, false),
            IrBinOp::Le => (ks + 1, true),
            IrBinOp::Gt => (ks + 1, false),
            _ => unreachable!(),
        };

        // 256B-aligned high-byte signed compare: `(x_hi ^ 0x80) <u (bound_hi ^ 0x80)`.
        if (bound as u16 & 0x00FF) == 0 {
            let biased_hi = ((bound as u16) >> 8) as u8 ^ 0x80;
            let vx = self.materialize_vreg(var_v, insts)?;
            let (hi, _) = self.ctl_split_pair16(vx, insts);
            let a0 = self.ctl_mov8_acc(hi, insts);
            let a1 = self.ctl_alu8_acc(AluOp8::Xor, a0, VOp8::Imm(0x80), insts);
            self.ctl_cp_acc(a1, VOp8::Imm(biased_hi), insts);
            return Some(VmirTerm::CondJump {
                cond: if want_lt { Cond::C } else { Cond::NC },
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // Byte-level signed compare immediately above a non-zero 256B boundary (#546):
        // `CF = ((h_k ^ 0x80) - (x_hi ^ 0x80) - (x_lo != 0) < 0)`.
        let prev = bound - 1;
        if (prev as u16 & 0x00FF) == 0 && prev != 0 && prev != i16::MIN {
            let cb = ((prev as u16) >> 8) as u8 ^ 0x80;
            let vx = self.materialize_vreg(var_v, insts)?;
            let (hi, lo) = self.ctl_split_pair16(vx, insts);
            let a0 = self.ctl_mov8_acc(hi, insts);
            let a1 = self.ctl_alu8_acc(AluOp8::Xor, a0, VOp8::Imm(0x80), insts);
            let hi_b = self.vmir.new_vreg(RegClass::Gpr8);
            insts.push(VmirInst::Mov8 { dst: hi_b, src: a1 });
            let a_zero = self.vmir.new_vreg(RegClass::Acc8);
            insts.push(VmirInst::Const8 {
                dst: a_zero,
                val: 0,
            });
            let a_cf = self.ctl_alu8_acc(AluOp8::Sub, a_zero, VOp8::VReg(lo), insts);
            // Reuse `a_cf` so `Const8` (`cb != 0` -> `ld a, cb`, preserves CF) and `Sbc`
            // remain pinned to the exact same AF bank as `Sub`.
            insts.push(VmirInst::Const8 { dst: a_cf, val: cb });
            let _ = self.ctl_alu8_acc(AluOp8::Sbc, a_cf, VOp8::VReg(hi_b), insts);
            return Some(VmirTerm::CondJump {
                cond: if want_lt { Cond::NC } else { Cond::C },
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // General non-aligned signed constant compare: share `__aun_cmp_s16` when the #546
        // helper policy selects it; otherwise bias `var_v ^ 0x8000` in HL against compile-time
        // biased `Const16(bound ^ 0x8000)` in DE (12-13B, 1 BB).
        let in_loop = self.loop_bbs.contains(&self.cur_mir_bb_id);
        if self.cmp_s16_mode.uses_helper(in_loop) {
            let hl = self.ctl_materialize_reg16(var_v, RegClass::Hl16, insts)?;
            let de = self.vmir.new_vreg(RegClass::Fixed16(PhysReg16::DE));
            insts.push(VmirInst::Const16 {
                dst: de,
                val: SymExpr::Addr(bound as u16),
            });
            insts.push(VmirInst::Call {
                target: "__aun_cmp_s16".to_string(),
                args: vec![
                    (hl, PhysLoc::Reg16(PhysReg16::HL)),
                    (de, PhysLoc::Reg16(PhysReg16::DE)),
                ],
                rets: vec![],
                clobbers: RegMask::HL,
                caller_save: RegMask::NONE,
            });
            return Some(VmirTerm::CondJump {
                cond: if want_lt { Cond::C } else { Cond::NC },
                then_bb: v_then,
                else_bb: v_else,
            });
        }
        let lhs_biased = self.bias_signed16(var_v, insts)?;
        let hl = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::Mov16 {
            dst: hl,
            src: lhs_biased,
        });
        let cond = if want_lt { Cond::C } else { Cond::NC };
        Some(self.ctl_sbc_hl_const_branch(hl, (bound as u16) ^ 0x8000, cond, v_then, v_else, insts))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_unsigned_const_branch_16(
        &mut self,
        var_v: ValueId,
        x_op: IrBinOp,
        k: u16,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        // Tautologies, contradictions, and zero-tests (`< 1`, `<= 0`, `> 0`, `>= 1`) were
        // already handled, so `bound` is strictly in `2..=0xFFFF`.
        let (bound, want_lt) = match x_op {
            IrBinOp::Lt => (k, true),
            IrBinOp::Ge => (k, false),
            IrBinOp::Le => (k + 1, true),
            IrBinOp::Gt => (k + 1, false),
            _ => unreachable!(),
        };

        // 256B-aligned unsigned high-byte-only compare (`bound = hi_k << 8`).
        if (bound & 0x00FF) == 0 {
            let hi_k = (bound >> 8) as u8;
            let vx = self.materialize_vreg(var_v, insts)?;
            let (hi, _) = self.ctl_split_pair16(vx, insts);
            if hi_k == 1 {
                self.ctl_byte_zero_test(hi, insts);
                return Some(VmirTerm::CondJump {
                    cond: if want_lt { Cond::Z } else { Cond::NZ },
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }
            if hi_k == 0x80 {
                insts.push(VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(hi),
                });
                return Some(VmirTerm::CondJump {
                    cond: if want_lt { Cond::Z } else { Cond::NZ },
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }
            let a = self.ctl_mov8_acc(hi, insts);
            self.ctl_cp_acc(a, VOp8::Imm(hi_k), insts);
            return Some(VmirTerm::CondJump {
                cond: if want_lt { Cond::C } else { Cond::NC },
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // Small-constant unsigned compare (`bound in 2..=255`, #96):
        // non-destructive high-byte-zero check followed by 8-bit `cp thresh` on low byte.
        if bound < 256 {
            let thresh = bound as u8;
            let vx = self.materialize_vreg(var_v, insts)?;
            let (hi, lo) = self.ctl_split_pair16(vx, insts);
            self.ctl_byte_zero_test(hi, insts);
            let hi_nz_target = if want_lt { v_else } else { v_then };
            let lo_cmp_bb = self.alloc_vbid();
            self.split_cur_block(
                insts,
                VmirTerm::CondJump {
                    cond: Cond::NZ,
                    then_bb: hi_nz_target,
                    else_bb: lo_cmp_bb,
                },
                lo_cmp_bb,
            );
            let a_lo = self.ctl_mov8_acc(lo, insts);
            self.ctl_cp_acc(a_lo, VOp8::Imm(thresh), insts);
            return Some(VmirTerm::CondJump {
                cond: if want_lt { Cond::C } else { Cond::NC },
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // General unsigned non-aligned constant (`bound > 256`): keep `var_v` in HL.
        let hl = self.ctl_materialize_reg16(var_v, RegClass::Hl16, insts)?;
        let cond = if want_lt { Cond::C } else { Cond::NC };
        Some(self.ctl_sbc_hl_const_branch(hl, bound, cond, v_then, v_else, insts))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_fused_branch_cmp_16(
        &mut self,
        op: IrBinOp,
        signed: bool,
        lhs: ValueId,
        rhs: ValueId,
        v_then: VBlockId,
        v_else: VBlockId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        if let (Some(cl), Some(cr)) = (self.ctl_const_u16_val(lhs), self.ctl_const_u16_val(rhs)) {
            let taken = eval_const_cmp16(op, signed, cl, cr)?;
            return Some(VmirTerm::Jump(if taken { v_then } else { v_else }));
        }

        // Normalize single 16-bit constant onto RHS (`var_v x_op k`).
        let const_norm = match (self.ctl_const_u16_val(lhs), self.ctl_const_u16_val(rhs)) {
            (_, Some(k)) => Some((lhs, op, k)),
            (Some(k), _) => Some((rhs, flip_cmp_op(op), k)),
            (None, None) => None,
        };
        if let Some((var_v, x_op, k)) = const_norm {
            if !signed {
                match (x_op, k) {
                    (IrBinOp::Lt, 0) | (IrBinOp::Gt, 0xFFFF) => {
                        return Some(VmirTerm::Jump(v_else));
                    }
                    (IrBinOp::Ge, 0) | (IrBinOp::Le, 0xFFFF) => {
                        return Some(VmirTerm::Jump(v_then));
                    }
                    _ => {}
                }
            } else {
                match (x_op, k as i16) {
                    (IrBinOp::Lt, i16::MIN) | (IrBinOp::Gt, i16::MAX) => {
                        return Some(VmirTerm::Jump(v_else));
                    }
                    (IrBinOp::Ge, i16::MIN) | (IrBinOp::Le, i16::MAX) => {
                        return Some(VmirTerm::Jump(v_then));
                    }
                    _ => {}
                }
            }

            // 16-bit zero-test branch (`x == 0`, `x != 0`, unsigned `<= 0 / < 1 / > 0 / >= 1`):
            // `ld a, hi; or lo; jr z/nz` (non-destructive, 0 `DE` clobber).
            let zero_cond = match (x_op, k, signed) {
                (IrBinOp::Eq, 0, _) | (IrBinOp::Le, 0, false) | (IrBinOp::Lt, 1, false) => {
                    Some(Cond::Z)
                }
                (IrBinOp::Ne, 0, _) | (IrBinOp::Gt, 0, false) | (IrBinOp::Ge, 1, false) => {
                    Some(Cond::NZ)
                }
                _ => None,
            };
            if let Some(cond) = zero_cond {
                let vx = self.materialize_vreg(var_v, insts)?;
                self.ctl_zero_test_16(vx, insts);
                return Some(VmirTerm::CondJump {
                    cond,
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }

            // Compact `x == 1` / `x != 1` (`dec rr; ld a, hi; or lo`) and `x == 0xFFFF` /
            // `x != 0xFFFF` (`inc rr; ld a, hi; or lo`) without loading a 16-bit immediate.
            if matches!(x_op, IrBinOp::Eq | IrBinOp::Ne) && (k == 1 || k == 0xFFFF) {
                let vx = self.materialize_vreg(var_v, insts)?;
                let adj = self.vmir.new_vreg(RegClass::Gpr16);
                insts.push(if k == 1 {
                    VmirInst::Dec16 { dst: adj, src: vx }
                } else {
                    VmirInst::Inc16 { dst: adj, src: vx }
                });
                self.ctl_zero_test_16(adj, insts);
                return Some(VmirTerm::CondJump {
                    cond: if x_op == IrBinOp::Eq {
                        Cond::Z
                    } else {
                        Cond::NZ
                    },
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }

            if matches!(x_op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
                return if signed {
                    self.emit_signed_const_branch_16(var_v, x_op, k as i16, v_then, v_else, insts)
                } else {
                    self.emit_unsigned_const_branch_16(var_v, x_op, k, v_then, v_else, insts)
                };
            }

            // General 16-bit equality vs non-special constant: keep `var_v` in HL.
            let hl = self.ctl_materialize_reg16(var_v, RegClass::Hl16, insts)?;
            let cond = if x_op == IrBinOp::Eq {
                Cond::Z
            } else {
                Cond::NZ
            };
            return Some(self.ctl_sbc_hl_const_branch(hl, k, cond, v_then, v_else, insts));
        }

        // General signed 16-bit ordered var-vs-var comparison:
        // `sbc hl, de` sets `P/V` on signed 16-bit overflow; `a < b` iff `(S ^ V) == 1`.
        // Test bit 7 of `diff_hi` inside both `no_ovf_bb` and `ovf_bb` (never relying on Z80 `S`
        // surviving across a CFG edge, keeping shadow-bank switching 100% sound), avoiding
        // `xor 0x80` bias on both operands and preserving `A` and `DE`.
        if signed && matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge) {
            let (a_val, b_val, want_lt) = match op {
                IrBinOp::Lt => (lhs, rhs, true),
                IrBinOp::Ge => (lhs, rhs, false),
                IrBinOp::Gt => (rhs, lhs, true),
                IrBinOp::Le => (rhs, lhs, false),
                _ => unreachable!(),
            };
            let in_loop = self.loop_bbs.contains(&self.cur_mir_bb_id);
            if self.cmp_s16_mode.uses_helper(in_loop) {
                self.emit_cmp_s16_call(a_val, b_val, insts)?;
                return Some(VmirTerm::CondJump {
                    cond: if want_lt { Cond::C } else { Cond::NC },
                    then_bb: v_then,
                    else_bb: v_else,
                });
            }
            let hl = self.ctl_materialize_reg16(a_val, RegClass::Hl16, insts)?;
            let de = self.ctl_materialize_reg16(b_val, RegClass::BcDe16, insts)?;
            let diff_hl = self.vmir.new_vreg(RegClass::Hl16);
            insts.push(VmirInst::ClearCarry);
            insts.push(VmirInst::SbcHl {
                dst: diff_hl,
                lhs: hl,
                rhs: de,
            });
            let no_ovf_bb = self.alloc_vbid();
            let ovf_bb = self.alloc_vbid();
            self.split_cur_block(
                insts,
                VmirTerm::CondJump {
                    cond: Cond::PE,
                    then_bb: ovf_bb,
                    else_bb: no_ovf_bb,
                },
                no_ovf_bb,
            );
            // Z80 `sbc hl, rr` sets both `S` (bit 15) and `P/V` (signed overflow), and `jp pe`
            // preserves all flags: branch directly on `S` (`jp m` / `jp p`) without `bit 7, h`.
            self.split_cur_block(
                insts,
                VmirTerm::CondJump {
                    cond: if want_lt { Cond::M } else { Cond::P },
                    then_bb: v_then,
                    else_bb: v_else,
                },
                ovf_bb,
            );
            return Some(VmirTerm::CondJump {
                cond: if want_lt { Cond::P } else { Cond::M },
                then_bb: v_then,
                else_bb: v_else,
            });
        }

        // General unsigned 16-bit var-vs-var ordered & equality compare.
        let (a_val, b_val, cond) = match op {
            IrBinOp::Eq => (lhs, rhs, Cond::Z),
            IrBinOp::Ne => (lhs, rhs, Cond::NZ),
            IrBinOp::Lt => (lhs, rhs, Cond::C),
            IrBinOp::Ge => (lhs, rhs, Cond::NC),
            IrBinOp::Gt => (rhs, lhs, Cond::C),
            IrBinOp::Le => (rhs, lhs, Cond::NC),
            _ => return None,
        };
        let hl = self.ctl_materialize_reg16(a_val, RegClass::Hl16, insts)?;
        let de = self.ctl_materialize_reg16(b_val, RegClass::BcDe16, insts)?;
        let dst = self.vmir.new_vreg(RegClass::Hl16);
        insts.push(VmirInst::ClearCarry);
        insts.push(VmirInst::SbcHl {
            dst,
            lhs: hl,
            rhs: de,
        });
        Some(VmirTerm::CondJump {
            cond,
            then_bb: v_then,
            else_bb: v_else,
        })
    }

    /// Calls the shared compare, which sets the carry when `a < b` as signed words.
    pub(super) fn emit_cmp_s16_call(
        &mut self,
        a: ValueId,
        b: ValueId,
        insts: &mut Vec<VmirInst>,
    ) -> Option<()> {
        let hl = self.ctl_materialize_reg16(a, RegClass::Hl16, insts)?;
        let de = self.ctl_materialize_reg16(b, RegClass::Fixed16(PhysReg16::DE), insts)?;
        insts.push(VmirInst::Call {
            target: "__aun_cmp_s16".to_string(),
            args: vec![
                (hl, PhysLoc::Reg16(PhysReg16::HL)),
                (de, PhysLoc::Reg16(PhysReg16::DE)),
            ],
            rets: vec![],
            clobbers: RegMask::HL,
            caller_save: RegMask::NONE,
        });
        Some(())
    }

    fn bias_signed16(&mut self, vid: ValueId, insts: &mut Vec<VmirInst>) -> Option<VReg> {
        if let Some(ValBinding::Const16(k)) = self.vals.get(&vid) {
            let biased = *k ^ 0x8000;
            let dst = self.vmir.new_vreg(RegClass::Any16);
            insts.push(VmirInst::Const16 {
                dst,
                val: SymExpr::Addr(biased),
            });
            return Some(dst);
        }
        let v = self.materialize_vreg(vid, insts)?;
        let hi = self.vmir.new_vreg(RegClass::Gpr8);
        let lo = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::PairSplit { hi, lo, src: v });
        let a = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Mov8 { dst: a, src: hi });
        let a2 = self.vmir.new_vreg(RegClass::Acc8);
        insts.push(VmirInst::Alu8 {
            op: AluOp8::Xor,
            dst: Some(a2),
            lhs: a,
            rhs: VOp8::Imm(0x80),
        });
        let hi2 = self.vmir.new_vreg(RegClass::Gpr8);
        insts.push(VmirInst::Mov8 { dst: hi2, src: a2 });
        let biased = self.vmir.new_vreg(RegClass::Gpr16);
        insts.push(VmirInst::PairJoin {
            dst: biased,
            hi: hi2,
            lo,
        });
        Some(biased)
    }

    pub(super) fn lower_switch(
        &mut self,
        sw: &SwitchTerm,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        let default_vbb = self.bb_map[&sw.default_bb];
        if sw.cases.is_empty() {
            return Some(VmirTerm::Jump(default_vbb));
        }
        if is_scalar_32(self.program, &sw.ty) {
            return self.lower_switch_32(sw, insts);
        }
        let w = is_scalar_1_or_2(self.program, &sw.ty)?;

        match w {
            VRegWidth::W8 => {
                let discr_v = self.materialize_vreg(sw.discr, insts)?;
                let n = sw.cases.len();
                let mut next_ids = Vec::with_capacity(n);
                for i in 0..n {
                    if i + 1 < n {
                        next_ids.push(self.alloc_vbid());
                    } else {
                        next_ids.push(default_vbb);
                    }
                }
                let mut first_term = None;
                for (i, &(val, tgt)) in sw.cases.iter().enumerate() {
                    let tgt_vbb = self.bb_map[&tgt];
                    let else_vbb = next_ids[i];
                    let a = self.vmir.new_vreg(RegClass::Acc8);
                    let cmp_insts = vec![
                        VmirInst::Mov8 {
                            dst: a,
                            src: discr_v,
                        },
                        VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a,
                            rhs: VOp8::Imm(val as u8),
                        },
                    ];
                    let term = VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: tgt_vbb,
                        else_bb: else_vbb,
                    };
                    if i == 0 {
                        insts.extend(cmp_insts);
                        first_term = Some(term);
                    } else {
                        self.extra_blocks.push(VmirBlock {
                            id: next_ids[i - 1],
                            label: None,
                            insts: cmp_insts,
                            term,
                        });
                    }
                }
                first_term
            }
            VRegWidth::W16 => {
                let discr_v = self.materialize_vreg(sw.discr, insts)?;
                let hi = self.vmir.new_vreg(RegClass::Gpr8);
                let lo = self.vmir.new_vreg(RegClass::Gpr8);
                insts.push(VmirInst::PairSplit {
                    hi,
                    lo,
                    src: discr_v,
                });
                let n = sw.cases.len();
                let mut next_ids = Vec::with_capacity(n);
                for i in 0..n {
                    if i + 1 < n {
                        next_ids.push(self.alloc_vbid());
                    } else {
                        next_ids.push(default_vbb);
                    }
                }
                let mut first_term = None;
                for (i, &(val, tgt)) in sw.cases.iter().enumerate() {
                    let tgt_vbb = self.bb_map[&tgt];
                    let else_vbb = next_ids[i];
                    let hi_vbb = self.alloc_vbid();
                    let w16 = val as u16;
                    let a_lo = self.vmir.new_vreg(RegClass::Acc8);
                    let lo_insts = vec![
                        VmirInst::Mov8 { dst: a_lo, src: lo },
                        VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a_lo,
                            rhs: VOp8::Imm((w16 & 0xFF) as u8),
                        },
                    ];
                    let lo_term = VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: hi_vbb,
                        else_bb: else_vbb,
                    };
                    let a_hi = self.vmir.new_vreg(RegClass::Acc8);
                    let hi_insts = vec![
                        VmirInst::Mov8 { dst: a_hi, src: hi },
                        VmirInst::Alu8 {
                            op: AluOp8::Cp,
                            dst: None,
                            lhs: a_hi,
                            rhs: VOp8::Imm((w16 >> 8) as u8),
                        },
                    ];
                    let hi_term = VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: tgt_vbb,
                        else_bb: else_vbb,
                    };
                    if i == 0 {
                        insts.extend(lo_insts);
                        first_term = Some(lo_term);
                    } else {
                        self.extra_blocks.push(VmirBlock {
                            id: next_ids[i - 1],
                            label: None,
                            insts: lo_insts,
                            term: lo_term,
                        });
                    }
                    self.extra_blocks.push(VmirBlock {
                        id: hi_vbb,
                        label: None,
                        insts: hi_insts,
                        term: hi_term,
                    });
                }
                first_term
            }
        }
    }

    /// Lowers a 16-bit -> `u8 in lo..=hi` saturating clamp plan via the compact `H == 0`
    /// fast path + 8-bit `cp` (#609), avoiding `__aun_cmp_s16` calls.
    pub(super) fn lower_clamp16_plan(
        &mut self,
        plan: &crate::analysis::clamp::Clamp16Plan,
        insts: &mut Vec<VmirInst>,
    ) -> Option<VmirTerm> {
        use crate::analysis::clamp::Clamp16Sink;

        let out_a = self.vmir.new_vreg(RegClass::Acc8);
        if plan.lo == plan.hi {
            insts.push(VmirInst::Const8 {
                dst: out_a,
                val: plan.lo,
            });
        } else if let Some(k) = self.ctl_const_u16_val(plan.val) {
            let clamped = if plan.signed {
                (k as i16).clamp(i16::from(plan.lo), i16::from(plan.hi)) as u8
            } else {
                k.clamp(u16::from(plan.lo), u16::from(plan.hi)) as u8
            };
            insts.push(VmirInst::Const8 {
                dst: out_a,
                val: clamped,
            });
        } else {
            let vx = self.materialize_vreg(plan.val, insts)?;
            let (hi, lo_b) = self.ctl_split_pair16(vx, insts);
            let a_hi = self.ctl_mov8_acc(hi, insts);
            insts.push(VmirInst::Alu8 {
                op: AluOp8::Or,
                dst: None,
                lhs: a_hi,
                rhs: VOp8::VReg(a_hi),
            });
            let [in_byte_bb, hi_bb, done_bb] = self.alloc_vbids();
            if plan.signed {
                let [out_bb, lo_bb] = self.alloc_vbids();
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb: out_bb,
                        else_bb: in_byte_bb,
                    },
                    in_byte_bb,
                );
                insts.push(VmirInst::Mov8 {
                    dst: out_a,
                    src: lo_b,
                });
                if plan.lo > 0 {
                    self.ctl_cp_acc(out_a, VOp8::Imm(plan.lo), insts);
                    let next_bb = if plan.hi < 255 {
                        self.alloc_vbid()
                    } else {
                        done_bb
                    };
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::C,
                            then_bb: lo_bb,
                            else_bb: next_bb,
                        },
                        if plan.hi < 255 { next_bb } else { out_bb },
                    );
                }
                if plan.hi < 255 {
                    self.ctl_cp_acc(out_a, VOp8::Imm(plan.hi + 1), insts);
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::C,
                            then_bb: done_bb,
                            else_bb: hi_bb,
                        },
                        out_bb,
                    );
                } else if plan.lo == 0 {
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), out_bb);
                }
                // `hi != 0`: bit 7 of `a_hi` selects negative (`lo`) vs `>= 256` (`hi`).
                let rot = self.vmir.new_vreg(RegClass::Acc8);
                insts.push(VmirInst::Rlca {
                    dst: rot,
                    src: a_hi,
                });
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::C,
                        then_bb: lo_bb,
                        else_bb: hi_bb,
                    },
                    hi_bb,
                );
                insts.push(VmirInst::Const8 {
                    dst: out_a,
                    val: plan.hi,
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), lo_bb);
                insts.push(VmirInst::Const8 {
                    dst: out_a,
                    val: plan.lo,
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
            } else {
                // Unsigned `u16 -> u8 in lo..=hi`: `hi != 0` always clamps to `hi`.
                self.split_cur_block(
                    insts,
                    VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb: hi_bb,
                        else_bb: in_byte_bb,
                    },
                    in_byte_bb,
                );
                insts.push(VmirInst::Mov8 {
                    dst: out_a,
                    src: lo_b,
                });
                if plan.lo > 0 {
                    let lo_bb = self.alloc_vbid();
                    let next_bb = if plan.hi < 255 {
                        self.alloc_vbid()
                    } else {
                        done_bb
                    };
                    self.ctl_cp_acc(out_a, VOp8::Imm(plan.lo), insts);
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::C,
                            then_bb: lo_bb,
                            else_bb: next_bb,
                        },
                        lo_bb,
                    );
                    insts.push(VmirInst::Const8 {
                        dst: out_a,
                        val: plan.lo,
                    });
                    self.split_cur_block(
                        insts,
                        VmirTerm::Jump(done_bb),
                        if plan.hi < 255 { next_bb } else { hi_bb },
                    );
                }
                if plan.hi < 255 {
                    self.ctl_cp_acc(out_a, VOp8::Imm(plan.hi + 1), insts);
                    self.split_cur_block(
                        insts,
                        VmirTerm::CondJump {
                            cond: Cond::C,
                            then_bb: done_bb,
                            else_bb: hi_bb,
                        },
                        hi_bb,
                    );
                } else if plan.lo == 0 {
                    self.split_cur_block(insts, VmirTerm::Jump(done_bb), hi_bb);
                }
                insts.push(VmirInst::Const8 {
                    dst: out_a,
                    val: plan.hi,
                });
                self.split_cur_block(insts, VmirTerm::Jump(done_bb), done_bb);
            }
        }

        match plan.sink {
            Clamp16Sink::Return => Some(VmirTerm::Ret {
                cond: None,
                vals: vec![(out_a, PhysLoc::Reg8(PhysReg8::A))],
            }),
            Clamp16Sink::StoreLocal { slot, join_bb } => {
                if let Some(&fsid) = self.slot_frame.get(&slot) {
                    insts.push(VmirInst::StoreFrame8 {
                        slot: fsid,
                        offset: 0,
                        src: out_a,
                    });
                } else {
                    let sv = *self.slot_vreg.get(&slot)?;
                    insts.push(VmirInst::Mov8 {
                        dst: sv,
                        src: out_a,
                    });
                }
                Some(VmirTerm::Jump(self.bb_map[&join_bb]))
            }
        }
    }
}

pub(super) struct FusedBranchCmp {
    pub(super) cmp_idx: usize,
    pub(super) bit_and_idx: Option<usize>,
    pub(super) bit_test: Option<(ValueId, u8, Cond)>,
    pub(super) then_bb: BlockId,
    pub(super) else_bb: BlockId,
}

pub(super) struct FusedDjnz {
    pub(super) slot: SlotId,
    pub(super) target_bb: BlockId,
    pub(super) fallthrough_bb: BlockId,
    pub(super) skip_insts: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::LirEmission;

    fn compile_fn_vmir_text(src: &str, fn_name: &str, shadow: bool) -> String {
        let prog = aun_front::compile_str(0, src).expect("front");
        let mut prep = aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        );
        prep.internalize_whole_program_pub_fns = false;
        let prepared = aun_ir::pipeline::prepare(&prog, aun_ir::TargetArch::Z80, &prep);
        let opt_prog = prepared.as_program();
        let fi = opt_prog
            .functions
            .iter()
            .position(|f| f.name == fn_name)
            .unwrap_or_else(|| panic!("function `{fn_name}` not found"));
        let func = &opt_prog.functions[fi];
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(
            opt_prog,
            &crate::CompileOptions::release(),
        );
        let cfg = if shadow {
            RegAllocConfig {
                has_index_regs: true,
                reserved_ix: false,
                save_ix_if_used: false,
                reserved_iy: false,
                save_iy_if_used: false,
                allowed_shadow_mask: RegMask::SHADOW_ALL,
                strategy: crate::vmir::regalloc::AllocStrategy::default(),
            }
        } else {
            RegAllocConfig::main_only(true, false)
        };
        let (compiled, _, _) = compile_mir_fn_via_vmir(
            opt_prog,
            func,
            &analysis.fns[fi],
            &analysis.fns,
            &analysis.fn_clobbers,
            &cfg,
            false,
            false,
        )
        .expect("compile_mir_fn_via_vmir err")
        .unwrap_or_else(|| panic!("`{fn_name}` must lower via VMIR"));
        crate::vmir::verify::verify_vmir(&compiled.vmir, true).expect("post-alloc VMIR verify");

        let mut frame_addrs = HashMap::new();
        for (&sid, &off) in &compiled.slot_offsets {
            frame_addrs.insert(sid, SymExpr::SymOffset("__aun_ram".into(), off as i16));
        }
        let mut asm = LirEmission::new();
        lower::lower_vmir_to_lir(&compiled.vmir, &frame_addrs, &mut asm).expect("lower");
        asm.into_text()
    }

    #[test]
    fn vmir_branch_u16_zero_test_uses_or_not_sbc() {
        let src = r#"
            pub fn is_nz(x: u16) -> u8 {
                if x != 0u16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn is_z_swapped(x: u16) -> u8 {
                if 0u16 == x {
                    unsafe { io_out(0x10u8, 7u8); }
                    return 7u8;
                }
                3u8
            }
            pub fn main() -> u8 {
                is_nz(42u16) +% is_z_swapped(0u16)
            }
        "#;
        for shadow in [false, true] {
            let t1 = compile_fn_vmir_text(src, "is_nz", shadow);
            assert!(t1.contains("or "), "expected `or` zero test:\n{t1}");
            assert!(!t1.contains("sbc hl,"), "unexpected sbc hl:\n{t1}");
            let t2 = compile_fn_vmir_text(src, "is_z_swapped", shadow);
            assert!(t2.contains("or "), "expected `or` zero test:\n{t2}");
            assert!(!t2.contains("sbc hl,"), "unexpected sbc hl:\n{t2}");
        }
    }

    #[test]
    fn vmir_branch_u16_bit_test_and_single_byte_mask() {
        let src = r#"
            pub fn crc_step(crc: u16) -> u16 {
                if (crc & 0x8000u16) != 0u16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return (crc << 1u16) ^ 0x1021u16;
                }
                crc << 1u16
            }
            pub fn low_bit(x: u16) -> u8 {
                if (x & 0x0008u16) == 0u16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                2u8
            }
            pub fn low_mask(x: u16) -> u8 {
                if (x & 0x003Cu16) != 0u16 {
                    unsafe { io_out(0x10u8, 5u8); }
                    return 5u8;
                }
                9u8
            }
            pub fn high_mask(x: u16) -> u8 {
                if (x & 0x3C00u16) == 0u16 {
                    unsafe { io_out(0x10u8, 4u8); }
                    return 4u8;
                }
                8u8
            }
            pub fn main() -> u16 {
                crc_step(0x8001u16)
                    +% (low_bit(8u16) as u16)
                    +% (low_mask(4u16) as u16)
                    +% (high_mask(0x0400u16) as u16)
            }
        "#;
        for shadow in [false, true] {
            let tcrc = compile_fn_vmir_text(src, "crc_step", shadow);
            assert!(tcrc.contains("bit 7, "), "expected bit 7 on hi:\n{tcrc}");
            assert!(!tcrc.contains("and "), "unexpected 16-bit and:\n{tcrc}");
            assert!(!tcrc.contains("sbc hl,"), "unexpected sbc hl:\n{tcrc}");

            let tlo = compile_fn_vmir_text(src, "low_bit", shadow);
            assert!(tlo.contains("bit 3, "), "expected bit 3 on lo:\n{tlo}");
            assert!(!tlo.contains("and "), "unexpected and:\n{tlo}");

            let tlm = compile_fn_vmir_text(src, "low_mask", shadow);
            assert!(tlm.contains("and 0x3C"), "expected single-byte and:\n{tlm}");
            assert!(!tlm.contains("sbc hl,"), "unexpected sbc hl:\n{tlm}");

            let thm = compile_fn_vmir_text(src, "high_mask", shadow);
            assert!(thm.contains("and 0x3C"), "expected single-byte and:\n{thm}");
            assert!(!thm.contains("sbc hl,"), "unexpected sbc hl:\n{thm}");
        }
    }

    #[test]
    fn vmir_branch_signed_i16_zero_and_var_cmp() {
        let src = r#"
            pub fn s_gt_zero(x: i16) -> u8 {
                if x > 0i16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn s_le_zero(x: i16) -> u8 {
                if x <= 0i16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn s_lt_var(a: i16, b: i16) -> u8 {
                if a < b {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn s_le_var(a: i16, b: i16) -> u8 {
                if a <= b {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn s_gt_256(x: i16) -> u8 {
                if x > 256i16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn main() -> u8 {
                let min_v: i16 = 0x8000u16 as i16;
                s_gt_zero(1i16)
                    +% s_le_zero(min_v)
                    +% s_lt_var(min_v, 32767i16)
                    +% s_le_var(32767i16, min_v)
                    +% s_gt_256(257i16)
            }
        "#;
        for shadow in [false, true] {
            let tgt0 = compile_fn_vmir_text(src, "s_gt_zero", shadow);
            assert!(tgt0.contains("bit 7, "), "expected bit 7:\n{tgt0}");
            assert!(!tgt0.contains("xor 0x80"), "unexpected xor 0x80:\n{tgt0}");
            assert!(!tgt0.contains("sbc hl,"), "unexpected sbc hl:\n{tgt0}");

            let tle0 = compile_fn_vmir_text(src, "s_le_zero", shadow);
            assert!(tle0.contains("bit 7, "), "expected bit 7:\n{tle0}");
            assert!(!tle0.contains("xor 0x80"), "unexpected xor 0x80:\n{tle0}");

            let tlt = compile_fn_vmir_text(src, "s_lt_var", shadow);
            assert!(tlt.contains("sbc hl,"), "expected sbc hl:\n{tlt}");
            assert!(
                tlt.contains("jp pe,") || tlt.contains("jp po,"),
                "expected P/V overflow branch:\n{tlt}"
            );
            assert!(
                tlt.contains("jp m,") || tlt.contains("jp p,"),
                "expected direct S-flag jp m/p branch:\n{tlt}"
            );
            assert!(!tlt.contains("bit 7, "), "redundant bit 7:\n{tlt}");
            assert!(!tlt.contains("xor 0x80"), "unexpected xor 0x80:\n{tlt}");

            let tle = compile_fn_vmir_text(src, "s_le_var", shadow);
            assert!(tle.contains("sbc hl,"), "expected sbc hl:\n{tle}");
            assert!(
                tle.contains("jp m,") || tle.contains("jp p,"),
                "expected direct S-flag jp m/p branch:\n{tle}"
            );
            assert!(!tle.contains("bit 7, "), "redundant bit 7:\n{tle}");

            let tgt256 = compile_fn_vmir_text(src, "s_gt_256", shadow);
            assert!(
                tgt256.contains("sbc a, "),
                "expected #546 byte-level sbc:\n{tgt256}"
            );
            assert!(
                !tgt256.contains("sbc hl,"),
                "unexpected 16-bit sbc hl:\n{tgt256}"
            );
        }
    }

    #[test]
    fn vmir_branch_u16_small_const_issue96_and_high_byte() {
        let src = r#"
            pub fn lt_small(x: u16) -> u8 {
                if x < 100u16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn le_small(x: u16) -> u8 {
                if x <= 200u16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn gt_small_swapped(x: u16) -> u8 {
                if 50u16 < x {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn lt_256(x: u16) -> u8 {
                if x < 256u16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn ge_high_bit(x: u16) -> u8 {
                if x >= 0x8000u16 {
                    unsafe { io_out(0x10u8, 1u8); }
                    return 1u8;
                }
                0u8
            }
            pub fn main() -> u8 {
                lt_small(99u16)
                    +% le_small(200u16)
                    +% gt_small_swapped(51u16)
                    +% lt_256(255u16)
                    +% ge_high_bit(0x8000u16)
            }
        "#;
        for shadow in [false, true] {
            let tlt = compile_fn_vmir_text(src, "lt_small", shadow);
            assert!(tlt.contains("or a"), "expected hi-byte or a:\n{tlt}");
            assert!(tlt.contains("cp 0x64"), "expected lo-byte cp 100:\n{tlt}");
            assert!(!tlt.contains("sbc hl,"), "unexpected sbc hl:\n{tlt}");

            let tle = compile_fn_vmir_text(src, "le_small", shadow);
            assert!(tle.contains("or a"), "expected hi-byte or a:\n{tle}");
            assert!(tle.contains("cp 0xC9"), "expected lo-byte cp 201:\n{tle}");
            assert!(!tle.contains("sbc hl,"), "unexpected sbc hl:\n{tle}");

            let tgt = compile_fn_vmir_text(src, "gt_small_swapped", shadow);
            assert!(tgt.contains("or a"), "expected hi-byte or a:\n{tgt}");
            assert!(tgt.contains("cp 0x33"), "expected lo-byte cp 51:\n{tgt}");
            assert!(!tgt.contains("sbc hl,"), "unexpected sbc hl:\n{tgt}");

            let t256 = compile_fn_vmir_text(src, "lt_256", shadow);
            assert!(t256.contains("or a"), "expected hi-only or a:\n{t256}");
            assert!(!t256.contains("cp "), "unexpected lo cp for < 256:\n{t256}");

            let thb = compile_fn_vmir_text(src, "ge_high_bit", shadow);
            assert!(
                thb.contains("bit 7, "),
                "expected bit 7 for >= 0x8000:\n{thb}"
            );
            assert!(!thb.contains("sbc hl,"), "unexpected sbc hl:\n{thb}");
        }
    }

    #[test]
    fn issue609_clamp16_uses_h_zero_fast_path_and_issue885_2d_unroll_hoists_iy() {
        let clamp_src = r#"
static mut G_OUT: u8 = 0u8;
pub fn clamp_i16_mid(v: i16) -> u8 { v as| u8 in 20..=224 }
pub fn clamp_i16_full(v: i16) -> u8 { v as| u8 in 0..=255 }
pub fn clamp_i16_lo(v: i16) -> u8 { v as| u8 in 10..=255 }
pub fn clamp_u16_mid(v: u16) -> u8 { v as| u8 in 10..=200 }
pub fn clamp_u16_hi(v: u16) -> u8 { v as| u8 in 0..=200 }
pub fn clamp_store(v: i16) -> u8 {
    let x: u8 = (v >> 6i16) as| u8 in 24..=248;
    G_OUT = x;
    x +% 1u8
}
"#;
        for shadow in [false, true] {
            for name in [
                "clamp_i16_mid",
                "clamp_i16_full",
                "clamp_i16_lo",
                "clamp_u16_mid",
                "clamp_u16_hi",
                "clamp_store",
            ] {
                let asm = compile_fn_vmir_text(clamp_src, name, shadow);
                assert!(
                    asm.contains("or a") && !asm.contains("__aun_cmp_s16"),
                    "issue #609 {name} (shadow={shadow}) must use H==0 fast path:\n{asm}"
                );
            }
        }

        let unroll_src = r#"
#[hot]
pub fn copy_plain(d_in: u16, s_in: u16, w: u8, h: u8, stride: u16) {
    if w == 0u8 || h == 0u8 { return; }
    let mut d = d_in;
    let mut s = s_in;
    let ss: u16 = w as u16;
    unsafe {
        for _row in 0u8..h {
            for x in 0u8..w {
                mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
            }
            d = d +% stride;
            s = s +% ss;
        }
    }
}
#[hot]
pub fn copy_unroll(d_in: u16, s_in: u16, w: u8, h: u8, stride: u16) {
    if w == 0u8 || h == 0u8 { return; }
    let mut d = d_in;
    let mut s = s_in;
    let ss: u16 = w as u16;
    unsafe {
        #[unroll(100%)]
        for _row in 0u8..h {
            for x in 0u8..w {
                mem_write_u8(d +% (x as u16), mem_read_u8(s +% (x as u16)));
            }
            d = d +% stride;
            s = s +% ss;
        }
    }
}
"#;
        let mut ir = aun_front::compile_str(0, unroll_src).expect("front #885");
        ir.opt_goal = OptGoal::Size;
        let mut prep = aun_ir::pipeline::PrepareOptions::from_checks(
            true, false, false, false, false, false, false,
        );
        prep.internalize_whole_program_pub_fns = false;
        let mut prepared = aun_ir::pipeline::prepare_with_cost_model_and_hook(
            &ir,
            aun_ir::TargetArch::Z80,
            &prep,
            &crate::cost_model::Z80CostModel,
            |p| crate::loop_opt::optimize_z80_specific_mir(p, true),
        );
        crate::loop_opt::lower_volatile_copies(prepared.as_program_mut());
        let prog = prepared.as_program();
        let analysis = crate::analysis::ProgramAnalysis::analyze_with_options(
            prog,
            &crate::CompileOptions::release(),
        );
        let lower_one = |name: &str, shadow: bool| -> String {
            let fi = prog.functions.iter().position(|f| f.name == name).unwrap();
            let cfg = if shadow {
                crate::vmir::regalloc::RegAllocConfig {
                    has_index_regs: true,
                    reserved_ix: false,
                    save_ix_if_used: false,
                    reserved_iy: false,
                    save_iy_if_used: true,
                    allowed_shadow_mask: RegMask::SHADOW_ALL,
                    strategy: crate::vmir::regalloc::AllocStrategy::default(),
                }
            } else {
                crate::vmir::regalloc::RegAllocConfig::main_only(true, false)
            };
            let (compiled, _, _) = compile_mir_fn_via_vmir(
                prog,
                &prog.functions[fi],
                &analysis.fns[fi],
                &analysis.fns,
                &analysis.fn_clobbers,
                &cfg,
                false,
                false,
            )
            .expect("compile")
            .expect("vmir");
            crate::vmir::verify::verify_vmir(&compiled.vmir, true).expect("verify");
            let frame_addrs: HashMap<FrameSlotId, SymExpr> = compiled
                .slot_offsets
                .iter()
                .map(|(&s, &o)| (s, SymExpr::SymOffset("__aun_ram".into(), o as i16)))
                .collect();
            let mut em = LirEmission::new();
            crate::vmir::lower::lower_vmir_to_lir(&compiled.vmir, &frame_addrs, &mut em)
                .expect("lower");
            em.into_text()
        };
        for shadow in [false, true] {
            let plain = lower_one("copy_plain", shadow);
            assert!(
                plain.contains("ldir") && !plain.contains("__aun_ldi8_"),
                "issue #885 copy_plain must keep ldir (shadow={shadow}):\n{plain}"
            );
            let unroll = lower_one("copy_unroll", shadow);
            assert!(
                unroll.contains("__aun_ldi8_2d_")
                    && unroll.contains("jp (iy)")
                    && !unroll.contains("ldir"),
                "issue #885 copy_unroll must hoist IY and emit 8x ldi slide (shadow={shadow}):\n{unroll}"
            );
        }
    }
}
