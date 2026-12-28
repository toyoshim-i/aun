use super::super::super::{BitPackAction, U8PackTerm};
use super::CountdownBranch;
use crate::analysis::{count_val_uses, is_signed_ty};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

#[allow(clippy::too_many_arguments)]
pub(in crate::codegen::func) fn only_folded_consts_between(
    program: &IrProgram,
    func: &IrFunction,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    bi: usize,
    bb: &BasicBlock,
    start_ii: usize,
    end_ii: usize,
    skip_set: &HashSet<(usize, usize)>,
) -> bool {
    ((start_ii + 1)..end_ii).all(|k| {
        skip_set.contains(&(bi, k))
            || matches!(
                bb.insts[k],
                IrInst::ConstInt { dst, .. }
                    if crate::analysis::is_const_always_folded(
                        program,
                        func,
                        dst,
                        fused_cmp_dsts,
                        skip_set,
                    )
            )
    })
}

#[allow(clippy::too_many_arguments)]
fn can_fuse_u8_term_across(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    val_offsets: &[u16],
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    bi: usize,
    bb: &BasicBlock,
    t_ii: usize,
    target_ii: usize,
    x_v: ValueId,
    skip_set: &HashSet<(usize, usize)>,
) -> bool {
    if only_folded_consts_between(
        program,
        func,
        fused_cmp_dsts,
        bi,
        bb,
        t_ii,
        target_ii,
        skip_set,
    ) {
        return true;
    }
    if fn_consts.contains_key(&x_v) {
        return true;
    }
    let Some(&xa) = val_offsets.get(x_v as usize) else {
        return false;
    };
    if xa == u16::MAX {
        return true;
    }
    let xsz = fa.val_sizes.get(&x_v).copied().unwrap_or(1).clamp(1, 4);
    for m_ii in (t_ii + 1)..target_ii {
        if skip_set.contains(&(bi, m_ii)) {
            continue;
        }
        let inst_m = &bb.insts[m_ii];
        if matches!(
            inst_m,
            IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. }
                if crate::analysis::is_const_always_folded(
                    program,
                    func,
                    *dst,
                    fused_cmp_dsts,
                    skip_set,
                )
        ) {
            continue;
        }
        if matches!(
            inst_m,
            IrInst::StoreLocal { .. }
                | IrInst::StorePtr { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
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
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm(_)
        ) {
            return false;
        }
        if crate::regalloc::inst_internal_clobber_mask(program, inst_m, fn_consts) != RegMask::NONE
        {
            return false;
        }
        if let Some(m_dst) = inst_m.dst()
            && !fa.direct_reg_dsts.contains_key(&m_dst)
            && !fused_cmp_dsts.contains(&m_dst)
            && let Some(&ma) = val_offsets.get(m_dst as usize)
            && ma != u16::MAX
        {
            let msz = fa.val_sizes.get(&m_dst).copied().unwrap_or(2).clamp(1, 4);
            if xa < ma.saturating_add(msz) && ma < xa.saturating_add(xsz) {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
fn inst_preserves_de(
    program: &IrProgram,
    fa: &crate::analysis::FnAnalysis,
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    known_ix_disp: &HashMap<ValueId, i8>,
    known_const_or_rom: &HashSet<ValueId>,
    inst: &IrInst,
) -> bool {
    if let Some(d) = inst.dst()
        && fa
            .direct_reg_dsts
            .get(&d)
            .is_some_and(|r| r.mask().intersects(RegMask::DE))
    {
        return false;
    }
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. } => true,
        IrInst::LoadLocal { ty, .. } => program.type_size(ty) <= 2,
        IrInst::StoreLocal { slot, ty, .. } => {
            program.type_size(ty) <= 2
                && !fa.is_ix_local_slot(*slot)
                && !fa.is_ix_alias_slot(*slot)
                && !fa
                    .reg_alloc
                    .slot_reg(*slot)
                    .is_some_and(|r| r.mask().intersects(RegMask::DE))
        }
        IrInst::FieldAddr {
            base, byte_offset, ..
        } => {
            *byte_offset <= 3
                || known_const_or_rom.contains(base)
                || known_ix_disp
                    .get(base)
                    .is_some_and(|&d| (-128..=125).contains(&(d as i32 + *byte_offset as i32)))
        }
        IrInst::LoadPtr { ty, .. } => program.type_size(ty) == 1,
        IrInst::Cast { from_ty, to_ty, .. } => {
            !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
                && program.type_size(from_ty) <= 2
                && program.type_size(to_ty) <= 2
        }
        IrInst::UnOp { ty, .. } => program.type_size(ty) <= 2,
        IrInst::BitCount { .. } => true,
        IrInst::BinOp {
            dst,
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            if matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) || *ty == IrType::Bool
                || matches!(ty, IrType::Fixed { .. })
                || fused_cmp_dsts.contains(dst)
            {
                return false;
            }
            match program.type_size(ty) {
                1 if *mode != ArithMode::Saturating => match op {
                    IrBinOp::Shl | IrBinOp::Shr => fn_consts.contains_key(rhs),
                    IrBinOp::Add
                    | IrBinOp::Sub
                    | IrBinOp::BitAnd
                    | IrBinOp::BitOr
                    | IrBinOp::BitXor => fn_consts.contains_key(rhs),
                    IrBinOp::Mul => fn_consts
                        .get(rhs)
                        .or_else(|| fn_consts.get(lhs))
                        .is_some_and(|&c| {
                            let k = (c & 0xFF) as u8;
                            matches!(k, 0 | 1 | 0xFF | 0x80) || k.is_power_of_two()
                        }),
                    _ => false,
                },
                2 => match op {
                    IrBinOp::Shl | IrBinOp::Shr => fn_consts.contains_key(rhs),
                    IrBinOp::Add | IrBinOp::Sub if *mode != ArithMode::Saturating => {
                        fn_consts.get(rhs).is_some_and(|&c| (0..=3).contains(&c))
                    }
                    IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => {
                        fn_consts.contains_key(lhs) || fn_consts.contains_key(rhs)
                    }
                    _ => false,
                },
                _ => false,
            }
        }
        _ => false,
    }
}

#[allow(clippy::too_many_arguments)]
fn can_read_u8_val_across(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    val_offsets: &[u16],
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    addr_taken_locals: &HashSet<SlotId>,
    def_ii_in_bb: &HashMap<ValueId, usize>,
    bi: usize,
    bb: &BasicBlock,
    from_ii: usize,
    to_ii: usize,
    x_v: ValueId,
    skip_set: &HashSet<(usize, usize)>,
    extra_skips: &[usize],
) -> bool {
    let is_skipped = |m_ii: usize| skip_set.contains(&(bi, m_ii)) || extra_skips.contains(&m_ii);
    if fn_consts.contains_key(&x_v) {
        return true;
    }
    if extra_skips.is_empty()
        && only_folded_consts_between(
            program,
            func,
            fused_cmp_dsts,
            bi,
            bb,
            from_ii,
            to_ii,
            skip_set,
        )
    {
        return true;
    }

    let reg_preserved = |reg: RegLoc, watch_slot: Option<SlotId>| -> bool {
        let mask = reg.mask();
        for m_ii in (from_ii + 1)..to_ii {
            if is_skipped(m_ii) {
                continue;
            }
            let inst_m = &bb.insts[m_ii];
            if matches!(
                inst_m,
                IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. }
                    if crate::analysis::is_const_always_folded(
                        program,
                        func,
                        *dst,
                        fused_cmp_dsts,
                        skip_set,
                    )
            ) {
                continue;
            }
            match inst_m {
                IrInst::StoreLocal { slot, .. } => {
                    if watch_slot == Some(*slot) {
                        return false;
                    }
                    if fa
                        .reg_alloc
                        .slot_reg(*slot)
                        .is_some_and(|r| r.mask().intersects(mask))
                    {
                        return false;
                    }
                }
                IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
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
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm(_) => return false,
                _ => {}
            }
            if crate::regalloc::inst_internal_clobber_mask(program, inst_m, fn_consts)
                .intersects(mask)
            {
                return false;
            }
            if let Some(m_dst) = inst_m.dst()
                && fa
                    .direct_reg_dsts
                    .get(&m_dst)
                    .is_some_and(|r| r.mask().intersects(mask))
            {
                return false;
            }
        }
        true
    };

    if let Some(&def_ii) = def_ii_in_bb.get(&x_v)
        && let IrInst::LoadLocal { slot, .. } = &bb.insts[def_ii]
    {
        if bi == 0
            && let Some(&ep_reg) = fa.entry_direct_params.get(slot)
        {
            return match ep_reg {
                crate::analysis::EntryParamReg::A => false,
                crate::analysis::EntryParamReg::Reg(reg) => reg_preserved(reg, Some(*slot)),
            };
        }
        if let Some(reg) = fa.reg_alloc.slot_reg(*slot) {
            return reg_preserved(reg, Some(*slot));
        }
        let escaped = addr_taken_locals.contains(slot);
        for m_ii in (from_ii + 1)..to_ii {
            if is_skipped(m_ii) {
                continue;
            }
            match &bb.insts[m_ii] {
                IrInst::StoreLocal { slot: s, .. } if s == slot => return false,
                IrInst::StorePtr { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm(_)
                    if escaped =>
                {
                    return false;
                }
                _ => {}
            }
        }
        return true;
    }

    if let Some(&reg) = fa.direct_reg_dsts.get(&x_v) {
        return reg_preserved(reg, None);
    }

    let xa = val_offsets.get(x_v as usize).copied().unwrap_or(u16::MAX);
    if xa == u16::MAX {
        return false;
    }
    let xsz = fa.val_sizes.get(&x_v).copied().unwrap_or(1).clamp(1, 4);
    for m_ii in (from_ii + 1)..to_ii {
        if is_skipped(m_ii) {
            continue;
        }
        let inst_m = &bb.insts[m_ii];
        if matches!(inst_m, IrInst::InlineAsm(_)) {
            return false;
        }
        if let Some(m_dst) = inst_m.dst()
            && !fa.direct_reg_dsts.contains_key(&m_dst)
            && !fused_cmp_dsts.contains(&m_dst)
            && let Some(&ma) = val_offsets.get(m_dst as usize)
            && ma != u16::MAX
        {
            let msz = fa.val_sizes.get(&m_dst).copied().unwrap_or(2).clamp(1, 4);
            if xa < ma.saturating_add(msz) && ma < xa.saturating_add(xsz) {
                return false;
            }
        }
    }
    true
}

#[allow(clippy::too_many_arguments)]
pub(in crate::codegen::func) fn collect_bb_bitpack_plans(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    val_offsets: &[u16],
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    addr_taken_locals: &HashSet<SlotId>,
    countdown_branches: &[Option<CountdownBranch>],
    bi: usize,
    bb: &BasicBlock,
    limit_ii: usize,
    fused_skip_insts: &mut HashSet<(usize, usize)>,
    fused_u8_shl16: &mut HashMap<ValueId, U8PackTerm>,
    fused_bitor_u8_term: &mut HashMap<ValueId, (ValueId, U8PackTerm)>,
    fused_byte_pack: &mut HashMap<ValueId, (ValueId, ValueId)>,
    bitpack_actions: &mut HashMap<ValueId, BitPackAction>,
) {
    let _ = countdown_branches;
    let mut known_ix_disp: HashMap<ValueId, i8> = HashMap::new();
    let mut known_const_or_rom: HashSet<ValueId> = HashSet::new();
    let mut ix_param_addr_vals: HashMap<ValueId, i8> = HashMap::new();
    let mut def_ii_in_bb: HashMap<ValueId, usize> = HashMap::new();
    let mut all_u8_casts: HashMap<ValueId, (usize, ValueId)> = HashMap::new();
    let mut all_u8_shl8: HashMap<ValueId, (usize, usize, ValueId, ValueId)> = HashMap::new();
    let mut u8_terms: HashMap<ValueId, (usize, U8PackTerm)> = HashMap::new();
    let mut bitor_nodes: HashMap<ValueId, (usize, ValueId, ValueId)> = HashMap::new();

    // Pre-scan direct `((hi as u16) << 8) | (lo as u16)` (and `+`) byte-pair packs (#556).
    // Unlike the `DE`-accumulator chain below, direct `ld h, hi; ld l, lo` composition does
    // not clobber `DE` and handles multi-use CSE'd `(x as u16) << 8` / `(y as u16)` halves.
    for (ii, inst) in bb.insts[..limit_ii].iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_ii_in_bb.insert(d, ii);
        }
        if fused_skip_insts.contains(&(bi, ii)) {
            continue;
        }
        match inst {
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if !is_signed_ty(from_ty)
                && !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
                && program.type_size(from_ty) == 1
                && program.type_size(to_ty) == 2
                && *to_ty != IrType::Bool =>
            {
                all_u8_casts.insert(*dst, (ii, *val));
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::Shl,
                ty,
                lhs,
                rhs,
                ..
            } if program.type_size(ty) == 2
                && !matches!(ty, IrType::Fixed { .. })
                && fn_consts.get(rhs) == Some(&8) =>
            {
                if let Some(&(cast_ii, x_v)) = all_u8_casts.get(lhs) {
                    all_u8_shl8.insert(*dst, (ii, cast_ii, *lhs, x_v));
                }
            }
            _ => {}
        }
    }
    let mut byte_pack_uses: HashMap<ValueId, usize> = HashMap::new();
    let mut byte_pack_roots: HashSet<usize> = HashSet::new();
    for (ii, inst) in bb.insts[..limit_ii].iter().enumerate() {
        if fused_skip_insts.contains(&(bi, ii)) {
            continue;
        }
        let IrInst::BinOp {
            dst,
            op: IrBinOp::BitOr | IrBinOp::Add,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } = inst
        else {
            continue;
        };
        if program.type_size(ty) != 2
            || matches!(ty, IrType::Fixed { .. })
            || *mode == ArithMode::Saturating
            || *lhs == *rhs
        {
            continue;
        }
        for &(hi_cand, lo_cand) in &[(*lhs, *rhs), (*rhs, *lhs)] {
            if let Some(&(shl_ii, hi_cast_ii, hi_cast_v, hi_v)) = all_u8_shl8.get(&hi_cand)
                && let Some(&(lo_cast_ii, lo_v)) = all_u8_casts.get(&lo_cand)
            {
                let is_load_ptr = |v: ValueId| {
                    def_ii_in_bb
                        .get(&v)
                        .is_some_and(|&d_ii| matches!(bb.insts[d_ii], IrInst::LoadPtr { .. }))
                };
                let mut extra_skips_buf = [usize::MAX; 3];
                let mut n_extra = 0;
                if !is_load_ptr(hi_v) && !is_load_ptr(lo_v) {
                    if count_val_uses(func, hi_cand) == 1
                        && !fa.direct_reg_dsts.contains_key(&hi_cand)
                    {
                        extra_skips_buf[n_extra] = shl_ii;
                        n_extra += 1;
                        if count_val_uses(func, hi_cast_v) == 1
                            && !fa.direct_reg_dsts.contains_key(&hi_cast_v)
                        {
                            extra_skips_buf[n_extra] = hi_cast_ii;
                            n_extra += 1;
                        }
                    }
                    if count_val_uses(func, lo_cand) == 1
                        && !fa.direct_reg_dsts.contains_key(&lo_cand)
                    {
                        extra_skips_buf[n_extra] = lo_cast_ii;
                        n_extra += 1;
                    }
                }
                let extra_skips = &extra_skips_buf[..n_extra];
                if can_read_u8_val_across(
                    program,
                    func,
                    fa,
                    val_offsets,
                    fn_consts,
                    fused_cmp_dsts,
                    addr_taken_locals,
                    &def_ii_in_bb,
                    bi,
                    bb,
                    hi_cast_ii,
                    ii,
                    hi_v,
                    fused_skip_insts,
                    extra_skips,
                ) && can_read_u8_val_across(
                    program,
                    func,
                    fa,
                    val_offsets,
                    fn_consts,
                    fused_cmp_dsts,
                    addr_taken_locals,
                    &def_ii_in_bb,
                    bi,
                    bb,
                    lo_cast_ii,
                    ii,
                    lo_v,
                    fused_skip_insts,
                    extra_skips,
                ) {
                    fused_byte_pack.insert(*dst, (hi_v, lo_v));
                    byte_pack_roots.insert(ii);
                    *byte_pack_uses.entry(hi_cand).or_insert(0) += 1;
                    *byte_pack_uses.entry(lo_cand).or_insert(0) += 1;
                    break;
                }
            }
        }
    }
    for (&shl_v, &(shl_ii, _cast_ii, cast_v, _x_v)) in &all_u8_shl8 {
        if byte_pack_uses.get(&shl_v).copied().unwrap_or(0) == count_val_uses(func, shl_v)
            && count_val_uses(func, shl_v) > 0
            && !fa.direct_reg_dsts.contains_key(&shl_v)
        {
            fused_skip_insts.insert((bi, shl_ii));
            *byte_pack_uses.entry(cast_v).or_insert(0) += 1;
        }
    }
    for (&cast_v, &(cast_ii, _x_v)) in &all_u8_casts {
        if byte_pack_uses.get(&cast_v).copied().unwrap_or(0) == count_val_uses(func, cast_v)
            && count_val_uses(func, cast_v) > 0
            && !fa.direct_reg_dsts.contains_key(&cast_v)
        {
            fused_skip_insts.insert((bi, cast_ii));
        }
    }

    let in_inner = fa
        .ix_inner_region
        .as_ref()
        .is_some_and(|r| !r.use_iy && r.inner_bbs.contains(&bb.id));
    for (ii, inst) in bb.insts[..limit_ii].iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_ii_in_bb.insert(d, ii);
        }
        match inst {
            IrInst::AddrLocal { dst, slot } => {
                if !in_inner && fa.is_ix_slot(*slot) {
                    ix_param_addr_vals.insert(*dst, 0);
                } else if !in_inner && let Some(disp) = fa.ix_alias_slot_disp(*slot) {
                    ix_param_addr_vals.insert(*dst, disp);
                } else {
                    known_const_or_rom.insert(*dst);
                }
            }
            IrInst::AddrGlobal { dst, .. } | IrInst::AddrFn { dst, .. } => {
                known_const_or_rom.insert(*dst);
            }
            IrInst::LoadLocal { dst, slot, .. } if !in_inner && fa.is_ix_slot(*slot) => {
                known_ix_disp.insert(*dst, 0);
            }
            IrInst::LoadLocal { dst, slot, .. }
                if !in_inner && fa.ix_alias_slot_disp(*slot).is_some() =>
            {
                if let Some(disp) = fa.ix_alias_slot_disp(*slot) {
                    known_ix_disp.insert(*dst, disp);
                }
            }
            IrInst::LoadPtr {
                dst,
                addr,
                volatile: false,
                ..
            } if ix_param_addr_vals.contains_key(addr) => {
                known_ix_disp.insert(*dst, ix_param_addr_vals[addr]);
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                if let Some(&d) = known_ix_disp.get(base)
                    && let Some(nd) = (d as i32)
                        .checked_add(*byte_offset as i32)
                        .filter(|&x| (-128..=125).contains(&x))
                {
                    known_ix_disp.insert(*dst, nd as i8);
                } else if known_const_or_rom.contains(base) {
                    known_const_or_rom.insert(*dst);
                }
            }
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if program.type_size(from_ty) == 2 && program.type_size(to_ty) == 2 => {
                if known_const_or_rom.contains(val) {
                    known_const_or_rom.insert(*dst);
                }
            }
            _ => {}
        }

        if fused_skip_insts.contains(&(bi, ii)) {
            continue;
        }
        match inst {
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if !is_signed_ty(from_ty)
                && !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
                && program.type_size(from_ty) == 1
                && program.type_size(to_ty) == 2
                && *to_ty != IrType::Bool
                && count_val_uses(func, *dst) == 1
                && !fa.direct_reg_dsts.contains_key(dst) =>
            {
                u8_terms.insert(
                    *dst,
                    (
                        ii,
                        U8PackTerm {
                            x_v: *val,
                            k: 0,
                            mask8: 0xFF,
                        },
                    ),
                );
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::BitAnd,
                ty,
                lhs,
                rhs,
                ..
            } if program.type_size(ty) == 2 && !matches!(ty, IrType::Fixed { .. }) => {
                let matched = fn_consts
                    .get(rhs)
                    .map(|&m| (*lhs, m))
                    .or_else(|| fn_consts.get(lhs).map(|&m| (*rhs, m)));
                if let Some((side, m_raw)) = matched
                    && let Some(&(t_ii, term)) = u8_terms.get(&side)
                    && can_fuse_u8_term_across(
                        program,
                        func,
                        fa,
                        val_offsets,
                        fn_consts,
                        fused_cmp_dsts,
                        bi,
                        bb,
                        t_ii,
                        ii,
                        term.x_v,
                        fused_skip_insts,
                    )
                {
                    let m16 = m_raw as u16;
                    let new_mask8 = if term.k >= 16 {
                        0
                    } else {
                        term.mask8 & ((m16 >> term.k) as u8)
                    };
                    let new_term = U8PackTerm {
                        x_v: term.x_v,
                        k: term.k,
                        mask8: new_mask8,
                    };
                    fused_skip_insts.insert((bi, t_ii));
                    u8_terms.remove(&side);
                    fused_u8_shl16.remove(&side);
                    fused_u8_shl16.insert(*dst, new_term);
                    if count_val_uses(func, *dst) == 1 && !fa.direct_reg_dsts.contains_key(dst) {
                        u8_terms.insert(*dst, (ii, new_term));
                    }
                }
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::Shl,
                ty,
                lhs,
                rhs,
                ..
            } if program.type_size(ty) == 2 && !matches!(ty, IrType::Fixed { .. }) => {
                if let Some(&k_raw) = fn_consts.get(rhs)
                    && k_raw >= 0
                    && let Some(&(t_ii, term)) = u8_terms.get(lhs)
                    && can_fuse_u8_term_across(
                        program,
                        func,
                        fa,
                        val_offsets,
                        fn_consts,
                        fused_cmp_dsts,
                        bi,
                        bb,
                        t_ii,
                        ii,
                        term.x_v,
                        fused_skip_insts,
                    )
                {
                    let k_add = k_raw.clamp(0, 16) as u8;
                    let new_k = (term.k as u16 + k_add as u16).min(16) as u8;
                    let new_term = U8PackTerm {
                        x_v: term.x_v,
                        k: new_k,
                        mask8: term.mask8,
                    };
                    fused_skip_insts.insert((bi, t_ii));
                    u8_terms.remove(lhs);
                    fused_u8_shl16.remove(lhs);
                    fused_u8_shl16.insert(*dst, new_term);
                    if count_val_uses(func, *dst) == 1 && !fa.direct_reg_dsts.contains_key(dst) {
                        u8_terms.insert(*dst, (ii, new_term));
                    }
                }
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::BitOr,
                ty,
                lhs,
                rhs,
                ..
            } if program.type_size(ty) == 2
                && !matches!(ty, IrType::Fixed { .. })
                && *lhs != *rhs
                && !byte_pack_roots.contains(&ii) =>
            {
                bitor_nodes.insert(*dst, (ii, *lhs, *rhs));
            }
            _ => {}
        }
    }

    let is_de_reg_slot = |slot: SlotId| -> bool {
        fa.reg_alloc
            .slot_reg(slot)
            .is_some_and(|r| r.mask().intersects(RegMask::DE))
            || (bi == 0
                && matches!(
                    fa.entry_direct_params.get(&slot),
                    Some(crate::analysis::EntryParamReg::Reg(r))
                        if r.mask().intersects(RegMask::DE)
                ))
    };
    let mut de_reg_vals: HashSet<ValueId> = HashSet::new();
    let mut non_slot_de_vals: HashSet<ValueId> = HashSet::new();
    for (&v, &r) in &fa.direct_reg_dsts {
        if r.mask().intersects(RegMask::DE) {
            de_reg_vals.insert(v);
            non_slot_de_vals.insert(v);
        }
    }
    for inst in &bb.insts {
        if let IrInst::LoadLocal { dst, slot, .. } = inst
            && is_de_reg_slot(*slot)
        {
            de_reg_vals.insert(*dst);
            if bi == 0
                && matches!(
                    fa.entry_direct_params.get(slot),
                    Some(crate::analysis::EntryParamReg::Reg(r))
                        if r.mask().intersects(RegMask::DE)
                )
            {
                non_slot_de_vals.insert(*dst);
            }
        }
    }

    let mut used_in_de_chain = vec![false; limit_ii];
    let is_de_safe_span = |start_ii: usize,
                           end_ii: usize,
                           tree_bitors: &BTreeSet<usize>,
                           used: &[bool],
                           skip_set: &HashSet<(usize, usize)>|
     -> bool {
        if used[start_ii..=end_ii].iter().any(|&u| u) {
            return false;
        }
        ((start_ii + 1)..end_ii).all(|m_ii| {
            skip_set.contains(&(bi, m_ii))
                || tree_bitors.contains(&m_ii)
                || inst_preserves_de(
                    program,
                    fa,
                    fn_consts,
                    fused_cmp_dsts,
                    &known_ix_disp,
                    &known_const_or_rom,
                    &bb.insts[m_ii],
                )
        })
    };

    for root_ii in (0..limit_ii).rev() {
        let IrInst::BinOp {
            dst: root_dst,
            op: IrBinOp::BitOr,
            ..
        } = &bb.insts[root_ii]
        else {
            continue;
        };
        if !bitor_nodes.contains_key(root_dst)
            || used_in_de_chain[root_ii]
            || fused_skip_insts.contains(&(bi, root_ii))
            || count_val_uses(func, *root_dst) == 0
        {
            continue;
        }

        // Phase 1: expand maximal DE-safe `BitOr` subtree rooted at `root_ii`.
        let mut tree_bitors: BTreeSet<usize> = BTreeSet::new();
        tree_bitors.insert(root_ii);
        let mut queue: VecDeque<usize> = VecDeque::new();
        queue.push_back(root_ii);
        while let Some(b_ii) = queue.pop_front() {
            let IrInst::BinOp { lhs, rhs, .. } = &bb.insts[b_ii] else {
                continue;
            };
            for &op_v in &[lhs, rhs] {
                if let Some(&(child_ii, _, _)) = bitor_nodes.get(op_v)
                    && child_ii < b_ii
                    && !tree_bitors.contains(&child_ii)
                    && !fused_skip_insts.contains(&(bi, child_ii))
                    && count_val_uses(func, *op_v) == 1
                    && !fa.direct_reg_dsts.contains_key(op_v)
                    && is_de_safe_span(
                        child_ii,
                        root_ii,
                        &tree_bitors,
                        &used_in_de_chain,
                        fused_skip_insts,
                    )
                {
                    tree_bitors.insert(child_ii);
                    queue.push_back(child_ii);
                }
            }
        }

        // Phase 2: classify leaves of `tree_bitors`.
        let mut const_lo = 0u8;
        let mut const_hi = 0u8;
        let mut const_term_skips: Vec<(usize, ValueId)> = Vec::new();
        let mut tree_u8_terms: BTreeMap<usize, (ValueId, U8PackTerm)> = BTreeMap::new();
        let mut other16_leaves: Vec<(usize, ValueId)> = Vec::new();
        let mut span_start = *tree_bitors.iter().next().unwrap_or(&root_ii);

        for &b_ii in &tree_bitors {
            let IrInst::BinOp { lhs, rhs, .. } = &bb.insts[b_ii] else {
                continue;
            };
            for &op_v in &[lhs, rhs] {
                if let Some(&(child_ii, _, _)) = bitor_nodes.get(op_v)
                    && tree_bitors.contains(&child_ii)
                {
                    continue;
                }
                if let Some(&c) = fn_consts.get(op_v) {
                    let w = c as u16;
                    const_lo |= (w & 0xFF) as u8;
                    const_hi |= (w >> 8) as u8;
                } else if let Some(&(term_ii, term)) = u8_terms.get(op_v) {
                    if let Some(&xc) = fn_consts.get(&term.x_v) {
                        let w = if term.k >= 16 {
                            0
                        } else {
                            ((xc as u16) & (term.mask8 as u16)).wrapping_shl(term.k as u32)
                        };
                        const_lo |= (w & 0xFF) as u8;
                        const_hi |= (w >> 8) as u8;
                        const_term_skips.push((term_ii, *op_v));
                    } else if is_de_safe_span(
                        term_ii,
                        root_ii,
                        &tree_bitors,
                        &used_in_de_chain,
                        fused_skip_insts,
                    ) {
                        span_start = span_start.min(term_ii);
                        tree_u8_terms.insert(term_ii, (*op_v, term));
                    } else {
                        other16_leaves.push((b_ii, *op_v));
                    }
                } else {
                    other16_leaves.push((b_ii, *op_v));
                }
            }
        }

        let should_use_de =
            tree_bitors.len() >= 2 || (other16_leaves.is_empty() && !tree_u8_terms.is_empty());
        if !should_use_de {
            continue;
        }

        // Soundness: a `DE`-accumulator chain clobbers `D`/`E`/`DE` starting at `span_start`
        // through `root_ii`. Reject if any value or slot residing in `D`/`E`/`DE` is read
        // after `span_start` (or at `span_start` when a `pre_other` loads `DE` first).
        if !de_reg_vals.is_empty() {
            let mut de_conflict = false;
            let first_term_ii_chk = tree_u8_terms.keys().next().copied();
            let has_pre_other = first_term_ii_chk.is_some_and(|ft_ii| {
                other16_leaves.iter().any(|&(_, ov)| {
                    def_ii_in_bb
                        .get(&ov)
                        .copied()
                        .is_none_or(|d_ii| d_ii < ft_ii)
                })
            });
            for (&t_ii, &(_, term)) in &tree_u8_terms {
                if de_reg_vals.contains(&term.x_v) && (t_ii > span_start || has_pre_other) {
                    de_conflict = true;
                    break;
                }
            }
            if !de_conflict {
                let first_other_is_first =
                    has_pre_other || (first_term_ii_chk.is_none() && other16_leaves.len() == 1);
                for (oi, &(b_ii, ov)) in other16_leaves.iter().enumerate() {
                    if de_reg_vals.contains(&ov)
                        && (b_ii > span_start || !(oi == 0 && first_other_is_first))
                    {
                        de_conflict = true;
                        break;
                    }
                }
            }
            if !de_conflict {
                for m_ii in (span_start + 1)..=root_ii {
                    if fused_skip_insts.contains(&(bi, m_ii)) || tree_bitors.contains(&m_ii) {
                        continue;
                    }
                    let inst_m = &bb.insts[m_ii];
                    if let IrInst::LoadLocal { slot, .. } = inst_m
                        && is_de_reg_slot(*slot)
                    {
                        de_conflict = true;
                        break;
                    }
                    inst_m.for_each_use(|v| {
                        if de_reg_vals.contains(&v) {
                            de_conflict = true;
                        }
                    });
                    if de_conflict {
                        break;
                    }
                }
            }
            if !de_conflict && !non_slot_de_vals.is_empty() {
                for inst_after in &bb.insts[root_ii + 1..] {
                    if let IrInst::LoadLocal { slot, .. } = inst_after
                        && bi == 0
                        && matches!(
                            fa.entry_direct_params.get(slot),
                            Some(crate::analysis::EntryParamReg::Reg(r))
                                if r.mask().intersects(RegMask::DE)
                        )
                    {
                        de_conflict = true;
                        break;
                    }
                    inst_after.for_each_use(|v| {
                        if non_slot_de_vals.contains(&v) {
                            de_conflict = true;
                        }
                    });
                    if de_conflict {
                        break;
                    }
                }
                if !de_conflict {
                    match &bb.term {
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                            if non_slot_de_vals.contains(v) =>
                        {
                            de_conflict = true;
                        }
                        _ => {}
                    }
                }
            }
            if de_conflict {
                continue;
            }
        }

        for i_used in &mut used_in_de_chain[span_start..=root_ii] {
            *i_used = true;
        }
        for (term_ii, term_dst) in const_term_skips {
            fused_skip_insts.insert((bi, term_ii));
            u8_terms.remove(&term_dst);
            fused_u8_shl16.remove(&term_dst);
        }
        for (term_dst, _) in tree_u8_terms.values() {
            u8_terms.remove(term_dst);
            fused_u8_shl16.remove(term_dst);
        }

        other16_leaves.sort_by_key(|&(b_ii, v)| (b_ii, v));
        let first_term_ii = tree_u8_terms.keys().next().copied();
        let mut pre_other: Option<ValueId> = None;
        if let Some(ft_ii) = first_term_ii
            && let Some(pos) = other16_leaves.iter().position(|&(_, ov)| {
                def_ii_in_bb
                    .get(&ov)
                    .copied()
                    .is_none_or(|d_ii| d_ii < ft_ii)
            })
        {
            pre_other = Some(other16_leaves.remove(pos).1);
        }

        let mut bitor_others: HashMap<usize, (ValueId, Option<ValueId>)> = HashMap::new();
        for (b_ii, ov) in other16_leaves {
            bitor_others
                .entry(b_ii)
                .and_modify(|e| e.1 = Some(ov))
                .or_insert((ov, None));
        }

        let (tail_other1, tail_other2) = match bitor_others.remove(&root_ii) {
            Some((v1, v2)) => (Some(v1), v2),
            None => (None, None),
        };

        // Mark internal BitOr nodes without `Other16` leaves as skipped first so we can check
        // whether the very last `U8Term` folds directly into `Finish` at `root_ii`.
        for &b_ii in &tree_bitors {
            if b_ii != root_ii && !bitor_others.contains_key(&b_ii) {
                fused_skip_insts.insert((bi, b_ii));
            }
        }

        let mut tail_u8: Option<U8PackTerm> = None;
        if tail_other1.is_none()
            && let Some(&last_term_ii) = tree_u8_terms.keys().next_back()
            && (pre_other.is_none() || tree_u8_terms.len() >= 2)
            && only_folded_consts_between(
                program,
                func,
                fused_cmp_dsts,
                bi,
                bb,
                last_term_ii,
                root_ii,
                fused_skip_insts,
            )
        {
            let (_, last_term) = tree_u8_terms.remove(&last_term_ii).unwrap();
            fused_skip_insts.insert((bi, last_term_ii));
            tail_u8 = Some(last_term);
        }

        for (idx, (_, (term_dst, term))) in tree_u8_terms.into_iter().enumerate() {
            bitpack_actions.insert(
                term_dst,
                BitPackAction::U8Term {
                    pre_other: if idx == 0 { pre_other.take() } else { None },
                    term,
                },
            );
        }
        for (b_ii, (v1, v2)) in bitor_others {
            if let Some(b_dst) = bb.insts[b_ii].dst() {
                bitpack_actions.insert(b_dst, BitPackAction::Other16 { val: v1, val2: v2 });
            }
        }
        bitpack_actions.insert(
            *root_dst,
            BitPackAction::Finish {
                tail_u8,
                tail_other1,
                tail_other2,
                const_lo,
                const_hi,
            },
        );
    }

    // Fallback for remaining single `BitOr(other, u8_term)` not covered by a `DE` chain.
    for (ii, inst) in bb.insts[..limit_ii].iter().enumerate() {
        if used_in_de_chain[ii]
            || byte_pack_roots.contains(&ii)
            || fused_skip_insts.contains(&(bi, ii))
        {
            continue;
        }
        if let IrInst::BinOp {
            dst,
            op: IrBinOp::BitOr,
            ty,
            lhs,
            rhs,
            ..
        } = inst
            && program.type_size(ty) == 2
            && !matches!(ty, IrType::Fixed { .. })
            && *lhs != *rhs
        {
            for &(side, other) in &[(*rhs, *lhs), (*lhs, *rhs)] {
                if let Some(&(term_ii, term)) = u8_terms.get(&side)
                    && can_fuse_u8_term_across(
                        program,
                        func,
                        fa,
                        val_offsets,
                        fn_consts,
                        fused_cmp_dsts,
                        bi,
                        bb,
                        term_ii,
                        ii,
                        term.x_v,
                        fused_skip_insts,
                    )
                {
                    fused_skip_insts.insert((bi, term_ii));
                    u8_terms.remove(&side);
                    fused_u8_shl16.remove(&side);
                    fused_bitor_u8_term.insert(*dst, (other, term));
                    break;
                }
            }
        }
    }
}
