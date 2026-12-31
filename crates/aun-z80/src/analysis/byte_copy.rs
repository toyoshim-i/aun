use super::*;
use crate::regalloc::{self, FnRegAlloc, RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

pub(crate) fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(it) | IrType::Fixed { base: it, .. } => it.is_signed(),
        _ => false,
    }
}

pub(crate) fn bb_uses_val(bb: &BasicBlock, target: ValueId) -> bool {
    if bb.insts.iter().any(|i| i.uses_val(target)) {
        return true;
    }
    matches!(
        bb.term,
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == target
    )
}

pub(crate) fn count_val_uses(func: &IrFunction, target: ValueId) -> usize {
    let mut n = 0usize;
    for bb in &func.blocks {
        for inst in &bb.insts {
            if inst.uses_val(target) {
                n += 1;
            }
        }
        if matches!(
            bb.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == target
        ) {
            n += 1;
        }
    }
    n
}

pub(crate) fn is_val_used_outside_term(
    func: &IrFunction,
    target: ValueId,
    skip_bb_idx: usize,
) -> bool {
    for (idx, bb) in func.blocks.iter().enumerate() {
        if bb.insts.iter().any(|inst| inst.uses_val(target)) {
            return true;
        }
        if idx != skip_bb_idx
            && matches!(
                bb.term,
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == target
            )
        {
            return true;
        }
    }
    false
}

/// Checks if a `LoadLocal` of a register-allocated slot (`B`/`C`/`BC`) at
/// `(bb_idx, inst_idx)` can stay in its assigned register without spilling to scratch RAM.
pub(crate) fn can_alias_reg_load(
    program: &IrProgram,
    func: &IrFunction,
    reg_alloc: &FnRegAlloc,
    fn_clobbers: &[RegMask],
    (bb_idx, inst_idx): (usize, usize),
    dst: ValueId,
    reg: RegLoc,
) -> bool {
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let reg_sz = reg.byte_size();
    let bb = &func.blocks[bb_idx];
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if !inst.uses_val(dst) {
            continue;
        }
        let supported = match inst {
            IrInst::StoreLocal { val, .. } => *val == dst,
            IrInst::StorePtr { addr, val, .. } => *val == dst && *addr != dst,
            IrInst::LoadPtr { addr, .. } => reg_sz == 2 && *addr == dst,
            IrInst::FieldAddr { base, .. } => reg_sz == 2 && *base == dst,
            IrInst::IndexAddr { base, index, .. } => {
                (reg_sz == 1 && *index == dst && *base != dst)
                    || (reg_sz == 2 && *base == dst && *index != dst)
            }
            IrInst::Cast {
                from_ty,
                to_ty,
                val,
                ..
            } => {
                *val == dst
                    && if reg_sz == 1 {
                        matches!(
                            (program.type_size(from_ty), program.type_size(to_ty)),
                            (1, 1) | (1, 2)
                        )
                    } else {
                        matches!(
                            (program.type_size(from_ty), program.type_size(to_ty)),
                            (2, 1) | (2, 2)
                        )
                    }
            }
            IrInst::Call { args, .. } => {
                // Emitting `a1` into `E`/`DE` precedes loading `a0`/`a2`, so don't keep `a0`/`a2`
                // aliased in `D`/`E` when a second argument is present.
                !(reg.mask().intersects(RegMask::DE)
                    && args.len() >= 2
                    && (args.first() == Some(&dst) || args.get(2) == Some(&dst)))
            }
            IrInst::ExternCall { .. } | IrInst::UnOp { .. } => true,
            IrInst::InlineAsm(asm) => {
                let InlineAsmInst {
                    inputs, outputs, ..
                } = asm.as_ref();
                let asm_reg_mask = |r: &str| -> RegMask {
                    match r.to_ascii_lowercase().as_str() {
                        "b" => RegMask::B,
                        "c" => RegMask::C,
                        "d" => RegMask::D,
                        "e" => RegMask::E,
                        "bc" => RegMask::BC,
                        "de" => RegMask::DE,
                        "ix" => RegMask::IX,
                        "hlde" | "dehl" => RegMask::DE,
                        _ => RegMask::NONE,
                    }
                };
                !outputs.iter().any(|(_, a, _)| *a == dst)
                    && inputs.iter().all(|(r, v, ty)| {
                        let rl = r.to_ascii_lowercase();
                        if *v == dst {
                            let sz = program.type_size(ty);
                            (reg_sz == 1
                                && sz == 1
                                && matches!(rl.as_str(), "a" | "b" | "c" | "d" | "e" | "h" | "l"))
                                || (reg_sz == 2
                                    && sz == 2
                                    && matches!(rl.as_str(), "hl" | "de" | "bc"))
                        } else {
                            // Another input must not clobber `reg` before `dst` is read.
                            !asm_reg_mask(&rl).intersects(reg.mask())
                        }
                    })
            }
            IrInst::PortOut { val, port } => reg_sz == 1 && (*val == dst || *port == dst),
            IrInst::PortIn { port, .. } => reg_sz == 1 && *port == dst,
            IrInst::BinOp {
                op, ty, lhs, rhs, ..
            } => {
                // 8-bit fallback ALU/compare uses `D` as scratch (`ld d, a`), so never alias `D`
                // directly into a `BinOp` operand.
                if reg == RegLoc::D {
                    false
                } else {
                    let is_cmp = matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    );
                    if is_cmp {
                        true
                    } else if reg_sz == 1 {
                        program.type_size(ty) == 1
                        && (matches!(
                            op,
                            IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor
                        ) || (matches!(op, IrBinOp::Shl | IrBinOp::Shr)
                            && *lhs == dst
                            && *rhs != dst
                            && func.blocks[bb_idx].insts[..inst_idx]
                                .iter()
                                .any(|pi| matches!(pi, IrInst::ConstInt { dst: cd, .. } if *cd == *rhs))))
                        && !(*lhs == dst && *rhs == dst)
                    } else {
                        program.type_size(ty) == 2
                            && matches!(
                                op,
                                IrBinOp::Add
                                    | IrBinOp::Sub
                                    | IrBinOp::BitAnd
                                    | IrBinOp::BitOr
                                    | IrBinOp::BitXor
                            )
                    }
                }
            }
            _ => false,
        };
        if !supported {
            return false;
        }
        last_use = Some(j);
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        lu
    } else {
        return true;
    };
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for pi in &bb.insts[..=inst_idx] {
        if let IrInst::ConstInt { dst: cd, val, .. } = pi {
            const_ints.insert(*cd, *val);
        }
    }
    for (j, inst) in bb.insts.iter().enumerate().take(end_idx).skip(inst_idx + 1) {
        if let IrInst::ConstInt { dst: cd, val, .. } = inst {
            const_ints.insert(*cd, *val);
            continue;
        }
        let self_port_c_use = reg == RegLoc::C
            && matches!(
                inst,
                IrInst::PortOut { port, .. } | IrInst::PortIn { port, .. } if *port == dst
            );
        if !self_port_c_use
            && regalloc::inst_internal_clobber_mask(program, inst, &const_ints)
                .intersects(reg.mask())
        {
            return false;
        }
        match inst {
            IrInst::StoreLocal { slot, .. } => {
                if let Some(other_reg) = reg_alloc.slot_reg(*slot)
                    && other_reg.mask().intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::Call { func: cid, .. } => {
                let cm = fn_clobbers
                    .get(*cid as usize)
                    .copied()
                    .unwrap_or(RegMask::BC);
                if cm.intersects(reg.mask())
                    && !reg_alloc.call_live_mask(bb_idx, j).intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::ExternCall { extern_fn, .. } => {
                let em = regalloc::extern_clobber_mask(&program.externs[*extern_fn as usize]);
                if em.intersects(reg.mask())
                    && !reg_alloc.call_live_mask(bb_idx, j).intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::CallIndirect {
                sig: Some(sig_id), ..
            } => {
                let fm = regalloc::fn_ptr_clobber_mask(&program.fn_ptr_sigs[*sig_id as usize]);
                if fm.intersects(reg.mask())
                    && !reg_alloc.call_live_mask(bb_idx, j).intersects(reg.mask())
                {
                    return false;
                }
            }
            IrInst::CallIndirect { sig: None, .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. } => {
                return false;
            }
            _ => {}
        }
    }
    true
}

/// Checks if `LoadLocal { dst, slot }` at `inst_idx` in `bb_idx` can safely alias `slot_addr`
/// directly (0 instructions emitted!) without being clobbered before its last use.
pub(crate) fn can_alias_local_load(
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    slot: SlotId,
) -> bool {
    let is_slice_slot = matches!(
        func.locals.get(slot as usize).map(|l| &l.ty),
        Some(IrType::Slice { .. } | IrType::ConstSlice(_))
    );
    let slot_truly_escaped = func.blocks.iter().any(|b| {
        b.insts.iter().any(|inst| {
            if let IrInst::AddrLocal { dst: ad, slot: s } = inst
                && *s == slot
            {
                func.blocks.iter().any(|ub| {
                    ub.insts.iter().any(|u| {
                        u.uses_val(*ad)
                            && !matches!(u, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == *ad)
                    }) || matches!(
                        ub.term,
                        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == *ad
                    )
                })
            } else {
                false
            }
        })
    });
    if is_slice_slot {
        let unmodified_unescaped = !slot_truly_escaped
            && !func.blocks.iter().any(|b| {
                b.insts
                    .iter()
                    .any(|inst| matches!(inst, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            });
        if unmodified_unescaped {
            return true;
        }
    }
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if inst.uses_val(dst) {
            last_use = Some(j);
        }
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        if matches!(bb.insts[lu], IrInst::StateTransition { .. }) {
            return false;
        }
        lu
    } else {
        return true;
    };
    let is_non_escaped = !slot_truly_escaped;
    for inst in &bb.insts[inst_idx + 1..end_idx] {
        match inst {
            IrInst::StoreLocal { slot: s, .. } if *s == slot => return false,
            IrInst::StorePtr { .. }
            | IrInst::MemSet { .. }
            | IrInst::MemCopy { .. }
            | IrInst::MemFill { .. }
                if is_non_escaped => {}
            IrInst::StorePtr { .. }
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
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::InlineAsm(_) => return false,
            _ => {}
        }
    }
    true
}

/// Checks if a `LoadPtr` from `(ix + d)` at `(bb_idx, inst_idx)` can be kept as a lazy
/// `ix_val_loads` entry (0 scratch spill!) and loaded directly by every consumer in `bb_idx`.
pub(crate) fn can_alias_ix_load(
    program: &IrProgram,
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    fa: &FnAnalysis,
) -> bool {
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    for pi in &bb.insts[..=inst_idx] {
        if let IrInst::ConstInt { dst: cd, .. } = pi {
            const_ints.insert(*cd);
        }
    }
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if let IrInst::ConstInt { dst: cd, .. } = inst {
            const_ints.insert(*cd);
        }
        if !inst.uses_val(dst) {
            continue;
        }
        let supported = match inst {
            IrInst::StoreLocal { val, .. } => *val == dst,
            IrInst::StorePtr { addr, val, .. } => *val == dst && *addr != dst,
            IrInst::LoadPtr { addr, .. } => *addr == dst,
            IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => *slice == dst,
            IrInst::FixedInt { val, .. } => *val == dst,
            IrInst::Cast {
                from_ty,
                to_ty,
                val,
                ..
            } => {
                *val == dst
                    && matches!(
                        (program.type_size(from_ty), program.type_size(to_ty)),
                        (1, 1) | (1, 2) | (2, 1) | (2, 2) | (4, 1) | (4, 2) | (4, 4)
                    )
            }
            IrInst::Call { .. } => true,
            IrInst::CallIndirect { addr, args, .. } => {
                *addr == dst && !args.iter().any(|(a, _)| *a == dst)
            }
            IrInst::InlineAsm(asm) => {
                let InlineAsmInst {
                    inputs, outputs, ..
                } = asm.as_ref();
                !outputs.iter().any(|(_, a, _)| *a == dst)
                    && inputs.iter().all(|(r, v, ty)| {
                        *v != dst
                            || matches!(
                                (program.type_size(ty), r.to_ascii_lowercase().as_str()),
                                (1, "a" | "b" | "c" | "d" | "e" | "h" | "l")
                                    | (2, "hl" | "de" | "bc")
                            )
                    })
            }
            IrInst::BinOp {
                dst: bd,
                op,
                mode,
                ty,
                lhs,
                rhs,
                ..
            } => {
                if fused_cmp_dsts.contains(bd)
                    || matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    )
                {
                    true
                } else {
                    let sz = program.type_size(ty);
                    match sz {
                        1 => {
                            (*mode != ArithMode::Saturating
                                || matches!(op, IrBinOp::Add | IrBinOp::Sub))
                                && matches!(
                                    op,
                                    IrBinOp::Add
                                        | IrBinOp::Sub
                                        | IrBinOp::BitAnd
                                        | IrBinOp::BitOr
                                        | IrBinOp::BitXor
                                )
                                && !(*lhs == dst && *rhs == dst)
                        }
                        2 => {
                            matches!(
                                op,
                                IrBinOp::Add
                                    | IrBinOp::Sub
                                    | IrBinOp::BitAnd
                                    | IrBinOp::BitOr
                                    | IrBinOp::BitXor
                                    | IrBinOp::Shl
                                    | IrBinOp::Shr
                            ) || (*op == IrBinOp::Mul
                                && ((*lhs == dst && const_ints.contains(rhs))
                                    || (*rhs == dst && const_ints.contains(lhs))))
                        }
                        _ => false,
                    }
                }
            }
            _ => false,
        };
        if !supported {
            return false;
        }
        last_use = Some(j);
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        lu
    } else {
        return true;
    };
    for inst in &bb.insts[inst_idx + 1..end_idx] {
        match inst {
            IrInst::StoreLocal { slot, .. } if fa.is_ix_local_slot(*slot) => return false,
            IrInst::StorePtr { .. }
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
            | IrInst::Call { .. }
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::InlineAsm(_) => return false,
            _ => {}
        }
    }
    true
}

/// Checks if a non-volatile `LoadPtr` from a constant address (`AddrGlobal` / `AddrLocal` /
/// constant `FieldAddr` / `IndexAddr`) can be aliased directly by every consumer in `bb_idx`
/// without copying to scratch RAM.
pub(crate) fn can_alias_const_addr_load(
    program: &IrProgram,
    func: &IrFunction,
    bb_idx: usize,
    inst_idx: usize,
    dst: ValueId,
    src: ConstAddrSrc,
) -> bool {
    for (i, bb) in func.blocks.iter().enumerate() {
        if i != bb_idx && bb_uses_val(bb, dst) {
            return false;
        }
    }
    let bb = &func.blocks[bb_idx];
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    for pi in &bb.insts[..=inst_idx] {
        if let IrInst::ConstInt { dst: cd, .. } = pi {
            const_ints.insert(*cd);
        }
    }
    let mut last_use: Option<usize> = None;
    for (j, inst) in bb.insts.iter().enumerate().skip(inst_idx + 1) {
        if let IrInst::ConstInt { dst: cd, .. } = inst {
            const_ints.insert(*cd);
        }
        if !inst.uses_val(dst) {
            continue;
        }
        let supported = match inst {
            IrInst::StoreLocal { val, .. } => *val == dst,
            IrInst::StorePtr { addr, val, .. } => *val == dst && *addr != dst,
            IrInst::LoadPtr { addr, .. } => *addr == dst,
            IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => *slice == dst,
            IrInst::FieldAddr { base, .. } => *base == dst,
            IrInst::IndexAddr { base, index, .. } => *base == dst && *index != dst,
            IrInst::Cast {
                from_ty,
                to_ty,
                val,
                ..
            } => {
                *val == dst
                    && matches!(
                        (program.type_size(from_ty), program.type_size(to_ty)),
                        (1 | 2 | 4, 1 | 2 | 4)
                    )
            }
            IrInst::UnOp { val, .. } | IrInst::BitCount { val, .. } => *val == dst,
            IrInst::PortOut { val, port } => *val == dst && *port != dst,
            IrInst::Assert { cond, .. } => *cond == dst,
            IrInst::Call { .. } | IrInst::ExternCall { .. } | IrInst::CallIndirect { .. } => true,
            IrInst::BinOp {
                op, ty, lhs, rhs, ..
            } => {
                if matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                ) {
                    true
                } else {
                    let sz = program.type_size(ty);
                    match sz {
                        1 => true,
                        2 => {
                            *op != IrBinOp::Mul
                                || (*lhs == dst && const_ints.contains(rhs))
                                || (*rhs == dst && const_ints.contains(lhs))
                        }
                        4 => matches!(
                            op,
                            IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor
                                | IrBinOp::Shl
                                | IrBinOp::Shr
                        ),
                        _ => false,
                    }
                }
            }
            _ => false,
        };
        if !supported {
            return false;
        }
        last_use = Some(j);
    }
    let used_in_term = match bb.term {
        Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => v == dst,
        _ => false,
    };
    let end_idx = if used_in_term {
        bb.insts.len()
    } else if let Some(lu) = last_use {
        if matches!(bb.insts[lu], IrInst::StateTransition { .. }) {
            return false;
        }
        lu
    } else {
        return true;
    };
    let fn_bases = collect_global_bases(func);
    let fn_local_addrs = collect_local_addrs(func);
    // If any ISR exists and may write the target global, do not rematerialize across calls/stores.
    let target_gid_opt = match src {
        ConstAddrSrc::Global(gid) => Some(gid),
        ConstAddrSrc::Local(_) => None,
    };
    let isr_may_write_target = target_gid_opt.is_some_and(|gid| {
        program
            .functions
            .iter()
            .any(|f| program.is_isr_root(f) && callee_may_write_global(program, f.id, gid))
    });
    for inst in &bb.insts[inst_idx + 1..end_idx] {
        match inst {
            IrInst::StoreLocal { slot, .. } => {
                if matches!(src, ConstAddrSrc::Local(ls) if ls == *slot) {
                    return false;
                }
            }
            IrInst::StorePtr { addr, .. }
            | IrInst::MemSet { dst_addr: addr, .. }
            | IrInst::MemCopy { dst_addr: addr, .. }
            | IrInst::MemFill { dst_addr: addr, .. } => {
                let safe = target_gid_opt.is_some_and(|gid| {
                    !isr_may_write_target
                        && (fn_local_addrs.contains(addr)
                            || fn_bases
                                .get(addr)
                                .is_some_and(|&wg| globals_disjoint(program, wg, gid)))
                });
                if !safe {
                    return false;
                }
            }
            IrInst::Call { func: cid, .. } => {
                let safe = target_gid_opt.is_some_and(|gid| {
                    !isr_may_write_target && !callee_may_write_global(program, *cid, gid)
                });
                if !safe {
                    return false;
                }
            }
            IrInst::LoadPtr { volatile: true, .. }
            | IrInst::PoolAlloc { .. }
            | IrInst::PoolFree { .. }
            | IrInst::QueuePush { .. }
            | IrInst::QueuePop { .. }
            | IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
            | IrInst::CallIndirect { .. }
            | IrInst::ExternCall { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. }
            | IrInst::InlineAsm(_) => return false,
            _ => {}
        }
    }
    true
}

/// Value of `val` in `func` when it is defined by a constant instruction.
pub(crate) fn const_value_of(func: &IrFunction, val: ValueId) -> Option<i64> {
    func.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .find_map(|i| match i {
            IrInst::ConstInt { dst, val: c, .. } if *dst == val => Some(*c),
            IrInst::ConstBool { dst, val: c } if *dst == val => Some(i64::from(*c)),
            _ => None,
        })
}

/// Selects the hottest eligible 1-byte non-escaping local slot in `func` to live permanently
/// in Z80 register `C` (0 bytes of Uchiguri RAM, 1-byte loads/stores/ALU).
pub(super) fn collect_val_sizes(program: &IrProgram, func: &IrFunction) -> HashMap<ValueId, u16> {
    let mut sizes = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::BcdByte { dst, .. } => {
                    sizes.insert(*dst, 2);
                }
                IrInst::ConstInt { dst, ty, .. } => {
                    sizes.insert(*dst, program.type_size(ty));
                }
                IrInst::ConstBool { dst, .. }
                | IrInst::StateTag { dst, .. }
                | IrInst::BcdShiftByte { dst, .. }
                | IrInst::BcdChain { dst, .. }
                | IrInst::BcdCompare { dst, .. } => {
                    sizes.insert(*dst, 1);
                }
                IrInst::BcdChainConst { dst: Some(dst), .. } => {
                    sizes.insert(*dst, 1);
                }
                IrInst::BinOp { dst, op, ty, .. } => {
                    let sz = match op {
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge => 1,
                        _ => program.type_size(ty),
                    };
                    sizes.insert(*dst, sz);
                }
                IrInst::UnOp { dst, ty, .. } => {
                    sizes.insert(*dst, program.type_size(ty));
                }
                IrInst::AddCarry { dst, ty, .. } => {
                    sizes.insert(*dst, ty.byte_size());
                }
                IrInst::BitCount { dst, .. } => {
                    sizes.insert(*dst, 1);
                }
                IrInst::Cast { dst, to_ty, .. } | IrInst::MakeSlice { dst, ty: to_ty, .. } => {
                    sizes.insert(*dst, program.type_size(to_ty));
                }
                IrInst::FixedInt { dst, base, .. } => {
                    sizes.insert(*dst, base.byte_size());
                }
                IrInst::LoadLocal { dst, ty, .. }
                | IrInst::LoadPtr { dst, ty, .. }
                | IrInst::Phi { dst, ty, .. } => {
                    sizes.insert(*dst, program.type_size(ty));
                }
                IrInst::AddrLocal { dst, .. }
                | IrInst::AddrGlobal { dst, .. }
                | IrInst::AddrFn { dst, .. }
                | IrInst::FieldAddr { dst, .. }
                | IrInst::IndexAddr { dst, .. }
                | IrInst::SlicePtr { dst, .. }
                | IrInst::SliceLen { dst, .. }
                | IrInst::PoolElemAddr { dst, .. } => {
                    sizes.insert(*dst, 2);
                }
                IrInst::PoolAlloc { dst, .. }
                | IrInst::PortIn { dst, .. }
                | IrInst::QueuePush { dst, .. }
                | IrInst::QueuePop { dst, .. }
                | IrInst::QueueIsEmpty { dst, .. }
                | IrInst::QueueLen { dst, .. } => {
                    sizes.insert(*dst, 1);
                }
                IrInst::Call {
                    dst: Some(d),
                    func: callee_id,
                    ..
                } => {
                    let sz = program
                        .functions
                        .get(*callee_id as usize)
                        .map(|f| program.type_size(&f.ret_ty))
                        .unwrap_or(2);
                    sizes.insert(*d, sz);
                }
                IrInst::ExternCall {
                    dst: Some(d),
                    extern_fn,
                    ..
                } => {
                    let sz = program
                        .externs
                        .get(*extern_fn as usize)
                        .and_then(|e| e.ret.as_ref())
                        .map(|(ty, _)| program.type_size(ty))
                        .unwrap_or(2);
                    sizes.insert(*d, sz);
                }
                IrInst::CallIndirect {
                    dst: Some(d),
                    sig: Some(sig_id),
                    ..
                } => {
                    let sz = program
                        .fn_ptr_sigs
                        .get(*sig_id as usize)
                        .and_then(|s| s.ret.as_ref())
                        .map(|(ty, _)| program.type_size(ty))
                        .unwrap_or(2);
                    sizes.insert(*d, sz);
                }
                _ => {}
            }
        }
    }
    sizes
}

/// Detects pure leaf `fn(v: i16) -> i16 { if v < 0 { 0 -% v } else { v } }` (or `v >= 0`)
/// so codegen can emit a 10-byte `HL`-only body without clobbering `BC`/`DE` (#198).
pub(super) fn detect_abs_i16_leaf(func: &IrFunction) -> bool {
    if func.is_test
        || func.interrupt_source.is_some()
        || func.param_count != 1
        || func.locals.is_empty()
        || func.locals[0].ty != IrType::Int(IntType::I16)
        || func.ret_ty != IrType::Int(IntType::I16)
        || !(3..=4).contains(&func.blocks.len())
    {
        return false;
    }
    let bb_map: HashMap<BlockId, &BasicBlock> = func.blocks.iter().map(|b| (b.id, b)).collect();
    let entry = &func.blocks[0];
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = entry.term
    else {
        return false;
    };
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut param0_vals: HashSet<ValueId> = HashSet::new();
    let mut cmp_op: Option<IrBinOp> = None;
    for inst in &entry.insts {
        match inst {
            IrInst::ConstInt { dst, val, .. } => {
                consts.insert(*dst, *val);
            }
            IrInst::LoadLocal { dst, slot: 0, .. } => {
                param0_vals.insert(*dst);
            }
            IrInst::BinOp {
                dst,
                op: op @ (IrBinOp::Lt | IrBinOp::Ge),
                ty: IrType::Int(IntType::I16),
                lhs,
                rhs,
                ..
            } if *dst == cond && param0_vals.contains(lhs) && consts.get(rhs) == Some(&0) => {
                cmp_op = Some(*op);
            }
            _ => return false,
        }
    }
    let Some(op) = cmp_op else {
        return false;
    };
    let (neg_id, pos_id) = match op {
        IrBinOp::Lt => (then_bb, else_bb),
        IrBinOp::Ge => (else_bb, then_bb),
        _ => return false,
    };
    let (Some(&neg_bb), Some(&pos_bb)) = (bb_map.get(&neg_id), bb_map.get(&pos_id)) else {
        return false;
    };

    // Helper: check a block evaluates either `v` (`expect_neg == false`) or `0 -% v` (`expect_neg == true`),
    // returning `Some(None)` if it returns directly, or `Some(Some((ret_slot, join_id)))` if it stores and jumps.
    let check_arm = |bb: &BasicBlock, expect_neg: bool| -> Option<Option<(SlotId, BlockId)>> {
        let mut lconsts = consts.clone();
        let mut lp0 = param0_vals.clone();
        let mut neg_vals: HashSet<ValueId> = HashSet::new();
        let mut stored: Option<(SlotId, ValueId)> = None;
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    lconsts.insert(*dst, *val);
                }
                IrInst::LoadLocal { dst, slot: 0, .. } => {
                    lp0.insert(*dst);
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::I16),
                    lhs,
                    rhs,
                    ..
                } if expect_neg && lconsts.get(lhs) == Some(&0) && lp0.contains(rhs) => {
                    neg_vals.insert(*dst);
                }
                IrInst::UnOp {
                    dst,
                    op: IrUnOp::Neg,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(IntType::I16),
                    val,
                    ..
                } if expect_neg && lp0.contains(val) => {
                    neg_vals.insert(*dst);
                }
                IrInst::StoreLocal { slot, val, .. } if *slot != 0 && stored.is_none() => {
                    stored = Some((*slot, *val));
                }
                _ => return None,
            }
        }
        let is_expected = |v: ValueId| {
            if expect_neg {
                neg_vals.contains(&v)
            } else {
                lp0.contains(&v)
            }
        };
        match (stored, &bb.term) {
            (None, &Terminator::Return(Some(v))) if is_expected(v) => Some(None),
            (Some((s, v)), &Terminator::Goto(join)) if is_expected(v) => Some(Some((s, join))),
            _ => None,
        }
    };

    let (Some(neg_res), Some(pos_res)) = (check_arm(neg_bb, true), check_arm(pos_bb, false)) else {
        return false;
    };
    match (neg_res, pos_res) {
        (None, None) => func.blocks.len() == 3,
        (Some((s1, j1)), Some((s2, j2))) if s1 == s2 && j1 == j2 && func.blocks.len() == 4 => {
            let Some(&join_bb) = bb_map.get(&j1) else {
                return false;
            };
            matches!(
                (join_bb.insts.as_slice(), &join_bb.term),
                ([IrInst::LoadLocal { dst, slot, .. }], &Terminator::Return(Some(rv)))
                    if *slot == s1 && *dst == rv
            )
        }
        _ => false,
    }
}

pub(super) fn collect_fused_cmp_dsts(func: &IrFunction) -> BTreeSet<ValueId> {
    let mut fused_cmp_dsts = BTreeSet::new();
    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        if let Terminator::Branch { cond, .. } = bb.term
            && let Some(IrInst::BinOp { dst, op, .. }) = bb.insts.last()
            && *dst == cond
            && matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            )
            && !is_val_used_outside_term(func, cond, bb_idx)
        {
            fused_cmp_dsts.insert(*dst);
        }
    }
    fused_cmp_dsts
}

/// Identifies single-use 1B/2B instruction results whose sole use is a same-block `StoreLocal`
/// into a register-allocated slot (`B`/`C`/`BC`), when no intervening instruction reads/writes
/// that slot, uses an aliased value from that slot, or clobbers the target register.
pub(super) fn collect_direct_reg_dsts(
    program: &IrProgram,
    func: &IrFunction,
    reg_alloc: &FnRegAlloc,
) -> HashMap<ValueId, RegLoc> {
    let mut out = HashMap::new();
    for bb in &func.blocks {
        let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
        let mut load_slot_of: HashMap<ValueId, SlotId> = HashMap::new();
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    load_slot_of.insert(*dst, *slot);
                }
                _ => {}
            }
        }
        for (def_ii, inst) in bb.insts.iter().enumerate() {
            let Some(d) = inst.dst() else {
                continue;
            };
            let eligible_sz = match inst {
                IrInst::BinOp { op, ty, .. } => {
                    if matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    ) {
                        Some(1)
                    } else {
                        Some(program.type_size(ty))
                    }
                }
                IrInst::UnOp { ty, .. } => Some(program.type_size(ty)),
                IrInst::BitCount { .. } => Some(1),
                IrInst::Cast { to_ty, .. } => Some(program.type_size(to_ty)),
                IrInst::LoadPtr {
                    ty,
                    volatile: false,
                    ..
                } => Some(program.type_size(ty)),
                IrInst::PortIn { .. } => Some(1),
                IrInst::Call { func: cid, .. } => program
                    .functions
                    .get(*cid as usize)
                    .map(|f| program.type_size(&f.ret_ty)),
                _ => None,
            };
            let Some(sz) = eligible_sz.filter(|&s| s == 1 || s == 2) else {
                continue;
            };
            if count_val_uses(func, d) != 1 {
                continue;
            }
            let Some((store_ii, slot, reg)) = bb
                .insts
                .iter()
                .enumerate()
                .skip(def_ii + 1)
                .find_map(|(j, u)| {
                    if let IrInst::StoreLocal { slot, val, .. } = u
                        && *val == d
                        && let Some(reg) = reg_alloc.slot_reg(*slot)
                        && reg.byte_size() == sz
                    {
                        Some((j, *slot, reg))
                    } else {
                        None
                    }
                })
            else {
                continue;
            };
            // Ensure `reg` and `slot` (including any aliased `LoadLocal(slot)` value) are untouched
            // between `def_ii + 1` and `store_ii`.
            let safe = bb.insts[def_ii + 1..store_ii].iter().all(|mid| {
                if let IrInst::LoadLocal { slot: s, .. } | IrInst::StoreLocal { slot: s, .. } = mid
                    && (*s == slot
                        || reg_alloc
                            .slot_reg(*s)
                            .is_some_and(|r| r.mask().intersects(reg.mask())))
                {
                    return false;
                }
                let mut uses_slot_val = false;
                mid.for_each_use(|uv| {
                    if let Some(&ls) = load_slot_of.get(&uv)
                        && (ls == slot
                            || reg_alloc
                                .slot_reg(ls)
                                .is_some_and(|r| r.mask().intersects(reg.mask())))
                    {
                        uses_slot_val = true;
                    }
                });
                if uses_slot_val {
                    return false;
                }
                if regalloc::inst_internal_clobber_mask(program, mid, &const_ints)
                    .intersects(reg.mask())
                {
                    return false;
                }
                !matches!(
                    mid,
                    IrInst::Call { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::InlineAsm(_)
                )
            });
            if safe {
                out.insert(d, reg);
            }
        }
    }
    out
}

/// Detects canonical walking-pointer byte-copy loops produced by `loop_opt::osr_byte_copy_loops`
/// so Z80 codegen keeps `src` in `HL`, `dst` in `DE`, `cnt` in `B`/`BC`, and `ch` in `A`.
pub(crate) fn detect_byte_copy_loops(program: &IrProgram, func: &IrFunction) -> Vec<ByteCopyLoop> {
    if func.blocks.is_empty() {
        return Vec::new();
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let escaped = func.escaped_locals();
    let bb_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }
    let mut out = Vec::new();
    let mut seen_hdrs: HashSet<BlockId> = HashSet::new();

    for lp in cfg.natural_loops() {
        if !seen_hdrs.insert(lp.header) {
            continue;
        }
        if lp.body.len() > 2 || !lp.body.contains(&lp.header) || !lp.body.contains(&lp.latch) {
            continue;
        }
        let hdr_bb = lp.header;
        let step_bb = lp.latch;
        if lp.body.len() == 2 && hdr_bb == step_bb {
            continue;
        }
        let Some(&hdr_idx) = bb_map.get(&hdr_bb) else {
            continue;
        };
        let Some(&step_idx) = bb_map.get(&step_bb) else {
            continue;
        };

        let outside_preds: Vec<BlockId> = cfg
            .preds(hdr_bb)
            .iter()
            .copied()
            .filter(|p| !lp.body.contains(p))
            .collect();
        if outside_preds.is_empty()
            || !outside_preds.iter().all(|p| {
                bb_map.get(p).is_some_and(
                    |&pi| matches!(func.blocks[pi].term, Terminator::Goto(t) if t == hdr_bb),
                )
            })
        {
            continue;
        }

        // Match `hdr_bb`:
        //   p_src = LoadLocal(src_slot)
        //   ch = LoadPtr(p_src, u8/i8/bool, volatile=false)
        //   [optional sentinel check + Branch(..., step_bb / exit_sentinel_bb)]
        let hdr_insts = &func.blocks[hdr_idx].insts;
        if hdr_insts.len() < 2 {
            continue;
        }
        let (
            IrInst::LoadLocal {
                dst: p_src,
                slot: src_slot,
                ..
            },
            IrInst::LoadPtr {
                dst: ch_val,
                addr: load_addr,
                ty: load_ty,
                volatile: false,
            },
        ) = (&hdr_insts[0], &hdr_insts[1])
        else {
            continue;
        };
        let src_slot = *src_slot;
        let ch_val = *ch_val;
        if *load_addr != *p_src || program.type_size(load_ty) != 1 {
            continue;
        }

        let (sentinel, exit_sentinel_bb, step_start_idx) = if hdr_bb != step_bb {
            if cfg.preds(step_bb) != [hdr_bb] {
                continue;
            }
            let Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } = func.blocks[hdr_idx].term
            else {
                continue;
            };
            let Some(IrInst::BinOp {
                dst: cmp_dst,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                ty: cmp_ty,
                lhs,
                rhs,
                ..
            }) = hdr_insts.last()
            else {
                continue;
            };
            if *cmp_dst != cond || program.type_size(cmp_ty) != 1 || *cmp_ty == IrType::Bool {
                continue;
            }
            // Allow only optional ConstInt between LoadPtr and BinOp
            if !hdr_insts[2..hdr_insts.len() - 1]
                .iter()
                .all(|i| matches!(i, IrInst::ConstInt { .. }))
            {
                continue;
            }
            let sval = if *lhs == ch_val {
                const_ints.get(rhs).copied()
            } else if *rhs == ch_val {
                const_ints.get(lhs).copied()
            } else {
                None
            };
            let Some(sval) = sval.filter(|&v| (0..=255).contains(&v)) else {
                continue;
            };
            let (exit_s, exit_on_eq) = if then_bb == step_bb && !lp.body.contains(&else_bb) {
                (else_bb, *cmp_op == IrBinOp::Ne)
            } else if else_bb == step_bb && !lp.body.contains(&then_bb) {
                (then_bb, *cmp_op == IrBinOp::Eq)
            } else {
                continue;
            };
            (Some((sval as u8, exit_on_eq)), Some(exit_s), 0usize)
        } else {
            (None, None, 2usize)
        };

        // Match `step_bb[step_start_idx..]`:
        //   LoadLocal(p_dst, dst_slot)
        //   StorePtr(p_dst, ch_val, 1B, volatile=false)
        //   LoadLocal(s1, src_slot); ConstInt(1); Add; StoreLocal(src_slot)
        //   LoadLocal(d1, dst_slot); ConstInt(1); Add; StoreLocal(dst_slot)
        //   LoadLocal(c1, cnt_slot); ConstInt(1); Sub; StoreLocal(cnt_slot); ConstInt(0); Ne
        //   Branch(nz, hdr_bb, exit_bound_bb)
        let step_insts = &func.blocks[step_idx].insts[step_start_idx..];
        if step_insts.len() != 16 {
            continue;
        }
        let Terminator::Branch {
            cond: step_cond,
            then_bb: step_then,
            else_bb: exit_bound_bb,
        } = func.blocks[step_idx].term
        else {
            continue;
        };
        if step_then != hdr_bb || lp.body.contains(&exit_bound_bb) {
            continue;
        }
        let (
            IrInst::LoadLocal {
                dst: p_dst,
                slot: dst_slot,
                ..
            },
            IrInst::StorePtr {
                addr: st_addr,
                val: st_val,
                ty: st_ty,
                volatile: false,
            },
        ) = (&step_insts[0], &step_insts[1])
        else {
            continue;
        };
        let dst_slot = *dst_slot;
        if *st_addr != *p_dst || *st_val != ch_val || program.type_size(st_ty) != 1 {
            continue;
        }

        let check_inc1 = |insts: &[IrInst], expected_slot: SlotId| -> bool {
            let [
                IrInst::LoadLocal {
                    dst: l, slot: s1, ..
                },
                IrInst::ConstInt { dst: o, val: 1, .. },
                IrInst::BinOp {
                    dst: a,
                    op: IrBinOp::Add,
                    lhs,
                    rhs,
                    ..
                },
                IrInst::StoreLocal {
                    slot: s2, val: sv, ..
                },
            ] = insts
            else {
                return false;
            };
            *s1 == expected_slot
                && *s2 == expected_slot
                && *sv == *a
                && ((*lhs == *l && *rhs == *o) || (*lhs == *o && *rhs == *l))
        };
        if !check_inc1(&step_insts[2..6], src_slot) || !check_inc1(&step_insts[6..10], dst_slot) {
            continue;
        }

        let [
            IrInst::LoadLocal {
                dst: c_cur,
                slot: cnt_slot,
                ty: cnt_ty,
            },
            IrInst::ConstInt {
                dst: c_one, val: 1, ..
            },
            IrInst::BinOp {
                dst: c_dec,
                op: IrBinOp::Sub,
                lhs: sub_l,
                rhs: sub_r,
                ..
            },
            IrInst::StoreLocal {
                slot: cnt_s2,
                val: cnt_sv,
                ..
            },
            IrInst::ConstInt {
                dst: c_zero,
                val: 0,
                ..
            },
            IrInst::BinOp {
                dst: c_nz,
                op: IrBinOp::Ne,
                lhs: ne_l,
                rhs: ne_r,
                ..
            },
        ] = &step_insts[10..16]
        else {
            continue;
        };
        let cnt_slot = *cnt_slot;
        let cnt_sz = program.type_size(cnt_ty);
        if *cnt_s2 != cnt_slot
            || *cnt_sv != *c_dec
            || *sub_l != *c_cur
            || *sub_r != *c_one
            || *c_nz != step_cond
            || !((*ne_l == *c_dec && *ne_r == *c_zero) || (*ne_l == *c_zero && *ne_r == *c_dec))
            || !matches!(cnt_sz, 1 | 2)
        {
            continue;
        }
        if src_slot == dst_slot || src_slot == cnt_slot || dst_slot == cnt_slot {
            continue;
        }
        if [src_slot, dst_slot, cnt_slot].iter().any(|&s| {
            (s as usize) < func.param_count || (s as usize) >= escaped.len() || escaped[s as usize]
        }) {
            continue;
        }
        if program.type_size(&func.locals[src_slot as usize].ty) != 2
            || program.type_size(&func.locals[dst_slot as usize].ty) != 2
        {
            continue;
        }

        // Verify `src_slot` and `cnt_slot` are never read outside `lp.body`,
        // and no value defined in `lp.body` is used outside `lp.body`.
        let mut outside_reads_src_or_cnt = false;
        let mut dst_live_out = false;
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        for &bid in &lp.body {
            for inst in &func.blocks[bb_map[&bid]].insts {
                if let Some(d) = inst.dst() {
                    body_defs.insert(d);
                }
            }
        }
        for bb in &func.blocks {
            if lp.body.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. } if *slot == src_slot || *slot == cnt_slot => {
                        outside_reads_src_or_cnt = true;
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == dst_slot => {
                        dst_live_out = true;
                    }
                    _ => {}
                }
                inst.for_each_use(|v| {
                    if body_defs.contains(&v) {
                        outside_reads_src_or_cnt = true;
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && body_defs.contains(&v)
            {
                outside_reads_src_or_cnt = true;
            }
        }
        if outside_reads_src_or_cnt {
            continue;
        }

        let dst_name = &func.locals[dst_slot as usize].name;
        let is_u8_cnt = cnt_sz == 1;
        let inc_e_fixed = is_u8_cnt && dst_name.starts_with("__bcl_dst256_fixed_");
        let inc_e_ram_global = is_u8_cnt && dst_name.starts_with("__bcl_dst256_global_");

        out.push(ByteCopyLoop {
            hdr_bb,
            step_bb,
            src_slot,
            dst_slot,
            cnt_slot,
            is_u8_cnt,
            sentinel,
            exit_sentinel_bb,
            exit_bound_bb,
            dst_live_out,
            inc_e_fixed,
            inc_e_ram_global,
        });
    }
    out
}
