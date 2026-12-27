use super::super::{BitPackAction, U8PackTerm, fmt_uchiguri_mem};
use crate::analysis::{count_val_uses, is_signed_ty};
use crate::lir::builder as b;
use crate::lir::{LirEmission, Reg8, Reg16};
use crate::regalloc::{RegLoc, RegMask};
use aun_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub(super) struct ScanLoopInfo {
    pub(super) preheader_bi: usize,
    pub(super) header_bi: usize,
    pub(super) header_id: BlockId,
    pub(super) latch_bi: usize,
    pub(super) latch_id: BlockId,
    pub(super) exit_id: BlockId,
    pub(super) cold_id: BlockId,
    pub(super) cold_region: BTreeSet<BlockId>,
    pub(super) ptr_addr: u16,
    pub(super) ptr_is_ix: bool,
    pub(super) preheader_ix_init: Option<(usize, ValueId)>,
    pub(super) countdown_reg: RegLoc,
    pub(super) field_off: u16,
    pub(super) stride: i16,
    pub(super) cmp_imm: Option<u8>,
    pub(super) jp_cc_to_cold: &'static str,
    pub(super) needs_cold_save: bool,
    pub(super) reenters_latch: bool,
}

pub(super) fn emit_scan_hl_sub_field_off(asm: &mut LirEmission, field_off: u16) {
    if field_off == 0 {
        return;
    }
    if field_off <= 4 {
        for _ in 0..field_off {
            emit_inst!(asm, Dec, b::r16(Reg16::HL)).unwrap();
        }
    } else {
        emit_inst!(asm, Or, b::r8(Reg8::A)).unwrap();
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&field_off)).unwrap();
        emit_inst!(asm, Sbc, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    }
}

pub(super) fn emit_scan_field_off_and_de(asm: &mut LirEmission, sl: &ScanLoopInfo) {
    if sl.field_off > 0 && sl.field_off <= 3 {
        for _ in 0..sl.field_off {
            emit_inst!(asm, Inc, b::r16(Reg16::HL)).unwrap();
        }
    } else if sl.field_off > 3 {
        emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&sl.field_off)).unwrap();
        emit_inst!(asm, Add, b::r16(Reg16::HL), b::r16(Reg16::DE)).unwrap();
    }
    emit_inst!(asm, Ld, b::r16(Reg16::DE), b::arg(&(sl.stride as u16))).unwrap();
}

pub(super) fn emit_scan_load_hl_and_de(asm: &mut LirEmission, ram_base: u16, sl: &ScanLoopInfo) {
    if sl.ptr_is_ix {
        emit_inst!(asm, Push, b::r16(Reg16::IX)).unwrap();
        emit_inst!(asm, Pop, b::r16(Reg16::HL)).unwrap();
    } else {
        let mem = fmt_uchiguri_mem(ram_base, sl.ptr_addr);
        emit_inst!(asm, Ld, b::r16(Reg16::HL), b::arg(&mem)).unwrap();
    }
    emit_scan_field_off_and_de(asm, sl);
}

pub(super) type CountdownBranch = (usize, SlotId, RegLoc, BlockId, BlockId);

pub(super) fn detect_scan_loops(
    program: &IrProgram,
    func: &IrFunction,
    fa: &crate::analysis::FnAnalysis,
    slot_addrs: &HashMap<(u32, SlotId), u16>,
    countdown_branches: &[Option<CountdownBranch>],
    fn_consts: &HashMap<ValueId, i64>,
) -> Vec<ScanLoopInfo> {
    if fa.ix_inner_region.is_some() {
        return Vec::new();
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let escaped = func.escaped_locals();
    let mut preds: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    let mut succs: HashMap<BlockId, Vec<BlockId>> = HashMap::new();
    for bb in &func.blocks {
        preds.entry(bb.id).or_default();
        let sv = succs.entry(bb.id).or_default();
        match bb.term {
            Terminator::Goto(t) => {
                sv.push(t);
                preds.entry(t).or_default().push(bb.id);
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                sv.push(then_bb);
                preds.entry(then_bb).or_default().push(bb.id);
                if else_bb != then_bb {
                    sv.push(else_bb);
                    preds.entry(else_bb).or_default().push(bb.id);
                }
            }
            _ => {}
        }
    }

    let mut result: Vec<ScanLoopInfo> = Vec::new();
    let mut used_blocks: HashSet<BlockId> = HashSet::new();

    for (latch_bi, latch_bb) in func.blocks.iter().enumerate() {
        let Some((
            skip_from,
            counter_slot,
            countdown_reg @ (RegLoc::B | RegLoc::C),
            header_id,
            exit_id,
        )) = countdown_branches[latch_bi]
        else {
            continue;
        };
        let latch_id = latch_bb.id;
        if header_id == latch_id || exit_id == header_id || exit_id == latch_id {
            continue;
        }
        let Some(&header_bi) = id_to_idx.get(&header_id) else {
            continue;
        };
        let Some(h_preds) = preds.get(&header_id) else {
            continue;
        };
        if h_preds.len() != 2 || !h_preds.contains(&latch_id) {
            continue;
        }
        let preheader_id = if h_preds[0] == latch_id {
            h_preds[1]
        } else {
            h_preds[0]
        };
        if preheader_id == header_id || preheader_id == latch_id {
            continue;
        }
        let Some(&preheader_bi) = id_to_idx.get(&preheader_id) else {
            continue;
        };
        if !matches!(func.blocks[preheader_bi].term, Terminator::Goto(t) if t == header_id) {
            continue;
        }

        // Match `latch_bb.insts[..skip_from]` as a single pointer step `ptr = ptr + stride`.
        let mut latch_non_const: Vec<usize> = Vec::new();
        let mut latch_const_ok = true;
        for (ii, inst) in latch_bb.insts[..skip_from].iter().enumerate() {
            if let IrInst::ConstInt { dst, .. } = inst {
                for (obi, obb) in func.blocks.iter().enumerate() {
                    if obi != latch_bi
                        && (obb.insts.iter().any(|i| i.uses_val(*dst))
                            || matches!(
                                obb.term,
                                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == *dst
                            ))
                    {
                        latch_const_ok = false;
                        break;
                    }
                }
            } else {
                latch_non_const.push(ii);
            }
        }
        if !latch_const_ok || latch_non_const.len() != 3 {
            continue;
        }
        let IrInst::LoadLocal {
            dst: lp0,
            slot: ptr_slot,
            ..
        } = latch_bb.insts[latch_non_const[0]]
        else {
            continue;
        };
        let IrInst::BinOp {
            dst: lp1,
            op: IrBinOp::Add,
            ty: step_ty,
            lhs: step_lhs,
            rhs: step_rhs,
            ..
        } = &latch_bb.insts[latch_non_const[1]]
        else {
            continue;
        };
        let IrInst::StoreLocal {
            slot: store_slot,
            val: store_val,
            ..
        } = latch_bb.insts[latch_non_const[2]]
        else {
            continue;
        };
        if store_slot != ptr_slot
            || store_val != *lp1
            || program.type_size(step_ty) != 2
            || count_val_uses(func, lp0) != 1
            || count_val_uses(func, *lp1) != 1
        {
            continue;
        }
        let stride_opt = if *step_lhs == lp0 {
            fn_consts.get(step_rhs).copied()
        } else if *step_rhs == lp0 {
            fn_consts.get(step_lhs).copied()
        } else {
            None
        };
        let Some(stride_i64) = stride_opt else {
            continue;
        };
        if !(-32768..=32767).contains(&stride_i64) || stride_i64 == 0 {
            continue;
        }
        let stride = stride_i64 as i16;

        let ps_idx = ptr_slot as usize;
        if (ps_idx < escaped.len() && escaped[ps_idx])
            || fa.reg_alloc.slot_reg(ptr_slot).is_some()
            || fa.ix_param_slot == Some(ptr_slot)
            || fa.is_iy_stepped_slot(ptr_slot)
        {
            continue;
        }
        let ptr_is_ix = fa.is_ix_local_slot(ptr_slot);
        let ptr_addr = if ptr_is_ix {
            0
        } else {
            let Some(&addr) = slot_addrs.get(&(func.id, ptr_slot)) else {
                continue;
            };
            addr
        };

        // Match `header_bi` as a single 1-byte field guard jumping either to `latch_id` or `cold_id`.
        let header_bb = &func.blocks[header_bi];
        if header_bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::Phi { .. }))
        {
            continue;
        }
        let Terminator::Branch {
            cond: h_cond,
            then_bb: h_then,
            else_bb: h_else,
        } = header_bb.term
        else {
            continue;
        };
        let (skip_on_true, cold_id) = if h_then == latch_id && h_else != latch_id {
            (true, h_else)
        } else if h_else == latch_id && h_then != latch_id {
            (false, h_then)
        } else {
            continue;
        };
        if cold_id == header_id || cold_id == preheader_id || cold_id == exit_id {
            continue;
        }

        // Verify all header values are used strictly inside `header_bi` and match the 1-byte guard.
        let mut hdr_vals_ok = true;
        for inst in &header_bb.insts {
            if let Some(d) = inst.dst() {
                for (obi, obb) in func.blocks.iter().enumerate() {
                    if obi != header_bi
                        && (obb.insts.iter().any(|i| i.uses_val(d))
                            || matches!(
                                obb.term,
                                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } if v == d
                            ))
                    {
                        hdr_vals_ok = false;
                        break;
                    }
                }
            }
            if !hdr_vals_ok {
                break;
            }
        }
        if !hdr_vals_ok {
            continue;
        }

        // Parse `header_bb.insts` strictly.
        let mut h_non_const: Vec<usize> = Vec::new();
        let mut h_consts: HashMap<ValueId, i64> = HashMap::new();
        for (ii, inst) in header_bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    h_consts.insert(*dst, *val);
                }
                IrInst::ConstBool { dst, val } => {
                    h_consts.insert(*dst, if *val { 1 } else { 0 });
                }
                _ => h_non_const.push(ii),
            }
        }
        if !matches!(h_non_const.len(), 2..=4) {
            continue;
        }

        let IrInst::LoadLocal {
            dst: hv_ptr,
            slot: h_ptr_slot,
            ..
        } = header_bb.insts[h_non_const[0]]
        else {
            continue;
        };
        if h_ptr_slot != ptr_slot {
            continue;
        }
        let (expected_load_ptr, field_off, load_idx) = if matches!(
            h_non_const.get(1).map(|&i| &header_bb.insts[i]),
            Some(IrInst::FieldAddr { .. })
        ) {
            let IrInst::FieldAddr {
                dst: hv_fld,
                base,
                byte_offset,
                ..
            } = header_bb.insts[h_non_const[1]]
            else {
                unreachable!()
            };
            let off_u16 = byte_offset;
            if base != hv_ptr {
                continue;
            }
            (hv_fld, off_u16, 2usize)
        } else {
            (hv_ptr, 0u16, 1usize)
        };
        let Some(&load_inst_ii) = h_non_const.get(load_idx) else {
            continue;
        };
        let IrInst::LoadPtr {
            dst: hv_byte,
            addr: load_ptr,
            ty: byte_ty,
            volatile: false,
        } = &header_bb.insts[load_inst_ii]
        else {
            continue;
        };
        if *load_ptr != expected_load_ptr
            || program.type_size(byte_ty) != 1
            || !matches!(byte_ty, IrType::Int(_) | IrType::Bool)
        {
            continue;
        }
        let (cmp_imm, jp_cc_to_cold) = if let Some(&cmp_ii) = h_non_const.get(load_idx + 1) {
            if cmp_ii != *h_non_const.last().unwrap() {
                continue;
            }
            let IrInst::BinOp {
                dst: hv_cmp,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                ty: cmp_ty,
                lhs: cmp_lhs,
                rhs: cmp_rhs,
                ..
            } = &header_bb.insts[cmp_ii]
            else {
                continue;
            };
            if *hv_cmp != h_cond || program.type_size(cmp_ty) != 1 {
                continue;
            }
            let imm_opt = if *cmp_lhs == *hv_byte {
                h_consts
                    .get(cmp_rhs)
                    .or_else(|| fn_consts.get(cmp_rhs))
                    .copied()
            } else if *cmp_rhs == *hv_byte {
                h_consts
                    .get(cmp_lhs)
                    .or_else(|| fn_consts.get(cmp_lhs))
                    .copied()
            } else {
                None
            };
            let Some(imm_val) = imm_opt else {
                continue;
            };
            let imm_u8 = (imm_val & 0xFF) as u8;
            let jp_cc = match (cmp_op, skip_on_true) {
                (IrBinOp::Eq, true) | (IrBinOp::Ne, false) => "nz",
                (IrBinOp::Eq, false) | (IrBinOp::Ne, true) => "z",
                _ => unreachable!(),
            };
            (Some(imm_u8), jp_cc)
        } else {
            if *hv_byte != h_cond || *byte_ty != IrType::Bool {
                continue;
            }
            let jp_cc = if skip_on_true { "z" } else { "nz" };
            (None, jp_cc)
        };

        // Collect dominated `cold_region` starting at `cold_id` (all preds inside `{header_id} U cold_region`).
        if preds
            .get(&cold_id)
            .is_none_or(|ps| ps.as_slice() != [header_id])
        {
            continue;
        }
        let mut cold_region: BTreeSet<BlockId> = BTreeSet::new();
        cold_region.insert(cold_id);
        loop {
            let mut added = false;
            let cur: Vec<BlockId> = cold_region.iter().copied().collect();
            for b in cur {
                if let Some(sv) = succs.get(&b) {
                    for &s in sv {
                        if s == latch_id
                            || s == exit_id
                            || s == header_id
                            || s == preheader_id
                            || cold_region.contains(&s)
                        {
                            continue;
                        }
                        if preds.get(&s).is_some_and(|ps| {
                            !ps.is_empty()
                                && ps
                                    .iter()
                                    .all(|p| *p == header_id || cold_region.contains(p))
                        }) {
                            cold_region.insert(s);
                            added = true;
                        }
                    }
                }
            }
            if !added {
                break;
            }
        }

        // Verify `cold_region` invariants:
        // - no direct edge back to `header_id` or `preheader_id`
        // - no `Branch` targeting `latch_id` (edges to `latch_id` must be `Terminator::Goto(latch_id)`)
        // - no `Phi`s inside `cold_region`
        // - no `StoreLocal` to `counter_slot` or `ptr_slot` inside `cold_region`
        let mut cold_ok = true;
        let mut reenters_latch = false;
        let mut cold_reads_ptr = false;
        for &cid in &cold_region {
            let Some(&cbi) = id_to_idx.get(&cid) else {
                cold_ok = false;
                break;
            };
            let cbb = &func.blocks[cbi];
            match cbb.term {
                Terminator::Goto(t) => {
                    if t == header_id || t == preheader_id {
                        cold_ok = false;
                        break;
                    }
                    if t == latch_id {
                        reenters_latch = true;
                    }
                }
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if then_bb == header_id
                        || else_bb == header_id
                        || then_bb == preheader_id
                        || else_bb == preheader_id
                        || then_bb == latch_id
                        || else_bb == latch_id
                    {
                        cold_ok = false;
                        break;
                    }
                }
                _ => {}
            }
            for (cii, inst) in cbb.insts.iter().enumerate() {
                match inst {
                    IrInst::Phi { .. } => {
                        cold_ok = false;
                        break;
                    }
                    IrInst::StoreLocal { slot, .. }
                        if *slot == counter_slot || *slot == ptr_slot =>
                    {
                        cold_ok = false;
                        break;
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == ptr_slot => {
                        cold_reads_ptr = true;
                    }
                    IrInst::Call { .. }
                        if ptr_is_ix && fa.ix_static_fast_calls.contains(&(cbi, cii)) =>
                    {
                        cold_reads_ptr = true;
                    }
                    _ => {}
                }
            }
            if !cold_ok {
                break;
            }
        }
        if !cold_ok {
            continue;
        }

        // Verify `ptr_slot` is not accessed outside `{preheader_id, header_id, latch_id} U cold_region`
        // (and not read in `preheader_id`).
        let mut ptr_outside_ok = true;
        for bb in &func.blocks {
            if bb.id == header_id || bb.id == latch_id || cold_region.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                        if *slot == ptr_slot =>
                    {
                        ptr_outside_ok = false;
                        break;
                    }
                    IrInst::StoreLocal { slot, .. }
                        if *slot == ptr_slot && bb.id != preheader_id =>
                    {
                        ptr_outside_ok = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !ptr_outside_ok {
                break;
            }
        }
        if !ptr_outside_ok {
            continue;
        }

        // Ensure disjointness with any previously matched scan loop.
        let mut touches = vec![preheader_id, header_id, latch_id];
        touches.extend(cold_region.iter().copied());
        if touches.iter().any(|b| used_blocks.contains(b)) {
            continue;
        }
        used_blocks.extend(touches);

        let preheader_ix_init = if ptr_is_ix {
            let pre_insts = &func.blocks[preheader_bi].insts;
            pre_insts.iter().enumerate().rev().find_map(|(ii, inst)| {
                let IrInst::StoreLocal { slot, val, .. } = inst else {
                    return None;
                };
                if *slot != ptr_slot {
                    return None;
                }
                // Safe to defer `emit_load_hl_from(val)` to the preheader end when nothing after
                // `ii` can clobber memory or the register holding `val`.
                let trailing_pure = pre_insts[ii + 1..].iter().all(|ti| {
                    matches!(ti, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
                        || matches!(ti, IrInst::StoreLocal { slot: s, .. } if *s == counter_slot)
                });
                trailing_pure.then_some((ii, *val))
            })
        } else {
            None
        };

        result.push(ScanLoopInfo {
            preheader_bi,
            header_bi,
            header_id,
            latch_bi,
            latch_id,
            exit_id,
            cold_id,
            cold_region,
            ptr_addr,
            ptr_is_ix,
            preheader_ix_init,
            countdown_reg,
            field_off,
            stride,
            cmp_imm,
            jp_cc_to_cold,
            needs_cold_save: ptr_is_ix || cold_reads_ptr || reenters_latch,
            reenters_latch,
        });
    }
    result
}

/// Computes a dominance-preserving greedy fallthrough basic-block emission order:
/// uses RPO to identify back-edges, then emits blocks in topological DFS trace order
/// preferring `else_bb` / `Goto` fallthrough to eliminate redundant unconditional jumps.
pub(super) fn compute_bb_order(
    func: &IrFunction,
    scan_loops: &[ScanLoopInfo],
    opt_goal: OptGoal,
) -> Vec<usize> {
    let n = func.blocks.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let effective_branch_hint = |u: usize| -> Option<BranchHint> {
        let Terminator::Branch {
            then_bb, else_bb, ..
        } = func.blocks[u].term
        else {
            return None;
        };
        let hint = *func.branch_hints.get(&func.blocks[u].id)?;
        let (hot_bi, cold_bi) = match hint {
            BranchHint::Likely => {
                let t_bi = id_to_idx.get(&then_bb).copied();
                let e_bi = id_to_idx.get(&else_bb).copied();
                // Preserve 1-byte conditional `ret cc` folding on `if likely(c) { return; }`:
                // do not force a trivial early-return `then_bb` ahead of `else_bb` (#236).
                let trivial_early_ret = t_bi.is_some_and(|bi| {
                    matches!(func.blocks[bi].term, Terminator::Return(_))
                        && func.blocks[bi].insts.iter().all(|i| {
                            matches!(i, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
                        })
                });
                if trivial_early_ret {
                    return None;
                }
                (t_bi, e_bi)
            }
            BranchHint::Unlikely => (
                id_to_idx.get(&else_bb).copied(),
                id_to_idx.get(&then_bb).copied(),
            ),
        };
        // Under OptGoal::Size, do not sink tiny cold fallthrough blocks (<= 3 pure/simple insts
        // that jump directly to the hot join) to the function tail, because sinking adds an
        // unconditional `jr`/`jp` back to the join (+2..4 B) (#236).
        if opt_goal == OptGoal::Size
            && let (Some(h_bi), Some(c_bi)) = (hot_bi, cold_bi)
            && func.blocks[c_bi].insts.len() <= 3
            && matches!(
                func.blocks[c_bi].term,
                Terminator::Goto(t) if id_to_idx.get(&t).copied() == Some(h_bi)
            )
            && !func.blocks[c_bi].insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::Call { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                )
            })
        {
            return None;
        }
        Some(hint)
    };
    let succs = |u: usize| -> Vec<usize> {
        let mut s = Vec::new();
        match func.blocks[u].term {
            Terminator::Goto(t) => {
                if let Some(&idx) = id_to_idx.get(&t) {
                    s.push(idx);
                }
            }
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                let (first, second) = match effective_branch_hint(u) {
                    Some(BranchHint::Likely) => (else_bb, then_bb),
                    _ => (then_bb, else_bb),
                };
                if let Some(&idx) = id_to_idx.get(&first) {
                    s.push(idx);
                }
                if let Some(&idx) = id_to_idx.get(&second)
                    && !s.contains(&idx)
                {
                    s.push(idx);
                }
            }
            _ => {}
        }
        s
    };

    // 1. Compute RPO from entry block 0
    let mut visited = vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    pub(super) fn dfs_po(
        u: usize,
        succs: &impl Fn(usize) -> Vec<usize>,
        visited: &mut [bool],
        po: &mut Vec<usize>,
    ) {
        visited[u] = true;
        for v in succs(u) {
            if !visited[v] {
                dfs_po(v, succs, visited, po);
            }
        }
        po.push(u);
    }
    dfs_po(0, &succs, &mut visited, &mut postorder);
    postorder.reverse();
    let mut rpo_pos = vec![usize::MAX; n];
    for (pos, &u) in postorder.iter().enumerate() {
        rpo_pos[u] = pos;
    }

    // 2. Count forward (non-backedge) in-degree for reachable blocks
    let mut in_deg = vec![0usize; n];
    let mut fwd_succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &u in &postorder {
        for v in succs(u) {
            if rpo_pos[u] < rpo_pos[v] {
                fwd_succs[u].push(v);
                in_deg[v] += 1;
            }
        }
    }

    // 3. Greedy stack-based topological trace: push `then_bb` first, `else_bb` last so
    //    `else_bb` is popped immediately for zero-jump fallthrough.
    //    For matched scan loops (`header -> latch -> cold_region -> exit`), emit `latch`
    //    immediately after `header` so `header` falls straight into `latch` and `djnz`
    //    only spans those two tiny blocks before `cold_region`.
    let scan_by_hdr: HashMap<usize, &ScanLoopInfo> =
        scan_loops.iter().map(|sl| (sl.header_bi, sl)).collect();
    let mut order = Vec::with_capacity(n);
    let mut emitted = vec![false; n];
    let mut is_cold_bb = vec![false; n];
    let mut hot_pred_emitted = vec![false; n];
    let mut ready: Vec<usize> = vec![0];
    let mut cold_ready: Vec<usize> = Vec::new();
    let pop_next = |ready: &mut Vec<usize>,
                    cold_ready: &mut Vec<usize>,
                    emitted: &[bool],
                    is_cold_bb: &[bool],
                    hot_pred_emitted: &[bool],
                    postorder: &[usize]|
     -> Option<usize> {
        while let Some(u) = ready.pop() {
            if !emitted[u] {
                return Some(u);
            }
        }
        // Before emitting any cold-hinted block, drain reachable non-cold join blocks whose
        // hot predecessor has already been emitted (e.g. `if unlikely(c) { cold(); } hot();`).
        if let Some(&v) = postorder
            .iter()
            .find(|&&v| !emitted[v] && !is_cold_bb[v] && hot_pred_emitted[v])
        {
            return Some(v);
        }
        while let Some(u) = cold_ready.pop() {
            if !emitted[u] {
                return Some(u);
            }
        }
        None
    };
    while let Some(u) = pop_next(
        &mut ready,
        &mut cold_ready,
        &emitted,
        &is_cold_bb,
        &hot_pred_emitted,
        &postorder,
    ) {
        if emitted[u] {
            continue;
        }
        emitted[u] = true;
        order.push(u);
        if let Some(sl) = scan_by_hdr.get(&u)
            && !emitted[sl.latch_bi]
        {
            let latch_bi = sl.latch_bi;
            emitted[latch_bi] = true;
            order.push(latch_bi);
            // Push any newly ready forward succs from `latch` (i.e. `exit`) first,
            // then forward succs from `header` (`cold_id`) on top so `cold_region` emits
            // right between `latch` and `exit`.
            for &v in &fwd_succs[latch_bi] {
                in_deg[v] = in_deg[v].saturating_sub(1);
                if in_deg[v] == 0 && !emitted[v] {
                    ready.push(v);
                }
            }
            for &v in &fwd_succs[u] {
                in_deg[v] = in_deg[v].saturating_sub(1);
                if in_deg[v] == 0 && !emitted[v] {
                    ready.push(v);
                }
            }
            continue;
        }
        let (hot_hint, cold_hint) = if let Terminator::Branch {
            then_bb, else_bb, ..
        } = func.blocks[u].term
        {
            match effective_branch_hint(u) {
                Some(BranchHint::Likely) => (
                    id_to_idx.get(&then_bb).copied(),
                    id_to_idx.get(&else_bb).copied(),
                ),
                Some(BranchHint::Unlikely) => (
                    id_to_idx.get(&else_bb).copied(),
                    id_to_idx.get(&then_bb).copied(),
                ),
                None => (None, None),
            }
        } else {
            (None, None)
        };
        if let Some(cv) = cold_hint {
            is_cold_bb[cv] = true;
        }
        let mut deferred_hot: Option<usize> = None;
        for &v in &fwd_succs[u] {
            in_deg[v] = in_deg[v].saturating_sub(1);
            if Some(v) == cold_hint || is_cold_bb[v] {
                if in_deg[v] == 0 && !emitted[v] {
                    cold_ready.push(v);
                }
            } else {
                if !is_cold_bb[u] {
                    hot_pred_emitted[v] = true;
                }
                if Some(v) == hot_hint && !is_cold_bb[u] && !emitted[v] {
                    // Push `u`'s immediate hot successor last (top of LIFO `ready`) so it
                    // emits immediately after `u` without unrelated `ready` or earlier-RPO
                    // blocks splicing into hot fallthroughs or loop latches (#236).
                    deferred_hot = Some(v);
                } else if in_deg[v] == 0 && !emitted[v] {
                    ready.push(v);
                }
            }
        }
        if let Some(hv) = deferred_hot {
            ready.push(hv);
        }
    }
    // Append any remaining blocks (unreachable or irreducible cycles) in original order
    for (i, &was_emitted) in emitted.iter().enumerate() {
        if !was_emitted {
            order.push(i);
        }
    }
    order
}

pub(crate) fn detect_countdown_latch(
    program: &IrProgram,
    func: &IrFunction,
    bb: &BasicBlock,
    fn_consts: &HashMap<ValueId, i64>,
) -> Option<(usize, SlotId, BlockId, BlockId)> {
    let Terminator::Branch {
        cond,
        then_bb,
        else_bb,
    } = bb.term
    else {
        return None;
    };

    // Walk backwards from end of `bb.insts`, ignoring ConstInt definitions,
    // expecting either:
    //   [LoadLocal(slot) -> v_cur, BinOp(Sub, u8/u16, v_cur, 1) -> v_dec,
    //    StoreLocal(slot, v_dec), BinOp(Ne|unsigned Gt, v_dec, 0) -> cond]
    // or with an intervening `LoadLocal(slot) -> v_reload` before the compare (#416).
    let mut non_const: Vec<usize> = Vec::with_capacity(5);
    for idx in (0..bb.insts.len()).rev() {
        if !matches!(bb.insts[idx], IrInst::ConstInt { .. }) {
            non_const.push(idx);
            if non_const.len() == 5 {
                break;
            }
        }
    }
    if non_const.len() < 4 {
        return None;
    }
    let idx_ne = non_const[0];
    let (reload_dst_opt, idx_store, idx_sub, idx_load) = if let IrInst::LoadLocal {
        dst: r_dst,
        slot: r_slot,
        ..
    } = &bb.insts[non_const[1]]
        && non_const.len() == 5
        && matches!(&bb.insts[non_const[2]], IrInst::StoreLocal { slot, .. } if slot == r_slot)
    {
        (Some(*r_dst), non_const[2], non_const[3], non_const[4])
    } else {
        (None, non_const[1], non_const[2], non_const[3])
    };

    let IrInst::BinOp {
        dst: ne_dst,
        op: ne_op,
        ty: ne_ty,
        lhs: ne_lhs,
        rhs: ne_rhs,
        ..
    } = &bb.insts[idx_ne]
    else {
        return None;
    };
    let is_unsigned_gt =
        *ne_op == IrBinOp::Gt && matches!(ne_ty, IrType::Int(IntType::U8 | IntType::U16));
    if *ne_op != IrBinOp::Ne && !is_unsigned_gt {
        return None;
    }
    let ne_sz = program.type_size(ne_ty);
    if *ne_dst != cond || !matches!(ne_sz, 1 | 2) || *ne_ty == IrType::Bool {
        return None;
    }
    let IrInst::StoreLocal {
        slot,
        val: store_val,
        ..
    } = &bb.insts[idx_store]
    else {
        return None;
    };
    let IrInst::BinOp {
        dst: sub_dst,
        op: IrBinOp::Sub,
        ty: sub_ty,
        lhs: sub_lhs,
        rhs: sub_rhs,
        ..
    } = &bb.insts[idx_sub]
    else {
        return None;
    };
    if program.type_size(sub_ty) != ne_sz || *sub_ty == IrType::Bool || *store_val != *sub_dst {
        return None;
    }
    let IrInst::LoadLocal {
        dst: load_dst,
        slot: load_slot,
        ..
    } = &bb.insts[idx_load]
    else {
        return None;
    };
    if *load_slot != *slot || *sub_lhs != *load_dst || fn_consts.get(sub_rhs) != Some(&1) {
        return None;
    }
    let cmp_val = reload_dst_opt.unwrap_or(*sub_dst);
    let ne_ok = if is_unsigned_gt {
        *ne_lhs == cmp_val && fn_consts.get(ne_rhs) == Some(&0)
    } else {
        (*ne_lhs == cmp_val && fn_consts.get(ne_rhs) == Some(&0))
            || (*ne_rhs == cmp_val && fn_consts.get(ne_lhs) == Some(&0))
    };
    if !ne_ok {
        return None;
    }
    let expected_sub_uses = if reload_dst_opt.is_some() { 1 } else { 2 };
    if count_val_uses(func, *load_dst) != 1
        || count_val_uses(func, *sub_dst) != expected_sub_uses
        || count_val_uses(func, *ne_dst) != 1
        || reload_dst_opt.is_some_and(|r| count_val_uses(func, r) != 1)
    {
        return None;
    }
    // Skip any trailing ConstInts immediately before `idx_load` that were only used by this latch.
    let mut skip_from = idx_load;
    for ii in idx_load..bb.insts.len() {
        if let IrInst::ConstInt { dst, .. } = bb.insts[ii]
            && count_val_uses(func, dst) > 1
        {
            return None;
        }
    }
    while skip_from > 0 {
        if let IrInst::ConstInt { dst, .. } = bb.insts[skip_from - 1]
            && count_val_uses(func, dst) == 1
            && (dst == *sub_rhs || dst == *ne_rhs)
        {
            skip_from -= 1;
        } else {
            break;
        }
    }
    Some((skip_from, *slot, then_bb, else_bb))
}

pub(super) fn can_use_direct_djnz(
    program: &IrProgram,
    func: &IrFunction,
    bb_order: &[usize],
    cur_pos: usize,
    then_bb: BlockId,
) -> bool {
    let Some(then_pos) = bb_order[..=cur_pos]
        .iter()
        .position(|&bi| func.blocks[bi].id == then_bb)
    else {
        return false;
    };
    let mut total_insts = 0usize;
    for &bi in &bb_order[then_pos..=cur_pos] {
        let b = &func.blocks[bi];
        total_insts += b.insts.len() + 1;
        if total_insts > 16 {
            return false;
        }
        for inst in &b.insts {
            match inst {
                IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemFill { .. }
                | IrInst::MemSet { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::QueueIsEmpty { .. }
                | IrInst::QueueLen { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm(_) => return false,
                IrInst::BinOp {
                    op: IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div | IrBinOp::Rem,
                    ty,
                    ..
                } if program.type_size(ty) >= 4 => return false,
                _ => {}
            }
        }
    }
    true
}

pub(super) use aun_ir::known_bits::compute_fn_possible_bits;

#[allow(clippy::too_many_arguments)]
pub(super) fn only_folded_consts_between(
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
pub(super) fn can_fuse_u8_term_across(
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
pub(super) fn inst_preserves_de(
    program: &IrProgram,
    fa: &crate::analysis::FnAnalysis,
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    known_ix_disp: &HashMap<ValueId, i8>,
    known_const_or_rom: &HashSet<ValueId>,
    inst: &IrInst,
) -> bool {
    match inst {
        IrInst::ConstInt { .. }
        | IrInst::ConstBool { .. }
        | IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::AddrFn { .. } => true,
        IrInst::LoadLocal { ty, .. } => program.type_size(ty) <= 2,
        IrInst::StoreLocal { slot, ty, .. } => {
            program.type_size(ty) <= 2 && !fa.is_ix_local_slot(*slot) && !fa.is_ix_alias_slot(*slot)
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
) -> bool {
    if fn_consts.contains_key(&x_v) {
        return true;
    }
    if only_folded_consts_between(
        program,
        func,
        fused_cmp_dsts,
        bi,
        bb,
        from_ii,
        to_ii,
        skip_set,
    ) {
        return true;
    }

    let reg_preserved = |reg: RegLoc, watch_slot: Option<SlotId>| -> bool {
        let mask = reg.mask();
        for m_ii in (from_ii + 1)..to_ii {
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
            if skip_set.contains(&(bi, m_ii)) {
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
        if skip_set.contains(&(bi, m_ii)) {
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
pub(super) fn collect_bb_bitpack_plans(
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
            if let Some(&(_shl_ii, hi_cast_ii, _hi_cast_v, hi_v)) = all_u8_shl8.get(&hi_cand)
                && let Some(&(lo_cast_ii, lo_v)) = all_u8_casts.get(&lo_cand)
                && can_read_u8_val_across(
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
                )
                && can_read_u8_val_across(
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
                )
            {
                fused_byte_pack.insert(*dst, (hi_v, lo_v));
                byte_pack_roots.insert(ii);
                *byte_pack_uses.entry(hi_cand).or_insert(0) += 1;
                *byte_pack_uses.entry(lo_cand).or_insert(0) += 1;
                break;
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

/// Live-out annotation for an internal function `ret`: the WPO-ABI return registers plus `B`/`C`,
/// which IPRA callers may keep live across the call, plus `D`/`E` when IPRA treats this function
/// as preserving them (callers then skip `push de`, so later passes must not clobber them either).
/// Consumed by peephole and LIR liveness analysis.
pub(super) fn ret_live_annot(
    ret_sz: u16,
    clobbers: crate::regalloc::RegMask,
) -> Option<Vec<crate::lir::Reg8>> {
    use crate::regalloc::RegMask;
    let mut regs: Vec<&str> = vec!["b"];
    match ret_sz {
        0 => {}
        1 => regs.push("a"),
        2 => regs.extend(["h", "l"]),
        _ => regs.extend(["d", "e", "h", "l"]),
    }
    if !clobbers.contains(RegMask::C) {
        regs.push("c");
    }
    if !clobbers.contains(RegMask::D) {
        regs.push("d");
    }
    if !clobbers.contains(RegMask::E) {
        regs.push("e");
    }
    regs.sort_unstable();
    regs.dedup();
    Some(
        regs.into_iter()
            .map(|r| crate::lir::Reg8::parse(r).unwrap())
            .collect(),
    )
}

/// Whether local slot `target` is ever read or address-taken in `func`.
pub(super) fn slot_is_read(func: &IrFunction, target: SlotId) -> bool {
    func.blocks.iter().any(|bb| {
        bb.insts.iter().any(|i| {
            matches!(
                i,
                IrInst::LoadLocal { slot, .. } | IrInst::AddrLocal { slot, .. }
                    if *slot == target
            )
        })
    })
}

/// Whether param 0 is read exactly once, in the entry block, so it is still in `A` there
/// unless the prologue clobbers it.
pub(super) fn p0_read_once_at_entry(func: &IrFunction) -> bool {
    let reads = |insts: &[IrInst]| {
        insts
            .iter()
            .filter(|i| {
                matches!(
                    i,
                    IrInst::LoadLocal { slot: 0, .. } | IrInst::AddrLocal { slot: 0, .. }
                )
            })
            .count()
    };
    let entry = func.blocks.first().map_or(0, |b| reads(&b.insts));
    entry == 1 && func.blocks.iter().map(|b| reads(&b.insts)).sum::<usize>() == 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_fn(blocks: Vec<BasicBlock>, branch_hints: HashMap<BlockId, BranchHint>) -> IrFunction {
        IrFunction {
            id: 0,
            name: "test_fn".into(),
            is_pub: true,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints,
            unroll_hints: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val: 4,
            ..Default::default()
        }
    }

    #[test]
    fn issue236_branch_hint_layout_keeps_hot_fallthrough_contiguous_and_preserves_ret_cc() {
        // 1. Unrelated sibling `bb1` on `ready` must NOT splice between hinted `bb2` and its hot
        //    join `bb4` (Speed mode).
        //    bb0: branch(cond, then=bb1 [unrelated], else=bb2 [hot path])
        //    bb1: return (unrelated sibling)
        //    bb2: unlikely branch(cond, then=bb3 [cold], else=bb4 [hot join])
        //    bb3: call + goto bb4
        //    bb4: return
        let f1 = make_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::Call {
                        dst: None,
                        func: 1,
                        args: vec![],
                        site_id: None,
                    }],
                    term: Terminator::Goto(4),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            HashMap::from([(2, BranchHint::Unlikely)]),
        );
        let order1 = compute_bb_order(&f1, &[], OptGoal::Speed);
        let pos2 = order1.iter().position(|&b| b == 2).unwrap();
        assert_eq!(
            order1.get(pos2 + 1).copied(),
            Some(4),
            "hot fallthrough bb4 must immediately follow bb2 (no bb1 splice): {order1:?}"
        );

        // 2. `if likely(c) { return; } body();` preserves `ret cc` by keeping `body` (bb2) right
        //    after `bb0` instead of forcing trivial early-return `bb1` ahead of it.
        let f2 = make_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::Call {
                        dst: None,
                        func: 1,
                        args: vec![],
                        site_id: None,
                    }],
                    term: Terminator::Return(None),
                },
            ],
            HashMap::from([(0, BranchHint::Likely)]),
        );
        let order2 = compute_bb_order(&f2, &[], OptGoal::Size);
        assert_eq!(
            order2[1], 2,
            "trivial early return under likely() must not displace body fallthrough: {order2:?}"
        );

        // 3. Under OptGoal::Size, tiny cold fallthrough block (<= 3 pure insts -> Goto(join))
        //    stays inline rather than sinking behind unrelated blocks.
        let f3 = make_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::ConstInt {
                        dst: 1,
                        ty: IrType::Int(IntType::U8),
                        val: 0,
                    }],
                    term: Terminator::Goto(4),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            HashMap::from([(2, BranchHint::Unlikely)]),
        );
        let order3 = compute_bb_order(&f3, &[], OptGoal::Size);
        let pos3 = order3.iter().position(|&b| b == 3).unwrap();
        let pos4 = order3.iter().position(|&b| b == 4).unwrap();
        assert_eq!(
            pos3 + 1,
            pos4,
            "tiny cold block bb3 in OptGoal::Size must fall straight through into bb4: {order3:?}"
        );
    }
}
