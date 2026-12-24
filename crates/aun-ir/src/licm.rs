//! Loop-Invariant Code Motion (LICM) with automatic loop preheader creation.

use crate::cfg::Cfg;
use crate::{
    ArithMode, BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, IrUnOp,
    Terminator, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Ensures `header` has a dedicated single predecessor block outside `body` that
/// unconditionally jumps (`Terminator::Goto`) to `header`.
///
/// Returns `None` if `header` is the entry block or has no reachable predecessors
/// outside `body`.
pub(crate) fn ensure_loop_preheader(
    func: &mut IrFunction,
    cfg: &Cfg,
    header: BlockId,
    body: &BTreeSet<BlockId>,
) -> Option<BlockId> {
    let entry_id = cfg.entry_block()?;
    if header == entry_id {
        return None;
    }

    let outside_preds: Vec<BlockId> = cfg
        .reachable_preds(header)
        .into_iter()
        .filter(|p| !body.contains(p))
        .collect();
    if outside_preds.is_empty() {
        return None;
    }

    let bb_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    if outside_preds.len() == 1 {
        let p = outside_preds[0];
        if matches!(func.blocks[bb_map[&p]].term, Terminator::Goto(t) if t == header) {
            return Some(p);
        }
    }

    let pre_id = func.blocks.iter().map(|b| b.id).max().map_or(0, |m| m + 1);
    let outside_set: HashSet<BlockId> = outside_preds.iter().copied().collect();

    // Redirect all outside predecessors' edges targeting `header` to `pre_id`.
    for &p in &outside_preds {
        let term = &mut func.blocks[bb_map[&p]].term;
        match term {
            Terminator::Goto(t) if *t == header => *t = pre_id,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                if *then_bb == header {
                    *then_bb = pre_id;
                }
                if *else_bb == header {
                    *else_bb = pre_id;
                }
            }
            _ => {}
        }
    }

    // Rewrite leading Phi nodes in `header` (splitting multi-predecessor outside incoming into `pre_id`).
    let mut pre_phis: Vec<IrInst> = Vec::new();
    let header_bb = &mut func.blocks[bb_map[&header]];
    for inst in &mut header_bb.insts {
        let IrInst::Phi { ty, incoming, .. } = inst else {
            break;
        };
        let mut out_entries = Vec::new();
        let mut in_entries = Vec::new();
        for &(pred, val) in incoming.iter() {
            if outside_set.contains(&pred) {
                out_entries.push((pred, val));
            } else {
                in_entries.push((pred, val));
            }
        }
        if out_entries.is_empty() {
            continue;
        }
        if out_entries.len() == 1 || out_entries.windows(2).all(|w| w[0].1 == w[1].1) {
            in_entries.push((pre_id, out_entries[0].1));
        } else {
            let pre_dst = func.next_val;
            func.next_val += 1;
            out_entries.sort_by_key(|&(p, _)| p);
            pre_phis.push(IrInst::Phi {
                dst: pre_dst,
                ty: ty.clone(),
                incoming: out_entries,
            });
            in_entries.push((pre_id, pre_dst));
        }
        in_entries.sort_by_key(|&(p, _)| p);
        *incoming = in_entries;
    }

    func.blocks.push(BasicBlock {
        id: pre_id,
        insts: pre_phis,
        term: Terminator::Goto(header),
    });

    Some(pre_id)
}

fn is_speculatively_hoistable_compute(inst: &IrInst) -> bool {
    match inst {
        IrInst::AddrLocal { .. }
        | IrInst::AddrGlobal { .. }
        | IrInst::FieldAddr { .. }
        | IrInst::Cast { .. }
        | IrInst::FixedInt { .. }
        | IrInst::Select { .. }
        | IrInst::MakeSlice { .. }
        | IrInst::SlicePtr { .. }
        | IrInst::SliceLen { .. } => true,
        IrInst::UnOp { op, mode, .. } => *op == IrUnOp::Not || *mode != ArithMode::Checked,
        IrInst::BinOp { op, mode, .. } => {
            matches!(
                op,
                IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor | IrBinOp::Shl | IrBinOp::Shr
            ) || (*mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem))
        }
        _ => false,
    }
}

/// Returns `true` when `inst` is a cheap, rematerializable operation whose Z80 spill cost
/// (preheader compute + RAM slot + loop reload) exceeds in-place recomputation (#568):
/// - zero-extending 1-byte -> 2-byte or narrowing 2-byte -> 1-byte `Cast` (unless `func.is_hot`
///   and executed unconditionally on every iteration), or
/// - 1-byte wrapping `Add`/`Sub` or bitwise `BitAnd`/`BitOr`/`BitXor` with an immediate operand
///   living inside a conditional branch (`branch_local`) of the loop.
fn is_cheap_z80_spill_op(
    inst: &IrInst,
    branch_local: bool,
    is_hot_fn: bool,
    const_int_vals: &HashSet<ValueId>,
) -> bool {
    match inst {
        IrInst::Cast { from_ty, to_ty, .. } => {
            let from_u8_like = matches!(
                from_ty,
                IrType::Int(IntType::U8) | IrType::Bool | IrType::Enum { .. }
            );
            let to_16 = matches!(
                to_ty,
                IrType::Int(IntType::U16 | IntType::I16)
                    | IrType::Fixed {
                        base: IntType::U16 | IntType::I16,
                        ..
                    }
            );
            let narrowing_16_to_8 = matches!(
                from_ty,
                IrType::Int(IntType::U16 | IntType::I16)
                    | IrType::Fixed {
                        base: IntType::U16 | IntType::I16,
                        ..
                    }
            ) && matches!(to_ty, IrType::Int(IntType::U8 | IntType::I8));
            (from_u8_like && to_16 && (!is_hot_fn || branch_local)) || narrowing_16_to_8
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } if branch_local => {
            let is_byte = matches!(ty, IrType::Int(IntType::U8 | IntType::I8));
            let is_cheap_op = match op {
                IrBinOp::Add | IrBinOp::Sub => *mode == ArithMode::Wrapping,
                IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor => true,
                _ => false,
            };
            is_byte && is_cheap_op && (const_int_vals.contains(lhs) || const_int_vals.contains(rhs))
        }
        _ => false,
    }
}

/// Hoists loop-invariant pure, non-trapping computations into dedicated loop preheaders
/// from innermost natural loops outward.
pub fn licm(func: &mut IrFunction) -> bool {
    licm_with_options(func, false, false)
}

/// Hoists loop-invariant pure computations (and, when `hoist_invariant_locals` is `true` on
/// wide-register targets, loop-invariant non-escaped scalar/ref `LoadLocal`s, #282) to loop
/// preheaders.
pub fn licm_with_config(func: &mut IrFunction, hoist_invariant_locals: bool) -> bool {
    licm_with_options(func, hoist_invariant_locals, false)
}

/// Target-cost-aware LICM (#282, #568): when `avoid_cheap_spill_hoist` is `true` (register-starved
/// 8-bit targets such as Z80), keeps leaf widening casts and branch-local immediate byte ops in
/// place rather than creating live-across-loop RAM spills.
pub fn licm_with_options(
    func: &mut IrFunction,
    hoist_invariant_locals: bool,
    avoid_cheap_spill_hoist: bool,
) -> bool {
    licm_with_costs(func, false, hoist_invariant_locals, avoid_cheap_spill_hoist)
}

pub(crate) fn licm_with_costs(
    func: &mut IrFunction,
    remat_u16_offsets: bool,
    hoist_invariant_locals: bool,
    avoid_cheap_spill_hoist: bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }

    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        // Merge back-edges sharing the same header into one natural loop body.
        let mut by_header: HashMap<BlockId, (BTreeSet<BlockId>, Vec<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header.entry(lp.header).or_default();
            entry.0.extend(&lp.body);
            entry.1.push(lp.latch);
        }
        let mut loops: Vec<(BlockId, BTreeSet<BlockId>, Vec<BlockId>)> = by_header
            .into_iter()
            .filter(|(h, _)| *h != entry_id && !processed_headers.contains(h))
            .map(|(h, (body, latches))| (h, body, latches))
            .collect();
        loops.sort_by_key(|(h, body, _)| (body.len(), *h));

        let Some((header, body, latches)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let has_outside_pred = cfg
            .reachable_preds(header)
            .into_iter()
            .any(|p| !body.contains(&p));
        if !has_outside_pred {
            continue;
        }

        let bb_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        let mut defined_in_loop: HashSet<ValueId> = HashSet::new();
        for &bb_id in &body {
            if let Some(&idx) = bb_map.get(&bb_id) {
                for inst in &func.blocks[idx].insts {
                    if let Some(d) = inst.dst() {
                        defined_in_loop.insert(d);
                    }
                }
            }
        }

        // Fixed-point invariant analysis over blocks in `body` ordered by RPO.
        let loop_rpo: Vec<BlockId> = cfg
            .rpo()
            .iter()
            .copied()
            .filter(|id| body.contains(id))
            .collect();

        let mut hoistable_local_slots: HashSet<crate::SlotId> = func
            .locals
            .iter()
            .filter(|l| {
                matches!(
                    l.ty,
                    crate::IrType::Slice { .. } | crate::IrType::ConstSlice(_)
                ) || (hoist_invariant_locals
                    && matches!(
                        l.ty,
                        crate::IrType::Int(_)
                            | crate::IrType::Bool
                            | crate::IrType::Enum { .. }
                            | crate::IrType::Fixed { .. }
                            | crate::IrType::Ref { .. }
                            | crate::IrType::VolatileRef { .. }
                            | crate::IrType::FnPtr(_)
                            | crate::IrType::Handle(_)
                    ))
            })
            .map(|l| l.id)
            .collect();
        for bb in &func.blocks {
            let in_loop = body.contains(&bb.id);
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrLocal { slot, .. } => {
                        hoistable_local_slots.remove(slot);
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        if in_loop
                            || matches!(
                                func.locals[*slot as usize].ty,
                                crate::IrType::Slice { .. } | crate::IrType::ConstSlice(_)
                            )
                        {
                            hoistable_local_slots.remove(slot);
                        }
                    }
                    _ => {}
                }
            }
        }

        let mut invariant_vals: HashSet<ValueId> = HashSet::new();
        let mut const_defs: HashMap<ValueId, (BlockId, usize)> = HashMap::new();
        let mut compute_hoist: HashSet<(BlockId, usize)> = HashSet::new();

        loop {
            let mut found_new = false;
            for &bb_id in &loop_rpo {
                let bb = &func.blocks[bb_map[&bb_id]];
                for (inst_idx, inst) in bb.insts.iter().enumerate() {
                    let Some(dst) = inst.dst() else {
                        continue;
                    };
                    if invariant_vals.contains(&dst) {
                        continue;
                    }
                    if matches!(inst, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }) {
                        invariant_vals.insert(dst);
                        const_defs.insert(dst, (bb_id, inst_idx));
                        found_new = true;
                        continue;
                    }
                    if !is_speculatively_hoistable_compute(inst)
                        && !matches!(inst, IrInst::LoadLocal { slot, .. } if hoistable_local_slots.contains(slot))
                    {
                        continue;
                    }
                    let mut all_inv = true;
                    inst.for_each_use(|u| {
                        if defined_in_loop.contains(&u) && !invariant_vals.contains(&u) {
                            all_inv = false;
                        }
                    });
                    if all_inv {
                        invariant_vals.insert(dst);
                        compute_hoist.insert((bb_id, inst_idx));
                        found_new = true;
                    }
                }
            }
            if !found_new {
                break;
            }
        }

        if compute_hoist.is_empty() {
            continue;
        }

        // #919: Avoid hoisting `FieldAddr(base, byte_offset)` when every use is a scalar
        // `LoadPtr`/`StorePtr` in the same basic block whose `byte_offset` fits direct
        // base+displacement addressing, and the `FieldAddr` is either branch-local (not
        // unconditionally executed) or part of a multi-offset cluster (>= 4) from the same base.
        // Hoisting those addresses breaks `FieldAddr + LoadPtr/StorePtr` fusion and spills
        // dozens of pointer slots into the function frame.
        {
            let mut same_bb_mem_only: HashMap<ValueId, bool> = HashMap::new();
            let mut base_hoist_counts: HashMap<ValueId, usize> = HashMap::new();
            let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
            for &(bb_id, idx) in &compute_hoist {
                if let IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } = func.blocks[bb_map[&bb_id]].insts[idx]
                    && byte_offset <= 255
                {
                    same_bb_mem_only.insert(dst, true);
                    def_bb.insert(dst, bb_id);
                    *base_hoist_counts.entry(base).or_default() += 1;
                }
            }
            if !same_bb_mem_only.is_empty() {
                for bb in &func.blocks {
                    for inst in &bb.insts {
                        match inst {
                            IrInst::LoadPtr { addr, .. } => {
                                if let Some(ok) = same_bb_mem_only.get_mut(addr)
                                    && def_bb.get(addr).copied() != Some(bb.id)
                                {
                                    *ok = false;
                                }
                            }
                            IrInst::StorePtr { addr, val, .. } => {
                                if let Some(ok) = same_bb_mem_only.get_mut(val) {
                                    *ok = false;
                                }
                                if let Some(ok) = same_bb_mem_only.get_mut(addr)
                                    && def_bb.get(addr).copied() != Some(bb.id)
                                {
                                    *ok = false;
                                }
                            }
                            _ => {
                                inst.for_each_use(|u| {
                                    if let Some(ok) = same_bb_mem_only.get_mut(&u) {
                                        *ok = false;
                                    }
                                });
                            }
                        }
                    }
                    match &bb.term {
                        Terminator::Branch { cond, .. } => {
                            if let Some(ok) = same_bb_mem_only.get_mut(cond) {
                                *ok = false;
                            }
                        }
                        Terminator::Return(Some(v)) => {
                            if let Some(ok) = same_bb_mem_only.get_mut(v) {
                                *ok = false;
                            }
                        }
                        _ => {}
                    }
                }
                let mut used_by_hoisted: HashSet<ValueId> = HashSet::new();
                for &(bb_id, idx) in &compute_hoist {
                    func.blocks[bb_map[&bb_id]].insts[idx].for_each_use(|u| {
                        used_by_hoisted.insert(u);
                    });
                }
                compute_hoist.retain(|&(bb_id, idx)| {
                    if let IrInst::FieldAddr { dst, base, .. } =
                        func.blocks[bb_map[&bb_id]].insts[idx]
                        && !used_by_hoisted.contains(&dst)
                        && same_bb_mem_only.get(&dst).copied().unwrap_or(false)
                    {
                        let branch_local = !latches.iter().all(|&l| cfg.dominates(bb_id, l));
                        let cluster = base_hoist_counts.get(&base).copied().unwrap_or(0) >= 4;
                        if branch_local || cluster {
                            return false;
                        }
                    }
                    true
                });
            }
            if compute_hoist.is_empty() {
                continue;
            }
        }

        // Prune leaf hoists on 8-bit targets (#568) and ARM (#655) whose
        // spill/reload cost exceeds in-place recomputation. Iterate to fixed point so pruning
        // a leaf Cast can also expose an underlying branch-local immediate byte op.
        if avoid_cheap_spill_hoist || remat_u16_offsets {
            let mut const_int_vals: HashSet<ValueId> = HashSet::new();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let IrInst::ConstInt { dst, .. } = inst {
                        const_int_vals.insert(*dst);
                    }
                }
            }
            loop {
                let mut used_by_hoisted: HashSet<ValueId> = HashSet::new();
                for &(bb_id, idx) in &compute_hoist {
                    func.blocks[bb_map[&bb_id]].insts[idx].for_each_use(|u| {
                        used_by_hoisted.insert(u);
                    });
                }
                let before = compute_hoist.len();
                compute_hoist.retain(|&(bb_id, idx)| {
                    let inst = &func.blocks[bb_map[&bb_id]].insts[idx];
                    if let Some(dst) = inst.dst()
                        && !used_by_hoisted.contains(&dst)
                    {
                        let branch_local = !latches.iter().all(|&l| cfg.dominates(bb_id, l));
                        if remat_u16_offsets
                            && branch_local
                            && let IrInst::BinOp {
                                op: IrBinOp::Add | IrBinOp::Sub,
                                mode: ArithMode::Wrapping,
                                ty: IrType::Int(IntType::U16),
                                rhs,
                                ..
                            } = inst
                            && const_int_vals.contains(rhs)
                        {
                            return false;
                        }
                        if avoid_cheap_spill_hoist
                            && is_cheap_z80_spill_op(
                                inst,
                                branch_local,
                                func.is_hot,
                                &const_int_vals,
                            )
                        {
                            return false;
                        }
                    }
                    true
                });
                if compute_hoist.len() == before {
                    break;
                }
            }
            if compute_hoist.is_empty() {
                continue;
            }
        }

        // Only hoist loop-defined constants that are actually required by hoisted computations.
        let mut to_hoist: HashSet<(BlockId, usize)> = compute_hoist.clone();
        let mut worklist: Vec<(BlockId, usize)> = compute_hoist.into_iter().collect();
        while let Some((bb_id, idx)) = worklist.pop() {
            let inst = &func.blocks[bb_map[&bb_id]].insts[idx];
            inst.for_each_use(|u| {
                if let Some(&loc) = const_defs.get(&u)
                    && to_hoist.insert(loc)
                {
                    worklist.push(loc);
                }
            });
        }

        let Some(pre_id) = ensure_loop_preheader(func, &cfg, header, &body) else {
            continue;
        };

        // Recompute bb_map since ensure_loop_preheader may have pushed a new preheader block.
        let bb_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        let mut hoisted_insts = Vec::with_capacity(to_hoist.len());
        for &bb_id in &loop_rpo {
            let bb = &mut func.blocks[bb_map[&bb_id]];
            let mut new_insts = Vec::with_capacity(bb.insts.len());
            for (idx, inst) in bb.insts.drain(..).enumerate() {
                if to_hoist.contains(&(bb_id, idx)) {
                    hoisted_insts.push(inst);
                } else {
                    new_insts.push(inst);
                }
            }
            bb.insts = new_insts;
        }

        let pre_idx = bb_map[&pre_id];
        func.blocks[pre_idx].insts.extend(hoisted_insts);
        any_changed = true;
    }

    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;
    use crate::{IntType, IrProgram, IrType, LocalSlot};

    fn verify_prog(func: IrFunction) -> IrProgram {
        IrProgram {
            functions: vec![func],
            ..Default::default()
        }
    }

    fn base_fn(blocks: Vec<BasicBlock>, next_val: u32) -> IrFunction {
        IrFunction {
            id: 0,
            name: "test".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "a".into(),
                    ty: IrType::Int(IntType::U8),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "b".into(),
                    ty: IrType::Int(IntType::U8),
                    mutable: false,
                },
            ],
            ret_ty: IrType::Int(IntType::U8),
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
            loop_bounds: std::collections::HashMap::new(),
            blocks,
            next_val,
        }
    }

    #[test]
    fn licm_hoists_invariant_arith_and_field_addr_to_preheader() {
        let u8t = IrType::Int(IntType::U8);
        // bb0: a = LoadLocal(0), b = LoadLocal(1), cond = ConstBool(true), addr0 = AddrLocal(0) -> Goto(bb1)
        // bb1 (header): Phi(iv), Branch(cond, bb2, bb3)
        // bb2 (latch): inv1 = a +% b; fa = FieldAddr(addr0, 4); StorePtr(fa, inv1); Goto(bb1)
        // bb3: Return(iv)
        let func = base_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstBool { dst: 2, val: true },
                        IrInst::AddrLocal { dst: 3, slot: 0 },
                        IrInst::ConstInt {
                            dst: 4,
                            ty: u8t.clone(),
                            val: 0,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::Phi {
                        dst: 5,
                        ty: u8t.clone(),
                        incoming: vec![(0, 4), (2, 7)],
                    }],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::FieldAddr {
                            dst: 7,
                            base: 3,
                            byte_offset: 4,
                        },
                        IrInst::StorePtr {
                            addr: 7,
                            val: 6,
                            ty: u8t,
                            volatile: false,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(5)),
                },
            ],
            8,
        );

        let mut prog = verify_prog(func);
        assert!(licm(&mut prog.functions[0]));
        verify_program(&prog).expect("LICM output must verify");

        // inv1 (dst 6) and fa (dst 7) must have been hoisted into bb0; only StorePtr remains in bb2.
        assert_eq!(prog.functions[0].blocks[2].insts.len(), 1);
        assert!(matches!(
            prog.functions[0].blocks[2].insts[0],
            IrInst::StorePtr { .. }
        ));
        assert!(prog.functions[0].blocks[0].insts.len() == 7);
    }

    #[test]
    fn licm_creates_preheader_when_multiple_outside_entries() {
        let u8t = IrType::Int(IntType::U8);
        // bb0 -> Branch(c, bb1, bb2)
        // bb1 -> x = 10 -> Goto(bb3)
        // bb2 -> x = 20 -> Goto(bb3)
        // bb3 (header): p = Phi((bb1, 10), (bb2, 20), (bb4, p)); Branch(c, bb4, bb5)
        // bb4 (latch): inv = a +% b; Goto(bb3)
        // bb5: Return(p)
        let func = base_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstBool { dst: 2, val: true },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 10,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 20,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::Phi {
                        dst: 5,
                        ty: u8t.clone(),
                        incoming: vec![(1, 3), (2, 4), (4, 5)],
                    }],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 4,
                        else_bb: 5,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t,
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![],
                    term: Terminator::Return(Some(5)),
                },
            ],
            7,
        );

        let mut prog = verify_prog(func);
        let orig_blocks = prog.functions[0].blocks.len();
        assert!(licm(&mut prog.functions[0]));
        verify_program(&prog).expect("LICM with created preheader must verify");
        assert_eq!(prog.functions[0].blocks.len(), orig_blocks + 1);
        assert!(prog.functions[0].blocks[4].insts.is_empty());
    }

    #[test]
    fn licm_does_not_hoist_trapping_or_memory_loads() {
        let u8t = IrType::Int(IntType::U8);
        // bb0 -> bb1 -> bb2 (Div, Checked Add, LoadLocal) -> bb1 | bb3
        let func = base_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstBool { dst: 2, val: true },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Div,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Add,
                            mode: ArithMode::Checked,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 0,
                            ty: u8t,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(0)),
                },
            ],
            6,
        );

        let mut prog = verify_prog(func);
        assert!(!licm(&mut prog.functions[0]));
        verify_program(&prog).expect("non-hoistable loop must verify");
        assert_eq!(prog.functions[0].blocks[2].insts.len(), 3);
    }

    #[test]
    fn issue568_avoids_hoisting_widening_cast_and_branch_local_u8_imm_on_z80() {
        let u8t = IrType::Int(IntType::U8);
        let i16t = IrType::Int(IntType::I16);
        // bb0: px = LoadLocal(0), cond_loop = ConstBool(true), cond_arm = ConstBool(true), c55 = 55
        // bb1 (header): Branch(cond_loop, bb2, bb5)
        // bb2 (uncond body): Branch(cond_arm, bb3, bb4)
        // bb3 (branch-local arm): sub = px -% 55; wide = Cast(px -> i16); Goto(bb4)
        // bb4 (latch): Goto(bb1)
        // bb5: Return(px)
        let func = base_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstBool { dst: 1, val: true },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 55,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 1,
                        then_bb: 2,
                        else_bb: 5,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 1,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 2,
                            site_id: 0,
                        },
                        IrInst::Cast {
                            dst: 4,
                            val: 0,
                            from_ty: u8t,
                            to_ty: i16t,
                        },
                    ],
                    term: Terminator::Goto(4),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![],
                    term: Terminator::Return(Some(0)),
                },
            ],
            5,
        );

        // Wide target (`avoid_cheap_spill_hoist = false`) hoists both.
        let mut wide = verify_prog(func.clone());
        assert!(licm_with_options(&mut wide.functions[0], false, false));
        assert!(wide.functions[0].blocks[3].insts.is_empty());

        // Z80 (`avoid_cheap_spill_hoist = true`) keeps both in bb3 to avoid spills.
        let mut z80 = verify_prog(func);
        assert!(!licm_with_options(&mut z80.functions[0], false, true));
        verify_program(&z80).expect("Z80 LICM output must verify");
        assert_eq!(z80.functions[0].blocks[3].insts.len(), 2);
    }

    #[test]
    fn keep_conditional_halfword_offsets_in_the_loop() {
        let ty = IrType::Int(IntType::U16);
        let mut f = base_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: ty.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            val: 6,
                            ty: ty.clone(),
                        },
                        IrInst::ConstBool { dst: 2, val: true },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: ty.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Goto(1),
                },
            ],
            4,
        );
        f.locals[0].ty = ty;
        assert!(!licm_with_costs(&mut f, true, true, false));
        assert_eq!(f.blocks[2].insts.len(), 1);
        assert!(licm_with_config(&mut f, true));
        assert!(f.blocks[2].insts.is_empty());
    }
}
