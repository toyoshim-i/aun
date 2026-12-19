//! Two-sided 16-bit range-test fusion (#791, #796, #804).
//!
//! Fuses short-circuit conjunctions/disjunctions of two 16-bit constant comparisons on the
//! same scalar or non-volatile field load (`x >= LO && x <= HI`, `x < LO || x > HI`) —
//! both control-flow branch chains and value-producing bool `Phi` diamonds — into a single
//! unsigned range check `((x -% LO) as u16) <= (HI - LO) as u16` (or `>` for disjunctions).

use std::collections::HashMap;

use crate::{
    ArithMode, BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, SlotId,
    Terminator, ValueId,
};

use super::simplify::is_pure_inst;

#[derive(Clone, PartialEq, Eq)]
enum RangeSrc {
    Val(ValueId),
    Local(SlotId),
    Global(u32, u16),
    Field(ValueId, u16),
    LocalField(SlotId, u16),
}

fn invert_cmp(op: IrBinOp) -> Option<IrBinOp> {
    match op {
        IrBinOp::Lt => Some(IrBinOp::Ge),
        IrBinOp::Le => Some(IrBinOp::Gt),
        IrBinOp::Gt => Some(IrBinOp::Le),
        IrBinOp::Ge => Some(IrBinOp::Lt),
        _ => None,
    }
}

fn flip_cmp(op: IrBinOp) -> Option<IrBinOp> {
    match op {
        IrBinOp::Lt => Some(IrBinOp::Gt),
        IrBinOp::Le => Some(IrBinOp::Ge),
        IrBinOp::Gt => Some(IrBinOp::Lt),
        IrBinOp::Ge => Some(IrBinOp::Le),
        _ => None,
    }
}

fn cmp_to_interval(op: IrBinOp, c: i64, it: IntType) -> Option<(i64, i64)> {
    let min_v = it.min_i64();
    let max_v = it.max_i64();
    match op {
        IrBinOp::Ge => Some((c.max(min_v), max_v)),
        IrBinOp::Gt => (c < max_v).then_some(((c + 1).max(min_v), max_v)),
        IrBinOp::Le => Some((min_v, c.min(max_v))),
        IrBinOp::Lt => (c > min_v).then_some((min_v, (c - 1).min(max_v))),
        _ => None,
    }
}

struct FnRangeIndex {
    def_block: HashMap<ValueId, usize>,
    consts: HashMap<ValueId, i64>,
    bool_consts: HashMap<ValueId, bool>,
    sources: HashMap<ValueId, RangeSrc>,
}

impl FnRangeIndex {
    fn build(func: &IrFunction) -> Self {
        let mut def_block: HashMap<ValueId, usize> = HashMap::new();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut bool_consts: HashMap<ValueId, bool> = HashMap::new();
        let mut globals: HashMap<ValueId, (u32, u16)> = HashMap::new();
        let mut locals: HashMap<ValueId, SlotId> = HashMap::new();
        let mut local_fields: HashMap<ValueId, (SlotId, u16)> = HashMap::new();
        let mut fields: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        let mut loads: Vec<(ValueId, ValueId)> = Vec::new();
        let mut sources: HashMap<ValueId, RangeSrc> = HashMap::new();

        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    def_block.insert(d, bi);
                }
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        consts.insert(*dst, *val);
                    }
                    IrInst::ConstBool { dst, val } => {
                        bool_consts.insert(*dst, *val);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        globals.insert(*dst, (*global, 0));
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        locals.insert(*dst, *slot);
                        sources.insert(*dst, RangeSrc::Local(*slot));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(g, off)) = globals.get(base)
                            && let Some(sum) = off.checked_add(*byte_offset)
                        {
                            globals.insert(*dst, (g, sum));
                        } else if let Some(&slot) = locals.get(base) {
                            local_fields.insert(*dst, (slot, *byte_offset));
                        } else if let Some(&(slot, off)) = local_fields.get(base)
                            && let Some(sum) = off.checked_add(*byte_offset)
                        {
                            local_fields.insert(*dst, (slot, sum));
                        } else if let Some(&(orig, off)) = fields.get(base)
                            && let Some(sum) = off.checked_add(*byte_offset)
                        {
                            fields.insert(*dst, (orig, sum));
                        } else {
                            fields.insert(*dst, (*base, *byte_offset));
                        }
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } => {
                        loads.push((*dst, *addr));
                    }
                    _ => {}
                }
            }
        }
        // Resolve non-volatile pointer loads after all address defs are indexed (handles any
        // block order where a dominating `LoadLocal`/`FieldAddr` appears later in `func.blocks`).
        for (dst, addr) in loads {
            if let Some(&(g, off)) = globals.get(&addr) {
                sources.insert(dst, RangeSrc::Global(g, off));
            } else if let Some(&(slot, off)) = local_fields.get(&addr) {
                sources.insert(dst, RangeSrc::LocalField(slot, off));
            } else if let Some(&(base, off)) = fields.get(&addr) {
                sources.insert(dst, RangeSrc::Field(base, off));
            }
        }
        Self {
            def_block,
            consts,
            bool_consts,
            sources,
        }
    }

    fn resolve_src(&self, val: ValueId) -> RangeSrc {
        self.sources
            .get(&val)
            .cloned()
            .unwrap_or(RangeSrc::Val(val))
    }
}

fn extract_bound(
    bb: &BasicBlock,
    cond: ValueId,
    consts: &HashMap<ValueId, i64>,
) -> Option<(ValueId, IntType, IrBinOp, i64, usize)> {
    for (ii, inst) in bb.insts.iter().enumerate() {
        if let IrInst::BinOp {
            dst,
            op,
            ty:
                IrType::Int(it @ (IntType::I16 | IntType::U16))
                | IrType::Fixed {
                    base: it @ (IntType::I16 | IntType::U16),
                    ..
                },
            lhs,
            rhs,
            ..
        } = inst
            && *dst == cond
        {
            if let Some(&c) = consts.get(rhs)
                && matches!(op, IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge)
            {
                return Some((*lhs, *it, *op, c, ii));
            }
            if let Some(&c) = consts.get(lhs)
                && let Some(flipped) = flip_cmp(*op)
            {
                return Some((*rhs, *it, flipped, c, ii));
            }
        }
    }
    None
}

enum MatchKind {
    BranchChain {
        pass_id: BlockId,
        fail_id: BlockId,
    },
    BoolPhiDiamond {
        join_id: BlockId,
        else_pred_id: BlockId,
        drop_else_bi: Option<usize>,
        /// True for `||` (`((x -% lo) as u16) > width`), false for `&&` (`<= width`).
        negated: bool,
    },
}

struct TwoSidedRangeMatch {
    ai: usize,
    bi: usize,
    x_a: ValueId,
    it: IntType,
    lo: i64,
    width: u16,
    kind: MatchKind,
}

/// Fuses two-sided 16-bit constant range tests (`x >= LO && x <= HI`, `x < LO || x > HI`, etc.)
/// on the same scalar or field load into a single unsigned range check
/// `((x -% LO) as u16) <= (HI - LO) as u16` (#791, #796, #804).
pub(crate) fn fuse_two_sided_16bit_range_tests(func: &mut IrFunction) -> bool {
    if func.blocks.len() < 3 {
        return false;
    }

    let mut any_changed = false;
    loop {
        let id_to_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut pred_counts: HashMap<BlockId, usize> = HashMap::new();
        for bb in &func.blocks {
            match bb.term {
                Terminator::Goto(t) => *pred_counts.entry(t).or_default() += 1,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    *pred_counts.entry(then_bb).or_default() += 1;
                    if else_bb != then_bb {
                        *pred_counts.entry(else_bb).or_default() += 1;
                    }
                }
                _ => {}
            }
        }

        let idx = FnRangeIndex::build(func);
        // Track non-Phi external uses and Phi external uses separately so a bool-diamond `bb_b`
        // whose `cond_b` is only consumed by a `Phi` in `join_id` can still fuse (#804).
        let mut has_non_phi_ext_use = vec![false; func.blocks.len()];
        let mut has_any_ext_use = vec![false; func.blocks.len()];
        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                let is_phi = matches!(inst, IrInst::Phi { .. });
                inst.for_each_use(|v| {
                    if let Some(&db) = idx.def_block.get(&v)
                        && db != bi
                    {
                        has_any_ext_use[db] = true;
                        if !is_phi {
                            has_non_phi_ext_use[db] = true;
                        }
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && let Some(&db) = idx.def_block.get(&v)
                && db != bi
            {
                has_any_ext_use[db] = true;
                has_non_phi_ext_use[db] = true;
            }
        }

        let mut matched: Option<TwoSidedRangeMatch> = None;

        for (ai, bb_a) in func.blocks.iter().enumerate() {
            let Terminator::Branch {
                cond: cond_a,
                then_bb: then_a,
                else_bb: else_a,
            } = bb_a.term
            else {
                continue;
            };
            if then_a == else_a {
                continue;
            }
            let Some((x_a, it_a, op_a, c_a, cmp_a_idx)) = extract_bound(bb_a, cond_a, &idx.consts)
            else {
                continue;
            };
            // Ensure no memory-writing / side-effecting instruction runs after `x_a` in `bb_a`.
            let pure_from = bb_a
                .insts
                .iter()
                .position(|inst| inst.dst() == Some(x_a))
                .map_or(cmp_a_idx, |i| i.min(cmp_a_idx));
            if bb_a.insts[(pure_from + 1)..]
                .iter()
                .any(|inst| !is_pure_inst(inst))
            {
                continue;
            }
            let src_a = idx.resolve_src(x_a);

            // Try both outgoing edges of `bb_a`:
            // - `a_true_to_b = true`:  conjunction (`P1 && ...`), `bb_b = then_a`, `shared = else_a`
            // - `a_true_to_b = false`: disjunction (`P1 || ...`), `bb_b = else_a`, `shared = then_a`
            for (a_true_to_b, b_id, shared_id) in [(true, then_a, else_a), (false, else_a, then_a)]
            {
                if pred_counts.get(&b_id).copied().unwrap_or(0) != 1 || b_id == bb_a.id {
                    continue;
                }
                let Some(&bi) = id_to_idx.get(&b_id) else {
                    continue;
                };
                let bb_b = &func.blocks[bi];
                if bb_b.insts.iter().any(|inst| !is_pure_inst(inst)) {
                    continue;
                }

                // Case 1: Control-flow branch chain (`bb_b` ends in `Branch` sharing `shared_id`).
                if !has_any_ext_use[bi]
                    && let Terminator::Branch {
                        cond: cond_b,
                        then_bb: then_b,
                        else_bb: else_b,
                    } = bb_b.term
                    && then_b != else_b
                    && (then_b == shared_id || else_b == shared_id)
                    && let Some((x_b, it_b, op_b, c_b, _)) =
                        extract_bound(bb_b, cond_b, &idx.consts)
                    && it_b == it_a
                    && (x_a == x_b || src_a == idx.resolve_src(x_b))
                {
                    let (other_id, b_true_to_other) = if else_b == shared_id {
                        (then_b, true)
                    } else {
                        (else_b, false)
                    };
                    let eff_op_a = if a_true_to_b {
                        Some(op_a)
                    } else {
                        invert_cmp(op_a)
                    };
                    let eff_op_b = if b_true_to_other {
                        Some(op_b)
                    } else {
                        invert_cmp(op_b)
                    };
                    if let (Some(ea), Some(eb)) = (eff_op_a, eff_op_b)
                        && let (Some((lo1, hi1)), Some((lo2, hi2))) = (
                            cmp_to_interval(ea, c_a, it_a),
                            cmp_to_interval(eb, c_b, it_a),
                        )
                    {
                        let lo = lo1.max(lo2);
                        let hi = hi1.min(hi2);
                        let width_i64 = hi - lo;
                        let phi_ok = id_to_idx.get(&shared_id).is_none_or(|&si| {
                            func.blocks[si].insts.iter().all(|inst| {
                                let IrInst::Phi { incoming, .. } = inst else {
                                    return true;
                                };
                                let va = incoming
                                    .iter()
                                    .find(|&&(p, _)| p == bb_a.id)
                                    .map(|&(_, v)| v);
                                let vb =
                                    incoming.iter().find(|&&(p, _)| p == b_id).map(|&(_, v)| v);
                                match (va, vb) {
                                    (Some(a), Some(b)) => a == b,
                                    _ => true,
                                }
                            })
                        });
                        if lo > it_a.min_i64()
                            && hi < it_a.max_i64()
                            && lo <= hi
                            && (0..65535).contains(&width_i64)
                            && phi_ok
                        {
                            matched = Some(TwoSidedRangeMatch {
                                ai,
                                bi,
                                x_a,
                                it: it_a,
                                lo,
                                width: width_i64 as u16,
                                kind: MatchKind::BranchChain {
                                    pass_id: other_id,
                                    fail_id: shared_id,
                                },
                            });
                            break;
                        }
                    }
                }

                // Case 2: Value-producing bool diamond (`bb_b` ends in `Goto(join_id)` feeding a
                // `Phi` in `join_id` alongside `ConstBool(false)` for `&&` or `true` for `||`, #804).
                if !has_non_phi_ext_use[bi]
                    && let Terminator::Goto(join_id) = bb_b.term
                    && join_id != bb_a.id
                    && join_id != b_id
                    && let Some(&ji) = id_to_idx.get(&join_id)
                {
                    // `shared_id` is either `join_id` directly, or a single-pred pure trampoline
                    // block (e.g. from critical-edge splitting) that `Goto(join_id)`.
                    let (else_pred_id, drop_else_bi) = if shared_id == join_id {
                        (bb_a.id, None)
                    } else if pred_counts.get(&shared_id).copied().unwrap_or(0) == 1
                        && let Some(&ei) = id_to_idx.get(&shared_id)
                        && !has_non_phi_ext_use[ei]
                        && matches!(func.blocks[ei].term, Terminator::Goto(t) if t == join_id)
                        && func.blocks[ei].insts.iter().all(is_pure_inst)
                    {
                        (shared_id, Some(ei))
                    } else {
                        continue;
                    };

                    // Every `Phi` in `join_id` must either have identical incoming values from
                    // `else_pred_id` and `b_id`, or be the bool range `Phi` `(short_circuit, cond_b)`.
                    let short_val = !a_true_to_b;
                    let mut cond_b_val: Option<ValueId> = None;
                    let mut phis_ok = true;
                    for inst in &func.blocks[ji].insts {
                        let IrInst::Phi { incoming, .. } = inst else {
                            break;
                        };
                        let ve = incoming
                            .iter()
                            .find(|&&(p, _)| p == else_pred_id)
                            .map(|&(_, v)| v);
                        let vb = incoming.iter().find(|&&(p, _)| p == b_id).map(|&(_, v)| v);
                        match (ve, vb) {
                            (Some(a), Some(b)) if a == b => {}
                            (Some(a), Some(b))
                                if idx.bool_consts.get(&a) == Some(&short_val)
                                    && idx.def_block.get(&b) == Some(&bi) =>
                            {
                                if cond_b_val.is_some_and(|prev| prev != b) {
                                    phis_ok = false;
                                    break;
                                }
                                cond_b_val = Some(b);
                            }
                            _ => {
                                phis_ok = false;
                                break;
                            }
                        }
                    }
                    // Also ensure no other value defined in `bb_b` (or dropped `else`) is used by
                    // any `Phi` in any other block.
                    if !phis_ok {
                        continue;
                    }
                    let Some(cond_b) = cond_b_val else {
                        continue;
                    };
                    let other_phi_uses = func.blocks.iter().enumerate().any(|(oi, ob)| {
                        oi != ji
                            && ob.insts.iter().any(|inst| {
                                let mut used = false;
                                inst.for_each_use(|v| {
                                    if idx.def_block.get(&v) == Some(&bi)
                                        || drop_else_bi
                                            .is_some_and(|ei| idx.def_block.get(&v) == Some(&ei))
                                    {
                                        used = true;
                                    }
                                });
                                used
                            })
                    });
                    if other_phi_uses {
                        continue;
                    }
                    let Some((x_b, it_b, op_b, c_b, _)) = extract_bound(bb_b, cond_b, &idx.consts)
                    else {
                        continue;
                    };
                    if it_b != it_a || (x_a != x_b && src_a != idx.resolve_src(x_b)) {
                        continue;
                    }
                    let (eff_op_a, eff_op_b, negated) = if a_true_to_b {
                        (Some(op_a), Some(op_b), false)
                    } else {
                        (invert_cmp(op_a), invert_cmp(op_b), true)
                    };
                    if let (Some(ea), Some(eb)) = (eff_op_a, eff_op_b)
                        && let (Some((lo1, hi1)), Some((lo2, hi2))) = (
                            cmp_to_interval(ea, c_a, it_a),
                            cmp_to_interval(eb, c_b, it_a),
                        )
                    {
                        let lo = lo1.max(lo2);
                        let hi = hi1.min(hi2);
                        let width_i64 = hi - lo;
                        if lo > it_a.min_i64()
                            && hi < it_a.max_i64()
                            && lo <= hi
                            && (0..65535).contains(&width_i64)
                        {
                            matched = Some(TwoSidedRangeMatch {
                                ai,
                                bi,
                                x_a,
                                it: it_a,
                                lo,
                                width: width_i64 as u16,
                                kind: MatchKind::BoolPhiDiamond {
                                    join_id,
                                    else_pred_id,
                                    drop_else_bi,
                                    negated,
                                },
                            });
                            break;
                        }
                    }
                }
            }
            if matched.is_some() {
                break;
            }
        }

        let Some(TwoSidedRangeMatch {
            ai,
            bi,
            x_a,
            it,
            lo,
            width,
            kind,
        }) = matched
        else {
            break;
        };
        let a_id = func.blocks[ai].id;
        let b_id = func.blocks[bi].id;

        // Emit `((x_a -% lo) as u16) <= width` (or `> width` for negated bool diamond) in `bb_a`.
        let cmp_op = match kind {
            MatchKind::BoolPhiDiamond { negated: true, .. } => IrBinOp::Gt,
            _ => IrBinOp::Le,
        };
        let u16_ty = IrType::Int(IntType::U16);
        let mut alloc = || {
            let v = func.next_val;
            func.next_val += 1;
            v
        };
        let x_u16 = if it == IntType::I16 {
            let cv = alloc();
            func.blocks[ai].insts.push(IrInst::Cast {
                dst: cv,
                val: x_a,
                from_ty: IrType::Int(IntType::I16),
                to_ty: u16_ty.clone(),
            });
            cv
        } else {
            x_a
        };
        let diff_v = if lo == 0 {
            x_u16
        } else {
            let lo_v = alloc();
            let sub_v = alloc();
            func.blocks[ai].insts.push(IrInst::ConstInt {
                dst: lo_v,
                ty: u16_ty.clone(),
                val: i64::from(lo as u16),
            });
            func.blocks[ai].insts.push(IrInst::BinOp {
                dst: sub_v,
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: u16_ty.clone(),
                lhs: x_u16,
                rhs: lo_v,
                site_id: 0,
            });
            sub_v
        };
        let w_v = alloc();
        let cmp_v = alloc();
        func.blocks[ai].insts.push(IrInst::ConstInt {
            dst: w_v,
            ty: u16_ty.clone(),
            val: i64::from(width),
        });
        func.blocks[ai].insts.push(IrInst::BinOp {
            dst: cmp_v,
            op: cmp_op,
            mode: ArithMode::Wrapping,
            ty: u16_ty,
            lhs: diff_v,
            rhs: w_v,
            site_id: 0,
        });

        match kind {
            MatchKind::BranchChain { pass_id, fail_id } => {
                if let Some(&pi) = id_to_idx.get(&pass_id) {
                    for inst in &mut func.blocks[pi].insts {
                        if let IrInst::Phi { incoming, .. } = inst {
                            for (pred, _) in incoming.iter_mut() {
                                if *pred == b_id {
                                    *pred = a_id;
                                }
                            }
                        }
                    }
                }
                if let Some(&fi) = id_to_idx.get(&fail_id) {
                    for inst in &mut func.blocks[fi].insts {
                        if let IrInst::Phi { incoming, .. } = inst {
                            incoming.retain(|&(pred, _)| pred != b_id);
                        }
                    }
                }
                func.blocks[ai].term = Terminator::Branch {
                    cond: cmp_v,
                    then_bb: pass_id,
                    else_bb: fail_id,
                };
                func.blocks.remove(bi);
            }
            MatchKind::BoolPhiDiamond {
                join_id,
                else_pred_id,
                drop_else_bi,
                ..
            } => {
                if let Some(&ji) = id_to_idx.get(&join_id) {
                    for inst in &mut func.blocks[ji].insts {
                        let IrInst::Phi { incoming, .. } = inst else {
                            break;
                        };
                        let ve = incoming
                            .iter()
                            .find(|&&(p, _)| p == else_pred_id)
                            .map(|&(_, v)| v);
                        let vb = incoming.iter().find(|&&(p, _)| p == b_id).map(|&(_, v)| v);
                        let merged_val = match (ve, vb) {
                            (Some(a), Some(b)) if a == b => a,
                            _ => cmp_v,
                        };
                        incoming.retain(|&(p, _)| p != else_pred_id && p != b_id);
                        incoming.push((a_id, merged_val));
                    }
                }
                func.blocks[ai].term = Terminator::Goto(join_id);
                // Remove dead `bb_b` (and optional `else` trampoline) in descending index order.
                let mut to_remove = vec![bi];
                if let Some(ei) = drop_else_bi {
                    to_remove.push(ei);
                }
                to_remove.sort_unstable_by(|a, b| b.cmp(a));
                for ri in to_remove {
                    func.blocks.remove(ri);
                }
            }
        }
        any_changed = true;
    }

    any_changed
}
