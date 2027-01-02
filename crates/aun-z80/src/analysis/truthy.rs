//! `bool` values and slots that are only tested for zero or non-zero.

use super::*;

/// Returns whether `inst` uses `v` exclusively in truthy-only contexts (`== 0`/`!= 0`, stores
/// into `valid_slots`, or arguments at interprocedurally proven `truthy_only_params` positions).
fn is_truthy_inst_use(
    inst: &IrInst,
    v: ValueId,
    valid_slots: &std::collections::HashSet<SlotId>,
    zero_vals: &std::collections::HashSet<ValueId>,
    truthy_only_params: &std::collections::HashSet<(u32, usize)>,
) -> bool {
    match inst {
        IrInst::StoreLocal { slot, val, .. } if *val == v => valid_slots.contains(slot),
        IrInst::BinOp {
            op: IrBinOp::Eq | IrBinOp::Ne,
            lhs,
            rhs,
            ..
        } => (*lhs == v && zero_vals.contains(rhs)) || (*rhs == v && zero_vals.contains(lhs)),
        IrInst::Call { func, args, .. } => args
            .iter()
            .enumerate()
            .all(|(ai, &a)| a != v || truthy_only_params.contains(&(*func, ai))),
        _ => false,
    }
}

fn is_truthy_term_use(term: &Terminator, v: ValueId) -> bool {
    matches!(term, Terminator::Branch { cond, .. } if *cond == v)
}

/// Computes the maximal subset of `initial_slots` in `func` whose loaded values are only ever
/// consumed in truthy-only contexts (under the current `truthy_only_params` set) (#572, #969).
pub(crate) fn shrink_truthy_only_slots(
    func: &IrFunction,
    initial_slots: std::collections::HashSet<SlotId>,
    truthy_only_params: &std::collections::HashSet<(u32, usize)>,
) -> std::collections::HashSet<SlotId> {
    use std::collections::{HashMap, HashSet};

    if initial_slots.is_empty() {
        return initial_slots;
    }
    let mut zero_vals: HashSet<ValueId> = HashSet::new();
    let mut slot_loads: HashMap<ValueId, SlotId> = HashMap::new();
    let mut val_inst_uses: HashMap<ValueId, Vec<(usize, usize)>> = HashMap::new();
    let mut val_term_uses: HashMap<ValueId, Vec<usize>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val: 0, .. }
                | IrInst::ConstBool {
                    dst, val: false, ..
                } => {
                    zero_vals.insert(*dst);
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    slot_loads.insert(*dst, *slot);
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                val_inst_uses.entry(v).or_default().push((bi, ii));
            });
        }
        match &bb.term {
            Terminator::Branch { cond, .. } => {
                val_term_uses.entry(*cond).or_default().push(bi);
            }
            Terminator::Return(Some(v)) => {
                val_term_uses.entry(*v).or_default().push(bi);
            }
            Terminator::Switch(sw) => {
                val_term_uses.entry(sw.discr).or_default().push(bi);
            }
            _ => {}
        }
    }

    let mut valid_slots = initial_slots;
    loop {
        let mut removed = false;
        for (&lv, &slot) in &slot_loads {
            if !valid_slots.contains(&slot) {
                continue;
            }
            let iuses = val_inst_uses.get(&lv);
            let tuses = val_term_uses.get(&lv);
            let bad = iuses.is_some_and(|list| {
                list.iter().any(|&(bi, ii)| {
                    !is_truthy_inst_use(
                        &func.blocks[bi].insts[ii],
                        lv,
                        &valid_slots,
                        &zero_vals,
                        truthy_only_params,
                    )
                })
            }) || tuses.is_some_and(|list| {
                list.iter()
                    .any(|&bi| !is_truthy_term_use(&func.blocks[bi].term, lv))
            });
            if bad {
                valid_slots.remove(&slot);
                removed = true;
            }
        }
        if !removed {
            break;
        }
    }
    valid_slots
}

/// Identifies comparison-produced `bool` SSA values whose uses only observe truthiness
/// (`0` vs non-zero: `Terminator::Branch`, `== 0`/`!= 0`, stores into non-escaping
/// local `bool` slots that are likewise truthy-only, or arguments to interprocedurally
/// proven private WPO truthy-only `bool` parameters) (#572, #969).
pub(crate) fn compute_truthy_only_bools(
    func: &IrFunction,
    truthy_only_params: &std::collections::HashSet<(u32, usize)>,
) -> std::collections::HashSet<ValueId> {
    use std::collections::{HashMap, HashSet};

    let mut addr_taken_slots: HashSet<SlotId> = HashSet::new();
    let mut zero_vals: HashSet<ValueId> = HashSet::new();
    let mut cmp_dsts: Vec<ValueId> = Vec::new();
    let mut val_inst_uses: HashMap<ValueId, Vec<(usize, usize)>> = HashMap::new();
    let mut val_term_uses: HashMap<ValueId, Vec<usize>> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    addr_taken_slots.insert(*slot);
                }
                IrInst::ConstInt { dst, val: 0, .. }
                | IrInst::ConstBool {
                    dst, val: false, ..
                } => {
                    zero_vals.insert(*dst);
                }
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
                } => {
                    cmp_dsts.push(*dst);
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                val_inst_uses.entry(v).or_default().push((bi, ii));
            });
        }
        match &bb.term {
            Terminator::Branch { cond, .. } => {
                val_term_uses.entry(*cond).or_default().push(bi);
            }
            Terminator::Return(Some(v)) => {
                val_term_uses.entry(*v).or_default().push(bi);
            }
            Terminator::Switch(sw) => {
                val_term_uses.entry(sw.discr).or_default().push(bi);
            }
            _ => {}
        }
    }

    let initial_slots: HashSet<SlotId> = func
        .locals
        .iter()
        .enumerate()
        .filter(|&(idx, l)| {
            idx >= func.param_count && l.ty == IrType::Bool && !addr_taken_slots.contains(&l.id)
        })
        .map(|(_, l)| l.id)
        .collect();
    let valid_slots = shrink_truthy_only_slots(func, initial_slots, truthy_only_params);

    let all_uses_truthy = |v: ValueId| -> bool {
        let iuses = val_inst_uses.get(&v);
        let tuses = val_term_uses.get(&v);
        let has_any = iuses.is_some_and(|u| !u.is_empty()) || tuses.is_some_and(|u| !u.is_empty());
        if !has_any {
            return false;
        }
        if let Some(list) = iuses {
            for &(bi, ii) in list {
                if !is_truthy_inst_use(
                    &func.blocks[bi].insts[ii],
                    v,
                    &valid_slots,
                    &zero_vals,
                    truthy_only_params,
                ) {
                    return false;
                }
            }
        }
        if let Some(list) = tuses {
            for &bi in list {
                if !is_truthy_term_use(&func.blocks[bi].term, v) {
                    return false;
                }
            }
        }
        true
    };

    let mut out = HashSet::new();
    for v in cmp_dsts {
        if all_uses_truthy(v) {
            out.insert(v);
        }
    }
    out
}
