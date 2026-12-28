//! Per-parameter pointer escape analysis for finite-value global proofs (#989).

use crate::*;
use std::collections::HashSet;

/// Computes per-parameter pointer escape booleans `escapes[fn_idx][param_idx]`:
/// `false` proves that any `&T`, `&mut T`, or slice pointer passed to parameter `param_idx`
/// of `ssa_fns[fn_idx]` only undergoes bounded safe field/index/load/store/mem operations
/// within its referent and never escapes into `InlineAsm`, `ExternCall`, `CallIndirect`,
/// `Cast`, raw value `StorePtr`, `Return`, volatile memory accesses, or an escaping callee
/// parameter (#989).
pub(super) fn compute_param_pointer_escapes(
    p: &IrProgram,
    ssa_fns: &[IrFunction],
) -> Vec<Vec<bool>> {
    let n_fns = p.functions.len();
    let mut escapes: Vec<Vec<bool>> = p
        .functions
        .iter()
        .map(|f| vec![false; f.param_count])
        .collect();
    let mut deps: Vec<((usize, usize), (usize, usize))> = Vec::new();

    for (fi, f) in ssa_fns.iter().enumerate() {
        if f.blocks.is_empty() || p.naked_bodies.contains_key(&f.id) {
            escapes[fi].fill(true);
            continue;
        }
        for (pi, esc_slot) in escapes[fi].iter_mut().enumerate().take(f.param_count) {
            let is_ptr_or_slice = matches!(
                f.locals.get(pi).map(|l| &l.ty),
                Some(IrType::Ref { .. } | IrType::Slice { .. } | IrType::ConstSlice(_))
            );
            if !is_ptr_or_slice {
                *esc_slot = true;
                continue;
            }
            let mut derived_slots: HashSet<u32> = HashSet::from([pi as u32]);
            let mut derived_vals: HashSet<ValueId> = HashSet::new();
            let mut addr_of_derived_slots: HashSet<ValueId> = HashSet::new();

            for _ in 0..8 {
                let mut changed = false;
                for b in &f.blocks {
                    for i in &b.insts {
                        match i {
                            IrInst::LoadLocal { dst, slot, .. } if derived_slots.contains(slot) => {
                                changed |= derived_vals.insert(*dst);
                            }
                            IrInst::AddrLocal { dst, slot } if derived_slots.contains(slot) => {
                                changed |= addr_of_derived_slots.insert(*dst);
                            }
                            IrInst::LoadPtr {
                                dst,
                                addr,
                                volatile: false,
                                ..
                            } if addr_of_derived_slots.contains(addr) => {
                                changed |= derived_vals.insert(*dst);
                            }
                            IrInst::FieldAddr { dst, base, .. }
                            | IrInst::IndexAddr { dst, base, .. }
                            | IrInst::MakeSlice { dst, ptr: base, .. }
                            | IrInst::SlicePtr {
                                dst, slice: base, ..
                            } if derived_vals.contains(base) => {
                                changed |= derived_vals.insert(*dst);
                            }
                            IrInst::Phi { dst, incoming, .. }
                                if incoming.iter().any(|(_, v)| derived_vals.contains(v)) =>
                            {
                                changed |= derived_vals.insert(*dst);
                            }
                            IrInst::Select {
                                dst,
                                true_val,
                                false_val,
                                ..
                            } if derived_vals.contains(true_val)
                                || derived_vals.contains(false_val) =>
                            {
                                changed |= derived_vals.insert(*dst);
                            }
                            IrInst::StoreLocal { slot, val, .. } if derived_vals.contains(val) => {
                                changed |= derived_slots.insert(*slot);
                            }
                            _ => {}
                        }
                    }
                }
                if !changed {
                    break;
                }
            }

            let mut escaped = false;
            'scan: for b in &f.blocks {
                for i in &b.insts {
                    i.for_each_use(|v| {
                        if escaped {
                            return;
                        }
                        if addr_of_derived_slots.contains(&v)
                            && !matches!(i, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == v)
                        {
                            escaped = true;
                            return;
                        }
                        if !derived_vals.contains(&v) {
                            return;
                        }
                        let safe = match i {
                            IrInst::LoadPtr {
                                addr,
                                volatile: false,
                                ..
                            } => *addr == v,
                            IrInst::StorePtr {
                                addr,
                                val,
                                volatile: false,
                                ..
                            } => *addr == v && *val != v,
                            IrInst::StoreLocal { val, .. } => *val == v,
                            IrInst::FieldAddr { base, .. } => *base == v,
                            IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                            IrInst::Phi { .. } => true,
                            IrInst::Select { cond, .. } => *cond != v,
                            IrInst::MakeSlice { ptr, len, .. } => *ptr == v && *len != v,
                            IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => {
                                *slice == v
                            }
                            IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
                            IrInst::MemCopy {
                                dst_addr, src_addr, ..
                            } => *dst_addr == v || *src_addr == v,
                            IrInst::MemFill { dst_addr, .. } => *dst_addr == v,
                            IrInst::Call {
                                func: cid, args, ..
                            } => {
                                let ci = *cid as usize;
                                if ci >= n_fns {
                                    false
                                } else {
                                    let mut ok = true;
                                    for (arg_idx, a) in args.iter().enumerate() {
                                        if *a != v {
                                            continue;
                                        }
                                        if arg_idx < p.functions[ci].param_count {
                                            deps.push(((fi, pi), (ci, arg_idx)));
                                        } else {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    ok
                                }
                            }
                            IrInst::StateDispatch {
                                machine_addr,
                                machine_id,
                                method,
                                args,
                                ..
                            } => {
                                if *machine_addr == v {
                                    false
                                } else if let Some(mdef) = p.machines.get(*machine_id as usize) {
                                    let mut ok = true;
                                    for st in &mdef.states {
                                        if let Some(&mid) = st.methods.get(method) {
                                            let mi = mid as usize;
                                            if mi >= n_fns {
                                                ok = false;
                                                break;
                                            }
                                            for (arg_idx, a) in args.iter().enumerate() {
                                                if *a != v {
                                                    continue;
                                                }
                                                let callee_pi = arg_idx + 1;
                                                if callee_pi < p.functions[mi].param_count {
                                                    deps.push(((fi, pi), (mi, callee_pi)));
                                                } else {
                                                    ok = false;
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    ok
                                } else {
                                    false
                                }
                            }
                            _ => false,
                        };
                        if !safe {
                            escaped = true;
                        }
                    });
                    if escaped {
                        break 'scan;
                    }
                }
                b.term.for_each_use(|v| {
                    if derived_vals.contains(&v) || addr_of_derived_slots.contains(&v) {
                        escaped = true;
                    }
                });
                if escaped {
                    break 'scan;
                }
            }
            if escaped {
                *esc_slot = true;
            }
        }
    }

    for _ in 0..n_fns.min(32) {
        let mut changed = false;
        for &((caller_fi, caller_pi), (callee_fi, callee_pi)) in &deps {
            if !escapes[caller_fi][caller_pi] && escapes[callee_fi][callee_pi] {
                escapes[caller_fi][caller_pi] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    escapes
}
