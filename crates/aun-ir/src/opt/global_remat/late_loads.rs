//! Loads of globals that wait until the calls in front of their only use have returned.
//!
//! `total += step()` reads `total` before the call, so its value must survive the call in a saved
//! register or on the stack. When the callee does not write `total`, reading it afterwards gives
//! the same value and costs nothing extra.

use super::mod_ref::{GlobalEffects, WriteQuery, scalar_type_size};
use crate::{IrFunction, IrInst, IrType, ValueId};
use std::collections::{HashMap, HashSet};

fn is_call(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::Call { .. } | IrInst::ExternCall { .. } | IrInst::StateDispatch { .. }
    )
}

/// Whether memory may look different on the other side of `inst` without a write.
fn pins_loads(inst: &IrInst) -> bool {
    matches!(
        inst,
        IrInst::BankEnter { .. }
            | IrInst::BankExit { .. }
            | IrInst::CriticalEnter
            | IrInst::CriticalExit
    )
}

/// Moves each such load below the last call before its use in the same block.
pub(super) fn load_after_calls(func: &mut IrFunction, effects: &GlobalEffects) -> bool {
    if !func.blocks.iter().flat_map(|bb| &bb.insts).any(is_call) {
        return false;
    }
    let mut uses: HashMap<ValueId, u32> = HashMap::new();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut ptr_global_off: HashMap<ValueId, (u32, Option<u16>)> = HashMap::new();
    let mut local_ptr: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        bb.term.for_each_use(|v| *uses.entry(v).or_default() += 1);
        for inst in &bb.insts {
            inst.for_each_use(|v| *uses.entry(v).or_default() += 1);
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrLocal { dst, .. } => {
                    local_ptr.insert(*dst);
                }
                IrInst::AddrGlobal { dst, global } => {
                    ptr_global_off.insert(*dst, (*global, Some(0)));
                }
                IrInst::FieldAddr { dst, base, .. } | IrInst::IndexAddr { dst, base, .. } => {
                    let step = match inst {
                        IrInst::FieldAddr { byte_offset, .. } => Some(*byte_offset),
                        IrInst::IndexAddr {
                            index, elem_size, ..
                        } => const_ints
                            .get(index)
                            .and_then(|k| u16::try_from(k * i64::from(*elem_size)).ok()),
                        _ => None,
                    };
                    if let Some(&(g, off)) = ptr_global_off.get(base) {
                        let off = off.zip(step).and_then(|(o, s)| o.checked_add(s));
                        ptr_global_off.insert(*dst, (g, off));
                    } else if local_ptr.contains(base) {
                        local_ptr.insert(*dst);
                    }
                }
                _ => {}
            }
        }
    }
    let writes = WriteQuery {
        effects,
        ptr_global_off: &ptr_global_off,
        local_ptr: &local_ptr,
        fn_has_ptr_param: func.locals.iter().take(func.param_count).any(|l| {
            matches!(
                l.ty,
                IrType::Ref { .. } | IrType::VolatileRef { .. } | IrType::Slice { .. }
            )
        }),
    };
    let mut changed = false;
    for bb in &mut func.blocks {
        if !bb.insts.iter().any(is_call) {
            continue;
        }
        let mut only_use: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            inst.for_each_use(|v| {
                only_use.insert(v, ii);
            });
        }
        // For every instruction, the loads that go right behind it.
        let mut behind: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut moved = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter().enumerate() {
            let IrInst::LoadPtr {
                dst,
                addr,
                ty,
                volatile: false,
            } = inst
            else {
                continue;
            };
            let Some(&(g, Some(off))) = ptr_global_off.get(addr) else {
                continue;
            };
            if !ty.is_scalar()
                || uses.get(dst) != Some(&1)
                || effects
                    .global_is_volatile
                    .get(g as usize)
                    .copied()
                    .unwrap_or(true)
            {
                continue;
            }
            let Some(&use_at) = only_use.get(dst) else {
                continue;
            };
            let size = scalar_type_size(ty, effects.ptr_sz);
            let between = ii + 1..use_at;
            let Some(call) = between.clone().rev().find(|&k| is_call(&bb.insts[k])) else {
                continue;
            };
            if size > 0
                && !bb.insts[ii + 1..=call]
                    .iter()
                    .any(|i| pins_loads(i) || writes.may_write(i, g, off, size))
            {
                behind.entry(call).or_default().push(ii);
                moved[ii] = true;
            }
        }
        if behind.is_empty() {
            continue;
        }
        changed = true;
        let old = std::mem::take(&mut bb.insts);
        let mut slots: Vec<Option<IrInst>> = old.into_iter().map(Some).collect();
        for k in 0..slots.len() {
            if moved[k] {
                continue;
            }
            bb.insts.extend(slots[k].take());
            for &load in behind.get(&k).into_iter().flatten() {
                bb.insts.extend(slots[load].take());
            }
        }
    }
    changed
}
