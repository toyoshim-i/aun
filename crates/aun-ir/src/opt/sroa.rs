//! Scalar Replacement of Aggregates (SROA) for small constant-indexed local arrays (#299).
//!
//! Promotes non-escaping local arrays `h: [T; N]` (where `T` is scalar and `1 <= N <= 16`)
//! whose every access is a constant-offset load/store (or whole-array `MemSet(0)`/`MemFill`)
//! into `N` independent scalar `LocalSlot`s so `mem2reg` and `forward_and_coalesce_locals`
//! keep all elements in registers with zero Uchiguri/ScratchX memory traffic.

use crate::{IrFunction, IrInst, IrType, LocalSlot, SlotId, ValueId};
use std::collections::{HashMap, HashSet};

const MAX_SROA_ARRAY_LEN: u32 = 16;

fn scalar_byte_size(ty: &IrType) -> Option<u32> {
    match ty {
        IrType::Bool => Some(1),
        IrType::Int(it) => Some(u32::from(it.byte_size())),
        IrType::Fixed { base, .. } => Some(u32::from(base.byte_size())),
        _ => None,
    }
}

/// Promotes eligible small constant-indexed scalar local arrays in `func` into per-element
/// scalar `LocalSlot`s. Returns `true` if any array was promoted.
pub(super) fn sroa_local_arrays(func: &mut IrFunction) -> bool {
    // 1. Collect integer constants for constant index resolution.
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }

    // 2. Identify candidate non-param local array slots `[T; N]` with scalar `T`, `1 <= N <= 16`.
    let mut candidates: HashMap<SlotId, (IrType, u32, u32)> = HashMap::new(); // slot -> (elem_ty, elem_sz, len)
    for (idx, loc) in func.locals.iter().enumerate() {
        if idx < func.param_count {
            continue;
        }
        if let IrType::Array { elem, len } = &loc.ty
            && *len >= 1
            && *len <= MAX_SROA_ARRAY_LEN
            && let Some(esz) = scalar_byte_size(elem)
        {
            candidates.insert(loc.id, ((**elem).clone(), esz, *len));
        }
    }
    if candidates.is_empty() {
        return false;
    }

    // 3. Map `AddrLocal(slot)` and constant-offset derived addresses (`IndexAddr`/`FieldAddr`)
    //    to `(slot, elem_idx)`. Reject a candidate if ANY derived pointer escapes or has a
    //    dynamic/unsupported use.
    let mut ptr_map: HashMap<ValueId, (SlotId, u32)> = HashMap::new();
    let mut base_ptrs: HashSet<ValueId> = HashSet::new();
    let mut rejected: HashSet<SlotId> = HashSet::new();

    // Pass 3a: find base `AddrLocal` definitions.
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { dst, slot } = inst
                && candidates.contains_key(slot)
            {
                ptr_map.insert(*dst, (*slot, 0));
                base_ptrs.insert(*dst);
            }
        }
    }

    // Pass 3b: find 1-level derived constant-offset `IndexAddr` / `FieldAddr`.
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => {
                    if let Some(&(slot, base_idx)) = ptr_map.get(base) {
                        let (_, esz, len) = candidates[&slot];
                        if *elem_size as u32 == esz
                            && let Some(&k) = const_ints.get(index)
                            && k >= 0
                            && (base_idx as i64 + k) < len as i64
                        {
                            ptr_map.insert(*dst, (slot, base_idx + k as u32));
                        } else {
                            rejected.insert(slot);
                        }
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(slot, base_idx)) = ptr_map.get(base) {
                        let (_, esz, len) = candidates[&slot];
                        if (*byte_offset as u32).is_multiple_of(esz) {
                            let k = (*byte_offset as u32) / esz;
                            if base_idx + k < len {
                                ptr_map.insert(*dst, (slot, base_idx + k));
                            } else {
                                rejected.insert(slot);
                            }
                        } else {
                            rejected.insert(slot);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    // Pass 3c: verify EVERY use of any tracked pointer is an allowed scalar/init operation.
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::IndexAddr { base, .. } | IrInst::FieldAddr { base, .. } => {
                    // Already validated in Pass 3b; also ensure index isn't a tracked ptr.
                    if let IrInst::IndexAddr { index, .. } = inst
                        && let Some(&(slot, _)) = ptr_map.get(index)
                    {
                        rejected.insert(slot);
                    }
                    let _ = base;
                }
                IrInst::LoadPtr {
                    addr, ty, volatile, ..
                } => {
                    if let Some(&(slot, _)) = ptr_map.get(addr) {
                        let (ref elem_ty, _, _) = candidates[&slot];
                        if *volatile || ty != elem_ty {
                            rejected.insert(slot);
                        }
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                    ..
                } => {
                    if let Some(&(slot, _)) = ptr_map.get(val) {
                        rejected.insert(slot);
                    }
                    if let Some(&(slot, _)) = ptr_map.get(addr) {
                        let (ref elem_ty, _, _) = candidates[&slot];
                        if *volatile || ty != elem_ty {
                            rejected.insert(slot);
                        }
                    }
                }
                IrInst::MemSet { dst_addr, val, len } => {
                    if let Some(&(slot, _)) = ptr_map.get(val) {
                        rejected.insert(slot);
                    }
                    if let Some(&(slot, _)) = ptr_map.get(dst_addr) {
                        let (_, esz, arr_len) = candidates[&slot];
                        if !base_ptrs.contains(dst_addr)
                            || *len as u32 != esz * arr_len
                            || const_ints.get(val).copied() != Some(0)
                        {
                            rejected.insert(slot);
                        }
                    }
                }
                IrInst::MemFill {
                    dst_addr,
                    elem_size,
                    count,
                } => {
                    if let Some(&(slot, _)) = ptr_map.get(dst_addr) {
                        let (_, esz, arr_len) = candidates[&slot];
                        if !base_ptrs.contains(dst_addr)
                            || *elem_size as u32 != esz
                            || *count as u32 != arr_len
                        {
                            rejected.insert(slot);
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|v| {
                        if let Some(&(slot, _)) = ptr_map.get(&v) {
                            rejected.insert(slot);
                        }
                    });
                }
            }
        }
        match bb.term {
            crate::Terminator::Return(Some(v)) | crate::Terminator::Branch { cond: v, .. } => {
                if let Some(&(slot, _)) = ptr_map.get(&v) {
                    rejected.insert(slot);
                }
            }
            _ => {}
        }
    }

    // 4. Filter to promoted slots that actually have at least one tracked pointer.
    let mut promoted_slots: HashMap<SlotId, Vec<SlotId>> = HashMap::new();
    let mut ordered_candidates: Vec<SlotId> = candidates
        .keys()
        .copied()
        .filter(|s| !rejected.contains(s) && ptr_map.values().any(|&(ps, _)| ps == *s))
        .collect();
    ordered_candidates.sort_unstable();
    if ordered_candidates.is_empty() {
        return false;
    }

    for orig_slot in ordered_candidates {
        let (elem_ty, _, arr_len) = candidates[&orig_slot].clone();
        let base_name = func.locals[orig_slot as usize].name.clone();
        let mut elem_slots = Vec::with_capacity(arr_len as usize);
        for k in 0..arr_len {
            let new_id = func.locals.len() as SlotId;
            func.locals.push(LocalSlot {
                id: new_id,
                name: format!("{base_name}__sroa_{k}"),
                ty: elem_ty.clone(),
                mutable: true,
            });
            elem_slots.push(new_id);
        }
        promoted_slots.insert(orig_slot, elem_slots);
    }

    // 5. Rewrite LoadPtr/StorePtr/MemSet/MemFill on promoted slots into LoadLocal/StoreLocal.
    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    for bb in &mut func.blocks {
        let old = std::mem::take(&mut bb.insts);
        let mut new_insts = Vec::with_capacity(old.len());
        for inst in old {
            match inst {
                IrInst::LoadPtr { dst, addr, ty, .. }
                    if ptr_map
                        .get(&addr)
                        .is_some_and(|(s, _)| promoted_slots.contains_key(s)) =>
                {
                    let (slot, idx) = ptr_map[&addr];
                    let eslot = promoted_slots[&slot][idx as usize];
                    new_insts.push(IrInst::LoadLocal {
                        dst,
                        slot: eslot,
                        ty,
                    });
                }
                IrInst::StorePtr { addr, val, ty, .. }
                    if ptr_map
                        .get(&addr)
                        .is_some_and(|(s, _)| promoted_slots.contains_key(s)) =>
                {
                    let (slot, idx) = ptr_map[&addr];
                    let eslot = promoted_slots[&slot][idx as usize];
                    new_insts.push(IrInst::StoreLocal {
                        slot: eslot,
                        val,
                        ty,
                    });
                }
                IrInst::MemSet { dst_addr, .. }
                    if ptr_map
                        .get(&dst_addr)
                        .is_some_and(|(s, _)| promoted_slots.contains_key(s)) =>
                {
                    let (slot, _) = ptr_map[&dst_addr];
                    let (ref elem_ty, _, _) = candidates[&slot];
                    let z = alloc_val();
                    if matches!(elem_ty, IrType::Bool) {
                        new_insts.push(IrInst::ConstBool { dst: z, val: false });
                    } else {
                        new_insts.push(IrInst::ConstInt {
                            dst: z,
                            ty: elem_ty.clone(),
                            val: 0,
                        });
                    }
                    for &eslot in &promoted_slots[&slot] {
                        new_insts.push(IrInst::StoreLocal {
                            slot: eslot,
                            val: z,
                            ty: elem_ty.clone(),
                        });
                    }
                }
                IrInst::MemFill { dst_addr, .. }
                    if ptr_map
                        .get(&dst_addr)
                        .is_some_and(|(s, _)| promoted_slots.contains_key(s)) =>
                {
                    let (slot, _) = ptr_map[&dst_addr];
                    let (ref elem_ty, _, _) = candidates[&slot];
                    let eslots = &promoted_slots[&slot];
                    if eslots.len() > 1 {
                        let v0 = alloc_val();
                        new_insts.push(IrInst::LoadLocal {
                            dst: v0,
                            slot: eslots[0],
                            ty: elem_ty.clone(),
                        });
                        for &eslot in &eslots[1..] {
                            new_insts.push(IrInst::StoreLocal {
                                slot: eslot,
                                val: v0,
                                ty: elem_ty.clone(),
                            });
                        }
                    }
                }
                other => new_insts.push(other),
            }
        }
        bb.insts = new_insts;
    }
    func.next_val = next_val;
    true
}
