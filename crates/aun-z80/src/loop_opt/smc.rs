use aun_ir::*;
use std::collections::{HashMap, HashSet};

pub(super) fn type_contains_machine_instance(
    ty: &IrType,
    mid: u32,
    structs: &[aun_ir::StructDef],
    _machines: &[aun_ir::MachineDef],
) -> bool {
    match ty {
        IrType::Machine(m) => *m == mid,
        IrType::Array { elem, .. } | IrType::Pool { elem, .. } | IrType::Queue { elem, .. } => {
            type_contains_machine_instance(elem, mid, structs, _machines)
        }
        IrType::Struct(sid) => structs.get(*sid as usize).is_some_and(|sd| {
            sd.fields
                .iter()
                .any(|(_, fty, _)| type_contains_machine_instance(fty, mid, structs, _machines))
        }),
        IrType::Ref { .. } | IrType::Slice { .. } => false,
        _ => false,
    }
}

pub(super) fn collect_direct_or_addr_taken_fns(program: &IrProgram) -> HashSet<u32> {
    let mut out = HashSet::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        out.insert(*func);
                    }
                    IrInst::AddrFn {
                        target: aun_ir::IrFnTarget::Fn(func),
                        ..
                    } => {
                        out.insert(*func);
                    }
                    _ => {}
                }
            }
        }
    }
    out
}

/// For `#[dispatch(patchable)]` singleton machines backed by a single static global `G_M`, replace reads of
/// `self` (slot 0) inside state methods (`st.methods`) with `AddrGlobal(G_M)` so `self`
/// accesses become direct static addresses and slot 0 becomes dead (#183).
pub(super) fn specialize_smc_singleton_methods(program: &mut IrProgram) {
    let direct_fns = collect_direct_or_addr_taken_fns(program);
    let mut hook_fns: HashSet<u32> = HashSet::new();
    for mdef in &program.machines {
        for st in &mdef.states {
            if let Some(fid) = st.on_enter {
                hook_fns.insert(fid);
            }
            if let Some(fid) = st.on_exit {
                hook_fns.insert(fid);
            }
        }
    }

    let mut work: Vec<(u32, u32)> = Vec::new(); // (fid, singleton_gid)
    for mdef in &program.machines {
        if !mdef.smc {
            continue;
        }
        let mid = mdef.id;
        let mut direct_globals: Vec<u32> = Vec::new();
        let mut extra_instance = false;
        for (gid, g) in program.globals.iter().enumerate() {
            if g.ty == IrType::Machine(mid) {
                direct_globals.push(gid as u32);
            } else if type_contains_machine_instance(
                &g.ty,
                mid,
                &program.structs,
                &program.machines,
            ) {
                extra_instance = true;
            }
        }
        if direct_globals.len() != 1 || extra_instance {
            continue;
        }
        let singleton_gid = direct_globals[0];
        let local_instance = program.functions.iter().any(|f| {
            f.locals.iter().any(|l| {
                type_contains_machine_instance(&l.ty, mid, &program.structs, &program.machines)
            })
        });
        if local_instance {
            continue;
        }
        let mut seen_fids: HashSet<u32> = HashSet::new();
        for st in &mdef.states {
            for &fid in st.methods.values() {
                if seen_fids.insert(fid) && !direct_fns.contains(&fid) && !hook_fns.contains(&fid) {
                    work.push((fid, singleton_gid));
                }
            }
        }
    }

    for (fid, singleton_gid) in work {
        let Some(func) = program.functions.get_mut(fid as usize) else {
            continue;
        };
        if func.blocks.is_empty()
            || func.is_pub
            || func.interrupt_source.is_some()
            || func.param_count == 0
            || func.locals.is_empty()
        {
            continue;
        }
        if !matches!(func.locals[0].ty, IrType::Ref { .. }) {
            continue;
        }
        // Check slot 0 is never stored and any AddrLocal(0) is only consumed by non-volatile LoadPtr.
        let mut addr0_vals: HashSet<ValueId> = HashSet::new();
        let mut unsafe_slot0 = false;
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::StoreLocal { slot: 0, .. } => unsafe_slot0 = true,
                    IrInst::AddrLocal { dst, slot: 0 } => {
                        addr0_vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !unsafe_slot0 && !addr0_vals.is_empty() {
            for bb in &func.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::LoadPtr {
                            addr,
                            volatile: false,
                            ..
                        } if addr0_vals.contains(addr) => {}
                        _ => {
                            inst.for_each_use(|v| {
                                if addr0_vals.contains(&v) {
                                    unsafe_slot0 = true;
                                }
                            });
                        }
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if addr0_vals.contains(&v) =>
                    {
                        unsafe_slot0 = true;
                    }
                    _ => {}
                }
            }
        }
        if unsafe_slot0 {
            continue;
        }
        let mut changed = false;
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot: 0, .. } => {
                        let d = *dst;
                        *inst = IrInst::AddrGlobal {
                            dst: d,
                            global: singleton_gid,
                        };
                        changed = true;
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } if addr0_vals.contains(addr) => {
                        let d = *dst;
                        *inst = IrInst::AddrGlobal {
                            dst: d,
                            global: singleton_gid,
                        };
                        changed = true;
                    }
                    _ => {}
                }
            }
        }
        if changed {
            aun_ir::opt::dce(func);
        }
    }
}

/// Drops unused `self` (slot 0) from `#[dispatch(patchable)]` state methods whose implementations never
/// reference slot 0, shifting remaining parameters down by 1 so `StateDispatch` passes
/// them in Z80 registers (`A`/`HL`, `E`/`DE`) without loading `self` (#183).
pub(super) fn drop_unused_smc_self(program: &mut IrProgram) {
    let direct_fns = collect_direct_or_addr_taken_fns(program);
    let mut hook_fns: HashSet<u32> = HashSet::new();
    let mut fid_machine_count: HashMap<u32, usize> = HashMap::new();
    for mdef in &program.machines {
        let mut seen_in_m: HashSet<u32> = HashSet::new();
        for st in &mdef.states {
            if let Some(fid) = st.on_enter {
                hook_fns.insert(fid);
            }
            if let Some(fid) = st.on_exit {
                hook_fns.insert(fid);
            }
            for &fid in st.methods.values() {
                if seen_in_m.insert(fid) {
                    *fid_machine_count.entry(fid).or_insert(0) += 1;
                }
            }
        }
    }

    let mut fids_to_drop: Vec<u32> = Vec::new();
    for mdef in &program.machines {
        if !mdef.smc {
            continue;
        }
        let mid = mdef.id;
        let mut by_method: std::collections::BTreeMap<String, Vec<u32>> =
            std::collections::BTreeMap::new();
        for st in &mdef.states {
            for (mname, &fid) in &st.methods {
                let list = by_method.entry(mname.clone()).or_default();
                if !list.contains(&fid) {
                    list.push(fid);
                }
            }
        }
        for fids in by_method.values() {
            if fids.is_empty() {
                continue;
            }
            let all_ok = fids.iter().all(|&fid| {
                if direct_fns.contains(&fid)
                    || hook_fns.contains(&fid)
                    || fid_machine_count.get(&fid).copied().unwrap_or(0) != 1
                {
                    return false;
                }
                let Some(f) = program.functions.get(fid as usize) else {
                    return false;
                };
                if f.blocks.is_empty()
                    || f.is_pub
                    || f.interrupt_source.is_some()
                    || f.param_count == 0
                    || f.locals.is_empty()
                {
                    return false;
                }
                if !matches!(
                    &f.locals[0].ty,
                    IrType::Ref { inner, .. } if **inner == IrType::Machine(mid)
                ) {
                    return false;
                }
                // Slot 0 must have zero references anywhere in the function.
                !f.blocks.iter().any(|bb| {
                    bb.insts.iter().any(|inst| {
                        matches!(
                            inst,
                            IrInst::LoadLocal { slot: 0, .. }
                                | IrInst::StoreLocal { slot: 0, .. }
                                | IrInst::AddrLocal { slot: 0, .. }
                        )
                    })
                })
            });
            if all_ok {
                fids_to_drop.extend(fids.iter().copied());
            }
        }
    }

    fids_to_drop.sort_unstable();
    fids_to_drop.dedup();
    for fid in fids_to_drop {
        let func = &mut program.functions[fid as usize];
        func.locals.remove(0);
        func.param_count -= 1;
        for l in &mut func.locals {
            l.id -= 1;
        }
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. }
                    | IrInst::StoreLocal { slot, .. }
                    | IrInst::AddrLocal { slot, .. } => {
                        *slot -= 1;
                    }
                    _ => {}
                }
            }
        }
    }
}
