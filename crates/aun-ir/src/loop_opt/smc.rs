use crate::*;
use std::collections::{HashMap, HashSet};

pub fn type_contains_machine_instance(
    ty: &IrType,
    mid: u32,
    structs: &[crate::StructDef],
    _machines: &[crate::MachineDef],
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

pub fn collect_direct_or_addr_taken_fns(program: &IrProgram) -> HashSet<u32> {
    let mut out = HashSet::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        out.insert(*func);
                    }
                    IrInst::AddrFn {
                        target: crate::IrFnTarget::Fn(func),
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

/// For singleton machines backed by a single static global `G_M` (whether `#[dispatch(patchable)]`
/// or table-dispatched), replace reads of `self` (slot 0) inside state methods (`st.methods`)
/// with `AddrGlobal(G_M)` so `self` accesses become direct static addresses and slot 0 becomes
/// dead (#183, #237).
pub fn specialize_smc_singleton_methods(program: &mut IrProgram) {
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
        if program.fixed_abi_fns.contains(&fid) {
            continue;
        }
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
            crate::opt::dce(func);
        }
    }
}

/// Drops unused `self` (slot 0) from `#[dispatch(patchable)]` state methods whose implementations never
/// reference slot 0, shifting remaining parameters down by 1 so `StateDispatch` passes
/// them in Z80 registers (`A`/`HL`, `E`/`DE`) without loading `self` (#183).
pub fn drop_unused_smc_self(program: &mut IrProgram) {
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
                    || program.fixed_abi_fns.contains(&fid)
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
        let fn_id = func.id;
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
        let shifted: Vec<((u32, SlotId), (i64, i64))> = program
            .local_ranges
            .iter()
            .filter(|&(&(f, s), _)| f == fn_id && s > 0)
            .map(|(&(f, s), &r)| ((f, s - 1), r))
            .collect();
        program.local_ranges.retain(|&(f, _), _| f != fn_id);
        program.local_ranges.extend(shifted);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ConstRet {
    Bool(bool),
    Int(IntType, i64),
}

fn eval_const_return_fn(func: &IrFunction) -> Option<ConstRet> {
    if func.blocks.len() != 1 {
        return None;
    }
    let bb = &func.blocks[0];
    let Terminator::Return(Some(rv)) = bb.term else {
        return None;
    };
    let mut bools: HashMap<ValueId, bool> = HashMap::new();
    let mut ints: HashMap<ValueId, (IntType, i64)> = HashMap::new();
    for inst in &bb.insts {
        match inst {
            IrInst::ConstBool { dst, val } => {
                bools.insert(*dst, *val);
            }
            IrInst::ConstInt {
                dst,
                ty: IrType::Int(it),
                val,
            } => {
                ints.insert(*dst, (*it, *val));
            }
            IrInst::Cast {
                dst,
                val,
                to_ty: IrType::Int(to_it),
                ..
            } => {
                if let Some(&(_, v)) = ints.get(val) {
                    ints.insert(*dst, (*to_it, v));
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    if let Some(&b) = bools.get(&rv) {
        Some(ConstRet::Bool(b))
    } else if let Some(&(it, v)) = ints.get(&rv) {
        Some(ConstRet::Int(it, v))
    } else {
        None
    }
}

/// Folds `StateDispatch` calls whose every leaf state implementation returns a compile-time
/// constant (`bool` or integer) into direct tag comparisons / constants (#237).
pub fn fold_const_return_state_dispatches(program: &mut IrProgram) -> bool {
    // Precompute `(machine_id, method)` -> `Vec<(state_id, ConstRet)>` for all leaf states.
    let mut const_methods: HashMap<(u32, String), Vec<(u8, ConstRet)>> = HashMap::new();
    for mdef in &program.machines {
        let leaf_states: Vec<&StateDef> = mdef.states.iter().filter(|s| s.is_leaf).collect();
        if leaf_states.is_empty() {
            continue;
        }
        let mut method_names: HashSet<String> = HashSet::new();
        for st in &leaf_states {
            for m in st.methods.keys() {
                method_names.insert(m.clone());
            }
        }
        for mname in method_names {
            if program
                .naked_state_methods
                .contains_key(&(mdef.id, mname.clone()))
            {
                continue;
            }
            let mut entries: Vec<(u8, ConstRet)> = Vec::with_capacity(leaf_states.len());
            let mut all_const = true;
            for st in &leaf_states {
                let Some(&cid) = st.methods.get(&mname) else {
                    all_const = false;
                    break;
                };
                let Some(f) = program.functions.get(cid as usize) else {
                    all_const = false;
                    break;
                };
                if let Some(cr) = eval_const_return_fn(f) {
                    entries.push((st.id, cr));
                } else {
                    all_const = false;
                    break;
                }
            }
            if all_const && !entries.is_empty() {
                const_methods.insert((mdef.id, mname), entries);
            }
        }
    }
    if const_methods.is_empty() {
        return false;
    }

    let u8t = IrType::Int(IntType::U8);
    let mut any_changed = false;
    let machines_tag_off: Vec<u16> = program.machines.iter().map(|m| m.tag_offset).collect();

    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        let mut next_val = func.next_val;
        let mut fresh = || {
            let v = next_val;
            next_val += 1;
            v
        };
        let mut fn_changed = false;
        for bb in &mut func.blocks {
            let mut i = 0;
            while i < bb.insts.len() {
                let (dst_opt, machine_addr, machine_id, method) = match &bb.insts[i] {
                    IrInst::StateDispatch {
                        dst,
                        machine_addr,
                        machine_id,
                        method,
                        ..
                    } => (*dst, *machine_addr, *machine_id, method.clone()),
                    _ => {
                        i += 1;
                        continue;
                    }
                };
                let Some(entries) = const_methods.get(&(machine_id, method)) else {
                    i += 1;
                    continue;
                };
                let Some(dst_v) = dst_opt else {
                    // Pure constant-returning method with ignored result: remove completely.
                    bb.insts.remove(i);
                    fn_changed = true;
                    continue;
                };
                // Case 1: All states return the exact same constant.
                let first_cr = entries[0].1;
                if entries.iter().all(|&(_, cr)| cr == first_cr) {
                    bb.insts[i] = match first_cr {
                        ConstRet::Bool(b) => IrInst::ConstBool { dst: dst_v, val: b },
                        ConstRet::Int(it, v) => IrInst::ConstInt {
                            dst: dst_v,
                            ty: IrType::Int(it),
                            val: v,
                        },
                    };
                    fn_changed = true;
                    i += 1;
                    continue;
                }
                // Case 2: Boolean constant return — test minority states against `tag`.
                if matches!(first_cr, ConstRet::Bool(_)) {
                    let true_ids: Vec<u8> = entries
                        .iter()
                        .filter_map(|&(sid, cr)| matches!(cr, ConstRet::Bool(true)).then_some(sid))
                        .collect();
                    let false_ids: Vec<u8> = entries
                        .iter()
                        .filter_map(|&(sid, cr)| matches!(cr, ConstRet::Bool(false)).then_some(sid))
                        .collect();
                    let (test_ids, invert) = if true_ids.len() <= false_ids.len() {
                        (true_ids, false)
                    } else {
                        (false_ids, true)
                    };
                    let mut repl: Vec<IrInst> = Vec::new();
                    let tag_off = machines_tag_off[machine_id as usize];
                    let tag_addr = if tag_off == 0 {
                        machine_addr
                    } else {
                        let a = fresh();
                        repl.push(IrInst::FieldAddr {
                            dst: a,
                            base: machine_addr,
                            byte_offset: tag_off,
                        });
                        a
                    };
                    let tag_v = fresh();
                    repl.push(IrInst::LoadPtr {
                        dst: tag_v,
                        addr: tag_addr,
                        ty: u8t.clone(),
                        volatile: false,
                    });
                    let mut acc: Option<ValueId> = None;
                    for (idx, &sid) in test_ids.iter().enumerate() {
                        let is_last = idx + 1 == test_ids.len();
                        let sc = fresh();
                        repl.push(IrInst::ConstInt {
                            dst: sc,
                            ty: u8t.clone(),
                            val: sid as i64,
                        });
                        let eq_dst = if acc.is_none() && is_last && !invert {
                            dst_v
                        } else {
                            fresh()
                        };
                        repl.push(IrInst::BinOp {
                            dst: eq_dst,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: tag_v,
                            rhs: sc,
                            site_id: 0,
                        });
                        acc = Some(match acc {
                            None => eq_dst,
                            Some(prev) => {
                                let or_dst = if is_last && !invert { dst_v } else { fresh() };
                                repl.push(IrInst::BinOp {
                                    dst: or_dst,
                                    op: IrBinOp::BitOr,
                                    mode: ArithMode::Wrapping,
                                    ty: IrType::Bool,
                                    lhs: prev,
                                    rhs: eq_dst,
                                    site_id: 0,
                                });
                                or_dst
                            }
                        });
                    }
                    if invert {
                        repl.push(IrInst::UnOp {
                            dst: dst_v,
                            op: IrUnOp::Not,
                            mode: ArithMode::Wrapping,
                            ty: IrType::Bool,
                            val: acc.unwrap(),
                            site_id: 0,
                        });
                    }
                    let repl_len = repl.len();
                    bb.insts.splice(i..=i, repl);
                    fn_changed = true;
                    i += repl_len;
                    continue;
                }
                i += 1;
            }
        }
        if fn_changed {
            func.next_val = next_val;
            any_changed = true;
        }
    }
    if any_changed {
        // Prune folded methods from `mdef.states[i].methods` when no `StateDispatch` still
        // targets `(machine_id, method)` so dead-function DCE eliminates the unused handlers.
        let mut live_dispatches: HashSet<(u32, String)> = HashSet::new();
        for f in &program.functions {
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::StateDispatch {
                        machine_id, method, ..
                    } = inst
                    {
                        live_dispatches.insert((*machine_id, method.clone()));
                    }
                }
            }
        }
        for (mid, mname) in const_methods.keys() {
            if !live_dispatches.contains(&(*mid, mname.clone()))
                && let Some(mdef) = program.machines.get_mut(*mid as usize)
            {
                for st in &mut mdef.states {
                    st.methods.remove(mname);
                }
            }
        }
    }
    any_changed
}

/// Lowers single-caller `StateDispatch` sites into an explicit MIR tag-branch chain of direct
/// `Call`s so the MIR inliner can inline each private single-caller state handler directly into
/// its branch arm and eliminate standalone handler functions (#237).
pub fn lower_single_caller_state_dispatches(program: &mut IrProgram) -> bool {
    let direct_fns = collect_direct_or_addr_taken_fns(program);
    let mut dispatch_counts: HashMap<(u32, String), usize> = HashMap::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::StateDispatch {
                    machine_id, method, ..
                } = inst
                {
                    *dispatch_counts
                        .entry((*machine_id, method.clone()))
                        .or_insert(0) += 1;
                }
            }
        }
    }

    // Collect eligible `(machine_id, method)` pairs with exactly 1 call site.
    type SingleCallerDispatchEntry = (u16, Option<IrType>, Vec<(u8, u32)>);
    let mut eligible: HashMap<(u32, String), SingleCallerDispatchEntry> = HashMap::new();
    for ((mid, method), count) in dispatch_counts {
        if count != 1 {
            continue;
        }
        if program
            .naked_state_methods
            .contains_key(&(mid, method.clone()))
        {
            continue;
        }
        let Some(mdef) = program.machines.get(mid as usize) else {
            continue;
        };
        if mdef
            .states
            .iter()
            .any(|s| s.swap_boundary || s.overlay_slot.is_some())
        {
            continue;
        }
        let leaf_states: Vec<&StateDef> = mdef.states.iter().filter(|s| s.is_leaf).collect();
        if leaf_states.is_empty() || leaf_states.len() > 16 {
            continue;
        }
        let mut arms: Vec<(u8, u32)> = Vec::new();
        let mut ret_ty: Option<IrType> = None;
        let mut ok = true;
        let mut has_missing_arm = false;
        for st in &leaf_states {
            let Some(&cid) = st.methods.get(&method) else {
                has_missing_arm = true;
                continue;
            };
            let Some(cf) = program.functions.get(cid as usize) else {
                ok = false;
                break;
            };
            if cf.blocks.is_empty()
                || cf.is_pub
                || cf.is_reentrant
                || cf.interrupt_source.is_some()
                || cf.overlay_state.is_some()
                || direct_fns.contains(&cid)
            {
                ok = false;
                break;
            }
            if ret_ty.is_none() && cf.ret_ty != IrType::Unit {
                ret_ty = Some(cf.ret_ty.clone());
            }
            arms.push((st.id, cid));
        }
        if !ok || arms.is_empty() || (has_missing_arm && ret_ty.is_some()) {
            continue;
        }
        eligible.insert((mid, method), (mdef.tag_offset, ret_ty, arms));
    }
    if eligible.is_empty() {
        return false;
    }

    let u8t = IrType::Int(IntType::U8);
    let mut any_changed = false;

    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        loop {
            let found = func.blocks.iter().enumerate().find_map(|(bi, bb)| {
                bb.insts.iter().enumerate().find_map(|(ii, inst)| {
                    if let IrInst::StateDispatch {
                        machine_id, method, ..
                    } = inst
                        && eligible.contains_key(&(*machine_id, method.clone()))
                    {
                        Some((bi, ii))
                    } else {
                        None
                    }
                })
            });
            let Some((bi, ii)) = found else {
                break;
            };
            let IrInst::StateDispatch {
                dst,
                machine_addr,
                machine_id,
                method,
                args,
            } = func.blocks[bi].insts.remove(ii)
            else {
                unreachable!();
            };
            let (tag_off, ret_ty_opt, arms) = eligible[&(machine_id, method)].clone();

            let mut next_val = func.next_val;
            let mut fresh_val = || {
                let v = next_val;
                next_val += 1;
                v
            };
            let mut next_bb = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
            let mut fresh_bb = || {
                let b = next_bb;
                next_bb += 1;
                b
            };

            let res_slot = if dst.is_some()
                && let Some(rty) = ret_ty_opt.clone()
            {
                let sid = func.locals.len() as SlotId;
                func.locals.push(LocalSlot {
                    id: sid,
                    name: format!("__disp_res_{sid}"),
                    ty: rty,
                    mutable: true,
                });
                Some(sid)
            } else {
                None
            };

            // Split `func.blocks[bi]` at `ii`: suffix moves into `cont_bb`.
            let orig_bb_id = func.blocks[bi].id;
            let suffix_insts: Vec<IrInst> = func.blocks[bi].insts.split_off(ii);
            let orig_term = std::mem::replace(&mut func.blocks[bi].term, Terminator::Unreachable);
            let cont_bb = fresh_bb();
            for bb in &mut func.blocks {
                for inst in &mut bb.insts {
                    if let IrInst::Phi { incoming, .. } = inst {
                        for (pred, _) in incoming.iter_mut() {
                            if *pred == orig_bb_id {
                                *pred = cont_bb;
                            }
                        }
                    }
                }
            }
            let mut cont_insts = Vec::with_capacity(suffix_insts.len() + 1);
            if let (Some(dst_v), Some(sid), Some(rty)) = (dst, res_slot, ret_ty_opt.clone()) {
                cont_insts.push(IrInst::LoadLocal {
                    dst: dst_v,
                    slot: sid,
                    ty: rty,
                });
            }
            cont_insts.extend(suffix_insts);

            // Load tag in prefix block `bi`.
            let tag_addr = if tag_off == 0 {
                machine_addr
            } else {
                let a = fresh_val();
                func.blocks[bi].insts.push(IrInst::FieldAddr {
                    dst: a,
                    base: machine_addr,
                    byte_offset: tag_off,
                });
                a
            };
            let tag_v = fresh_val();
            func.blocks[bi].insts.push(IrInst::LoadPtr {
                dst: tag_v,
                addr: tag_addr,
                ty: u8t.clone(),
                volatile: false,
            });

            // Allocate check & arm blocks.
            let mut chk_bbs: Vec<BlockId> = Vec::with_capacity(arms.len());
            let mut arm_bbs: Vec<BlockId> = Vec::with_capacity(arms.len());
            for _ in &arms {
                chk_bbs.push(fresh_bb());
                arm_bbs.push(fresh_bb());
            }
            func.blocks[bi].term = Terminator::Goto(chk_bbs[0]);

            let mut call_args = Vec::with_capacity(args.len() + 1);
            call_args.push(machine_addr);
            call_args.extend(args);

            let mut new_blocks: Vec<BasicBlock> = Vec::with_capacity(arms.len() * 2 + 1);
            for (idx, &(sid, cid)) in arms.iter().enumerate() {
                let is_last = idx + 1 == arms.len();
                let else_bb = if is_last { cont_bb } else { chk_bbs[idx + 1] };
                let sc = fresh_val();
                let cond = fresh_val();
                new_blocks.push(BasicBlock {
                    id: chk_bbs[idx],
                    insts: vec![
                        IrInst::ConstInt {
                            dst: sc,
                            ty: u8t.clone(),
                            val: sid as i64,
                        },
                        IrInst::BinOp {
                            dst: cond,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: tag_v,
                            rhs: sc,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond,
                        then_bb: arm_bbs[idx],
                        else_bb,
                    },
                });
                let mut arm_insts = Vec::new();
                if let (Some(rsid), Some(rty)) = (res_slot, ret_ty_opt.clone()) {
                    let r = fresh_val();
                    arm_insts.push(IrInst::Call {
                        dst: Some(r),
                        func: cid,
                        args: call_args.clone(),
                        site_id: None,
                    });
                    arm_insts.push(IrInst::StoreLocal {
                        slot: rsid,
                        val: r,
                        ty: rty,
                    });
                } else {
                    arm_insts.push(IrInst::Call {
                        dst: None,
                        func: cid,
                        args: call_args.clone(),
                        site_id: None,
                    });
                }
                new_blocks.push(BasicBlock {
                    id: arm_bbs[idx],
                    insts: arm_insts,
                    term: Terminator::Goto(cont_bb),
                });
            }
            new_blocks.push(BasicBlock {
                id: cont_bb,
                insts: cont_insts,
                term: orig_term,
            });
            func.blocks.extend(new_blocks);
            func.next_val = next_val;
            any_changed = true;
        }
    }
    if any_changed {
        // All single-caller dispatches in `eligible` were lowered to direct `Call`s, so remove
        // their `st.methods` entries and clear `owner_state` (already verified `overlay_state.is_none()`)
        // so `inline_functions` can inline each single-caller handler directly into its switch arm.
        for ((mid, mname), (_, _, arms)) in &eligible {
            if let Some(mdef) = program.machines.get_mut(*mid as usize) {
                for st in &mut mdef.states {
                    st.methods.remove(mname);
                }
            }
            for &(_, cid) in arms {
                if let Some(cf) = program.functions.get_mut(cid as usize) {
                    cf.owner_state = None;
                }
            }
        }
    }
    any_changed
}
