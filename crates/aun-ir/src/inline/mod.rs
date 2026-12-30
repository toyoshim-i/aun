//! Target-independent MIR function inliner (`aun-ir`).
//!
//! Inlines non-public single-caller helpers (up to moderate size) and tiny leaf
//! helpers into callers before final target-specific optimization, then clears
//! dead non-public callees so backends reserve zero RAM/ROM for them.

use crate::{
    BlockId, InlineHint, IrFnTarget, IrFunction, IrInst, IrProgram, IrType, LocalSlot, OptGoal,
    SlotId, Terminator, ValueId,
    cfg::Cfg,
    cost_model::{DefaultCostModel, TargetCostModel, inline_asm_inst_count},
    opt::{self, InlinePolicy, OptConfig},
};
use std::collections::{HashMap, HashSet, VecDeque};

mod overlays;
pub use overlays::overlay_owners;
mod cluster_inline;
mod repeated_readers;

fn collect_fn_const_vals(f: &IrFunction) -> HashSet<ValueId> {
    let mut consts = HashSet::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, .. } | IrInst::FixedInt { dst, .. } = inst {
                consts.insert(*dst);
            }
        }
    }
    consts
}

fn fn_inst_cost_with(f: &IrFunction, cost_model: &dyn TargetCostModel) -> usize {
    let consts = collect_fn_const_vals(f);
    f.blocks
        .iter()
        .map(|b| {
            let extra: usize = b
                .insts
                .iter()
                .map(|i| {
                    let rt = if cost_model.is_runtime_call_inst(i, &consts) {
                        3
                    } else {
                        0
                    };
                    let asm_extra = match i {
                        IrInst::InlineAsm(asm) => {
                            inline_asm_inst_count(&asm.template).saturating_sub(1)
                        }
                        _ => 0,
                    };
                    rt + asm_extra
                })
                .sum();
            b.insts.len() + 1 + extra
        })
        .sum()
}

fn has_uninlineable_inst(f: &IrFunction) -> bool {
    if f.blocks.first().is_some_and(|bb| {
        bb.insts
            .iter()
            .any(|inst| matches!(inst, IrInst::Phi { .. }))
    }) {
        return true;
    }
    f.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                inst,
                IrInst::CriticalEnter
                    | IrInst::CriticalExit
                    | IrInst::BankEnter { .. }
                    | IrInst::BankExit { .. }
            )
        })
    })
}

fn is_call_free_fn(f: &IrFunction) -> bool {
    !f.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                inst,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
            )
        })
    })
}

#[cfg(test)]
fn fn_inst_cost(f: &IrFunction) -> usize {
    fn_inst_cost_with(f, &DefaultCostModel::from_config(&OptConfig::default()))
}

fn is_leaf_fn_with(f: &IrFunction, cost_model: &dyn TargetCostModel) -> bool {
    let consts = collect_fn_const_vals(f);
    is_call_free_fn(f)
        && !f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|inst| cost_model.is_runtime_call_inst(inst, &consts))
        })
}

#[cfg(test)]
fn is_leaf_fn(f: &IrFunction) -> bool {
    is_leaf_fn_with(f, &DefaultCostModel::from_config(&OptConfig::default()))
}

fn collect_addr_taken_and_machine_fns(program: &IrProgram) -> (HashSet<u32>, HashSet<u32>) {
    let mut addr_taken = HashSet::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrFn {
                    target: IrFnTarget::Fn(fid),
                    ..
                } = inst
                {
                    addr_taken.insert(*fid);
                }
            }
        }
    }
    let mut machine_fns = HashSet::new();
    for m in &program.machines {
        for st in &m.states {
            if let Some(fid) = st.on_enter {
                machine_fns.insert(fid);
            }
            if let Some(fid) = st.on_exit {
                machine_fns.insert(fid);
            }
            for &fid in st.methods.values() {
                machine_fns.insert(fid);
            }
        }
    }
    if let Some(target) = &program.target {
        let mut hook_names: HashSet<&str> = HashSet::new();
        if let Some(ref sfn) = target.on_swap_fn {
            hook_names.insert(sfn.as_str());
        }
        for slot in &target.overlay_slots {
            if let Some(ref lfn) = slot.load_fn {
                hook_names.insert(lfn.as_str());
            }
        }
        for f in &program.functions {
            if hook_names.contains(f.name.as_str()) {
                machine_fns.insert(f.id);
            }
        }
    }
    (addr_taken, machine_fns)
}

fn count_direct_calls(program: &IrProgram) -> Vec<usize> {
    let n = program.functions.len();
    let mut counts = vec![0usize; n];
    for f in &program.functions {
        if f.blocks.is_empty() {
            continue;
        }
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::Call { func, .. } = inst
                    && (*func as usize) < n
                {
                    counts[*func as usize] += 1;
                }
            }
        }
    }
    counts
}

fn count_hot_direct_calls(program: &IrProgram, hot_info: &LoopHotInfo) -> Vec<usize> {
    let n = program.functions.len();
    let mut counts = vec![0usize; n];
    for (caller_idx, f) in program.functions.iter().enumerate() {
        if f.blocks.is_empty() {
            continue;
        }
        for bb in &f.blocks {
            let is_hot =
                hot_info.loop_bbs[caller_idx].contains(&bb.id) || hot_info.loop_hot_fns[caller_idx];
            if !is_hot {
                continue;
            }
            for inst in &bb.insts {
                if let IrInst::Call { func, .. } = inst
                    && (*func as usize) < n
                {
                    counts[*func as usize] += 1;
                }
            }
        }
    }
    counts
}

fn caller_ref_param_origin_slots(caller: &IrFunction) -> HashSet<ValueId> {
    let ref_param_slots: HashSet<SlotId> = caller.locals
        [..caller.param_count.min(caller.locals.len())]
        .iter()
        .filter(|l| matches!(l.ty, IrType::Ref { .. }))
        .map(|l| l.id)
        .collect();
    if ref_param_slots.is_empty() {
        return HashSet::new();
    }
    let mut param_ref_vals = HashSet::new();
    for bb in &caller.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && ref_param_slots.contains(slot)
            {
                param_ref_vals.insert(*dst);
            }
        }
    }
    param_ref_vals
}

struct LoopHotInfo {
    loop_bbs: Vec<HashSet<BlockId>>,
    loop_depth: Vec<HashMap<BlockId, usize>>,
    loop_hot_fns: Vec<bool>,
    callees: Vec<HashSet<usize>>,
}

fn is_diverging_exit(
    start: BlockId,
    body: &std::collections::BTreeSet<BlockId>,
    cfg: &Cfg,
    block_map: &HashMap<BlockId, &crate::BasicBlock>,
    memo: &mut HashMap<BlockId, Option<bool>>,
) -> bool {
    if body.contains(&start) {
        return false;
    }
    if let Some(&cached) = memo.get(&start) {
        return cached.unwrap_or(false);
    }
    memo.insert(start, None);
    let res = match block_map.get(&start) {
        Some(bb) => match bb.term {
            Terminator::Unreachable => true,
            Terminator::Return(_) => false,
            _ => {
                let succs = cfg.succs(start);
                !succs.is_empty()
                    && succs
                        .iter()
                        .all(|&s| is_diverging_exit(s, body, cfg, block_map, memo))
            }
        },
        None => false,
    };
    memo.insert(start, Some(res));
    res
}

fn is_main_event_loop(
    f: &IrFunction,
    cfg: &Cfg,
    loops: &[crate::cfg::NaturalLoop],
    lp: &crate::cfg::NaturalLoop,
) -> bool {
    // Multiple continue/back edges to one header describe one scheduling loop.
    let mut regions: HashMap<BlockId, std::collections::BTreeSet<BlockId>> = HashMap::new();
    for other in loops {
        regions.entry(other.header).or_default().extend(&other.body);
    }
    let body = &regions[&lp.header];
    let is_outermost = !regions
        .values()
        .any(|other| body.len() < other.len() && body.is_subset(other));
    if !is_outermost {
        return false;
    }
    let block_map: HashMap<BlockId, &crate::BasicBlock> =
        f.blocks.iter().map(|bb| (bb.id, bb)).collect();
    let mut diverging_memo: HashMap<BlockId, Option<bool>> = HashMap::new();
    let mut is_real_exit = |s: BlockId| {
        !body.contains(&s) && !is_diverging_exit(s, body, cfg, &block_map, &mut diverging_memo)
    };
    // A trip test at entry or at a latch denotes a computation loop. In
    // particular, merely doing an external write in a bounded loop is not a
    // reason to classify it as an event loop.
    let header_tests_exit = f.blocks.iter().any(|bb| {
        bb.id == lp.header
            && matches!(bb.term, Terminator::Branch { .. })
            && cfg.succs(bb.id).iter().any(|&s| is_real_exit(s))
            && !bb.insts.iter().any(|i| {
                matches!(
                    i,
                    IrInst::Call { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                )
            })
    });
    let latch_tests_exit = loops
        .iter()
        .filter(|other| other.header == lp.header)
        .any(|other| cfg.succs(other.latch).iter().any(|&s| is_real_exit(s)));
    if header_tests_exit || latch_tests_exit || f.loop_bounds.contains_key(&lp.header) {
        return false;
    }
    let has_exit_edge = body
        .iter()
        .any(|&bb| cfg.succs(bb).iter().any(|&s| is_real_exit(s)));
    if !has_exit_edge {
        return true;
    }
    f.blocks.iter().any(|bb| {
        body.contains(&bb.id)
            && bb.insts.iter().any(|inst| {
                matches!(
                    inst,
                    IrInst::ExternCall { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                )
            })
    })
}

fn compute_loop_hot_info(program: &IrProgram) -> LoopHotInfo {
    let n = program.functions.len();
    let mut loop_bbs = vec![HashSet::new(); n];
    let mut loop_depth = vec![HashMap::new(); n];
    let mut callees = vec![HashSet::new(); n];
    let mut loop_hot_fns = vec![false; n];

    for (fi, f) in program.functions.iter().enumerate() {
        if f.blocks.is_empty() {
            continue;
        }
        if f.is_hot {
            loop_hot_fns[fi] = true;
        }
        let cfg = Cfg::build(f);
        let loops = cfg.natural_loops();
        for lp in loops {
            if f.name == "main" && is_main_event_loop(f, &cfg, loops, lp) {
                continue;
            }
            loop_bbs[fi].extend(lp.body.iter().copied());
            for &bb_id in &lp.body {
                *loop_depth[fi].entry(bb_id).or_insert(0) += 1;
            }
        }
        for bb in &f.blocks {
            let bb_in_loop = loop_bbs[fi].contains(&bb.id);
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        let cid = *func as usize;
                        if cid < n {
                            callees[fi].insert(cid);
                            if bb_in_loop {
                                loop_hot_fns[cid] = true;
                            }
                        }
                    }
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            if let Some(enter_fn) =
                                mdef.states.get(*to_state as usize).and_then(|s| s.on_enter)
                            {
                                let cid = enter_fn as usize;
                                if cid < n {
                                    callees[fi].insert(cid);
                                    if bb_in_loop {
                                        loop_hot_fns[cid] = true;
                                    }
                                }
                            }
                            if let Some(from) = from_state
                                && let Some(exit_fn) =
                                    mdef.states.get(*from as usize).and_then(|s| s.on_exit)
                            {
                                let cid = exit_fn as usize;
                                if cid < n {
                                    callees[fi].insert(cid);
                                    if bb_in_loop {
                                        loop_hot_fns[cid] = true;
                                    }
                                }
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    let cid = fid as usize;
                                    if cid < n {
                                        callees[fi].insert(cid);
                                        if bb_in_loop {
                                            loop_hot_fns[cid] = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut queue: VecDeque<usize> = loop_hot_fns
        .iter()
        .enumerate()
        .filter_map(|(i, &hot)| hot.then_some(i))
        .collect();
    while let Some(u) = queue.pop_front() {
        for &v in &callees[u] {
            if !loop_hot_fns[v] {
                loop_hot_fns[v] = true;
                queue.push_back(v);
            }
        }
    }

    LoopHotInfo {
        loop_bbs,
        loop_depth,
        loop_hot_fns,
        callees,
    }
}

fn can_reach(src: usize, dst: usize, callees: &[HashSet<usize>]) -> bool {
    if src == dst {
        return true;
    }
    let mut visited = vec![false; callees.len()];
    let mut stack = vec![src];
    visited[src] = true;
    while let Some(u) = stack.pop() {
        for &v in &callees[u] {
            if v == dst {
                return true;
            }
            if !visited[v] {
                visited[v] = true;
                stack.push(v);
            }
        }
    }
    false
}

fn is_in_call_cycle(fid: usize, callees: &[HashSet<usize>]) -> bool {
    callees[fid]
        .iter()
        .any(|&succ| can_reach(succ, fid, callees))
}

fn extern_requires_bank_or_di(program: &IrProgram, callee: &IrFunction) -> bool {
    callee.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            if let IrInst::ExternCall { extern_fn, .. } = inst
                && let Some(ef) = program.externs.get(*extern_fn as usize)
            {
                !ef.requires_banks.is_empty() || ef.requires_di
            } else {
                false
            }
        })
    })
}

fn has_state_op(f: &IrFunction) -> bool {
    f.blocks.iter().any(|bb| {
        bb.insts.iter().any(|inst| {
            matches!(
                inst,
                IrInst::StateTransition { .. } | IrInst::StateDispatch { .. }
            )
        })
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FnPlacement {
    Resident,
    Boundary(u32, u8),
}

fn to_boundary_owner(program: &IrProgram, owner_state: Option<(u32, u8)>) -> FnPlacement {
    let Some((mid, sid)) = owner_state else {
        return FnPlacement::Resident;
    };
    let Some(mdef) = program.machines.get(mid as usize) else {
        return FnPlacement::Resident;
    };
    for anc in mdef.ancestors(sid).into_iter().rev() {
        if let Some(st) = mdef.states.get(anc as usize)
            && (st.swap_boundary || st.overlay_slot.is_some())
        {
            return FnPlacement::Boundary(mid, anc);
        }
    }
    FnPlacement::Resident
}

fn placement_lca(program: &IrProgram, a: FnPlacement, b: FnPlacement) -> FnPlacement {
    if a == b {
        return a;
    }
    match (a, b) {
        (FnPlacement::Boundary(m1, s1), FnPlacement::Boundary(m2, s2)) if m1 == m2 => {
            let Some(mdef) = program.machines.get(m1 as usize) else {
                return FnPlacement::Resident;
            };
            to_boundary_owner(program, mdef.lca(s1, s2).map(|l| (m1, l)))
        }
        _ => FnPlacement::Resident,
    }
}

fn compute_fn_placements(
    program: &IrProgram,
    addr_taken: &HashSet<u32>,
    isr_roots: &HashSet<u32>,
) -> Vec<FnPlacement> {
    let n = program.functions.len();
    let mut swap_and_load_fns: HashSet<&str> = HashSet::new();
    if let Some(target) = &program.target {
        if let Some(ref s) = target.on_swap_fn {
            swap_and_load_fns.insert(s.as_str());
        }
        for slot in &target.overlay_slots {
            if let Some(ref l) = slot.load_fn {
                swap_and_load_fns.insert(l.as_str());
            }
        }
    }
    let machine_has_boundaries: Vec<bool> = program
        .machines
        .iter()
        .map(|m| {
            m.states
                .iter()
                .any(|s| s.swap_boundary || s.overlay_slot.is_some())
        })
        .collect();

    let mut owner_opt: Vec<Option<FnPlacement>> = vec![None; n];
    let mut pinned = vec![false; n];
    for (i, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            owner_opt[i] = Some(FnPlacement::Resident);
            pinned[i] = true;
            continue;
        }
        let is_fixed_resident = f.name == "main"
            || f.export_name.is_some()
            || f.interrupt_source.is_some()
            || isr_roots.contains(&f.id)
            || swap_and_load_fns.contains(f.name.as_str());
        if is_fixed_resident {
            owner_opt[i] = Some(FnPlacement::Resident);
            pinned[i] = true;
            continue;
        }
        if f.owner_state.is_some() {
            let b = to_boundary_owner(program, f.owner_state);
            owner_opt[i] = Some(b);
            if b != FnPlacement::Resident {
                pinned[i] = true;
            }
        } else if let Some((ref slot_name, ref state_name)) = f.overlay_state {
            let mut found = FnPlacement::Resident;
            for (mid, mdef) in program.machines.iter().enumerate() {
                if let Some(st) = mdef
                    .states
                    .iter()
                    .find(|s| s.name == *state_name && s.overlay_slot.as_deref() == Some(slot_name))
                {
                    found = FnPlacement::Boundary(mid as u32, st.id);
                    break;
                }
            }
            owner_opt[i] = Some(found);
            if found != FnPlacement::Resident {
                pinned[i] = true;
            }
        } else if f.is_pub || addr_taken.contains(&f.id) {
            owner_opt[i] = Some(FnPlacement::Resident);
            pinned[i] = true;
        }
    }

    for _ in 0..=n.saturating_mul(2).max(8) {
        let mut changed = false;
        for (u, f) in program.functions.iter().enumerate() {
            if f.is_test || f.blocks.is_empty() {
                continue;
            }
            let Some(u_owner) = owner_opt[u] else {
                continue;
            };
            let mut propagate_to = |v: usize| {
                if v >= n || pinned[v] {
                    return;
                }
                let next = match owner_opt[v] {
                    None => u_owner,
                    Some(prev) => placement_lca(program, prev, u_owner),
                };
                if owner_opt[v] != Some(next) {
                    owner_opt[v] = Some(next);
                    changed = true;
                }
            };
            for bb in &f.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::Call { func: v, .. } => propagate_to(*v as usize),
                        IrInst::StateTransition {
                            machine_id,
                            to_state,
                            ..
                        } if !machine_has_boundaries[*machine_id as usize] => {
                            let mdef = &program.machines[*machine_id as usize];
                            if let Some(enter_fn) = mdef.states[*to_state as usize].on_enter {
                                propagate_to(enter_fn as usize);
                            }
                        }
                        IrInst::StateDispatch {
                            machine_id, method, ..
                        } if !machine_has_boundaries[*machine_id as usize] => {
                            let mdef = &program.machines[*machine_id as usize];
                            for st in &mdef.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    propagate_to(fid as usize);
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    owner_opt
        .into_iter()
        .map(|o| o.unwrap_or(FnPlacement::Resident))
        .collect()
}

fn has_inline_asm(f: &IrFunction) -> bool {
    f.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|inst| matches!(inst, IrInst::InlineAsm(_)))
    })
}

fn banks_satisfy(active_banks: &[String], required_banks: &[String]) -> bool {
    for req_entry in required_banks {
        let req_alts: Vec<&str> = req_entry
            .split('|')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if req_alts.is_empty() {
            continue;
        }
        let satisfied = active_banks.iter().any(|c_entry| {
            let c_alts: Vec<&str> = c_entry
                .split('|')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            !c_alts.is_empty() && c_alts.iter().all(|ca| req_alts.contains(ca))
        });
        if !satisfied {
            return false;
        }
    }
    true
}

/// Returns `true` if the call site `(caller_bb_id, call_idx)` in `caller` already satisfies
/// `callee.requires_di` and `callee.requires_banks`, either via `caller`'s function-level
/// `#[requires(...)]` attributes or via enclosing `BankEnter`/`CriticalEnter` scopes (#948).
fn caller_satisfies_callee_bank_di(
    caller: &IrFunction,
    caller_bb_id: BlockId,
    call_idx: usize,
    callee: &IrFunction,
) -> bool {
    if !callee.requires_di && callee.requires_banks.is_empty() {
        return true;
    }
    if (!callee.requires_di || caller.requires_di)
        && banks_satisfy(&caller.requires_banks, &callee.requires_banks)
    {
        return true;
    }
    let has_scope_inst = caller.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|inst| matches!(inst, IrInst::BankEnter { .. } | IrInst::CriticalEnter))
    });
    if !has_scope_inst || caller.blocks.is_empty() {
        return false;
    }

    use std::collections::BTreeSet;
    let base_banks: BTreeSet<String> = caller.requires_banks.iter().cloned().collect();
    let base_di = caller.requires_di;
    let apply_inst = |inst: &IrInst, di: &mut bool, banks: &mut BTreeSet<String>| match inst {
        IrInst::CriticalEnter => *di = true,
        IrInst::CriticalExit => *di = base_di,
        IrInst::BankEnter {
            banks: enter_banks,
            needs_di,
            ..
        } => {
            if *needs_di {
                *di = true;
            }
            for b in enter_banks {
                banks.insert(b.clone());
            }
        }
        IrInst::BankExit { restore_ei, .. } => {
            *banks = base_banks.clone();
            if *restore_ei {
                *di = base_di;
            }
        }
        _ => {}
    };

    let cfg = Cfg::build(caller);
    let mut in_state: HashMap<BlockId, (bool, BTreeSet<String>)> = HashMap::new();
    let mut out_state: HashMap<BlockId, (bool, BTreeSet<String>)> = HashMap::new();
    let entry_id = caller.blocks[0].id;
    in_state.insert(entry_id, (base_di, base_banks.clone()));
    let mut worklist = VecDeque::new();
    worklist.push_back(entry_id);
    while let Some(bid) = worklist.pop_front() {
        let Some((mut di, mut banks)) = in_state.get(&bid).cloned() else {
            continue;
        };
        if let Some(bb) = caller.blocks.iter().find(|b| b.id == bid) {
            for inst in &bb.insts {
                apply_inst(inst, &mut di, &mut banks);
            }
        }
        let next_out = (di, banks);
        if out_state.get(&bid) == Some(&next_out) {
            continue;
        }
        out_state.insert(bid, next_out.clone());
        for &succ in cfg.succs(bid) {
            let changed = match in_state.get_mut(&succ) {
                None => {
                    in_state.insert(succ, next_out.clone());
                    true
                }
                Some((s_di, s_banks)) => {
                    let new_di = *s_di && next_out.0;
                    let new_banks: BTreeSet<String> =
                        s_banks.intersection(&next_out.1).cloned().collect();
                    if new_di != *s_di || new_banks != *s_banks {
                        *s_di = new_di;
                        *s_banks = new_banks;
                        true
                    } else {
                        false
                    }
                }
            };
            if changed {
                worklist.push_back(succ);
            }
        }
    }

    let Some((mut di, mut banks)) = in_state.get(&caller_bb_id).cloned() else {
        return false;
    };
    if let Some(bb) = caller.blocks.iter().find(|b| b.id == caller_bb_id) {
        for inst in bb.insts.iter().take(call_idx) {
            apply_inst(inst, &mut di, &mut banks);
        }
    }
    let active_vec: Vec<String> = banks.into_iter().collect();
    (!callee.requires_di || di) && banks_satisfy(&active_vec, &callee.requires_banks)
}

/// Counts non-trivial MIR instructions in `f`, excluding zero-cost bookkeeping ops
/// (`ConstInt`, `ConstBool`, `Phi`, `FieldAddr`, and parameter `LoadLocal`s) that fold into
/// operands or addressing modes on 16/32-bit targets (#1008).
fn fn_non_trivial_inst_count(f: &IrFunction) -> usize {
    f.blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .filter(|i| match i {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::Phi { .. }
                    | IrInst::FieldAddr { .. } => false,
                    IrInst::LoadLocal { slot, .. } if (*slot as usize) < f.param_count => false,
                    _ => true,
                })
                .count()
        })
        .sum()
}

fn is_callee_basically_inlineable(
    program: &IrProgram,
    callee: &IrFunction,
    addr_taken: &HashSet<u32>,
    machine_fns: &HashSet<u32>,
    isr_roots: &HashSet<u32>,
    policy: &InlinePolicy,
    cost_model: &dyn TargetCostModel,
) -> bool {
    if policy.explicit_only && callee.inline_hint != InlineHint::Always {
        return false;
    }
    let callee_is_leaf = is_leaf_fn_with(callee, cost_model);
    let callee_cost = fn_inst_cost_with(callee, cost_model);
    let is_wide_target = policy.max_tiny_leaf_insts >= 10;
    let pub_hot_leaf_ok = (callee.is_hot || has_inline_asm(callee) || is_wide_target)
        && callee_is_leaf
        && callee_cost <= 24;
    // On wide 16/32-bit targets, explicitly `#[hot]` cross-module `pub fn` helpers (both
    // leaf and small/medium non-leaf, e.g. `Mmu::read_u8` or `Cpu6502::fetch_u8`) may inline
    // into Speed callers while preserving their standalone exported symbol until DCE (#1008).
    let pub_hot_helper_ok = callee.is_hot
        && is_wide_target
        && callee_cost
            <= if callee_is_leaf {
                policy.max_hot_leaf_helper_insts
            } else {
                policy.max_hot_nonleaf_helper_insts
            };
    !(callee.blocks.is_empty()
        || callee.inline_hint == InlineHint::Never
        || (callee.is_pub
            && callee.inline_hint != InlineHint::Always
            && !pub_hot_leaf_ok
            && !pub_hot_helper_ok)
        || callee.export_name.is_some()
        || callee.name == "main"
        || callee.is_test
        || callee.interrupt_source.is_some()
        || isr_roots.contains(&callee.id)
        || callee.isr_using.is_some()
        || (callee.is_reentrant && callee.inline_hint != InlineHint::Always)
        || addr_taken.contains(&callee.id)
        || machine_fns.contains(&callee.id)
        || callee.locals.len() < callee.param_count
        || has_uninlineable_inst(callee)
        || callee.cycle_budget.is_some()
        || callee.mock_target.is_some()
        || extern_requires_bank_or_di(program, callee))
}

#[allow(clippy::too_many_arguments)]
fn callee_has_inlineable_call(
    program: &IrProgram,
    callee: &IrFunction,
    call_counts: &[usize],
    snapshots: &[IrFunction],
    addr_taken: &HashSet<u32>,
    machine_fns: &HashSet<u32>,
    isr_roots: &HashSet<u32>,
    callees: &[HashSet<usize>],
    policy: &InlinePolicy,
    cost_model: &dyn TargetCostModel,
) -> bool {
    callee.blocks.iter().any(|bb| {
        bb.insts.iter().enumerate().any(|(ii, inst)| {
            if let IrInst::Call { func, args, .. } = inst
                && let Some(sub) = snapshots.get(*func as usize)
                && sub.id != callee.id
                && args.len() == sub.param_count
                && is_callee_basically_inlineable(
                    program,
                    sub,
                    addr_taken,
                    machine_fns,
                    isr_roots,
                    policy,
                    cost_model,
                )
                && caller_satisfies_callee_bank_di(callee, bb.id, ii, sub)
                && !can_reach(sub.id as usize, callee.id as usize, callees)
            {
                let sub_cost = fn_inst_cost_with(sub, cost_model);
                let sub_leaf = is_leaf_fn_with(sub, cost_model);
                let sub_calls = call_counts.get(*func as usize).copied().unwrap_or(0);
                (sub_calls == 1 && sub_cost <= policy.max_hot_single_caller_insts)
                    || (sub_leaf && sub_cost <= policy.max_hot_leaf_helper_insts)
                    || (!sub_leaf && sub_cost <= policy.max_hot_nonleaf_helper_insts)
            } else {
                false
            }
        })
    })
}

/// Returns `true` when `callee` is a tiny single-block tail-forwarding wrapper around a single
/// `Call` or `ExternCall` (e.g. a 3–5 argument helper forwarding to an `extern "asm"` routine
/// or out-of-line callee). Inlining such wrappers replaces the outer call + spilled-arg setup
/// directly with the inner call, shrinking both code size and call overhead (#550).
/// Returns `true` when `anc` is guaranteed to be resident whenever `desc` executes:
/// `anc == desc`, `anc == Resident`, or `anc` is an ancestor `#[swap_boundary]` of `desc` (#851).
fn is_ancestor_placement(program: &IrProgram, anc: FnPlacement, desc: FnPlacement) -> bool {
    if anc == desc || anc == FnPlacement::Resident {
        return true;
    }
    match (anc, desc) {
        (FnPlacement::Boundary(amid, asid), FnPlacement::Boundary(dmid, dsid)) if amid == dmid => {
            program
                .machines
                .get(amid as usize)
                .is_some_and(|m| m.is_ancestor(asid, dsid))
        }
        _ => false,
    }
}

fn is_small_forwarding_wrapper(
    program: &IrProgram,
    callee: &IrFunction,
    callee_cost: usize,
    callee_has_inlineable: bool,
    caller_placement: FnPlacement,
    callee_placement: FnPlacement,
    placements: &[FnPlacement],
) -> bool {
    if callee.is_pub || callee.blocks.len() != 1 || callee_has_inlineable {
        return false;
    }
    let bb = &callee.blocks[0];
    let mut call_info: Option<(Option<ValueId>, Option<u32>)> = None;
    let mut extra_work = 0usize;
    for inst in &bb.insts {
        match inst {
            IrInst::Call { dst, func, .. } => {
                if call_info.is_some() {
                    return false;
                }
                call_info = Some((*dst, Some(*func)));
            }
            IrInst::ExternCall { dst, .. } => {
                if call_info.is_some() {
                    return false;
                }
                call_info = Some((*dst, None));
            }
            IrInst::CallIndirect { .. }
            | IrInst::StateDispatch { .. }
            | IrInst::StateTransition { .. } => return false,
            IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {}
            IrInst::LoadLocal { slot, .. } if (*slot as usize) < callee.param_count => {}
            _ => {
                if call_info.is_some() {
                    return false;
                }
                extra_work += 1;
            }
        }
    }
    let Some((call_dst, inner_fn_opt)) = call_info else {
        return false;
    };
    let tail_ok = match bb.term {
        Terminator::Return(None) => call_dst.is_none(),
        Terminator::Return(Some(rv)) => call_dst == Some(rv),
        _ => false,
    };
    if !tail_ok {
        return false;
    }
    if callee_placement != caller_placement {
        if !is_ancestor_placement(program, callee_placement, caller_placement) {
            return false;
        }
        if let Some(fid) = inner_fn_opt {
            let inner_pl = placements
                .get(fid as usize)
                .copied()
                .unwrap_or(FnPlacement::Resident);
            let inner_ok = is_ancestor_placement(program, inner_pl, caller_placement)
                && (inner_pl != FnPlacement::Resident
                    || program
                        .functions
                        .get(fid as usize)
                        .is_some_and(|f| f.overlay_state.is_none() && f.owner_state.is_none()));
            if !inner_ok {
                return false;
            }
        }
    }
    (callee.param_count >= 3 && extra_work <= 3 && callee_cost <= 16)
        || (callee.param_count >= 2 && extra_work == 0 && callee_cost <= 10)
}

#[allow(clippy::too_many_arguments)]
fn should_inline_site(
    program: &IrProgram,
    caller: &IrFunction,
    caller_cost: usize,
    caller_placement: FnPlacement,
    caller_bb_id: BlockId,
    caller_inst_idx: usize,
    callee: &IrFunction,
    callee_placement: FnPlacement,
    placements: &[FnPlacement],
    callee_cost: usize,
    callee_body_bytes: usize,
    callee_is_leaf: bool,
    callee_has_inlineable: bool,
    repeated_reader: bool,
    args: &[ValueId],
    call_count: usize,
    hot_call_count: usize,
    remaining_calls_to_callee: usize,
    inlined_dup_insts_so_far: usize,
    is_hot_site: bool,
    remaining_dup_budget: usize,
    addr_taken: &HashSet<u32>,
    machine_fns: &HashSet<u32>,
    isr_roots: &HashSet<u32>,
    callees: &[HashSet<usize>],
    caller_ref_vals: &HashSet<ValueId>,
    policy: &InlinePolicy,
    cost_model: &dyn TargetCostModel,
) -> bool {
    if callee.id == caller.id
        || caller.is_test
        || args.len() != callee.param_count
        || caller.locals.len() < caller.param_count
        || !is_callee_basically_inlineable(
            program,
            callee,
            addr_taken,
            machine_fns,
            isr_roots,
            policy,
            cost_model,
        )
        || !caller_satisfies_callee_bank_di(caller, caller_bb_id, caller_inst_idx, callee)
        || can_reach(callee.id as usize, caller.id as usize, callees)
        || is_in_call_cycle(callee.id as usize, callees)
    {
        return false;
    }

    if !is_ancestor_placement(program, callee_placement, caller_placement) {
        return false;
    }
    if callee_placement == FnPlacement::Resident
        && (callee.overlay_state.is_some() || callee.owner_state.is_some())
        && (caller.overlay_state != callee.overlay_state
            || caller.owner_state != callee.owner_state)
    {
        return false;
    }

    let caller_in_overlay = caller.overlay_state.is_some()
        || caller.owner_state.is_some()
        || matches!(caller_placement, FnPlacement::Boundary(_, _));
    if has_state_op(callee) && (call_count != 1 || caller_in_overlay) {
        return false;
    }

    let caller_goal = if caller.is_hot {
        OptGoal::Speed
    } else {
        program.fn_opt_goal(caller.id)
    };
    let is_wide_target = policy.max_tiny_leaf_insts >= 10;
    let effective_hot_site =
        is_hot_site || (callee.is_hot && caller_goal == OptGoal::Speed && is_wide_target);
    let is_explicit_always = callee.inline_hint == InlineHint::Always && callee_cost <= 256;
    // Small leaf / asm!-wrapper helpers (including `pub fn` helpers like `sat16` or
    // `mac_shr28_i32`) should always inline into hot Speed callers (#280): the inline body
    // is comparable to call setup and avoids caller-saved register spill cascades even in
    // large hot callers. On tight 8-bit budgets, restrict this bypass to `#[hot]` or `asm!`
    // leaves so Z80 code-size budgets (e.g. MDXNT) are preserved.
    let same_placement = callee_placement == caller_placement;
    let overlay_hot_small_leaf_ok = !caller_in_overlay
        || cost_model
            .max_overlay_hot_small_leaf_bytes(callee, same_placement, caller_goal)
            .is_some_and(|limit| callee_body_bytes <= limit);
    let is_hot_small_leaf = effective_hot_site
        && caller_goal == OptGoal::Speed
        && overlay_hot_small_leaf_ok
        && callee_is_leaf
        && callee_cost <= 24
        && (callee.is_hot || has_inline_asm(callee) || is_wide_target);
    // Small explicitly `#[hot]` non-leaf helpers (e.g. `Cpu6502::fetch_u8` calling `Mmu::read_u8`)
    // on wide 16/32-bit targets also bypass large-caller caps under `OptGoal::Speed` (#1008).
    let is_hot_small_explicit = callee.is_hot
        && caller_goal == OptGoal::Speed
        && !caller_in_overlay
        && is_wide_target
        && callee_cost <= 24;
    // Tiny leaf functions (size <= max_tiny_leaf_insts) cost no more than a call site,
    // so they always inline regardless of caller size budget (#369). Under `OptGoal::Size`
    // or across `Resident -> Overlay` boundaries, gate on the target cost model's encoded
    // byte estimate so small-MIR-count ops like `MemSet`/`MemCopy` are not duplicated as
    // large inline loops (#553). On wide 16/32-bit targets, also allow `pub fn` tiny leaves
    // (with overlay eligibility governed by `TargetCostModel`, #692) and compact multi-block
    // leaf getters (<= 6 non-trivial MIR ops, e.g. `if self.drive == 0 { a } else { b }`, #1008).
    let tiny_leaf_bytes_ok = cost_model
        .max_tiny_leaf_bytes(callee, caller_in_overlay, caller_goal)
        .is_none_or(|limit| callee_body_bytes <= limit);
    let pub_tiny_leaf_ok = is_wide_target
        && (!caller_in_overlay
            || cost_model.allow_overlay_pub_tiny_leaf(callee, same_placement, caller_goal));
    let is_compact_wide_leaf_getter = is_wide_target
        && caller_goal == OptGoal::Speed
        && !caller_in_overlay
        && callee_cost <= 18
        && fn_non_trivial_inst_count(callee) <= 6;
    let is_tiny_leaf = (!callee.is_pub || pub_tiny_leaf_ok)
        && call_count >= 1
        && callee_is_leaf
        && (callee_cost <= policy.max_tiny_leaf_insts
            || is_compact_wide_leaf_getter
            || (callee_cost <= 16 && callee_body_bytes <= cost_model.call_site_bytes(callee)))
        && tiny_leaf_bytes_ok;
    let is_forwarding_wrapper = call_count >= 1
        && is_small_forwarding_wrapper(
            program,
            callee,
            callee_cost,
            callee_has_inlineable,
            caller_placement,
            callee_placement,
            placements,
        );
    let pub_hot_wide_ok =
        callee.is_hot && is_wide_target && caller_goal == OptGoal::Speed && !caller_in_overlay;
    if callee.is_pub
        && !is_explicit_always
        && !is_hot_small_leaf
        && !is_hot_small_explicit
        && !is_tiny_leaf
        && !pub_hot_wide_ok
    {
        return false;
    }
    if caller_in_overlay
        && callee_placement != caller_placement
        && !is_tiny_leaf
        && !is_hot_small_leaf
        && !is_forwarding_wrapper
        && !is_explicit_always
    {
        return false;
    }

    let single_limit = if effective_hot_site {
        policy.max_hot_single_caller_insts
    } else {
        policy.max_single_caller_insts
    };
    let is_single_caller = !callee.is_pub && call_count == 1 && callee_cost <= single_limit;
    let eff_hot_call_count = if pub_hot_wide_ok && effective_hot_site {
        hot_call_count.max(call_count)
    } else {
        hot_call_count
    };
    let hot_dup_sites = if eff_hot_call_count == call_count {
        eff_hot_call_count.saturating_sub(1)
    } else {
        eff_hot_call_count
    };
    let net_dup_cost = if remaining_calls_to_callee <= 1 {
        0
    } else {
        callee_cost
    };
    // Under OptGoal::Speed, a call-free helper (only runtime arithmetic helpers like
    // `__aun_mul32`) called at <= 2 hot sites (`hot_dup_sites <= 1`) keeps the leaf
    // hot-helper budget so its loop IV folds cleanly (#156), while multi-site arithmetic
    // helpers (#140) remain out-of-line.
    let hot_leaf_like =
        callee_is_leaf || repeated_reader || (hot_dup_sites <= 1 && is_call_free_fn(callee));
    let hot_helper_limit = if hot_leaf_like {
        policy.max_hot_leaf_helper_insts
    } else {
        policy.max_hot_nonleaf_helper_insts
    };
    let total_dup_limit = if hot_leaf_like {
        policy.max_hot_leaf_total_dup_insts
    } else {
        policy.max_hot_nonleaf_total_dup_insts
    };
    let dup_budget_ok = if callee_is_leaf && callee_cost <= policy.max_small_hot_leaf_partial_insts
    {
        inlined_dup_insts_so_far.saturating_add(net_dup_cost) <= total_dup_limit
    } else {
        callee_cost.saturating_mul(hot_dup_sites) <= total_dup_limit
    };
    let is_hot_small = !is_single_caller
        && effective_hot_site
        && caller_goal == OptGoal::Speed
        && !caller_in_overlay
        && eff_hot_call_count >= 1
        && callee_cost <= hot_helper_limit
        && (!callee_has_inlineable || repeated_reader)
        && dup_budget_ok
        && remaining_dup_budget >= net_dup_cost;
    // Small private leaf callee where inlining all call sites eliminates the out-of-line
    // body, `ret`, and call/arg overhead for a net size win under OptGoal::Size too (#146, #158).
    // Gate on the target cost model's byte estimate so wide shifts / signed compares / MemSet
    // stay out-of-line (#553).
    let is_size_neutral_small = caller_goal == OptGoal::Size
        && !callee.is_pub
        && callee_is_leaf
        && !callee_has_inlineable
        && callee_placement == caller_placement
        && ((call_count == 2
            && callee_cost <= 12
            && callee_body_bytes <= cost_model.max_size_neutral_bytes(2))
            || (call_count == 3
                && callee_cost <= 8
                && callee_body_bytes <= cost_model.max_size_neutral_bytes(3)));
    if !is_explicit_always
        && !is_hot_small_leaf
        && !is_hot_small_explicit
        && !is_single_caller
        && !is_tiny_leaf
        && !is_forwarding_wrapper
        && !is_size_neutral_small
        && !is_hot_small
    {
        return false;
    }
    let caller_limit = if effective_hot_site || is_explicit_always {
        policy.max_hot_caller_insts_after_inline
    } else {
        policy.max_caller_insts_after_inline
    };
    if !is_explicit_always
        && !is_hot_small_leaf
        && !is_hot_small_explicit
        && !is_tiny_leaf
        && !is_forwarding_wrapper
        && (!is_single_caller || callee_cost > policy.max_single_caller_insts)
        && caller_cost + callee_cost > caller_limit
    {
        return false;
    }

    // Preserve IX-register promotion in callers that already take a `&`/`&mut` reference param
    // when the callee is medium-sized (> 20 IR insts) and operates on a different Ref target.
    let caller_has_ref = caller.locals[..caller.param_count]
        .iter()
        .any(|l| matches!(l.ty, IrType::Ref { .. }));
    if !is_explicit_always && caller_has_ref && callee_cost > policy.max_ref_mismatch_insts {
        let mut has_diff_ref = false;
        for (p_idx, arg_val) in args.iter().enumerate() {
            if matches!(callee.locals[p_idx].ty, IrType::Ref { .. })
                && !caller_ref_vals.contains(arg_val)
            {
                has_diff_ref = true;
                break;
            }
        }
        if has_diff_ref {
            return false;
        }
    }

    true
}

fn remap_inst(
    inst: &IrInst,
    val_map: &HashMap<ValueId, ValueId>,
    slot_map: &HashMap<SlotId, SlotId>,
    bb_map: &HashMap<BlockId, BlockId>,
    alloc_val: &mut dyn FnMut() -> ValueId,
    val_map_mut: &mut HashMap<ValueId, ValueId>,
) -> IrInst {
    let mut cloned = inst.clone();

    // First remap uses in-place (including Phi incoming ValueIds)
    cloned.for_each_use_mut(|v| {
        if let Some(&mapped) = val_map_mut.get(v) {
            *v = mapped;
        } else if let Some(&mapped) = val_map.get(v) {
            *v = mapped;
        }
    });

    // Remap slot IDs and Phi incoming BlockIds
    match &mut cloned {
        IrInst::LoadLocal { slot, .. }
        | IrInst::StoreLocal { slot, .. }
        | IrInst::AddrLocal { slot, .. } => {
            if let Some(&new_slot) = slot_map.get(slot) {
                *slot = new_slot;
            }
        }
        IrInst::Phi { incoming, .. } => {
            for (pred_bb, _) in incoming {
                if let Some(&new_bb) = bb_map.get(pred_bb) {
                    *pred_bb = new_bb;
                }
            }
        }
        _ => {}
    }

    // Remap defined destination ValueId (allocating if not yet pre-mapped)
    if let Some(dst) = cloned.dst_mut() {
        let orig = *dst;
        let new_v = *val_map_mut.entry(orig).or_insert_with(alloc_val);
        *dst = new_v;
    }

    cloned
}

/// Inlines `callee` at `(bb_idx, call_idx)` and returns newly created `BlockId`s.
fn inline_one_call_site(
    caller: &mut IrFunction,
    callee: &IrFunction,
    bb_idx: usize,
    call_idx: usize,
    track_caller_site: Option<u16>,
) -> Vec<BlockId> {
    let (dst_opt, args) = match &caller.blocks[bb_idx].insts[call_idx] {
        IrInst::Call { dst, args, .. } => (*dst, args.clone()),
        _ => return Vec::new(),
    };

    // 1. Allocate fresh LocalSlots in caller for all callee locals
    let mut next_slot_id: SlotId = caller.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
    let mut slot_map: HashMap<SlotId, SlotId> = HashMap::new();
    let mut param_slots: Vec<SlotId> = Vec::with_capacity(callee.param_count);
    for (idx, l) in callee.locals.iter().enumerate() {
        let new_id = next_slot_id;
        next_slot_id += 1;
        slot_map.insert(l.id, new_id);
        if idx < callee.param_count {
            param_slots.push(new_id);
        }
        caller.locals.push(LocalSlot {
            id: new_id,
            name: format!("__inl_{}_{}", callee.name, l.name),
            ty: l.ty.clone(),
            mutable: l.mutable || idx < callee.param_count,
            space: l.space.clone(),
            range: l.range,
        });
    }

    let ret_slot = match dst_opt {
        Some(_) if callee.ret_ty != IrType::Unit => {
            let sid = next_slot_id;
            caller.locals.push(LocalSlot::new(
                sid,
                format!("__inl_{}_ret", callee.name),
                callee.ret_ty.clone(),
                true,
            ));
            Some(sid)
        }
        _ => None,
    };

    // 2. Pre-allocate fresh ValueIds for all defs in callee so forward/back references resolve cleanly
    let mut next_val = caller.next_val;
    let mut val_map: HashMap<ValueId, ValueId> = HashMap::new();
    for cb in &callee.blocks {
        for inst in &cb.insts {
            if let Some(d) = inst.dst() {
                val_map.entry(d).or_insert_with(|| {
                    let nv = next_val;
                    next_val += 1;
                    nv
                });
            }
        }
    }

    // 3. Allocate fresh BlockIds for cloned callee blocks + continuation block
    let max_bb_id = caller.blocks.iter().map(|b| b.id).max().unwrap_or(0);
    let mut bb_map: HashMap<BlockId, BlockId> = HashMap::new();
    for (ci, cb) in callee.blocks.iter().enumerate() {
        bb_map.insert(cb.id, max_bb_id + 1 + ci as u32);
    }
    let cont_bb_id = max_bb_id + 1 + callee.blocks.len() as u32;
    let callee_entry_bb = bb_map[&callee.blocks[0].id];

    // 4. Split caller.blocks[bb_idx] around `call_idx`
    let pre_bb_id = caller.blocks[bb_idx].id;
    let mut tail_insts = caller.blocks[bb_idx].insts.split_off(call_idx + 1);
    caller.blocks[bb_idx].insts.pop(); // remove the Call itself
    let orig_term = std::mem::replace(
        &mut caller.blocks[bb_idx].term,
        Terminator::Goto(callee_entry_bb),
    );
    // Any caller Phi in a successor of `pre_bb_id` now receives control from `cont_bb_id`.
    let mut orig_targets = Vec::new();
    orig_term.for_each_succ(|t| orig_targets.push(t));
    for target_id in orig_targets {
        if let Some(target_bb) = caller.blocks.iter_mut().find(|b| b.id == target_id) {
            for inst in &mut target_bb.insts {
                if let IrInst::Phi { incoming, .. } = inst {
                    for (pred_bb, _) in incoming {
                        if *pred_bb == pre_bb_id {
                            *pred_bb = cont_bb_id;
                        }
                    }
                }
            }
        }
    }
    for (p_slot, arg_val) in param_slots.into_iter().zip(args.into_iter()) {
        let p_ty = callee
            .locals
            .iter()
            .find(|l| Some(&l.id) == slot_map.iter().find(|&(_, &v)| v == p_slot).map(|(k, _)| k))
            .map(|l| l.ty.clone())
            .unwrap_or(IrType::Unit);
        caller.blocks[bb_idx].insts.push(IrInst::StoreLocal {
            slot: p_slot,
            val: arg_val,
            ty: p_ty,
        });
    }

    // 5. Build cloned callee blocks
    let mut val_map_mut = val_map.clone();
    let mut alloc_val = || {
        let nv = next_val;
        next_val += 1;
        nv
    };
    let mut new_blocks = Vec::with_capacity(callee.blocks.len() + 1);
    for cb in &callee.blocks {
        let new_id = bb_map[&cb.id];
        let mut new_insts = Vec::with_capacity(cb.insts.len() + 1);
        for inst in &cb.insts {
            let mut mapped = remap_inst(
                inst,
                &val_map,
                &slot_map,
                &bb_map,
                &mut alloc_val,
                &mut val_map_mut,
            );
            if let Some(cs) = track_caller_site {
                match &mut mapped {
                    IrInst::Assert { site_id, .. } | IrInst::Panic { site_id, .. } => {
                        *site_id = cs;
                    }
                    IrInst::Call {
                        site_id: Some(sid), ..
                    } => {
                        *sid = cs;
                    }
                    _ => {}
                }
            }
            new_insts.push(mapped);
        }
        let new_term = match &cb.term {
            Terminator::Unreachable => Terminator::Unreachable,
            Terminator::Goto(t) => Terminator::Goto(bb_map[t]),
            Terminator::Branch {
                cond,
                then_bb,
                else_bb,
            } => Terminator::Branch {
                cond: *val_map_mut.get(cond).unwrap_or(cond),
                then_bb: bb_map[then_bb],
                else_bb: bb_map[else_bb],
            },
            Terminator::Switch(sw) => Terminator::Switch(Box::new(crate::SwitchTerm {
                discr: *val_map_mut.get(&sw.discr).unwrap_or(&sw.discr),
                ty: sw.ty.clone(),
                cases: sw.cases.iter().map(|&(c, t)| (c, bb_map[&t])).collect(),
                default_bb: bb_map[&sw.default_bb],
            })),
            Terminator::Return(ret_val) => {
                if let (Some(rs), Some(rv)) = (ret_slot, ret_val) {
                    let mapped_rv = *val_map_mut.get(rv).unwrap_or(rv);
                    new_insts.push(IrInst::StoreLocal {
                        slot: rs,
                        val: mapped_rv,
                        ty: callee.ret_ty.clone(),
                    });
                }
                Terminator::Goto(cont_bb_id)
            }
        };
        new_blocks.push(crate::BasicBlock {
            id: new_id,
            insts: new_insts,
            term: new_term,
        });
    }

    // 6. Continuation block receives optional return value load + caller tail instructions
    let mut cont_insts = Vec::with_capacity(tail_insts.len() + 1);
    if let Some(d) = dst_opt
        && let Some(rs) = ret_slot
    {
        cont_insts.push(IrInst::LoadLocal {
            dst: d,
            slot: rs,
            ty: callee.ret_ty.clone(),
        });
    }
    cont_insts.append(&mut tail_insts);
    new_blocks.push(crate::BasicBlock {
        id: cont_bb_id,
        insts: cont_insts,
        term: orig_term,
    });

    let added_bb_ids: Vec<BlockId> = new_blocks.iter().map(|b| b.id).collect();
    caller.next_val = next_val;
    caller.blocks.extend(new_blocks);
    for (&old_bb, &bound) in &callee.loop_bounds {
        if let Some(&new_bb) = bb_map.get(&old_bb) {
            caller.loop_bounds.entry(new_bb).or_insert(bound);
        }
    }
    for (&old_bb, &hint) in &callee.branch_hints {
        if let Some(&new_bb) = bb_map.get(&old_bb) {
            caller.branch_hints.entry(new_bb).or_insert(hint);
        }
    }
    for (&old_bb, &pct) in &callee.unroll_hints {
        if let Some(&new_bb) = bb_map.get(&old_bb) {
            caller.unroll_hints.entry(new_bb).or_insert(pct);
        }
    }
    added_bb_ids
}

/// Runs bounded single-caller, tiny-leaf, and loop-hot small-helper inlining over `program`,
/// then cleans up modified callers and eliminates unreferenced internal callees.
pub fn inline_functions(program: &mut IrProgram, cfg: &OptConfig) -> bool {
    let default_model = DefaultCostModel::from_config(cfg);
    inline_functions_with_cost_model(program, cfg, &default_model)
}

/// Runs [`inline_functions`] with an explicit target-specific [`TargetCostModel`] (#553).
pub fn inline_functions_with_cost_model(
    program: &mut IrProgram,
    cfg: &OptConfig,
    cost_model: &dyn TargetCostModel,
) -> bool {
    inline_functions_with_cost_model_impl(program, cfg, cost_model, false, 0).0
}

/// Persistent-SSA variant of [`inline_functions_with_cost_model`]: keeps modified callers in
/// SSA form without intermediate `destruct_ssa` / `mem2reg` round-trips.
pub(crate) fn inline_functions_in_ssa_with_cost_model(
    program: &mut IrProgram,
    cfg: &OptConfig,
    cost_model: &dyn TargetCostModel,
) -> bool {
    inline_functions_with_cost_model_impl(program, cfg, cost_model, true, 0).0
}

/// Post-overlay-clone inliner (#968): considers only newly cloned `__ovlclone_*` callees
/// (`callee_idx >= first_clone_idx`) for same-boundary single-caller / small-leaf inlining,
/// returning the set of modified caller function indices.
pub(crate) fn inline_cloned_callees_with_cost_model(
    program: &mut IrProgram,
    cfg: &OptConfig,
    cost_model: &dyn TargetCostModel,
    first_clone_idx: usize,
) -> HashSet<usize> {
    inline_functions_with_cost_model_impl(program, cfg, cost_model, false, first_clone_idx).1
}

fn inline_functions_with_cost_model_impl(
    program: &mut IrProgram,
    cfg: &OptConfig,
    cost_model: &dyn TargetCostModel,
    keep_ssa: bool,
    min_callee_idx: usize,
) -> (bool, HashSet<usize>) {
    let (addr_taken, machine_fns) = collect_addr_taken_and_machine_fns(program);
    let isr_roots: HashSet<u32> = program
        .functions
        .iter()
        .filter(|f| program.is_isr_root(f))
        .map(|f| f.id)
        .collect();
    let policy = &cfg.inline_policy;
    let initial_program_insts: usize = program
        .functions
        .iter()
        .map(|f| fn_inst_cost_with(f, cost_model))
        .sum();
    let mut remaining_dup_budget: usize = (initial_program_insts / 5).max(340);
    let mut any_changed = false;
    let mut all_modified_callers: HashSet<usize> = HashSet::new();
    let mut inlined_callees: HashSet<u32> = HashSet::new();

    // Phase 3 Stage A: Cluster-local parallel inlining when `--cluster-opt` is active.
    let cluster_mode = crate::cluster::active_cluster_opt_mode();
    if min_callee_idx == 0
        && cluster_mode != crate::cluster::ClusterOptMode::Off
        && policy.max_inline_rounds > 0
    {
        let plan = crate::cluster::partition_program(program);
        if crate::cluster::should_use_cluster_opt(
            cluster_mode,
            program.functions.len(),
            plan.clusters.len(),
        ) {
            crate::timings::note(|| format!("ir::inline_cluster_local: {}", plan.summary_line()));
            let (changed, spent) = cluster_inline::run_cluster_local_inlining(
                program,
                &plan,
                cfg,
                cost_model,
                &addr_taken,
                &machine_fns,
                &isr_roots,
                remaining_dup_budget,
                &mut inlined_callees,
                keep_ssa,
            );
            any_changed |= changed;
            remaining_dup_budget = remaining_dup_budget.saturating_sub(spent);
        }
    }

    for _round in 0..policy.max_inline_rounds {
        let mut round_changed = false;
        let call_counts = count_direct_calls(program);
        let mut hot_info = compute_loop_hot_info(program);
        let hot_call_counts = count_hot_direct_calls(program, &hot_info);
        let snapshots: Vec<IrFunction> = program.functions.clone();
        let repeated_readers = repeated_readers::find(program, policy);
        let placements = compute_fn_placements(program, &addr_taken, &isr_roots);
        let n = program.functions.len();
        let snapshot_metrics: Vec<(usize, usize, bool, bool)> =
            crate::parallel::par_map_indexed(&snapshots, |_, s| {
                let cost = fn_inst_cost_with(s, cost_model);
                let body_bytes = cost_model.fn_body_bytes(s);
                let is_leaf = is_leaf_fn_with(s, cost_model);
                let has_inlineable = callee_has_inlineable_call(
                    program,
                    s,
                    &call_counts,
                    &snapshots,
                    &addr_taken,
                    &machine_fns,
                    &isr_roots,
                    &hot_info.callees,
                    policy,
                    cost_model,
                );
                (cost, body_bytes, is_leaf, has_inlineable)
            });
        let snapshot_costs: Vec<usize> = snapshot_metrics.iter().map(|m| m.0).collect();
        let snapshot_body_bytes: Vec<usize> = snapshot_metrics.iter().map(|m| m.1).collect();
        let snapshot_is_leaf: Vec<bool> = snapshot_metrics.iter().map(|m| m.2).collect();
        let snapshot_has_inlineable_call: Vec<bool> =
            snapshot_metrics.iter().map(|m| m.3).collect();
        let mut remaining_calls: Vec<usize> = call_counts.clone();
        let mut inlined_dup_insts: Vec<usize> = vec![0usize; n];
        let mut caller_ref_vals: Vec<HashSet<ValueId>> =
            crate::parallel::par_map_indexed(&program.functions, |_, f| {
                caller_ref_param_origin_slots(f)
            });
        let mut modified_callers: Vec<bool> = vec![false; n];

        // Track direct callers of each callee so only affected callers are re-scanned
        // when a callee's remaining call count or duplication budget changes.
        let mut callers_of: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (caller_idx, f) in program.functions.iter().enumerate() {
            let mut seen = HashSet::new();
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::Call { func, .. } = inst {
                        let callee_idx = *func as usize;
                        if callee_idx < n && callee_idx != caller_idx && seen.insert(callee_idx) {
                            callers_of[callee_idx].push(caller_idx);
                        }
                    }
                }
            }
        }

        type PriorityKey = (
            bool,
            bool,
            usize,
            usize,
            std::cmp::Reverse<usize>,
            usize,
            usize,
            usize,
        );
        type InlineCandidate = (PriorityKey, usize, usize, usize, usize, bool, usize);

        let compute_caller_best = |program: &IrProgram,
                                   caller_idx: usize,
                                   caller_fn: &IrFunction,
                                   hot_info: &LoopHotInfo,
                                   remaining_calls: &[usize],
                                   inlined_dup_insts: &[usize],
                                   remaining_dup_budget: usize,
                                   caller_ref_set: &HashSet<ValueId>|
         -> Option<InlineCandidate> {
            if caller_fn.blocks.is_empty() {
                return None;
            }
            let caller_cost = fn_inst_cost_with(caller_fn, cost_model);
            let cold = crate::cfg::hinted_cold_blocks(caller_fn);
            let mut best: Option<InlineCandidate> = None;
            for (bi, bb) in caller_fn.blocks.iter().enumerate() {
                let is_hot_site = hot_info.loop_bbs[caller_idx].contains(&bb.id)
                    || hot_info.loop_hot_fns[caller_idx];
                let site_bb_depth = hot_info.loop_depth[caller_idx]
                    .get(&bb.id)
                    .copied()
                    .unwrap_or(0);
                let site_depth = site_bb_depth + usize::from(hot_info.loop_hot_fns[caller_idx]);
                for (ii, inst) in bb.insts.iter().enumerate() {
                    let IrInst::Call { func, args, .. } = inst else {
                        continue;
                    };
                    let callee_idx = *func as usize;
                    if callee_idx >= n || callee_idx == caller_idx || callee_idx < min_callee_idx {
                        continue;
                    }
                    let callee = &snapshots[callee_idx];
                    let caller_snap = &snapshots[caller_idx];
                    // Layout runs after inlining. Preserve both the execution
                    // space and recursive placement of any remaining calls.
                    if let Some(ref space) = callee.space
                        && (caller_snap.space.as_ref() != Some(space)
                            || (callee.space_recursive && !caller_snap.space_recursive))
                    {
                        continue;
                    }
                    // Preserve per-function `#[allow_regs(...)]` overrides across inlining.
                    if !callee.allow_regs.is_empty() && caller_snap.allow_regs != callee.allow_regs
                    {
                        continue;
                    }
                    // Avoid auto-inlining a loop-containing callee into a loop-containing
                    // caller (#293): merging two independent loop register sets inflates
                    // cross-block register pressure and spills both loops to RAM.
                    if !hot_info.loop_bbs[caller_idx].is_empty()
                        && !hot_info.loop_bbs[callee_idx].is_empty()
                        && callee.inline_hint != InlineHint::Always
                    {
                        continue;
                    }
                    let callee_cost = snapshot_costs[callee_idx];
                    let callee_is_leaf = snapshot_is_leaf[callee_idx];
                    let count = call_counts[callee_idx];
                    let hot_count = hot_call_counts[callee_idx];
                    // Avoid growing a cold path inside a hot caller. Keep tiny
                    // leaves and explicit requests eligible under the usual budgets.
                    if cold.contains(&bb.id)
                        && callee.inline_hint == InlineHint::Auto
                        && !(callee_is_leaf && callee_cost <= policy.max_tiny_leaf_insts)
                    {
                        continue;
                    }
                    if !should_inline_site(
                        program,
                        caller_fn,
                        caller_cost,
                        placements[caller_idx],
                        bb.id,
                        ii,
                        callee,
                        placements[callee_idx],
                        &placements,
                        callee_cost,
                        snapshot_body_bytes[callee_idx],
                        callee_is_leaf,
                        snapshot_has_inlineable_call[callee_idx],
                        repeated_readers.contains(&(caller_idx, callee_idx)),
                        args,
                        count,
                        hot_count,
                        remaining_calls[callee_idx],
                        inlined_dup_insts[callee_idx],
                        is_hot_site,
                        remaining_dup_budget,
                        &addr_taken,
                        &machine_fns,
                        &isr_roots,
                        &hot_info.callees,
                        caller_ref_set,
                        policy,
                        cost_model,
                    ) {
                        continue;
                    }
                    let hot_dup_sites = if count == 1 {
                        0
                    } else if hot_count == count {
                        hot_count.saturating_sub(1)
                    } else {
                        hot_count
                    };
                    let key: PriorityKey = (
                        !repeated_readers.contains(&(caller_idx, callee_idx)),
                        !callee_is_leaf,
                        callee_cost,
                        hot_dup_sites,
                        std::cmp::Reverse(site_depth),
                        caller_idx,
                        bi,
                        ii,
                    );
                    if best.as_ref().is_none_or(|(bk, ..)| key < *bk) {
                        best = Some((
                            key,
                            caller_idx,
                            bi,
                            ii,
                            callee_idx,
                            is_hot_site,
                            site_bb_depth,
                        ));
                    }
                }
            }
            best
        };

        let mut caller_best: Vec<Option<InlineCandidate>> =
            crate::parallel::par_map_indexed(&program.functions, |caller_idx, caller_fn| {
                compute_caller_best(
                    program,
                    caller_idx,
                    caller_fn,
                    &hot_info,
                    &remaining_calls,
                    &inlined_dup_insts,
                    remaining_dup_budget,
                    &caller_ref_vals[caller_idx],
                )
            });
        let mut dirty_flags = vec![false; n];
        let mut dirty_list: Vec<usize> = Vec::new();

        loop {
            let mut best: Option<InlineCandidate> = None;
            for cand in caller_best.iter().flatten() {
                if best.as_ref().is_none_or(|b| cand.0 < b.0) {
                    best = Some(*cand);
                }
            }

            let Some((_, caller_idx, bi, ii, callee_idx, was_hot_site, site_bb_depth)) = best
            else {
                break;
            };
            let callee = &snapshots[callee_idx];
            let callee_cost = snapshot_costs[callee_idx];
            let count = call_counts[callee_idx];
            let prev_budget = remaining_dup_budget;
            remaining_calls[callee_idx] = remaining_calls[callee_idx].saturating_sub(1);
            if count != 1
                && callee_cost > policy.max_tiny_leaf_insts
                && callee.inline_hint != InlineHint::Always
                && remaining_calls[callee_idx] > 0
            {
                remaining_dup_budget = remaining_dup_budget.saturating_sub(callee_cost);
                inlined_dup_insts[callee_idx] += callee_cost;
            }
            inlined_callees.insert(callee.id);
            let track_caller_site = if callee.track_caller {
                match program.functions[caller_idx].blocks[bi].insts[ii] {
                    IrInst::Call { site_id, .. } => site_id,
                    _ => None,
                }
            } else {
                None
            };
            let added_bbs = inline_one_call_site(
                &mut program.functions[caller_idx],
                callee,
                bi,
                ii,
                track_caller_site,
            );
            // Any calls copied from `callee` into `caller_idx` now have `caller_idx` as a caller.
            for bb in &callee.blocks {
                for inst in &bb.insts {
                    if let IrInst::Call { func, .. } = inst {
                        let sub_callee = *func as usize;
                        if sub_callee < n
                            && sub_callee != caller_idx
                            && !callers_of[sub_callee].contains(&caller_idx)
                        {
                            callers_of[sub_callee].push(caller_idx);
                        }
                    }
                }
            }
            if was_hot_site {
                hot_info.loop_bbs[caller_idx].extend(added_bbs.iter().copied());
            }
            if site_bb_depth > 0 {
                for bb_id in added_bbs {
                    hot_info.loop_depth[caller_idx]
                        .entry(bb_id)
                        .or_insert(site_bb_depth);
                }
            }
            caller_ref_vals[caller_idx] =
                caller_ref_param_origin_slots(&program.functions[caller_idx]);
            modified_callers[caller_idx] = true;
            round_changed = true;
            any_changed = true;

            dirty_list.clear();
            let mut mark_dirty = |c: usize| {
                if !dirty_flags[c] {
                    dirty_flags[c] = true;
                    dirty_list.push(c);
                }
            };
            mark_dirty(caller_idx);
            for &c in &callers_of[callee_idx] {
                mark_dirty(c);
            }
            if remaining_dup_budget < prev_budget {
                for (c, cand) in caller_best.iter().enumerate() {
                    if let Some(&(_, _, _, _, cand_callee, _, _)) = cand.as_ref()
                        && snapshot_costs[cand_callee] > remaining_dup_budget
                    {
                        mark_dirty(c);
                    }
                }
            }
            for &c in &dirty_list {
                dirty_flags[c] = false;
                caller_best[c] = compute_caller_best(
                    program,
                    c,
                    &program.functions[c],
                    &hot_info,
                    &remaining_calls,
                    &inlined_dup_insts,
                    remaining_dup_budget,
                    &caller_ref_vals[c],
                );
            }
        }

        for (caller_idx, &modified) in modified_callers.iter().enumerate() {
            if modified {
                all_modified_callers.insert(caller_idx);
            }
        }
        let goal = program.opt_goal;
        crate::parallel::par_for_each_mut_vec(&mut program.functions, |caller_idx, func| {
            if modified_callers[caller_idx] {
                let fn_goal = func.opt_goal.unwrap_or(goal);
                if keep_ssa {
                    opt::optimize_function_in_ssa_for_goal(func, cfg, fn_goal);
                } else {
                    opt::optimize_function_for_goal(func, cfg, fn_goal);
                }
            }
        });

        // Recompute call counts and clear dead non-public helpers whose callers were all inlined.
        let remaining_calls = count_direct_calls(program);
        for f in &mut program.functions {
            if inlined_callees.contains(&f.id)
                && !f.blocks.is_empty()
                && !f.is_pub
                && f.export_name.is_none()
                && f.name != "main"
                && !f.is_test
                && f.interrupt_source.is_none()
                && !isr_roots.contains(&f.id)
                && !addr_taken.contains(&f.id)
                && !machine_fns.contains(&f.id)
                && remaining_calls[f.id as usize] == 0
            {
                f.blocks.clear();
                f.locals.clear();
                f.param_count = 0;
                f.next_val = 0;
                round_changed = true;
                any_changed = true;
            }
        }

        if !round_changed {
            break;
        }
    }

    (any_changed, all_modified_callers)
}

#[cfg(test)]
mod tests;
