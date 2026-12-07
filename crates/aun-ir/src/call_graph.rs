//! Whole-program call-graph construction, reachability, and ISR-shared `#[reentrant]`
//! helper cloning shared across static-frame (*Uchiguri*) backends.
use crate::*;
use std::collections::{BTreeMap, HashMap, HashSet};

/// Builds a conservative whole-program call graph over `program.functions` indices.
///
/// Includes direct `Call`, `CallIndirect` (all address-taken functions), `StateTransition`
/// (`on_enter`/`on_exit` hooks and target overlay swap/load hooks), and `StateDispatch` methods.
pub fn build_call_graph(program: &IrProgram) -> Vec<Vec<usize>> {
    let n = program.functions.len();
    let mut addr_taken_fns: Vec<usize> = Vec::new();
    let mut addr_taken_seen = HashSet::new();
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrFn {
                    target: IrFnTarget::Fn(fid),
                    ..
                } = inst
                {
                    let c = *fid as usize;
                    if c < n && addr_taken_seen.insert(c) {
                        addr_taken_fns.push(c);
                    }
                }
            }
        }
    }
    let mut callees: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, f) in program.functions.iter().enumerate() {
        let mut seen = HashSet::new();
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Call { func, .. } => {
                        let c = *func as usize;
                        if c < n && seen.insert(c) {
                            callees[i].push(c);
                        }
                    }
                    IrInst::CallIndirect { .. } => {
                        for &c in &addr_taken_fns {
                            if c != i && seen.insert(c) {
                                callees[i].push(c);
                            }
                        }
                    }
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        let mdef = &program.machines[*machine_id as usize];
                        for anc in mdef.ancestors(*to_state) {
                            let below_lca = from_state.is_none_or(|from| {
                                let lca = mdef.lca(from, *to_state);
                                lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc))
                            });
                            if below_lca && let Some(enter_fn) = mdef.states[anc as usize].on_enter
                            {
                                let c = enter_fn as usize;
                                if c < n && seen.insert(c) {
                                    callees[i].push(c);
                                }
                            }
                        }
                        if let Some(from) = from_state {
                            let lca = mdef.lca(*from, *to_state);
                            for anc in mdef.ancestors(*from) {
                                let below_lca =
                                    lca.is_none_or(|l| anc != l && mdef.is_ancestor(l, anc));
                                if below_lca
                                    && let Some(exit_fn) = mdef.states[anc as usize].on_exit
                                {
                                    let c = exit_fn as usize;
                                    if c < n && seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        } else {
                            for st in &mdef.states {
                                if let Some(exit_fn) = st.on_exit {
                                    let c = exit_fn as usize;
                                    if c < n && seen.insert(c) {
                                        callees[i].push(c);
                                    }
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
                                if !f.is_test && hook_names.contains(f.name.as_str()) {
                                    let c = f.id as usize;
                                    if c < n && seen.insert(c) {
                                        callees[i].push(c);
                                    }
                                }
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        let mdef = &program.machines[*machine_id as usize];
                        for st in &mdef.states {
                            if let Some(&fid) = st.methods.get(method) {
                                let c = fid as usize;
                                if c < n && seen.insert(c) {
                                    callees[i].push(c);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    callees
}

/// DFS reachability helper over a call graph built by [`build_call_graph`].
pub fn mark_reachable(u: usize, callees: &[Vec<usize>], flags: &mut [bool]) {
    if flags[u] {
        return;
    }
    flags[u] = true;
    for &v in &callees[u] {
        mark_reachable(v, callees, flags);
    }
}

/// Auto-clones non-recursive `#[reentrant]` helpers shared between main/pub execution and an ISR
/// priority group (or across distinct ISR priority groups) into private per-ISR copies so each
/// context receives isolated static *Uchiguri* RAM frames without hardware stack spilling.
pub fn split_isr_shared_reentrant_fns(program: &mut IrProgram) {
    let n = program.functions.len();
    if n == 0 {
        return;
    }
    let callees = build_call_graph(program);
    let mut main_reachable = vec![false; n];
    let mut isr_groups: BTreeMap<u8, Vec<bool>> = BTreeMap::new();
    for (i, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        if let Some(prio) = program.isr_priority(f) {
            let flags = isr_groups.entry(prio).or_insert_with(|| vec![false; n]);
            mark_reachable(i, &callees, flags);
        } else if f.name == "main" || f.is_pub || f.export_name.is_some() {
            mark_reachable(i, &callees, &mut main_reachable);
        }
    }
    if isr_groups.is_empty() {
        return;
    }

    // Mark functions participating in recursive call cycles (cloning cannot eliminate true recursion).
    let mut in_cycle = vec![false; n];
    for start in 0..n {
        let mut seen = vec![false; n];
        let mut stack = callees[start].clone();
        while let Some(cur) = stack.pop() {
            if cur == start {
                in_cycle[start] = true;
                break;
            }
            if !seen[cur] {
                seen[cur] = true;
                stack.extend(&callees[cur]);
            }
        }
    }

    let prios: Vec<u8> = isr_groups.keys().copied().collect();
    for (idx, prio) in prios.iter().enumerate() {
        let group_reach = &isr_groups[prio];
        let mut clone_map: HashMap<u32, u32> = HashMap::new();
        for i in 0..n {
            let f = &program.functions[i];
            if !group_reach[i] || f.is_test || f.blocks.is_empty() || !f.is_reentrant || in_cycle[i]
            {
                continue;
            }
            let shared_with_other = main_reachable[i]
                || prios[..idx]
                    .iter()
                    .any(|p| isr_groups[p].get(i).copied().unwrap_or(false));
            if !shared_with_other {
                continue;
            }
            let orig_id = f.id;
            let clone_id = program.functions.len() as u32;
            let mut cloned = f.clone();
            cloned.id = clone_id;
            cloned.name = format!("{}__isr_p{prio}", f.name);
            cloned.is_pub = false;
            cloned.is_reentrant = false;
            cloned.interrupt_source = None;
            program.functions.push(cloned);
            clone_map.insert(orig_id, clone_id);
        }
        if clone_map.is_empty() {
            continue;
        }
        let mut rewrite_targets: Vec<usize> = Vec::new();
        for (i, _) in program.functions[..n].iter().enumerate() {
            if group_reach[i]
                && !main_reachable[i]
                && !clone_map.contains_key(&(i as u32))
                && prios
                    .iter()
                    .all(|p| p == prio || !isr_groups[p].get(i).copied().unwrap_or(false))
            {
                rewrite_targets.push(i);
            }
        }
        for &cid in clone_map.values() {
            rewrite_targets.push(cid as usize);
        }
        for fi in rewrite_targets {
            for bb in &mut program.functions[fi].blocks {
                for inst in &mut bb.insts {
                    if let IrInst::Call { func, .. } = inst
                        && let Some(&mapped) = clone_map.get(func)
                    {
                        *func = mapped;
                    }
                }
            }
        }
    }
}
