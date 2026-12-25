//! Compute mutually exclusive code ownership after optimization. An active
//! caller must never have its return address replaced by a transition.
use super::*;

/// Return the unique boundary owning each function, or None for resident code.
/// State dispatch and hook edges enter their own boundary. Ordinary calls
/// propagate the caller's ownership, including to private transitive helpers.
pub fn overlay_owners(program: &IrProgram, graph: &[Vec<usize>]) -> Vec<Option<(u32, u8)>> {
    let (taken, _) = collect_addr_taken_and_machine_fns(program);
    let hook = program
        .target
        .as_ref()
        .and_then(|t| t.on_swap_fn.as_deref());
    let mut resident: HashSet<u32> = taken;
    for f in &program.functions {
        if f.name == "main"
            || program.entry_fn == Some(f.id)
            || program.pre_init_fn == Some(f.id)
            || program.is_isr_root(f)
            || f.export_name.is_some()
            || Some(f.name.as_str()) == hook
            || program.fn_cold.contains(&f.id)
        {
            resident.insert(f.id);
        }
    }
    // Only propagate the may-swap property backwards. Calling an ordinary
    // resident helper does not require the caller to be resident.
    let mut swaps: Vec<bool> = program
        .functions
        .iter()
        .map(|f| {
            f.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(
                    i,
                    IrInst::StateTransition { .. } | IrInst::StateDispatch { .. }
                )
            })
        })
        .collect();
    loop {
        let mut changed = false;
        for (i, edges) in graph.iter().enumerate() {
            if !swaps[i] && edges.iter().any(|&v| swaps[v]) {
                swaps[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (i, &may_swap) in swaps.iter().enumerate() {
        if may_swap {
            resident.insert(i as u32);
        }
    }
    // Direct calls (including initial on_enter calls from Machine::new)
    // cannot assume an image was loaded by the state dispatcher.
    let mut owners = vec![None; program.functions.len()];
    let mut queue = std::collections::VecDeque::new();
    for f in &program.functions {
        let owner = if resident.contains(&f.id) {
            FnPlacement::Resident
        } else if f.owner_state.is_some() {
            to_boundary_owner(program, f.owner_state)
        } else {
            continue;
        };
        owners[f.id as usize] = Some(owner);
        queue.push_back(f.id as usize);
    }
    while let Some(i) = queue.pop_front() {
        let from = owners[i].unwrap();
        for inst in program.functions[i].blocks.iter().flat_map(|b| &b.insts) {
            if let IrInst::Call { func, .. } = inst {
                let j = *func as usize;
                let new = match owners[j] {
                    None => from,
                    Some(old) if old == from => from,
                    _ => FnPlacement::Resident,
                };
                if owners[j] != Some(new) {
                    owners[j] = Some(new);
                    queue.push_back(j);
                }
            }
        }
    }
    owners
        .into_iter()
        .map(|o| match o {
            Some(FnPlacement::Boundary(m, s)) => Some((m, s)),
            _ => None,
        })
        .collect()
}
