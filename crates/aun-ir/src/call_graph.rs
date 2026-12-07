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

/// Validates that no function is reachable from both `main_roots` and any ISR root,
/// or from two distinct ISR roots, after [`split_isr_shared_reentrant_fns`] has run.
///
/// Static-frame (*Uchiguri*) backends must call this before laying out frames so
/// interrupt preemption cannot silently corrupt a shared static frame.
pub fn validate_disjoint_isr_reachability(
    program: &IrProgram,
    callees: &[Vec<usize>],
    main_roots: &[usize],
    isr_roots: &[usize],
) -> Result<(), String> {
    let n = program.functions.len();
    if n == 0 || isr_roots.is_empty() {
        return Ok(());
    }
    let mut main_reach = vec![false; n];
    for &r in main_roots {
        if r < n {
            mark_reachable(r, callees, &mut main_reach);
        }
    }
    let mut isr_reaches: Vec<Vec<bool>> = Vec::with_capacity(isr_roots.len());
    for &r in isr_roots {
        let mut flags = vec![false; n];
        if r < n {
            mark_reachable(r, callees, &mut flags);
        }
        isr_reaches.push(flags);
    }
    for i in 0..n {
        if program.functions[i].is_test || program.functions[i].blocks.is_empty() {
            continue;
        }
        let isr_count = isr_reaches.iter().filter(|f| f[i]).count();
        if main_reach[i] && isr_count > 0 {
            return Err(format!(
                "re-entrancy hazard: function `{}` is reachable from both `main` and an ISR (mark non-recursive helpers `#[reentrant]` so they can be cloned)",
                program.functions[i].name
            ));
        }
        if isr_count >= 2 {
            return Err(format!(
                "re-entrancy hazard: function `{}` is reachable from multiple ISRs",
                program.functions[i].name
            ));
        }
    }
    Ok(())
}

/// Sound DAG-aware single-space *Uchiguri* call-tree frame placement (`m68k`, `i8086`).
///
/// Always propagates `eff_base + fn_ram_size[fn_idx]` to callees so diamond call graphs
/// never allow children to overlap a parent whose base was raised on an earlier path.
#[allow(clippy::too_many_arguments)]
pub fn place_single_space_tree(
    fn_idx: usize,
    callees: &[Vec<usize>],
    fn_ram_size: &[u32],
    cur_ram: u32,
    ram_limit: u32,
    align: u32,
    call_stack_bytes: u32,
    arch_label: &str,
    fn_ram_base: &mut [Option<u32>],
    ram_peak: &mut u32,
    visiting: &mut HashSet<usize>,
) -> Result<u32, String> {
    if !visiting.insert(fn_idx) {
        return Err(format!(
            "recursive call detected without #[reentrant] on {arch_label}"
        ));
    }
    let align_up = |a: u32| -> u32 {
        if align <= 1 {
            a
        } else {
            let rem = a % align;
            if rem == 0 { a } else { a + (align - rem) }
        }
    };
    let actual_base = align_up(cur_ram);
    let eff = fn_ram_base[fn_idx].map_or(actual_base, |p| p.max(actual_base));
    let eff_end = eff
        .checked_add(fn_ram_size[fn_idx])
        .ok_or_else(|| format!("RAM address overflow during {arch_label} Uchiguri placement"))?;
    let limit_excl = u64::from(ram_limit) + 1;
    if u64::from(eff_end) > limit_excl {
        return Err(format!(
            "RAM overflow during {arch_label} Uchiguri placement (need 0x{eff_end:06X}, limit 0x{ram_limit:06X})"
        ));
    }
    fn_ram_base[fn_idx] = Some(eff);
    if eff_end > *ram_peak {
        *ram_peak = eff_end;
    }
    let mut max_child_stack = 0u32;
    for &child in &callees[fn_idx] {
        let child_stk = place_single_space_tree(
            child,
            callees,
            fn_ram_size,
            eff_end,
            ram_limit,
            align,
            call_stack_bytes,
            arch_label,
            fn_ram_base,
            ram_peak,
            visiting,
        )?;
        max_child_stack = max_child_stack.max(child_stk + call_stack_bytes);
    }
    visiting.remove(&fn_idx);
    Ok(max_child_stack)
}

/// Sound DAG-aware dual-space (ZeroPage/DirectPage + RAM spill) *Uchiguri* call-tree
/// frame placement (`6502`, `65816`, `spc700`).
///
/// Tracks per-function spill state (`fn_zp_spilled`) so a function that spills to RAM on
/// any call path consistently places its ZP demand in RAM across all paths, and propagates
/// raised `eff_zp`/`eff_ram` ends to callees using overflow-safe `u32` bounds checks.
#[allow(clippy::too_many_arguments)]
pub fn place_dual_space_tree(
    fn_idx: usize,
    callees: &[Vec<usize>],
    fn_zp_size: &[u16],
    fn_ram_size: &[u16],
    zp_base: u16,
    ram_base: u16,
    zp_limit: u16,
    ram_limit: u16,
    call_stack_bytes: u16,
    arch_label: &str,
    fn_zp_base: &mut [Option<u16>],
    fn_ram_base: &mut [Option<u16>],
    fn_zp_spilled: &mut [bool],
    zp_peak: &mut u16,
    ram_peak: &mut u16,
    visiting: &mut HashSet<usize>,
) -> Result<u16, String> {
    if !visiting.insert(fn_idx) {
        return Err(format!(
            "unbounded recursion detected on {arch_label} target"
        ));
    }
    let zp_sz = u32::from(fn_zp_size[fn_idx]);
    let ram_sz = u32::from(fn_ram_size[fn_idx]);
    let zp_lim_excl = u32::from(zp_limit) + 1;
    let ram_lim_excl = u32::from(ram_limit) + 1;

    // Determine whether this function fits in fast page (ZP/DP) even after merging with
    // any previously assigned base, or must spill its fast-page demand into main RAM.
    let candidate_zp = if fn_zp_spilled[fn_idx] {
        None
    } else {
        let eff_zp =
            fn_zp_base[fn_idx].map_or(u32::from(zp_base), |p| u32::from(p).max(u32::from(zp_base)));
        if eff_zp + zp_sz <= zp_lim_excl {
            Some(eff_zp)
        } else {
            None
        }
    };

    let (next_zp, next_ram) = if let Some(eff_zp) = candidate_zp {
        let eff_ram = fn_ram_base[fn_idx].map_or(u32::from(ram_base), |p| {
            u32::from(p).max(u32::from(ram_base))
        });
        let eff_zp_end = eff_zp + zp_sz;
        let eff_ram_end = eff_ram + ram_sz;
        if eff_ram_end > ram_lim_excl {
            return Err(format!(
                "RAM overflow during {arch_label} Uchiguri frame placement (need 0x{eff_ram_end:04X}, limit 0x{ram_limit:04X})"
            ));
        }
        fn_zp_base[fn_idx] = Some(eff_zp as u16);
        fn_ram_base[fn_idx] = Some(eff_ram as u16);
        if eff_zp_end > u32::from(*zp_peak) {
            *zp_peak = eff_zp_end as u16;
        }
        if eff_ram_end > u32::from(*ram_peak) {
            *ram_peak = eff_ram_end as u16;
        }
        (eff_zp_end as u16, eff_ram_end as u16)
    } else {
        // Spill ZP/DP demand into RAM.
        let prev_spill_start = if fn_zp_spilled[fn_idx] {
            fn_zp_base[fn_idx].map(u32::from).unwrap_or(0)
        } else {
            fn_ram_base[fn_idx].map(u32::from).unwrap_or(0)
        };
        let eff_spill_base = prev_spill_start.max(u32::from(ram_base));
        let eff_ram_data = eff_spill_base + zp_sz;
        let eff_ram_end = eff_ram_data + ram_sz;
        if eff_ram_end > ram_lim_excl {
            return Err(format!(
                "RAM overflow during {arch_label} Uchiguri frame placement (need 0x{eff_ram_end:04X}, limit 0x{ram_limit:04X})"
            ));
        }
        fn_zp_spilled[fn_idx] = true;
        fn_zp_base[fn_idx] = Some(eff_spill_base as u16);
        fn_ram_base[fn_idx] = Some(eff_ram_data as u16);
        if eff_ram_end > u32::from(*ram_peak) {
            *ram_peak = eff_ram_end as u16;
        }
        (zp_base, eff_ram_end as u16)
    };

    let mut max_child_stack = 0u16;
    for &child in &callees[fn_idx] {
        let child_stk = place_dual_space_tree(
            child,
            callees,
            fn_zp_size,
            fn_ram_size,
            next_zp,
            next_ram,
            zp_limit,
            ram_limit,
            call_stack_bytes,
            arch_label,
            fn_zp_base,
            fn_ram_base,
            fn_zp_spilled,
            zp_peak,
            ram_peak,
            visiting,
        )?;
        max_child_stack = max_child_stack.max(child_stk + call_stack_bytes);
    }
    visiting.remove(&fn_idx);
    Ok(max_child_stack)
}

#[cfg(test)]
mod uchiguri_tests {
    use super::*;

    fn dummy_program(names: &[&str]) -> IrProgram {
        let mut prog = IrProgram::default();
        for (i, &name) in names.iter().enumerate() {
            prog.functions.push(crate::IrFunction {
                id: i as u32,
                name: name.to_string(),
                is_pub: false,
                inline_hint: crate::InlineHint::Auto,
                is_hot: false,
                param_count: 0,
                locals: Vec::new(),
                ret_ty: crate::IrType::Unit,
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                requires_banks: Vec::new(),
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: std::collections::HashMap::new(),
                branch_hints: std::collections::HashMap::new(),
                blocks: vec![crate::BasicBlock::default()],
                next_val: 0,
            });
        }
        prog
    }

    #[test]
    fn disjoint_isr_reachability_rejects_main_and_multi_isr_sharing() {
        let prog = dummy_program(&["main", "isr1", "shared", "isr2", "only_isr2"]);
        // 0: main -> 2, 1: isr1 -> 2, 3: isr2 -> 4
        let callees = vec![vec![2], vec![2], vec![], vec![4], vec![]];
        let err = validate_disjoint_isr_reachability(&prog, &callees, &[0], &[1, 3])
            .expect_err("main+ISR sharing must be rejected");
        assert!(err.contains("shared"), "unexpected error: {err}");

        // 0: main -> 4, 1: isr1 -> 2, 3: isr2 -> 2 (multi-ISR sharing)
        let callees2 = vec![vec![4], vec![2], vec![], vec![2], vec![]];
        let err2 = validate_disjoint_isr_reachability(&prog, &callees2, &[0], &[1, 3])
            .expect_err("multi-ISR sharing must be rejected");
        assert!(err2.contains("shared"), "unexpected error: {err2}");

        // Disjoint trees succeed
        let callees3 = vec![vec![4], vec![2], vec![], vec![], vec![]];
        assert!(validate_disjoint_isr_reachability(&prog, &callees3, &[0], &[1, 3]).is_ok());
    }

    #[test]
    fn single_space_diamond_dag_propagates_raised_base_to_callees() {
        // 0 (main, 4B) -> 1 (small, 4B) -> 3 (mid, 8B) -> 4 (leaf, 6B)
        // 0 (main, 4B) -> 2 (big, 32B)  -> 3 (mid, 8B) -> 4 (leaf, 6B)
        let callees = vec![vec![1, 2], vec![3], vec![3], vec![4], vec![]];
        let sizes = vec![4, 4, 32, 8, 6];
        let mut bases = vec![None; 5];
        let mut peak = 0x1000u32;
        let mut visiting = HashSet::new();
        let stk = place_single_space_tree(
            0,
            &callees,
            &sizes,
            0x1000,
            0x2000,
            2,
            4,
            "test",
            &mut bases,
            &mut peak,
            &mut visiting,
        )
        .expect("single-space placement should succeed");
        assert_eq!(stk, 12); // depth 3 calls * 4B
        let b2 = bases[2].unwrap();
        let b3 = bases[3].unwrap();
        let b4 = bases[4].unwrap();
        assert!(
            b3 >= b2 + 32,
            "mid ({b3:#x}) must not overlap big ({b2:#x}+32)"
        );
        assert!(
            b4 >= b3 + 8,
            "leaf ({b4:#x}) must not overlap mid ({b3:#x}+8) after mid's base was raised"
        );
        assert!(peak >= b4 + 6);
    }

    #[test]
    fn dual_space_diamond_dag_spills_consistently_without_overlap() {
        // ZP limit is tight (0x20..=0x3F = 32B).
        // 0 (main: 4B ZP) -> 1 (small: 4B ZP) -> 3 (mid: 16B ZP) -> 4 (leaf: 8B ZP)
        // 0 (main: 4B ZP) -> 2 (big:  24B ZP) -> 3 (mid: 16B ZP) -> 4 (leaf: 8B ZP)
        // On path 0->1->3, 3 fits in ZP at 0x28..0x38.
        // On path 0->2->3, 0+2 use 28B ZP (0x20..0x3C), so 3 (16B) must spill to RAM,
        // and 4 must not overlap 3's spilled RAM region.
        let callees = vec![vec![1, 2], vec![3], vec![3], vec![4], vec![]];
        let zp_sizes = vec![4, 4, 24, 16, 8];
        let ram_sizes = vec![0, 0, 10, 4, 4];
        let mut zp_bases = vec![None; 5];
        let mut ram_bases = vec![None; 5];
        let mut spilled = vec![false; 5];
        let mut zp_peak = 0x20u16;
        let mut ram_peak = 0x0300u16;
        let mut visiting = HashSet::new();
        let stk = place_dual_space_tree(
            0,
            &callees,
            &zp_sizes,
            &ram_sizes,
            0x20,
            0x0300,
            0x3F,
            0x07FF,
            2,
            "test",
            &mut zp_bases,
            &mut ram_bases,
            &mut spilled,
            &mut zp_peak,
            &mut ram_peak,
            &mut visiting,
        )
        .expect("dual-space placement should succeed");
        assert_eq!(stk, 6);
        assert!(spilled[3], "mid must spill to RAM on deeper path");
        let big_ram_end = ram_bases[2].unwrap() + ram_sizes[2];
        let mid_spill_base = zp_bases[3].unwrap();
        let mid_ram_end = ram_bases[3].unwrap() + ram_sizes[3];
        assert!(
            mid_spill_base >= big_ram_end,
            "spilled mid ({mid_spill_base:#x}) must not overlap big RAM ({big_ram_end:#x})"
        );
        assert!(
            ram_bases[4].unwrap() >= mid_ram_end,
            "leaf RAM ({:#x}) must not overlap spilled mid RAM ({mid_ram_end:#x})",
            ram_bases[4].unwrap()
        );
    }
}
