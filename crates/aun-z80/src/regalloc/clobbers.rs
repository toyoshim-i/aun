//! Bottom-up interprocedural register clobber analysis (IPRA) for Z80.

use super::RegMask;
use crate::analysis::FnAnalysis;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap};

/// Computes which registers every function may change, including through its callees (`A, B, C, D,
/// E, H, L, IX, IY` plus the shadow registers `AF', BC', DE', HL'`).
///
/// `compiled` holds the exact masks of the functions compiled so far. A function that is not
/// compiled yet is only looked at while compiling a function that calls it back, so those on a
/// call cycle count as changing everything their convention allows.
pub fn compute_fn_clobbers(
    program: &IrProgram,
    fns: &[FnAnalysis],
    must_preserve_ix: &[bool],
    compiled: &HashMap<u32, RegMask>,
) -> Vec<RegMask> {
    let n = program.functions.len();
    let mut clobbers = vec![RegMask::NONE; n];
    let mut callees: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    let iy_reserved = program
        .target
        .as_ref()
        .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("iy")));
    let mut on_swap_fn_ids: Vec<usize> = Vec::new();
    let mut on_swap_ext_clobbers = RegMask::NONE;
    if let Some(target) = &program.target {
        let mut collect_swap_name = |name: &str| {
            if let Some(pos) = program.functions.iter().position(|f| f.name == name) {
                if !on_swap_fn_ids.contains(&pos) {
                    on_swap_fn_ids.push(pos);
                }
            } else if let Some(ef) = program.externs.iter().find(|e| e.name == name) {
                on_swap_ext_clobbers =
                    on_swap_ext_clobbers.union(crate::regalloc::extern_clobber_mask(ef));
            }
        };
        if let Some(swap_name) = target.on_swap_fn.as_deref() {
            collect_swap_name(swap_name);
        } else {
            for slot in &target.overlay_slots {
                if let Some(load_name) = slot.load_fn.as_deref() {
                    collect_swap_name(load_name);
                }
            }
        }
    }

    for (i, func) in program.functions.iter().enumerate() {
        // Callers load the parameter registers even when the callee only reads them (#1013).
        let own = match compiled.get(&func.id) {
            Some(&mask) => mask,
            None => hand_written_bcd_clobbers(func),
        };
        clobbers[i] = own.union(incoming_reg_param_clobbers(program, func, &fns[i]));
        collect_fn_callees_and_indirect_clobbers(
            program,
            func,
            iy_reserved,
            &on_swap_fn_ids,
            on_swap_ext_clobbers,
            &mut clobbers[i],
            &mut callees[i],
        );
    }

    // `callees` at this point holds direct calls only, which is what makes a cycle.
    let mut on_cycle_mask = RegMask::MAIN_CALLER_SAVED.union(RegMask::SHADOW_ALL);
    if !iy_reserved {
        on_cycle_mask = on_cycle_mask.union(RegMask::IY);
    }
    for (i, func) in program.functions.iter().enumerate() {
        if !func.blocks.is_empty() && !compiled.contains_key(&func.id) && calls_itself(&callees, i)
        {
            clobbers[i] = clobbers[i].union(on_cycle_mask);
            if !must_preserve_ix.get(i).copied().unwrap_or(false) {
                clobbers[i] = clobbers[i].union(RegMask::IX);
            }
        }
    }

    let mut changed = true;
    while changed {
        changed = false;
        for i in 0..n {
            let mut m = clobbers[i];
            for &c in &callees[i] {
                if c < n {
                    m = m.union(clobbers[c]);
                }
            }
            if m != clobbers[i] {
                clobbers[i] = m;
                changed = true;
            }
        }
    }
    clobbers
}

/// Registers changed by the hand-written BCD helpers, which have no compiled body to ask.
fn hand_written_bcd_clobbers(func: &IrFunction) -> RegMask {
    let is = |prefix: &str| !func.is_pub && func.name.starts_with(prefix);
    let base = RegMask::A.union(RegMask::HL);
    if is("__aun_bcd_to_ascii_") || is("__aun_bcd_add_") || is("__aun_bcd_sub_") {
        base.union(RegMask::BC).union(RegMask::DE)
    } else if is("__aun_bcd_digit_count_") {
        base.union(RegMask::BC)
    } else {
        RegMask::NONE
    }
}

/// Returns `true` when `start` can reach itself through direct calls.
fn calls_itself(callees: &[BTreeSet<usize>], start: usize) -> bool {
    let mut seen = vec![false; callees.len()];
    let mut stack: Vec<usize> = callees[start].iter().copied().collect();
    while let Some(u) = stack.pop() {
        if u == start {
            return true;
        }
        if u < seen.len() && !seen[u] {
            seen[u] = true;
            stack.extend(callees[u].iter().copied());
        }
    }
    false
}

/// Incoming register-parameter setup registers that callers overwrite at the call site
/// (plus `BC` for `in stack` prologues) and therefore must always appear in `fn_clobbers`
/// even when the callee body only reads them (#1013).
fn incoming_reg_param_clobbers(program: &IrProgram, func: &IrFunction, fa: &FnAnalysis) -> RegMask {
    let mut mask = RegMask::NONE;
    if !func.fixed_abi_stack_params.is_empty() {
        // `in stack` prologue pops stack arguments via `pop hl; pop bc; ...; push hl` (#812).
        mask = mask.union(RegMask::BC);
    }
    if func.param_count >= 1
        && !func.locals.is_empty()
        && !func.fixed_abi_stack_params.contains(&0)
        && program.type_size(&func.locals[0].ty) == 4
    {
        // 4-byte param 0 uses `HLDE` (`DE` = lo16, `HL` = hi16); callers overwrite `DE`.
        mask = mask.union(RegMask::DE);
    }
    if fa.uses_reg_param1 {
        let p1_sz = program.type_size(&func.locals[1].ty);
        mask = mask.union(if p1_sz == 1 { RegMask::E } else { RegMask::DE });
    }
    if fa.uses_reg_param2 {
        let p2_sz = program.type_size(&func.locals[2].ty);
        mask = mask.union(if p2_sz == 1 { RegMask::C } else { RegMask::BC });
    }
    for &(_, reg) in &fa.extra_reg_params {
        mask = mask.union(reg.mask());
    }
    mask
}

fn collect_fn_callees_and_indirect_clobbers(
    program: &IrProgram,
    func: &IrFunction,
    iy_reserved: bool,
    on_swap_fn_ids: &[usize],
    on_swap_ext_clobbers: RegMask,
    clobbers: &mut RegMask,
    callees: &mut BTreeSet<usize>,
) {
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::Call { func: cid, .. } => {
                    callees.insert(*cid as usize);
                }
                IrInst::CallIndirect { .. } => {
                    if !iy_reserved {
                        // Indirect call helper uses `jp (iy)` when `IY` is not reserved.
                        *clobbers = clobbers.union(RegMask::IY);
                    }
                }
                IrInst::StateDispatch {
                    machine_id, method, ..
                } => {
                    // Z80 vtable dispatch uses `push de; ret` and SMC uses `jp target` (never `IY`):
                    // exact clobbers (including `IY` if any state method uses it) propagate from the
                    // implementing methods via `callees` and any naked state method declarations.
                    if let Some(m) = program.machines.get(*machine_id as usize) {
                        for st in &m.states {
                            if let Some(&mid) = st.methods.get(method) {
                                callees.insert(mid as usize);
                            }
                        }
                    }
                    if let Some(naked_map) = program
                        .naked_state_methods
                        .get(&(*machine_id, method.clone()))
                    {
                        for &eid in naked_map.values() {
                            if let Some(ef) = program.externs.get(eid as usize) {
                                *clobbers =
                                    clobbers.union(crate::regalloc::extern_clobber_mask(ef));
                            }
                        }
                    }
                }
                IrInst::StateTransition { machine_id, .. } => {
                    // The transition glue (`vmir/isel/hsm.rs`, `codegen/runtime/smc_swap.rs`) does
                    // not touch `IY` itself; exact hook and overlay-swap clobbers propagate from `on_enter`/`on_exit`/swap callees.
                    if let Some(m) = program.machines.get(*machine_id as usize) {
                        for st in &m.states {
                            if let Some(eid) = st.on_enter {
                                callees.insert(eid as usize);
                            }
                            if let Some(xid) = st.on_exit {
                                callees.insert(xid as usize);
                            }
                        }
                    }
                    for &swap_id in on_swap_fn_ids {
                        callees.insert(swap_id);
                    }
                    *clobbers = clobbers.union(on_swap_ext_clobbers);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::analysis::ProgramAnalysis;

    #[test]
    fn issue1013_vmir_override_preserves_incoming_reg_param_clobbers() {
        let src = r#"
            #[inline(never)]
            fn callee5(a: u8, b: u8, c: u8, d: u8, e: u8) -> u8 {
                if a > b { c } else if d > e { 1u8 } else { 0u8 }
            }
            pub fn main() -> u8 {
                callee5(1u8, 2u8, 3u8, 4u8, 5u8)
            }
        "#;
        let prog = aun_front::compile_str(0, src).expect("front");
        let pa = ProgramAnalysis::analyze(&prog);
        let ci = prog
            .functions
            .iter()
            .position(|f| f.name == "callee5")
            .expect("callee5");
        assert!(pa.fns[ci].uses_reg_param1, "expected reg param 1 (E)");
        assert!(pa.fns[ci].uses_reg_param2, "expected reg param 2 (C)");
        let mut overrides = HashMap::new();
        // Simulate a VMIR callee whose body only writes `A` (reads `E`/`C`/`B`/`D`).
        overrides.insert(prog.functions[ci].id, RegMask::A);
        let clob = compute_fn_clobbers(&prog, &pa.fns, &[], &overrides);
        assert!(
            clob[ci].contains(RegMask::E) && clob[ci].contains(RegMask::C),
            "issue #1013: VMIR override must retain incoming reg-param clobbers E/C, got {:?}",
            clob[ci]
        );
        for &(_, reg) in &pa.fns[ci].extra_reg_params {
            assert!(
                clob[ci].contains(reg.mask()),
                "issue #1013: VMIR override must retain extra_reg_param {:?}, got {:?}",
                reg,
                clob[ci]
            );
        }
    }

    #[test]
    fn hsm_state_dispatch_and_transition_propagate_exact_iy_clobbers() {
        let src = r#"
            machine Lamp {
                state Off;
                state On;
                transitions {
                    Off -> On;
                    On -> Off;
                }
                on Off {
                    fn on_enter(&mut self) {}
                    fn on_exit(&mut self) {}
                    fn tick(&mut self) {
                        transit On;
                    }
                }
                on On {
                    fn on_enter(&mut self) {}
                    fn on_exit(&mut self) {}
                    fn tick(&mut self) {}
                }
                initial Off;
            }
            #[inline(never)]
            fn drive(m: &mut Lamp) {
                m.tick();
            }
            pub fn main() {
                let mut m = Lamp::new();
                drive(&mut m);
            }
        "#;
        let prog = aun_front::compile_str(0, src).expect("front");
        let pa = ProgramAnalysis::analyze(&prog);
        let drive_i = prog
            .functions
            .iter()
            .position(|f| f.name == "drive")
            .expect("drive");
        let tick_off_i = prog
            .functions
            .iter()
            .position(|f| f.name.contains("Off") && f.name.contains("tick"))
            .expect("Off::tick");
        let tick_on_i = prog
            .functions
            .iter()
            .position(|f| f.name.contains("On") && f.name.contains("tick"))
            .expect("On::tick");

        // All VMIR overrides clean of IY: neither StateDispatch (`drive`) nor StateTransition
        // (`Off::tick`) spuriously adds IY.
        let mut clean_overrides = HashMap::new();
        for f in &prog.functions {
            clean_overrides.insert(f.id, RegMask::A.union(RegMask::HL));
        }
        let clean_clob = compute_fn_clobbers(&prog, &pa.fns, &[], &clean_overrides);
        assert!(
            !clean_clob[tick_off_i].contains(RegMask::IY),
            "IY-clean StateTransition must not spuriously clobber IY: {:?}",
            clean_clob[tick_off_i]
        );
        assert!(
            !clean_clob[drive_i].contains(RegMask::IY),
            "IY-clean StateDispatch must not spuriously clobber IY: {:?}",
            clean_clob[drive_i]
        );

        // When an implementing state method actually clobbers IY, IPRA propagates it to `drive`.
        let mut dirty_overrides = clean_overrides;
        dirty_overrides.insert(
            prog.functions[tick_on_i].id,
            RegMask::A.union(RegMask::HL).union(RegMask::IY),
        );
        let dirty_clob = compute_fn_clobbers(&prog, &pa.fns, &[], &dirty_overrides);
        assert!(
            dirty_clob[drive_i].contains(RegMask::IY),
            "StateDispatch must propagate implementing method's IY clobber: {:?}",
            dirty_clob[drive_i]
        );
    }
}
