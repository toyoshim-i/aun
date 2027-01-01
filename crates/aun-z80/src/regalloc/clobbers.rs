//! Bottom-up interprocedural register clobber analysis (IPRA) for Z80.

use super::{RegMask, analyze_internal_reg_constraints, fn_modifies_ix_via_ext_or_indirect};
use crate::analysis::FnAnalysis;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap};

/// Computes bottom-up interprocedural 16-bit clobber masks (`A, B, C, D, E, H, L, IX, IY` plus
/// Z80 shadow registers `AF', BC', DE', HL'`) for every function.
pub fn compute_fn_clobbers(program: &IrProgram, fns: &[FnAnalysis]) -> Vec<RegMask> {
    compute_fn_clobbers_with_overrides(program, fns, &HashMap::new())
}

/// Same as [`compute_fn_clobbers`], overriding the direct (self) clobber mask of any function
/// compiled via the unified VMIR pipeline so its exact 16-bit main+shadow clobbers propagate
/// transitively through callers and into normal `#[interrupt]` ISRs.
pub fn compute_fn_clobbers_with_overrides(
    program: &IrProgram,
    fns: &[FnAnalysis],
    vmir_clobbers: &HashMap<u32, RegMask>,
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
        let param_clobbers = incoming_reg_param_clobbers(program, func, &fns[i]);
        if let Some(&vm_mask) = vmir_clobbers.get(&func.id) {
            // Legacy callers (`regalloc` and `codegen/inst/call.rs` `need_save_bc`/`need_save_de`)
            // rely on `fn_clobbers[callee]` including incoming register-parameter setup registers
            // even when the VMIR callee body only reads (never writes) those registers (#1013).
            clobbers[i] = vm_mask.union(param_clobbers);
            collect_fn_callees_and_indirect_clobbers(
                program,
                func,
                iy_reserved,
                &on_swap_fn_ids,
                on_swap_ext_clobbers,
                &mut clobbers[i],
                &mut callees[i],
            );
            continue;
        }
        if fns[i].is_abs_i16_leaf {
            clobbers[i] = RegMask::NONE;
            continue;
        }
        let (mut mask, _, _, _, _) = analyze_internal_reg_constraints(program, func);
        mask = mask
            .union(fns[i].reg_alloc.used_mask())
            .union(param_clobbers);
        let unrolls = func.unroll_hints.values().any(|&p| p > 0);
        for bcl in &fns[i].byte_copy_loops {
            mask = mask.union(if bcl.is_u8_cnt {
                RegMask::B.union(RegMask::DE)
            } else {
                RegMask::BC.union(RegMask::DE)
            });
            if !iy_reserved && (func.is_hot || unrolls) {
                // Unrolled `ldi` Duff's device computes entry jump in `IY` (`jp (iy)`).
                mask = mask.union(RegMask::IY);
            }
        }
        if !iy_reserved && unrolls {
            // `expand_hot_ldir_to_ldi8` may expand unrolled `ldir` loops using `IY`.
            mask = mask.union(RegMask::IY);
        }
        if !func.is_pub
            && (func.name.starts_with("__aun_bcd_to_ascii_")
                || func.name.starts_with("__aun_bcd_add_")
                || func.name.starts_with("__aun_bcd_sub_"))
        {
            mask = mask.union(RegMask::BC).union(RegMask::DE);
        } else if !func.is_pub && func.name.starts_with("__aun_bcd_digit_count_") {
            mask = mask.union(RegMask::BC);
        }
        if fns[i].ix_local_slot.is_some() || fns[i].iy_stepped_slot.is_some() {
            // Advancing an IX/IY stepped pointer by a stride > 2 emits `ld de, stride; add ix/iy, de`
            // (and 3-cursor loop promotion repurposes DE for the 3rd cursor), so IPRA must treat DE
            // as clobbered (#734).
            let has_strided_step = func.blocks.iter().any(|bb| {
                bb.insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::FieldAddr { byte_offset, .. } if *byte_offset > 2
                    ) || matches!(inst, IrInst::BinOp { op: IrBinOp::Add | IrBinOp::Sub, ty, .. } if program.type_size(ty) == 2)
                })
            });
            if has_strided_step {
                mask = mask.union(RegMask::DE);
            }
        }
        clobbers[i] = mask;

        collect_fn_callees_and_indirect_clobbers(
            program,
            func,
            iy_reserved,
            &on_swap_fn_ids,
            on_swap_ext_clobbers,
            &mut clobbers[i],
            &mut callees[i],
        );

        let calls_ix_in_reg = callees[i]
            .iter()
            .any(|&c| fns.get(c).is_some_and(|cf| cf.ix_in_reg))
            || fn_modifies_ix_via_ext_or_indirect(program, func);
        let pinned_fast_only =
            fns[i].ix_static_only_fast && fns[i].ix_inner_region.as_ref().is_none_or(|r| r.use_iy);
        let modifies_ix = (fns[i].uses_ix() && !fns[i].ix_in_reg && !pinned_fast_only)
            || (!fns[i].uses_ix() && calls_ix_in_reg);
        if modifies_ix && !fns[i].save_ix {
            clobbers[i] = clobbers[i].union(RegMask::IX);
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
                    // Neither VMIR (`vmir/isel/hsm.rs`) nor legacy (`codegen/inst/state_pool.rs`,
                    // `codegen/runtime/smc_swap.rs`) touches `IY` in transition glue itself; exact
                    // hook and overlay-swap clobbers propagate from `on_enter`/`on_exit`/swap callees.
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
        let clob = compute_fn_clobbers_with_overrides(&prog, &pa.fns, &overrides);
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
        let clean_clob = compute_fn_clobbers_with_overrides(&prog, &pa.fns, &clean_overrides);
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
        let dirty_clob = compute_fn_clobbers_with_overrides(&prog, &pa.fns, &dirty_overrides);
        assert!(
            dirty_clob[drive_i].contains(RegMask::IY),
            "StateDispatch must propagate implementing method's IY clobber: {:?}",
            dirty_clob[drive_i]
        );
    }

    #[test]
    fn only_unrolled_byte_copies_clobber_iy() {
        for (attr, clobbers_iy) in [("", false), ("#[hot]", true)] {
            let src = format!(
                r#"
                {attr}
                pub fn copy(col: u8, s: &const [u8]) -> u8 {{
                    let mut c: u8 = col;
                    let mut i: u16 = 0u16;
                    while i < s.len() && c < 44u8 {{
                        let ch: u8 = s[i];
                        if ch == 0u8 {{ return c; }}
                        unsafe {{ mem_write_u8(0xF100u16 +% (c as u16), ch) }};
                        c = c +% 1u8;
                        i = i +% 1u16;
                    }}
                    c
                }}
                "#
            );
            let mut prog = aun_front::compile_str(0, &src).expect("front");
            aun_ir::opt::optimize_program(&mut prog);
            crate::loop_opt::optimize_z80_program(&mut prog, true);
            let pa = ProgramAnalysis::analyze(&prog);
            let ci = prog
                .functions
                .iter()
                .position(|f| f.name == "copy")
                .unwrap();
            assert!(!pa.fns[ci].byte_copy_loops.is_empty(), "not a copy loop");
            let clob = compute_fn_clobbers_with_overrides(&prog, &pa.fns, &HashMap::new());
            assert_eq!(clob[ci].contains(RegMask::IY), clobbers_iy, "{attr}");
        }
    }
}
