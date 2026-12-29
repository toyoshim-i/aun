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
    let on_swap_fn_id = program
        .target
        .as_ref()
        .and_then(|t| t.on_swap_fn.as_deref())
        .and_then(|name| program.functions.iter().position(|f| f.name == name));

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
                on_swap_fn_id,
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
        for bcl in &fns[i].byte_copy_loops {
            mask = mask.union(if bcl.is_u8_cnt {
                RegMask::B.union(RegMask::DE)
            } else {
                RegMask::BC.union(RegMask::DE)
            });
            if !iy_reserved {
                // Unrolled `ldi` Duff's device computes entry jump in `IY` (`jp (iy)`).
                mask = mask.union(RegMask::IY);
            }
        }
        if !iy_reserved && func.unroll_hints.values().any(|&p| p > 0) {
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
            on_swap_fn_id,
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
    on_swap_fn_id: Option<usize>,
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
                    if !iy_reserved {
                        *clobbers = clobbers.union(RegMask::IY);
                    }
                    if let Some(m) = program.machines.get(*machine_id as usize) {
                        for st in &m.states {
                            if let Some(&mid) = st.methods.get(method) {
                                callees.insert(mid as usize);
                            }
                        }
                    }
                }
                IrInst::StateTransition { machine_id, .. } => {
                    if !iy_reserved {
                        *clobbers = clobbers.union(RegMask::IY);
                    }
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
                    if let Some(swap_id) = on_swap_fn_id {
                        callees.insert(swap_id);
                    }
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
}
