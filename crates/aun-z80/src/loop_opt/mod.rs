//! Z80-specific MIR pre-codegen passes (`aun-z80`).
//!
//! Runs target-independent `aun_ir::loop_opt::optimize_common_mir_loops` first, followed by
//! Z80-specific MIR passes (IX displacement coalescing, div/rem colocation, Z80 regalloc slot
//! promotion, and cross-block rematerialization).

#[cfg(test)]
mod tests;

pub use aun_ir::loop_opt::*;
use aun_ir::*;

/// Z80-configured MIR pre-codegen passes (implemented in `aun_ir::loop_opt`).
pub(crate) fn optimize_z80_specific_mir(program: &mut IrProgram, is_release: bool) {
    let structs = &program.structs;
    let machines = &program.machines;
    let globals = &program.globals;
    let externs = &program.externs;
    let fn_ret_tys: Vec<IrType> = program.functions.iter().map(|f| f.ret_ty.clone()).collect();
    let ext_ret_tys: Vec<Option<IrType>> = program
        .externs
        .iter()
        .map(|e| e.ret.as_ref().map(|(ty, _)| ty.clone()))
        .collect();
    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        let coalesced_sib = coalesce_sibling_static_index_addrs_with_policy(func, 127, !is_release);
        let coalesced_off = coalesce_offset_index_addrs_with_policy(func, 127, is_release);
        if coalesced_sib || coalesced_off {
            aun_ir::loop_opt::schedule_loads_near_use_with_context(
                func, structs, machines, globals, externs,
            );
        }
        colocate_div_rem(func);
        promote_multi_use_ssa_to_slots(func, &fn_ret_tys, &ext_ret_tys);
        rematerialize_cross_block_local_loads(func);
        // Re-colocate `(Div, Rem)` pairs separated by `StoreLocal`/`LoadLocal` inserted
        // during slot promotion or cross-block rematerialization (#562).
        colocate_div_rem(func);
    }
}

/// Entry point for all Z80 pre-codegen MIR optimizations: common group first, then Z80-configured.
pub fn optimize_z80_program(program: &mut IrProgram, is_release: bool) {
    aun_ir::loop_opt::optimize_common_mir_loops(program, is_release);
    optimize_z80_specific_mir(program, is_release);
}

/// Select LDIR after scheduling, leaving the existing zero-trip guard intact.
pub(crate) fn lower_volatile_copies(program: &mut IrProgram) {
    for f in &mut program.functions {
        if !f.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch{then_bb,..} if then_bb == b.id)
                && b.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadPtr { volatile: true, .. }))
        }) {
            continue;
        }
        for copy in volatile_copies(f) {
            let bb = f.blocks.iter_mut().find(|b| b.id == copy.body).unwrap();
            bb.insts.clear();
            let word = IrType::Int(IntType::U16);
            let mut inputs = vec![];
            for (reg, slot) in [("de", copy.dst), ("hl", copy.src), ("bc", copy.count)] {
                let ty = f.locals[slot as usize].ty.clone();
                let mut dst = f.next_val;
                f.next_val += 1;
                bb.insts.push(IrInst::LoadLocal {
                    dst,
                    slot,
                    ty: ty.clone(),
                });
                if ty != word {
                    let val = dst;
                    dst = f.next_val;
                    f.next_val += 1;
                    bb.insts.push(IrInst::Cast {
                        dst,
                        val,
                        from_ty: ty,
                        to_ty: word.clone(),
                    });
                }
                inputs.push((reg.to_string(), dst, word.clone()));
            }
            bb.insts.push(IrInst::InlineAsm {
                template: "ldir".into(),
                inputs,
                outputs: vec![],
                dst: None,
                clobbers: Some(["af", "bc", "de", "hl"].map(String::from).into()),
            });
            bb.term = Terminator::Goto(copy.exit);
            f.loop_bounds.remove(&copy.body);
            f.branch_hints.remove(&copy.body);
        }
    }
}
