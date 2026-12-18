//! Z80-specific MIR pre-codegen passes (`aun-z80`).
//!
//! Runs target-independent `aun_ir::loop_opt::optimize_common_mir_loops` first, followed by
//! Z80-specific MIR passes (IX displacement coalescing, div/rem colocation, Z80 regalloc slot
//! promotion, and cross-block rematerialization).

mod nested_ldir;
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
    aun_ir::parallel::par_for_each_mut_vec(&mut program.functions, |_, func| {
        if func.blocks.is_empty() {
            return;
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
    });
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
            let word = IrType::Int(IntType::U16);
            let u8_ty = IrType::Int(IntType::U8);
            let mut inputs = vec![];
            let mut body_insts = Vec::new();
            for (reg, slot) in [("de", copy.dst), ("hl", copy.src)] {
                let ty = f.locals[slot as usize].ty.clone();
                let mut dst = f.next_val;
                f.next_val += 1;
                body_insts.push(IrInst::LoadLocal {
                    dst,
                    slot,
                    ty: ty.clone(),
                });
                if ty != word && !matches!(ty, IrType::Ref { .. } | IrType::VolatileRef { .. }) {
                    let val = dst;
                    dst = f.next_val;
                    f.next_val += 1;
                    body_insts.push(IrInst::Cast {
                        dst,
                        val,
                        from_ty: ty,
                        to_ty: word.clone(),
                    });
                }
                inputs.push((reg.to_string(), dst, word.clone()));
            }
            let count_ty = f.locals[copy.count as usize].ty.clone();
            if count_ty == u8_ty {
                // Pass `u8` count directly in `C` with `B = 0` so Z80 codegen avoids
                // widening through `HL` (which would clobber an entry `src` in `HL`, #678).
                let c_val = f.next_val;
                let z_val = f.next_val + 1;
                f.next_val += 2;
                body_insts.push(IrInst::LoadLocal {
                    dst: c_val,
                    slot: copy.count,
                    ty: u8_ty.clone(),
                });
                body_insts.push(IrInst::ConstInt {
                    dst: z_val,
                    ty: u8_ty.clone(),
                    val: 0,
                });
                inputs.push(("c".to_string(), c_val, u8_ty.clone()));
                inputs.push(("b".to_string(), z_val, u8_ty.clone()));
            } else {
                let mut dst = f.next_val;
                f.next_val += 1;
                body_insts.push(IrInst::LoadLocal {
                    dst,
                    slot: copy.count,
                    ty: count_ty.clone(),
                });
                if count_ty != word {
                    let val = dst;
                    dst = f.next_val;
                    f.next_val += 1;
                    body_insts.push(IrInst::Cast {
                        dst,
                        val,
                        from_ty: count_ty.clone(),
                        to_ty: word.clone(),
                    });
                }
                inputs.push(("bc".to_string(), dst, word.clone()));
            }
            body_insts.push(IrInst::InlineAsm {
                template: "ldir".into(),
                inputs,
                outputs: vec![],
                dst: None,
                clobbers: Some(["af", "bc", "de", "hl"].map(String::from).into()),
            });
            let bb = f.blocks.iter_mut().find(|b| b.id == copy.body).unwrap();
            bb.insts = body_insts;
            bb.term = Terminator::Goto(copy.exit);
            f.loop_bounds.remove(&copy.body);
            f.branch_hints.remove(&copy.body);

            // Simplify ascending `0 < count` guard to `count != 0` (`or a; ret z`) and
            // remove dead `counter` init stores when `counter` has no remaining loads (#678).
            if let Some(counter) = copy.ascending_counter {
                let g_ty = f.locals[copy.count as usize].ty.clone();
                if let Some(guard_bb) = f.blocks.iter_mut().find(|b| b.id == copy.guard)
                    && let Terminator::Branch { cond, .. } = guard_bb.term
                    && let Some(ci) = guard_bb.insts.iter().rposition(|i| i.dst() == Some(cond))
                    && let IrInst::BinOp {
                        op: IrBinOp::Lt,
                        rhs,
                        ..
                    } = guard_bb.insts[ci]
                {
                    let z = f.next_val;
                    f.next_val += 1;
                    guard_bb.insts[ci] = IrInst::BinOp {
                        dst: cond,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Checked,
                        ty: g_ty.clone(),
                        lhs: rhs,
                        rhs: z,
                        site_id: 0,
                    };
                    guard_bb.insts.insert(
                        ci,
                        IrInst::ConstInt {
                            dst: z,
                            ty: g_ty,
                            val: 0,
                        },
                    );
                    // Drop any now-unused `LoadLocal(counter)` in `guard_bb`.
                    let mut used = std::collections::HashSet::new();
                    for inst in &guard_bb.insts {
                        inst.for_each_use(|v| {
                            used.insert(v);
                        });
                    }
                    guard_bb.insts.retain(|inst| {
                        !matches!(inst, IrInst::LoadLocal { dst, slot, .. } if *slot == counter && !used.contains(dst))
                    });
                }
                let counter_still_read = f.blocks.iter().any(|b| {
                    b.insts
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == counter))
                });
                if !counter_still_read {
                    for b in &mut f.blocks {
                        b.insts.retain(
                            |i| !matches!(i, IrInst::StoreLocal { slot, .. } if *slot == counter),
                        );
                    }
                }
            }
            nested_ldir::optimize_nested_ldir_row_loop(f, &copy);
        }
    }
}
