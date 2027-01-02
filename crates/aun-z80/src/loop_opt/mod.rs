//! Z80-specific MIR pre-codegen passes (`aun-z80`).
//!
//! Runs target-independent `aun_ir::loop_opt::optimize_common_mir_loops` first, followed by
//! Z80-specific MIR passes (IX displacement coalescing, div/rem colocation, Z80 regalloc slot
//! promotion, and cross-block rematerialization).

mod nested_ldir;
mod slot_passes;
mod strided_ldi;
#[cfg(test)]
mod tests;
mod volatile_copy;

pub use aun_ir::loop_opt::*;
use aun_ir::*;
pub use slot_passes::*;
pub use volatile_copy::*;

/// Z80-configured MIR pre-codegen passes (implemented in `aun_ir::loop_opt`).
pub(crate) fn optimize_z80_specific_mir(program: &mut IrProgram, is_release: bool) {
    let structs = &program.structs;
    let machines = &program.machines;
    let globals = &program.globals;
    let externs = &program.externs;
    let data_layout = program.data_layout();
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
        let coalesced_off = coalesce_offset_index_addrs_with_policy(
            func,
            if is_release { u16::MAX } else { 127 },
            is_release,
        );
        if coalesced_sib || coalesced_off {
            aun_ir::loop_opt::schedule_loads_near_use_with_layout(
                func,
                structs,
                machines,
                globals,
                externs,
                data_layout,
            );
        }
        colocate_div_rem(func);
        let promoted = promote_multi_use_ssa_to_slots(func, &fn_ret_tys, &ext_ret_tys);
        rematerialize_cross_block_local_loads(func);
        // Slot promotion can reintroduce a copy on a loop backedge. Coalesce
        // it before selecting DJNZ and thread the now-empty edge to the header.
        if promoted && has_arithmetic_carry_branch(func) && coalesce_phi_copies(func) {
            aun_ir::opt::simplify_cfg(func);
        }
        // Re-colocate `(Div, Rem)` pairs separated by `StoreLocal`/`LoadLocal` inserted
        // during slot promotion or cross-block rematerialization (#562).
        colocate_div_rem(func);
    });
}

/// A reused arithmetic flag ties up A across the branch. Keep the loop
/// counter eligible for B so its zero test does not need A as well.
pub(crate) fn has_arithmetic_carry_branch(func: &IrFunction) -> bool {
    func.blocks.iter().any(|bb| {
        let Terminator::Branch { cond, .. } = bb.term else {
            return false;
        };
        let Some(IrInst::BinOp {
            dst,
            op: IrBinOp::Lt | IrBinOp::Ge,
            lhs,
            rhs,
            ty: IrType::Int(IntType::U8),
            ..
        }) = bb.insts.last()
        else {
            return false;
        };
        *dst == cond
            && bb.insts.iter().any(|inst| match inst {
                IrInst::BinOp {
                    op: IrBinOp::Sub,
                    lhs: x,
                    rhs: y,
                    ..
                } => (lhs, rhs) == (x, y),
                IrInst::BinOp {
                    op: IrBinOp::Add,
                    dst: sum,
                    lhs: x,
                    rhs: y,
                    ..
                } => lhs == sum && (rhs == x || rhs == y),
                _ => false,
            })
    })
}

/// All Z80 pre-codegen MIR optimizations: the common group first, then the Z80 ones.
#[cfg(test)]
pub(crate) fn optimize_z80_program(program: &mut IrProgram, is_release: bool) {
    aun_ir::loop_opt::optimize_common_mir_loops(program, is_release);
    optimize_z80_specific_mir(program, is_release);
}

/// Resolves a verified `(min, max)` range for `slot` from `LocalSlot::range`, tracing through
/// single-def `Cast(LoadLocal(src))` / `LoadLocal(src)` copies (e.g. `let n: u16 = w as u16;`).
fn resolve_slot_range(f: &IrFunction, mut slot: SlotId) -> Option<(i64, i64)> {
    let mut best: Option<(i64, i64)> = None;
    for _ in 0..4 {
        if let Some((lo, hi)) = f.local_range(slot) {
            best = Some(match best {
                Some((blo, bhi)) => (blo.max(lo), bhi.min(hi)),
                None => (lo, hi),
            });
        }
        let mut stores = f
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match i {
                IrInst::StoreLocal { slot: s, val, .. } if *s == slot => Some(*val),
                _ => None,
            });
        let Some(mut v) = stores.next() else {
            break;
        };
        if stores.next().is_some() {
            break;
        }
        let mut advanced = false;
        for _ in 0..4 {
            let def = f
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .find(|i| i.dst() == Some(v));
            match def {
                Some(IrInst::Cast { val, .. }) => v = *val,
                Some(IrInst::LoadLocal { slot: src, .. }) => {
                    slot = *src;
                    advanced = true;
                    break;
                }
                _ => break,
            }
        }
        if !advanced {
            break;
        }
    }
    if let Some((lo, hi)) = f.local_range(slot) {
        best = Some(match best {
            Some((blo, bhi)) => (blo.max(lo), bhi.min(hi)),
            None => (lo, hi),
        });
    }
    best
}

pub(crate) fn ldi_run_template(count: u16) -> String {
    let mut s = String::with_capacity(usize::from(count) * 4);
    for i in 0..count {
        if i > 0 {
            s.push('\n');
        }
        s.push_str("ldi");
    }
    s
}

/// Returns `true` if a dominating branch proves `slot != 0` on entry to `target_bb`
/// without any intervening store to `slot` (#832, #862).
fn is_slot_proven_nonzero_by_dom(f: &IrFunction, target_bb: BlockId, slot: SlotId) -> bool {
    let cfg = aun_ir::cfg::Cfg::build(f);
    aun_ir::loop_opt::is_slot_proven_nonzero_at(f, &cfg, target_bb, slot)
}

/// Drops pure instructions in `block_id` whose `dst` value is never used anywhere in `f` (#836).
pub(super) fn prune_dead_pure_insts_in_block(f: &mut IrFunction, block_id: BlockId) {
    let mut external_uses: std::collections::HashSet<ValueId> = std::collections::HashSet::new();
    for bb in &f.blocks {
        if bb.id == block_id {
            match bb.term {
                Terminator::Branch { cond, .. } => {
                    external_uses.insert(cond);
                }
                Terminator::Return(Some(v)) => {
                    external_uses.insert(v);
                }
                _ => {}
            }
            continue;
        }
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                external_uses.insert(v);
            });
        }
        match bb.term {
            Terminator::Branch { cond, .. } => {
                external_uses.insert(cond);
            }
            Terminator::Return(Some(v)) => {
                external_uses.insert(v);
            }
            _ => {}
        }
    }
    let Some(bb) = f.blocks.iter_mut().find(|b| b.id == block_id) else {
        return;
    };
    let mut live = external_uses;
    let mut keep = vec![false; bb.insts.len()];
    for (idx, inst) in bb.insts.iter().enumerate().rev() {
        let is_pure = match inst {
            IrInst::ConstInt { .. }
            | IrInst::ConstBool { .. }
            | IrInst::AddrGlobal { .. }
            | IrInst::LoadLocal { .. }
            | IrInst::UnOp { .. }
            | IrInst::BitCount { .. }
            | IrInst::Cast { .. }
            | IrInst::FieldAddr { .. }
            | IrInst::IndexAddr { .. } => true,
            IrInst::BinOp { op, mode, .. } => {
                matches!(
                    op,
                    IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                        | IrBinOp::Shl
                        | IrBinOp::Shr
                ) || (*mode == ArithMode::Wrapping && !matches!(op, IrBinOp::Div | IrBinOp::Rem))
            }
            _ => false,
        };
        let needed = !is_pure || inst.dst().is_some_and(|d| live.contains(&d));
        if needed {
            keep[idx] = true;
            inst.for_each_use(|v| {
                live.insert(v);
            });
        }
    }
    let mut i = 0;
    bb.insts.retain(|_| {
        let k = keep[i];
        i += 1;
        k
    });
}

/// Select LDIR / unrolled LDI after scheduling, leaving any needed zero-trip guard intact.
pub(crate) fn lower_volatile_copies(program: &mut IrProgram) {
    let fn_goals: Vec<aun_ir::OptGoal> = program
        .functions
        .iter()
        .map(|f| program.fn_opt_goal(f.id))
        .collect();
    let bcl_bodies: Vec<std::collections::HashSet<BlockId>> = program
        .functions
        .iter()
        .map(|f| {
            crate::analysis::detect_byte_copy_loops(program, f)
                .into_iter()
                .flat_map(|bcl| [bcl.hdr_bb, bcl.step_bb])
                .collect()
        })
        .collect();
    for (fi, f) in program.functions.iter_mut().enumerate() {
        let is_speed = fn_goals[fi] == aun_ir::OptGoal::Speed;
        if !f.blocks.iter().any(|b| {
            matches!(b.term, Terminator::Branch{then_bb,..} if then_bb == b.id)
                && b.insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::LoadPtr {
                            ty: IrType::Int(IntType::U8),
                            ..
                        } | IrInst::MemCopy { len: 2..=8, .. }
                    )
                })
        }) {
            continue;
        }
        for copy in volatile_copies(f) {
            // Preserve the zero-spill `pair_copy` + `size_rules` lowering for standalone
            // (non-nested) non-volatile runtime-count leaf copy loops like `hud_put_str` (#422).
            let in_outer_loop = {
                let mut seen = std::collections::HashSet::new();
                let mut stack = vec![copy.exit];
                let mut found = false;
                while let Some(bid) = stack.pop() {
                    if bid == copy.guard {
                        found = true;
                        break;
                    }
                    if !seen.insert(bid) {
                        continue;
                    }
                    if let Some(b) = f.blocks.iter().find(|b| b.id == bid) {
                        match b.term {
                            Terminator::Goto(t) => stack.push(t),
                            Terminator::Branch {
                                then_bb, else_bb, ..
                            } => {
                                stack.push(then_bb);
                                stack.push(else_bb);
                            }
                            _ => {}
                        }
                    }
                }
                found
            };
            let fn_speed = is_speed || f.is_hot;
            let has_unroll_hint = f.unroll_hints.get(&copy.body).is_some_and(|&p| p > 0)
                || f.unroll_hints.get(&copy.guard).is_some_and(|&p| p > 0);
            let want_fast_copy = fn_speed || has_unroll_hint;
            let want_ldi8 = f.is_hot || has_unroll_hint;
            if !copy.is_volatile
                && copy.const_count.is_none()
                && !in_outer_loop
                && !has_unroll_hint
                && !f.is_hot
                && bcl_bodies[fi].contains(&copy.body)
            {
                continue;
            }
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
            let use_unrolled_ldi = copy
                .const_count
                .is_some_and(|k| (want_fast_copy && k <= 16) || (!want_fast_copy && k <= 2));
            let mut clobbers_iy = false;
            let template: String = if let Some(k) = copy.const_count {
                if use_unrolled_ldi {
                    ldi_run_template(k)
                } else {
                    let dst = f.next_val;
                    f.next_val += 1;
                    body_insts.push(IrInst::ConstInt {
                        dst,
                        ty: word.clone(),
                        val: i64::from(k),
                    });
                    inputs.push(("bc".to_string(), dst, word.clone()));
                    if want_ldi8 && k > 16 {
                        let lbl = format!("__aun_ldi8_{}_{}", f.id, copy.body);
                        let rem = k % 8;
                        let mut tmpl = String::new();
                        if rem > 0 {
                            tmpl.push_str(&ldi_run_template(rem));
                            tmpl.push('\n');
                        }
                        tmpl.push_str(&format!("{lbl}:\n{}\njp pe, {lbl}", ldi_run_template(8)));
                        tmpl
                    } else {
                        "ldir".into()
                    }
                }
            } else {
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
                    if want_ldi8 && !in_outer_loop {
                        // #873: Computed-entry 8x `ldi` Duff's device for runtime `u8` 1D copies.
                        clobbers_iy = true;
                        let lbl = format!("__aun_ldi8_{}_{}", f.id, copy.body);
                        format!(
                            "push de\nld a, c\nneg\nand 7\nadd a, a\nld e, a\nld d, 0\nld iy, {lbl}\nadd iy, de\npop de\njp (iy)\n{lbl}:\n{}\njp pe, {lbl}",
                            ldi_run_template(8)
                        )
                    } else {
                        "ldir".into()
                    }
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
                    "ldir".into()
                }
            };
            let mut clobbers: Vec<String> = ["f", "bc", "de", "hl"].map(String::from).into();
            if clobbers_iy {
                clobbers.extend(["a".into(), "iy".into()]);
            }
            body_insts.push(IrInst::InlineAsm(Box::new(InlineAsmInst {
                template,
                inputs,
                outputs: vec![],
                dst: None,
                clobbers: Some(clobbers),
            })));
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
            let mut count_range = copy
                .const_count
                .map(|k| (i64::from(k), i64::from(k)))
                .or_else(|| resolve_slot_range(f, copy.count));
            if count_range.is_none_or(|(lo, _)| lo == 0)
                && is_slot_proven_nonzero_by_dom(f, copy.guard, copy.count)
            {
                let hi = count_range.map_or_else(
                    || {
                        if f.locals[copy.count as usize].ty == u8_ty {
                            255
                        } else {
                            65535
                        }
                    },
                    |(_, h)| h,
                );
                count_range = Some((1, hi));
            }
            let collapsed =
                nested_ldir::optimize_nested_ldir_row_loop(f, &copy, is_speed, count_range);
            if !collapsed
                && count_range.is_some_and(|(lo, _)| lo >= 1)
                && let Some(guard_bb) = f.blocks.iter_mut().find(|b| b.id == copy.guard)
                && matches!(guard_bb.term, Terminator::Branch { then_bb, .. } if then_bb == copy.body)
            {
                guard_bb.term = Terminator::Goto(copy.body);
                prune_dead_pure_insts_in_block(f, copy.guard);
            }
        }
        strided_ldi::lower_strided_ldi_loops(f, is_speed);
    }
}
