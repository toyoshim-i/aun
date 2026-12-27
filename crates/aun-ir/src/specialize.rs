//! Call-context function specialization (B3 / #98, `OptGoal::Speed` only).
//!
//! Clones functions called with constant scalar arguments that control branches
//! or expensive arithmetic (mul/div/rem/shifts/indexing), substitutes those
//! constants into the clone, optimizes the clone via SCCP/VRP/CFG simplification,
//! and rewrites matching call sites to drop the constant argument.

use crate::opt::{OptConfig, optimize_function_for_goal};
use crate::{IrBinOp, IrInst, IrProgram, IrType, OptGoal, SlotId, Terminator, ValueId};
use std::collections::{BTreeMap, HashMap, HashSet};

const MAX_SPEC_INSTS: usize = 80;
const MAX_EXPLICIT_SPEC_INSTS: usize = 240;
const MAX_CLONES_PER_CALLEE: usize = 4;
const MAX_EXPLICIT_CLONES_PER_CALLEE: usize = 8;
const MAX_TOTAL_CLONES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum ConstArg {
    Int(i64),
    Bool(bool),
}

fn is_specializable_ty(ty: &IrType) -> bool {
    matches!(ty, IrType::Bool | IrType::Int(_) | IrType::Enum { .. })
}

fn fn_inst_count(program: &IrProgram, fid: usize) -> usize {
    program.functions[fid]
        .blocks
        .iter()
        .map(|bb| bb.insts.len())
        .sum()
}

/// Returns the set of parameter slot indices in `callee` that are read-only
/// scalar parameters used in a branch, comparison, mul/div/rem/shift, or index.
fn sensitive_params(program: &IrProgram, callee_id: usize) -> HashSet<usize> {
    let func = &program.functions[callee_id];
    let mut written_or_addr: HashSet<usize> = HashSet::new();
    let mut param_vals: HashMap<ValueId, usize> = HashMap::new();

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => {
                    if (*slot as usize) < func.param_count {
                        written_or_addr.insert(*slot as usize);
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    if (*slot as usize) < func.param_count {
                        param_vals.insert(*dst, *slot as usize);
                    }
                }
                _ => {}
            }
        }
    }

    // Propagate through single-step Cast so `(p as u16)` is still recognized.
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::Cast { dst, val, .. } = inst
                && let Some(&p) = param_vals.get(val)
            {
                param_vals.insert(*dst, p);
            }
        }
    }

    let mut sensitive = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::BinOp {
                    op:
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                        | IrBinOp::Mul
                        | IrBinOp::Div
                        | IrBinOp::Rem,
                    lhs,
                    rhs,
                    ..
                } => {
                    if let Some(&p) = param_vals.get(lhs) {
                        sensitive.insert(p);
                    }
                    if let Some(&p) = param_vals.get(rhs) {
                        sensitive.insert(p);
                    }
                }
                IrInst::BinOp {
                    op: IrBinOp::Shl | IrBinOp::Shr,
                    rhs,
                    ..
                } => {
                    // Only a variable shift count (rhs) is cost-sensitive on 8-bit targets.
                    if let Some(&p) = param_vals.get(rhs) {
                        sensitive.insert(p);
                    }
                }
                IrInst::IndexAddr { index, .. } => {
                    if let Some(&p) = param_vals.get(index) {
                        sensitive.insert(p);
                    }
                }
                _ => {}
            }
        }
        if let Terminator::Branch { cond, .. } = bb.term
            && let Some(&p) = param_vals.get(&cond)
        {
            sensitive.insert(p);
        }
    }

    sensitive.retain(|&p| {
        p < func.param_count
            && !written_or_addr.contains(&p)
            && func
                .locals
                .get(p)
                .is_some_and(|l| is_specializable_ty(&l.ty))
    });
    sensitive
}

fn is_direct_recursive(program: &IrProgram, fid: usize) -> bool {
    let target = fid as u32;
    program.functions[fid].blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i, IrInst::Call { func, .. } if *func == target))
    })
}

/// Specializes `OptGoal::Speed` functions for recurring constant call contexts,
/// as well as functions annotated with explicit `#[specialize(param, ...)]` (#191)
/// under any `OptGoal`.
/// Returns the number of specialized clones created.
pub fn specialize_call_contexts(program: &mut IrProgram, cfg: &OptConfig) -> usize {
    let orig_fn_count = program.functions.len();
    let per_fn_sens: Vec<(HashSet<usize>, bool)> =
        crate::parallel::par_map_indexed(&program.functions, |fid, f| {
            let explicit_params = program.specialize_params.get(&f.id);
            let is_explicit = explicit_params.is_some_and(|v| !v.is_empty());
            if f.blocks.is_empty()
                || f.is_test
                || f.is_reentrant
                || (!is_explicit && f.inline_hint == crate::InlineHint::Never)
                || f.mock_target.is_some()
                || f.interrupt_source.is_some()
                || program.is_isr_root(f)
                || f.owner_state.is_some()
                || program.fixed_abi_fns.contains(&f.id)
                || f.param_count == 0
                || (!is_explicit && program.fn_opt_goal(f.id) != OptGoal::Speed)
                || fn_inst_count(program, fid)
                    > if is_explicit {
                        MAX_EXPLICIT_SPEC_INSTS
                    } else {
                        MAX_SPEC_INSTS
                    }
                || is_direct_recursive(program, fid)
            {
                return (HashSet::new(), false);
            }
            if let Some(ep) = explicit_params
                && !ep.is_empty()
            {
                // Explicit `#[specialize(...)]`: accept every listed read-only scalar param.
                let mut written_or_addr: HashSet<usize> = HashSet::new();
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        if let IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } =
                            inst
                            && (*slot as usize) < f.param_count
                        {
                            written_or_addr.insert(*slot as usize);
                        }
                    }
                }
                let mut sens = HashSet::new();
                for &p in ep {
                    if p < f.param_count
                        && !written_or_addr.contains(&p)
                        && f.locals.get(p).is_some_and(|l| is_specializable_ty(&l.ty))
                    {
                        sens.insert(p);
                    }
                }
                let exp = !sens.is_empty();
                (sens, exp)
            } else {
                (sensitive_params(program, fid), false)
            }
        });
    let sensitive_by_fn: Vec<HashSet<usize>> = per_fn_sens.iter().map(|(s, _)| s.clone()).collect();
    let explicit_by_fn: Vec<bool> = per_fn_sens.iter().map(|(_, e)| *e).collect();

    // Collect candidate (callee_id, spec_args) -> Vec<(caller_fid, bb_idx, inst_idx)> in parallel.
    type SpecKey = (usize, Vec<(usize, ConstArg)>);
    type CallSiteLoc = (usize, usize, usize);
    let per_caller_sites: Vec<Vec<(SpecKey, CallSiteLoc)>> =
        crate::parallel::par_map_indexed(&program.functions, |caller_fid, caller| {
            let mut local_sites = Vec::new();
            if caller.blocks.is_empty() || caller.is_test {
                return local_sites;
            }
            let caller_is_speed = program.fn_opt_goal(caller.id) == OptGoal::Speed;
            let mut consts: HashMap<ValueId, ConstArg> = HashMap::new();
            for bb in &caller.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::ConstInt { dst, val, .. } => {
                            consts.insert(*dst, ConstArg::Int(*val));
                        }
                        IrInst::ConstBool { dst, val } => {
                            consts.insert(*dst, ConstArg::Bool(*val));
                        }
                        _ => {}
                    }
                }
            }
            for (bi, bb) in caller.blocks.iter().enumerate() {
                for (ii, inst) in bb.insts.iter().enumerate() {
                    let IrInst::Call {
                        func: cid, args, ..
                    } = inst
                    else {
                        continue;
                    };
                    let callee_id = *cid as usize;
                    if callee_id >= orig_fn_count
                        || sensitive_by_fn[callee_id].is_empty()
                        || (!explicit_by_fn[callee_id] && !caller_is_speed)
                    {
                        continue;
                    }
                    let mut spec: Vec<(usize, ConstArg)> = Vec::new();
                    for (pi, &arg) in args.iter().enumerate() {
                        if sensitive_by_fn[callee_id].contains(&pi)
                            && let Some(&cv) = consts.get(&arg)
                        {
                            spec.push((pi, cv));
                        }
                    }
                    if !spec.is_empty() {
                        local_sites.push(((callee_id, spec), (caller_fid, bi, ii)));
                    }
                }
            }
            local_sites
        });
    let mut sites: BTreeMap<SpecKey, Vec<CallSiteLoc>> = BTreeMap::new();
    for local in per_caller_sites {
        for (key, loc) in local {
            sites.entry(key).or_default().push(loc);
        }
    }

    let mut clones_created = 0usize;
    let mut clones_per_callee: HashMap<usize, usize> = HashMap::new();

    // Order candidates: explicit `#[specialize]` first, then descending call-site count.
    let mut ordered: Vec<(SpecKey, Vec<CallSiteLoc>)> = sites.into_iter().collect();
    ordered.sort_by(|(ka, sa), (kb, sb)| {
        explicit_by_fn[kb.0]
            .cmp(&explicit_by_fn[ka.0])
            .then_with(|| sb.len().cmp(&sa.len()))
            .then_with(|| ka.cmp(kb))
    });

    let count_expensive = |f: &crate::IrFunction| -> usize {
        f.blocks
            .iter()
            .flat_map(|bb| bb.insts.iter())
            .filter(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem,
                        ..
                    }
                )
            })
            .count()
    };

    // Build and optimize candidate specialized clones in parallel, then accept up to the
    // deterministic per-callee and global budgets in canonical `ordered` order.
    let pre_opt: Vec<Option<(crate::IrFunction, HashMap<SlotId, SlotId>)>> =
        crate::parallel::par_map_indexed(&ordered, |_, ((callee_id, spec), _)| {
            let callee_id = *callee_id;
            let is_explicit = explicit_by_fn[callee_id];
            let orig_insts = fn_inst_count(program, callee_id);
            let spec_map: HashMap<usize, ConstArg> = spec.iter().copied().collect();

            let mut clone = program.functions[callee_id].clone();
            clone.is_pub = false;
            clone.export_name = None;

            let mut slot_remap: HashMap<SlotId, SlotId> = HashMap::new();
            let mut new_locals = Vec::with_capacity(clone.locals.len());
            let mut new_param_count = 0usize;
            for (old_idx, mut loc) in clone.locals.into_iter().enumerate() {
                if old_idx < clone.param_count && spec_map.contains_key(&old_idx) {
                    continue;
                }
                let new_slot = new_locals.len() as SlotId;
                slot_remap.insert(loc.id, new_slot);
                loc.id = new_slot;
                if old_idx < clone.param_count {
                    new_param_count += 1;
                }
                new_locals.push(loc);
            }
            clone.locals = new_locals;
            clone.param_count = new_param_count;

            for bb in &mut clone.blocks {
                for inst in &mut bb.insts {
                    match inst {
                        IrInst::LoadLocal { dst, slot, ty } => {
                            if let Some(&cv) = spec_map.get(&(*slot as usize)) {
                                let d = *dst;
                                let t = ty.clone();
                                *inst = match cv {
                                    ConstArg::Int(val) => IrInst::ConstInt { dst: d, ty: t, val },
                                    ConstArg::Bool(val) => IrInst::ConstBool { dst: d, val },
                                };
                            } else if let Some(&ns) = slot_remap.get(slot) {
                                *slot = ns;
                            }
                        }
                        IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => {
                            if let Some(&ns) = slot_remap.get(slot) {
                                *slot = ns;
                            }
                        }
                        _ => {}
                    }
                }
            }

            optimize_function_for_goal(&mut clone, cfg, program.fn_opt_goal(callee_id as u32));

            let orig_expensive = count_expensive(&program.functions[callee_id]);
            let new_expensive = count_expensive(&clone);
            let new_insts: usize = clone.blocks.iter().map(|bb| bb.insts.len()).sum();
            let simplified =
                is_explicit || new_expensive < orig_expensive || new_insts * 4 <= orig_insts * 3;
            simplified.then_some((clone, slot_remap))
        });

    for (((callee_id, spec), call_sites), opt_res) in ordered.into_iter().zip(pre_opt) {
        let Some((mut clone, slot_remap)) = opt_res else {
            continue;
        };
        let is_explicit = explicit_by_fn[callee_id];
        if clones_created >= MAX_TOTAL_CLONES {
            break;
        }
        let max_per_callee = if is_explicit {
            MAX_EXPLICIT_CLONES_PER_CALLEE
        } else {
            MAX_CLONES_PER_CALLEE
        };
        let cnt = clones_per_callee.entry(callee_id).or_insert(0);
        if *cnt >= max_per_callee {
            continue;
        }

        let spec_map: HashMap<usize, ConstArg> = spec.iter().copied().collect();
        let new_id = program.functions.len() as u32;
        clone.id = new_id;
        clone.name = format!("{}__spec_{}", clone.name, *cnt);

        let orig_fn_id = program.functions[callee_id].id;
        program.functions.push(clone);
        program.clone_fn_metadata(orig_fn_id, new_id, Some(&slot_remap), false);

        for (caller_fid, bi, ii) in call_sites {
            if let IrInst::Call { func, args, .. } =
                &mut program.functions[caller_fid].blocks[bi].insts[ii]
            {
                *func = new_id;
                let mut kept = Vec::with_capacity(args.len());
                for (pi, &a) in args.iter().enumerate() {
                    if !spec_map.contains_key(&pi) {
                        kept.push(a);
                    }
                }
                *args = kept;
            }
        }

        *cnt += 1;
        clones_created += 1;
    }

    clones_created
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;
    use crate::{ArithMode, BasicBlock, InlineHint, IntType, IrFunction, LocalSlot};

    fn make_branching_callee() -> IrFunction {
        let u8t = IrType::Int(IntType::U8);
        IrFunction {
            id: 0,
            name: "apply_mode".into(),
            is_pub: false,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "mode".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "x".into(),
                    ty: u8t.clone(),
                    mutable: false,
                },
            ],
            ret_ty: u8t.clone(),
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
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Eq,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 1,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 3,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 4,
                            ty: u8t.clone(),
                            val: 10,
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 3,
                            rhs: 4,
                            site_id: 2,
                        },
                    ],
                    term: Terminator::Return(Some(5)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 7,
                            ty: u8t.clone(),
                            val: 3,
                        },
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Sub,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 6,
                            rhs: 7,
                            site_id: 3,
                        },
                    ],
                    term: Terminator::Return(Some(8)),
                },
            ],
            next_val: 9,
        }
    }

    fn make_caller() -> IrFunction {
        let u8t = IrType::Int(IntType::U8);
        IrFunction {
            id: 1,
            name: "main".into(),
            is_pub: true,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: u8t.clone(),
                mutable: false,
            }],
            ret_ty: u8t.clone(),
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
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 0,
                    },
                    IrInst::Call {
                        dst: Some(2),
                        func: 0,
                        args: vec![1, 0],
                        site_id: None,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::Call {
                        dst: Some(4),
                        func: 0,
                        args: vec![3, 2],
                        site_id: None,
                    },
                ],
                term: Terminator::Return(Some(4)),
            }],
            next_val: 5,
        }
    }

    #[test]
    fn specializes_constant_branch_callee_in_speed_mode_and_skips_size_mode() {
        let mut speed_prog = IrProgram {
            functions: vec![make_branching_callee(), make_caller()],
            opt_goal: OptGoal::Speed,
            ..Default::default()
        };
        let created = specialize_call_contexts(&mut speed_prog, &OptConfig::default());
        assert_eq!(created, 2, "expected 2 specialized clones in speed mode");
        assert_eq!(speed_prog.functions[2].blocks.len(), 1);
        assert_eq!(speed_prog.functions[3].blocks.len(), 1);
        assert_eq!(speed_prog.functions[2].param_count, 1);
        verify_program(&speed_prog).expect("specialized program must verify");

        let mut size_prog = IrProgram {
            functions: vec![make_branching_callee(), make_caller()],
            opt_goal: OptGoal::Size,
            ..Default::default()
        };
        let created_size = specialize_call_contexts(&mut size_prog, &OptConfig::default());
        assert_eq!(
            created_size, 0,
            "size mode must suppress specialization clones"
        );
    }

    #[test]
    fn specializes_overlay_function_preserving_overlay_state() {
        let mut callee = make_branching_callee();
        callee.overlay_state = Some(("Stage3".into(), "Game::Play::Stage3".into()));
        let mut prog = IrProgram {
            functions: vec![callee, make_caller()],
            opt_goal: OptGoal::Size,
            ..Default::default()
        };
        prog.specialize_params.insert(0, vec![0]);
        let created = specialize_call_contexts(&mut prog, &OptConfig::default());
        assert_eq!(
            created, 2,
            "explicit #[specialize] on #[overlay] fn must create 2 specialized clones"
        );
        let expected_ovl = Some(("Stage3".to_string(), "Game::Play::Stage3".to_string()));
        assert_eq!(prog.functions[2].overlay_state, expected_ovl);
        assert_eq!(prog.functions[3].overlay_state, expected_ovl);
        verify_program(&prog).expect("specialized overlay program must verify");
    }

    #[test]
    fn specializes_function_preserving_side_table_metadata() {
        let mut prog = IrProgram {
            functions: vec![make_branching_callee(), make_caller()],
            opt_goal: OptGoal::Speed,
            ..Default::default()
        };
        prog.fn_source_files.insert(0, 5);
        prog.fn_opt_goals.insert(0, OptGoal::Speed);
        prog.fn_spaces.insert(0, "SramCode".into());
        prog.fn_spaces_recursive.insert(0);
        prog.fn_cold.insert(0);
        prog.enum_match_fns.insert(0);
        prog.track_caller_fns.insert(0);
        // Slot 0 is specialized away; slot 1 is remapped to slot 0 in clones.
        prog.local_spaces.insert((0, 0), "Dropped".into());
        prog.local_spaces.insert((0, 1), "XData".into());
        prog.local_ranges.insert((0, 1), (0, 100));

        let created = specialize_call_contexts(&mut prog, &OptConfig::default());
        assert_eq!(created, 2);
        for clone_id in [2u32, 3u32] {
            assert_eq!(prog.fn_source_files.get(&clone_id), Some(&5));
            assert_eq!(
                prog.fn_spaces.get(&clone_id).map(String::as_str),
                Some("SramCode")
            );
            assert!(prog.fn_spaces_recursive.contains(&clone_id));
            assert!(prog.fn_cold.contains(&clone_id));
            assert!(prog.enum_match_fns.contains(&clone_id));
            assert!(prog.track_caller_fns.contains(&clone_id));
            assert_eq!(
                prog.local_spaces.get(&(clone_id, 0)).map(String::as_str),
                Some("XData")
            );
            assert_eq!(prog.local_ranges.get(&(clone_id, 0)), Some(&(0, 100)));
        }
    }
}
