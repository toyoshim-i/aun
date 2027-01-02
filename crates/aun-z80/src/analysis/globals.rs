use super::*;
use crate::regalloc::{self};
use aun_ir::*;
use std::collections::{HashSet, VecDeque};

pub(super) fn inst_write_target(
    program: &IrProgram,
    inst: &IrInst,
) -> Option<(ValueId, Option<u16>)> {
    match inst {
        IrInst::StorePtr { addr, ty, .. } => Some((*addr, Some(program.type_size(ty)))),
        IrInst::MemSet { dst_addr, len, .. } | IrInst::MemCopy { dst_addr, len, .. } => {
            Some((*dst_addr, Some(*len)))
        }
        IrInst::MemFill {
            dst_addr,
            elem_size,
            count,
        } => Some((*dst_addr, elem_size.checked_mul(*count))),
        IrInst::BcdFromInt { out, .. }
        | IrInst::BcdRight { out, .. }
        | IrInst::BcdChain { out, .. }
        | IrInst::BcdChainConst { out, .. } => Some((*out, None)),
        IrInst::PoolAlloc { pool_addr, .. } | IrInst::PoolFree { pool_addr, .. } => {
            Some((*pool_addr, None))
        }
        IrInst::QueuePush { queue_addr, .. } | IrInst::QueuePop { queue_addr, .. } => {
            Some((*queue_addr, None))
        }
        _ => None,
    }
}

pub(super) fn compute_fn_loop_hot(program: &IrProgram) -> Vec<bool> {
    let n = program.functions.len();
    let mut loop_hot = vec![false; n];
    let mut callees: Vec<HashSet<usize>> = vec![HashSet::new(); n];

    let is_main_event_loop = |f: &IrFunction,
                              cfg: &aun_ir::cfg::Cfg,
                              loops: &[aun_ir::cfg::NaturalLoop],
                              lp: &aun_ir::cfg::NaturalLoop|
     -> bool {
        let has_exit = lp
            .body
            .iter()
            .any(|&bb| cfg.succs(bb).iter().any(|s| !lp.body.contains(s)));
        if !has_exit {
            return true;
        }
        let is_outermost = !loops
            .iter()
            .any(|other| other.body.len() > lp.body.len() && lp.body.is_subset(&other.body));
        if !is_outermost {
            return false;
        }
        f.blocks.iter().any(|bb| {
            lp.body.contains(&bb.id)
                && bb.insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::ExternCall { .. }
                            | IrInst::StateDispatch { .. }
                            | IrInst::StateTransition { .. }
                    )
                })
        })
    };

    for (fi, f) in program.functions.iter().enumerate() {
        if f.is_test || f.blocks.is_empty() {
            continue;
        }
        if f.is_hot {
            loop_hot[fi] = true;
        }
        let cfg = aun_ir::cfg::Cfg::build(f);
        let loops = cfg.natural_loops();
        let mut loop_bbs: HashSet<BlockId> = HashSet::new();
        for lp in loops {
            if f.name == "main" && is_main_event_loop(f, &cfg, loops, lp) {
                continue;
            }
            loop_bbs.extend(lp.body.iter().copied());
        }
        for bb in &f.blocks {
            let in_lp = loop_bbs.contains(&bb.id);
            for inst in &bb.insts {
                let mut record_edge = |cid: usize| {
                    if cid < n {
                        callees[fi].insert(cid);
                        if in_lp {
                            loop_hot[cid] = true;
                        }
                    }
                };
                match inst {
                    IrInst::Call { func: cid, .. } => record_edge(*cid as usize),
                    IrInst::StateTransition {
                        machine_id,
                        from_state,
                        to_state,
                        ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            if let Some(enter_fn) =
                                mdef.states.get(*to_state as usize).and_then(|s| s.on_enter)
                            {
                                record_edge(enter_fn as usize);
                            }
                            if let Some(from) = from_state
                                && let Some(exit_fn) =
                                    mdef.states.get(*from as usize).and_then(|s| s.on_exit)
                            {
                                record_edge(exit_fn as usize);
                            }
                        }
                    }
                    IrInst::StateDispatch {
                        machine_id, method, ..
                    } => {
                        if let Some(mdef) = program.machines.get(*machine_id as usize) {
                            for st in &mdef.states {
                                if let Some(&fid) = st.methods.get(method) {
                                    record_edge(fid as usize);
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let mut queue: VecDeque<usize> = loop_hot
        .iter()
        .enumerate()
        .filter_map(|(i, &hot)| hot.then_some(i))
        .collect();
    while let Some(u) = queue.pop_front() {
        for &v in &callees[u] {
            if !loop_hot[v] {
                loop_hot[v] = true;
                queue.push_back(v);
            }
        }
    }
    loop_hot
}

pub(super) fn is_leaf_fn(func: &IrFunction) -> bool {
    for bb in &func.blocks {
        for inst in &bb.insts {
            if matches!(
                inst,
                IrInst::Call { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::InlineAsm(_)
            ) {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if `func` uses the WPO-ABI 2nd-parameter register convention
/// (`DE` for 2-byte, `E` for 1-byte) instead of passing param 1 through Uchiguri RAM.
/// State-machine methods/hooks keep RAM passing because table-driven dispatch uses `DE`.
pub(super) fn uses_reg_param1(
    program: &IrProgram,
    func: &IrFunction,
    smc_self_dropped_fns: &HashSet<usize>,
) -> bool {
    if func.blocks.is_empty()
        || func.param_count < 2
        || func.locals.len() < func.param_count
        || func.interrupt_source.is_some()
        || func
            .fixed_abi_stack_params
            .iter()
            .any(|&p| p == 0 || p == 1)
    {
        return false;
    }
    let p0_sz = program.type_size(&func.locals[0].ty);
    let p1_sz = program.type_size(&func.locals[1].ty);
    if !matches!(p0_sz, 1 | 2) || !matches!(p1_sz, 1 | 2) {
        return false;
    }
    if smc_self_dropped_fns.contains(&(func.id as usize)) {
        return true;
    }
    // SDCC `--sdcccall 1` passes `(u16, u8)` as `(HL, stack 1B)` with callee cleanup, not `(HL, E)`.
    if func.is_pub && p0_sz == 2 && p1_sz == 1 {
        return false;
    }
    for mdef in &program.machines {
        for st in &mdef.states {
            if st.on_enter == Some(func.id)
                || st.on_exit == Some(func.id)
                || st.methods.values().any(|&fid| fid == func.id)
            {
                return false;
            }
        }
    }
    true
}

/// Returns `true` if private `func` (resident or with all direct callers in the same overlay
/// state) can pass its 3rd scalar argument (index 2) in Z80 register `C` (1-byte) or `BC`
/// (2-byte) instead of Uchiguri RAM (#594).
pub(super) fn uses_reg_param2(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
    same_overlay_abi_ok: bool,
    addr_taken_fns: &HashSet<usize>,
    machine_method_fns: &HashSet<usize>,
) -> bool {
    if !reg_p1
        || !same_overlay_abi_ok
        || func.param_count < 3
        || func.locals.len() < 3
        || func.is_pub
        || func.export_name.is_some()
        || func.name == "main"
        || func.is_test
        || func.interrupt_source.is_some()
        || addr_taken_fns.contains(&(func.id as usize))
        || machine_method_fns.contains(&(func.id as usize))
        || func.is_fixed_abi
    {
        return false;
    }
    let p2_sz = program.type_size(&func.locals[2].ty);
    matches!(p2_sz, 1 | 2)
}

/// Registers for 1-byte params 3.. of a function already passing params 1 and 2 in registers:
/// `B` is free beside a 1-byte param 2 (`C`), `D` beside a 1-byte param 1 (`E`).
///
/// A constant argument becomes `ld r, n` (saving 3B over `ld a, n; ld (slot), a`), but a
/// computed one has to wait on the stack while the other arguments are placed (1B worse), and
/// the callee pays 4B to store the register. A param is taken only when that is a net win.
pub(super) fn extra_reg_params(
    program: &IrProgram,
    func: &IrFunction,
) -> Vec<(usize, regalloc::RegLoc)> {
    let size = |i: usize| program.type_size(&func.locals[i].ty);
    let mut free = Vec::new();
    if size(2) == 1 {
        free.push(regalloc::RegLoc::B);
    }
    if size(1) == 1 {
        free.push(regalloc::RegLoc::D);
    }
    if free.is_empty() {
        return Vec::new();
    }
    // #627: With direct caller-side loading (`ld b/d, imm` = 2 B, `ld b/d, (ix+d)` = 3 B,
    // `ld b/d, r` = 1 B, or `ld a, (ram); ld b/d, a` = 4 B vs 5-6 B `__aun_ram` arg spills),
    // both constant (+3 B/site) and runtime (+2 B/site) 1-byte arguments win over RAM spills.
    let gain = |p: usize| -> i32 {
        program
            .functions
            .iter()
            .flat_map(|caller| {
                caller
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .filter_map(move |i| match i {
                        IrInst::Call {
                            func: cid, args, ..
                        } if *cid == func.id => {
                            let arg = *args.get(p)?;
                            Some(if const_value_of(caller, arg).is_some() {
                                3
                            } else {
                                2
                            })
                        }
                        _ => None,
                    })
            })
            .sum()
    };
    (3..func.param_count.min(func.locals.len()))
        .filter(|&p| size(p) == 1 && gain(p) >= 2)
        .zip(free)
        .collect()
}
