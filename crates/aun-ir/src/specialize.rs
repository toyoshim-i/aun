//! Call-context function specialization (B3 / #98, `OptGoal::Speed` only).
//!
//! Clones functions called with constant scalar arguments that control branches
//! or expensive arithmetic (mul/div/rem/shifts/indexing), substitutes those
//! constants into the clone, optimizes the clone via SCCP/VRP/CFG simplification,
//! and rewrites matching call sites to drop the constant argument.

use crate::opt::{OptConfig, optimize_function_for_goal, optimize_function_in_ssa_for_goal};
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
    specialize_call_contexts_impl(program, cfg, false)
}

/// Persistent-SSA variant of [`specialize_call_contexts`] that keeps specialized clones in SSA.
pub(crate) fn specialize_call_contexts_in_ssa(program: &mut IrProgram, cfg: &OptConfig) -> usize {
    specialize_call_contexts_impl(program, cfg, true)
}

fn specialize_call_contexts_impl(
    program: &mut IrProgram,
    cfg: &OptConfig,
    keep_ssa: bool,
) -> usize {
    let orig_fn_count = program.functions.len();
    let per_fn_sens: Vec<(HashSet<usize>, bool)> =
        crate::parallel::par_map_indexed(&program.functions, |fid, f| {
            let is_explicit = !f.specialize_params.is_empty();
            if f.blocks.is_empty()
                || f.is_test
                || f.is_reentrant
                || (!is_explicit && f.inline_hint == crate::InlineHint::Never)
                || f.mock_target.is_some()
                || f.is_isr_root()
                || f.owner_state.is_some()
                || f.is_fixed_abi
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
            if !f.specialize_params.is_empty() {
                let ep = &f.specialize_params;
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
            let cold = crate::cfg::hinted_cold_blocks(caller);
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
                        || (!explicit_by_fn[callee_id]
                            && (!caller_is_speed || caller.is_cold || cold.contains(&bb.id)))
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
    let pre_opt: Vec<Option<crate::IrFunction>> =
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

            let fn_goal = program.fn_opt_goal(callee_id as u32);
            if keep_ssa {
                optimize_function_in_ssa_for_goal(&mut clone, cfg, fn_goal);
            } else {
                optimize_function_for_goal(&mut clone, cfg, fn_goal);
            }

            let orig_expensive = count_expensive(&program.functions[callee_id]);
            let new_expensive = count_expensive(&clone);
            let new_insts: usize = clone.blocks.iter().map(|bb| bb.insts.len()).sum();
            let simplified =
                is_explicit || new_expensive < orig_expensive || new_insts * 4 <= orig_insts * 3;
            simplified.then_some(clone)
        });

    for (((callee_id, spec), call_sites), opt_res) in ordered.into_iter().zip(pre_opt) {
        let Some(mut clone) = opt_res else {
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
        clone.is_fixed_abi = false;
        clone.fixed_abi_stack_params.clear();
        clone.specialize_params.clear();

        program.functions.push(clone);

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

/// In-place specialization of private functions whose `&T` / `&mut T` parameter receives the
/// exact same static global `(global_id, byte_offset)` at every call site (#960, #968).
///
/// Replaces parameter reads with `AddrGlobal` (+ `FieldAddr` if offset != 0), drops the
/// redundant pointer parameter from the callee and all call sites, and re-optimizes modified
/// callees. Works in both `OptGoal::Speed` and `OptGoal::Size` because it never clones code.
pub fn specialize_singleton_ref_params(
    program: &mut IrProgram,
    cfg: &OptConfig,
    keep_ssa: bool,
) -> usize {
    let mut non_private: HashSet<u32> = cfg.excluded_private_fns.iter().copied().collect();
    if let Some(eid) = program.entry_fn {
        non_private.insert(eid);
    }
    if let Some(ref target) = program.target
        && let Some(ref swap_name) = target.on_swap_fn
    {
        for f in &program.functions {
            if f.name == *swap_name {
                non_private.insert(f.id);
            }
        }
    }
    for mdef in &program.machines {
        for st in &mdef.states {
            if let Some(fid) = st.on_enter {
                non_private.insert(fid);
            }
            if let Some(fid) = st.on_exit {
                non_private.insert(fid);
            }
            for &fid in st.methods.values() {
                non_private.insert(fid);
            }
        }
    }
    for f in &program.functions {
        for bb in &f.blocks {
            for inst in &bb.insts {
                if let IrInst::AddrFn {
                    target: crate::IrFnTarget::Fn(fid),
                    ..
                } = inst
                {
                    non_private.insert(*fid);
                }
            }
        }
    }

    let mut total_specialized = 0usize;
    for _round in 0..8 {
        // Resolve static `(global_id, byte_offset)` values per function.
        let fn_static_vals: Vec<HashMap<ValueId, (u32, u16)>> =
            crate::parallel::par_map_indexed(&program.functions, |_, f| resolve_fn_static_addrs(f));

        // For each eligible callee, collect every call site's argument mapping.
        // `None` = non-static or conflicting; `Some((gid, off))` = unique static address seen.
        let n_fns = program.functions.len();
        let mut eligible = vec![false; n_fns];
        let mut readonly_ref_params: Vec<Vec<bool>> = Vec::with_capacity(n_fns);
        let mut self_param_vals: Vec<HashMap<ValueId, usize>> = Vec::with_capacity(n_fns);

        for (fi, f) in program.functions.iter().enumerate() {
            let ok = !f.blocks.is_empty()
                && !f.is_pub
                && f.export_name.is_none()
                && !f.is_test
                && f.interrupt_source.is_none()
                && !f.is_fixed_abi
                && f.mock_target.is_none()
                && !non_private.contains(&f.id)
                && f.param_count > 0;
            eligible[fi] = ok;
            if ok {
                let (ro, pvals) = collect_readonly_ref_params(f);
                readonly_ref_params.push(ro);
                self_param_vals.push(pvals);
            } else {
                readonly_ref_params.push(Vec::new());
                self_param_vals.push(HashMap::new());
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum StaticTarget {
            Unseen,
            Unique(u32, u16),
            Conflict,
        }

        let mut param_target: Vec<Vec<StaticTarget>> = (0..n_fns)
            .map(|fi| vec![StaticTarget::Unseen; readonly_ref_params[fi].len()])
            .collect();
        let mut has_any_call = vec![false; n_fns];

        for (caller_idx, caller) in program.functions.iter().enumerate() {
            if caller.blocks.is_empty() {
                continue;
            }
            let addrs = &fn_static_vals[caller_idx];
            let caller_pvals = &self_param_vals[caller_idx];
            for bb in &caller.blocks {
                for inst in &bb.insts {
                    let IrInst::Call {
                        func: cid, args, ..
                    } = inst
                    else {
                        continue;
                    };
                    let ci = *cid as usize;
                    if ci >= n_fns || !eligible[ci] {
                        continue;
                    }
                    has_any_call[ci] = true;
                    for (pi, &arg) in args.iter().enumerate() {
                        if pi >= readonly_ref_params[ci].len() || !readonly_ref_params[ci][pi] {
                            continue;
                        }
                        // Self-recursive passthrough of the exact same parameter preserves invariance.
                        if caller_idx == ci && caller_pvals.get(&arg) == Some(&pi) {
                            continue;
                        }
                        let resolved = addrs.get(&arg).copied();
                        let slot = &mut param_target[ci][pi];
                        match (*slot, resolved) {
                            (StaticTarget::Conflict, _) => {}
                            (_, None) => *slot = StaticTarget::Conflict,
                            (StaticTarget::Unseen, Some((g, off))) => {
                                *slot = StaticTarget::Unique(g, off);
                            }
                            (StaticTarget::Unique(pg, poff), Some((g, off)))
                                if pg == g && poff == off => {}
                            (StaticTarget::Unique(..), Some(_)) => {
                                *slot = StaticTarget::Conflict;
                            }
                        }
                    }
                }
            }
        }

        // Collect all specializations to apply in this round.
        let mut specs_by_fn: HashMap<usize, HashMap<usize, (u32, u16)>> = HashMap::new();
        for ci in 0..n_fns {
            if !eligible[ci] || !has_any_call[ci] {
                continue;
            }
            let callee_has_owner = program.functions[ci].owner_state.is_some();
            let mut spec_map: HashMap<usize, (u32, u16)> = HashMap::new();
            for (pi, target) in param_target[ci].iter().enumerate() {
                let StaticTarget::Unique(gid, off) = *target else {
                    continue;
                };
                let Some(g) = program.globals.get(gid as usize) else {
                    continue;
                };
                // Never bake an overlay-owned global into an unowned resident helper before
                // overlay cloning; once cloned into that overlay, `callee_has_owner` is true.
                if g.owner_state.is_some() && !callee_has_owner {
                    continue;
                }
                spec_map.insert(pi, (gid, off));
            }
            if !spec_map.is_empty() {
                total_specialized += spec_map.len();
                specs_by_fn.insert(ci, spec_map);
            }
        }

        if specs_by_fn.is_empty() {
            break;
        }

        // Rewrite callees in place.
        let mut modified_fids: Vec<usize> = specs_by_fn.keys().copied().collect();
        modified_fids.sort_unstable();
        for &ci in &modified_fids {
            let spec_map = &specs_by_fn[&ci];
            let f = &mut program.functions[ci];
            let mut slot_remap: HashMap<SlotId, SlotId> = HashMap::new();
            let mut new_locals = Vec::with_capacity(f.locals.len());
            let mut new_param_count = 0usize;
            for (old_idx, mut loc) in std::mem::take(&mut f.locals).into_iter().enumerate() {
                if old_idx < f.param_count && spec_map.contains_key(&old_idx) {
                    continue;
                }
                let new_slot = new_locals.len() as SlotId;
                slot_remap.insert(loc.id, new_slot);
                loc.id = new_slot;
                if old_idx < f.param_count {
                    new_param_count += 1;
                }
                new_locals.push(loc);
            }
            f.locals = new_locals;
            f.param_count = new_param_count;
            f.specialize_params.retain_mut(|p| {
                if let Some(&ns) = slot_remap.get(&(*p as SlotId)) {
                    *p = ns as usize;
                    true
                } else {
                    false
                }
            });

            // Collect AddrLocal(spec_slot) values so their LoadPtrs are replaced too.
            let mut spec_addr_vals: HashMap<ValueId, (u32, u16)> = HashMap::new();
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let IrInst::AddrLocal { dst, slot } = inst
                        && let Some(&target) = spec_map.get(&(*slot as usize))
                    {
                        spec_addr_vals.insert(*dst, target);
                    }
                }
            }

            let mut next_val = f.next_val;
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let Some(d) = inst.dst() {
                        next_val = next_val.max(d + 1);
                    }
                }
            }
            for bb in &mut f.blocks {
                let mut new_insts = Vec::with_capacity(bb.insts.len());
                for inst in std::mem::take(&mut bb.insts) {
                    match inst {
                        IrInst::AddrLocal { slot, .. }
                            if spec_map.contains_key(&(slot as usize)) =>
                        {
                            // Dead once its LoadPtr consumers are replaced below.
                        }
                        IrInst::LoadLocal { dst, slot, .. }
                            if spec_map.contains_key(&(slot as usize)) =>
                        {
                            let (gid, off) = spec_map[&(slot as usize)];
                            emit_static_addr_insts(&mut new_insts, &mut next_val, dst, gid, off);
                        }
                        IrInst::LoadPtr { dst, addr, .. } if spec_addr_vals.contains_key(&addr) => {
                            let (gid, off) = spec_addr_vals[&addr];
                            emit_static_addr_insts(&mut new_insts, &mut next_val, dst, gid, off);
                        }
                        mut other => {
                            match &mut other {
                                IrInst::LoadLocal { slot, .. }
                                | IrInst::StoreLocal { slot, .. }
                                | IrInst::AddrLocal { slot, .. } => {
                                    if let Some(&ns) = slot_remap.get(slot) {
                                        *slot = ns;
                                    }
                                }
                                _ => {}
                            }
                            new_insts.push(other);
                        }
                    }
                }
                bb.insts = new_insts;
            }
            f.next_val = next_val;
        }

        // Drop specialized arguments from all Call sites across the program.
        for caller in &mut program.functions {
            for bb in &mut caller.blocks {
                for inst in &mut bb.insts {
                    if let IrInst::Call { func, args, .. } = inst
                        && let Some(spec_map) = specs_by_fn.get(&(*func as usize))
                    {
                        let mut kept = Vec::with_capacity(args.len());
                        for (pi, &a) in args.iter().enumerate() {
                            if !spec_map.contains_key(&pi) {
                                kept.push(a);
                            }
                        }
                        *args = kept;
                    }
                }
            }
        }

        // Re-optimize modified callees so newly constant global addresses fold cleanly.
        let goal = program.opt_goal;
        for &ci in &modified_fids {
            let fn_goal = program.functions[ci].opt_goal.unwrap_or(goal);
            if keep_ssa {
                optimize_function_in_ssa_for_goal(&mut program.functions[ci], cfg, fn_goal);
            } else {
                optimize_function_for_goal(&mut program.functions[ci], cfg, fn_goal);
            }
        }
    }

    total_specialized
}

fn emit_static_addr_insts(
    out: &mut Vec<IrInst>,
    next_val: &mut ValueId,
    dst: ValueId,
    global: u32,
    byte_offset: u16,
) {
    if byte_offset == 0 {
        out.push(IrInst::AddrGlobal { dst, global });
    } else {
        let base = *next_val;
        *next_val += 1;
        out.push(IrInst::AddrGlobal { dst: base, global });
        out.push(IrInst::FieldAddr {
            dst,
            base,
            byte_offset,
        });
    }
}

fn resolve_fn_static_addrs(f: &crate::IrFunction) -> HashMap<ValueId, (u32, u16)> {
    let mut addrs: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut slot_store_count: HashMap<SlotId, usize> = HashMap::new();
    let mut slot_addr_taken: HashSet<SlotId> = HashSet::new();
    let mut slot_single_val: HashMap<SlotId, ValueId> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    slot_addr_taken.insert(*slot);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let c = slot_store_count.entry(*slot).or_default();
                    *c += 1;
                    if *c == 1 {
                        slot_single_val.insert(*slot, *val);
                    } else {
                        slot_single_val.remove(slot);
                    }
                }
                _ => {}
            }
        }
    }
    let mut slot_addrs: HashMap<SlotId, (u32, u16)> = HashMap::new();

    for _ in 0..8 {
        let mut changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                let res = match inst {
                    IrInst::AddrGlobal { dst, global } => Some((*dst, (*global, 0u16))),
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => addrs.get(base).and_then(|&(g, off)| {
                        off.checked_add(*byte_offset).map(|n| (*dst, (g, n)))
                    }),
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Ref { .. },
                        to_ty: IrType::Ref { .. },
                    } => addrs.get(val).copied().map(|a| (*dst, a)),
                    IrInst::LoadLocal { dst, slot, .. } => {
                        slot_addrs.get(slot).copied().map(|a| (*dst, a))
                    }
                    IrInst::Phi { dst, incoming, .. } if !incoming.is_empty() => {
                        let first = incoming[0].1;
                        addrs.get(&first).copied().and_then(|a| {
                            incoming
                                .iter()
                                .all(|&(_, v)| addrs.get(&v) == Some(&a))
                                .then_some((*dst, a))
                        })
                    }
                    _ => None,
                };
                if let Some((dst, target)) = res
                    && addrs.insert(dst, target) != Some(target)
                {
                    changed = true;
                }
            }
        }
        for (&slot, &val) in &slot_single_val {
            if (slot as usize) >= f.param_count
                && !slot_addr_taken.contains(&slot)
                && let Some(&target) = addrs.get(&val)
                && slot_addrs.insert(slot, target) != Some(target)
            {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    addrs
}

fn collect_readonly_ref_params(f: &crate::IrFunction) -> (Vec<bool>, HashMap<ValueId, usize>) {
    let mut ro = vec![false; f.param_count];
    for (pi, loc) in f.locals.iter().enumerate().take(f.param_count) {
        if matches!(loc.ty, IrType::Ref { .. }) {
            ro[pi] = true;
        }
    }
    let mut addr_vals: HashMap<ValueId, usize> = HashMap::new();
    let mut param_vals: HashMap<ValueId, usize> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } if (*slot as usize) < f.param_count => {
                    ro[*slot as usize] = false;
                }
                IrInst::AddrLocal { dst, slot } if (*slot as usize) < f.param_count => {
                    if ro[*slot as usize] {
                        addr_vals.insert(*dst, *slot as usize);
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } if (*slot as usize) < f.param_count => {
                    if ro[*slot as usize] {
                        param_vals.insert(*dst, *slot as usize);
                    }
                }
                _ => {}
            }
        }
    }
    if !addr_vals.is_empty() {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } if addr_vals.contains_key(addr) => {
                        param_vals.insert(*dst, addr_vals[addr]);
                    }
                    _ => {
                        inst.for_each_use(|v| {
                            if let Some(&pi) = addr_vals.get(&v) {
                                ro[pi] = false;
                            }
                        });
                    }
                }
            }
            match &bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if let Some(&pi) = addr_vals.get(v) {
                        ro[pi] = false;
                    }
                }
                Terminator::Switch(sw) => {
                    if let Some(&pi) = addr_vals.get(&sw.discr) {
                        ro[pi] = false;
                    }
                }
                _ => {}
            }
        }
    }
    (ro, param_vals)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CloneArgVal {
    GlobalAddr(u32, u16),
    ConstInt(i64),
    ConstBool(bool),
}

/// Post-overlay-clone invariant argument specialization (#968):
///
/// For newly created `__ovlclone_*` functions (`ci >= first_clone_idx`), propagates
/// call-site-invariant constant scalars (`Int`/`Enum`/`Bool`) and single-target static
/// global addresses (`&T` / `&mut T`, including overlay-owned statics) in place, drops the
/// specialized parameters from callee and callers, and re-optimizes each modified clone.
/// Returns the set of modified function indices (both specialized clones and updated callers).
pub fn specialize_cloned_overlay_params(
    program: &mut IrProgram,
    first_clone_idx: usize,
    cfg: &OptConfig,
) -> HashSet<usize> {
    let mut all_modified: HashSet<usize> = HashSet::new();
    let n_fns = program.functions.len();
    if first_clone_idx >= n_fns {
        return all_modified;
    }

    for _round in 0..8 {
        let fn_invariants: Vec<HashMap<ValueId, CloneArgVal>> =
            crate::parallel::par_map_indexed(&program.functions, |_, f| {
                resolve_fn_clone_invariants(f)
            });

        let mut eligible = vec![false; n_fns];
        let mut readonly_params: Vec<Vec<bool>> = vec![Vec::new(); n_fns];
        let mut self_param_vals: Vec<HashMap<ValueId, usize>> = vec![HashMap::new(); n_fns];

        for ci in first_clone_idx..n_fns {
            let f = &program.functions[ci];
            let ok = !f.blocks.is_empty()
                && !f.is_pub
                && f.export_name.is_none()
                && !f.is_test
                && f.interrupt_source.is_none()
                && !f.is_fixed_abi
                && f.mock_target.is_none()
                && f.param_count > 0;
            eligible[ci] = ok;
            if ok {
                let (ro, pvals) = collect_readonly_clone_params(f);
                readonly_params[ci] = ro;
                self_param_vals[ci] = pvals;
            }
        }

        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Target {
            Unseen,
            Unique(CloneArgVal),
            Conflict,
        }
        let mut param_target: Vec<Vec<Target>> = (0..n_fns)
            .map(|fi| vec![Target::Unseen; readonly_params[fi].len()])
            .collect();
        let mut has_any_call = vec![false; n_fns];

        for (caller_idx, caller) in program.functions.iter().enumerate() {
            if caller.blocks.is_empty() {
                continue;
            }
            let invs = &fn_invariants[caller_idx];
            let caller_pvals = &self_param_vals[caller_idx];
            for bb in &caller.blocks {
                for inst in &bb.insts {
                    let IrInst::Call {
                        func: cid, args, ..
                    } = inst
                    else {
                        continue;
                    };
                    let ci = *cid as usize;
                    if ci < first_clone_idx || ci >= n_fns || !eligible[ci] {
                        continue;
                    }
                    has_any_call[ci] = true;
                    for (pi, &arg) in args.iter().enumerate() {
                        if pi >= readonly_params[ci].len() || !readonly_params[ci][pi] {
                            continue;
                        }
                        if caller_idx == ci && caller_pvals.get(&arg) == Some(&pi) {
                            continue;
                        }
                        let resolved = invs.get(&arg).copied().filter(|val| {
                            matches!(
                                (&program.functions[ci].locals[pi].ty, val),
                                (IrType::Ref { .. }, CloneArgVal::GlobalAddr(..))
                                    if cfg.specialize_singleton_refs
                            ) || matches!(
                                (&program.functions[ci].locals[pi].ty, val),
                                (
                                    IrType::Int(_) | IrType::Enum { .. },
                                    CloneArgVal::ConstInt(_)
                                ) | (IrType::Bool, CloneArgVal::ConstBool(_))
                            )
                        });
                        let slot = &mut param_target[ci][pi];
                        match (*slot, resolved) {
                            (Target::Conflict, _) => {}
                            (_, None) => *slot = Target::Conflict,
                            (Target::Unseen, Some(v)) => *slot = Target::Unique(v),
                            (Target::Unique(pv), Some(v)) if pv == v => {}
                            (Target::Unique(_), Some(_)) => *slot = Target::Conflict,
                        }
                    }
                }
            }
        }

        let mut specs_by_fn: HashMap<usize, HashMap<usize, CloneArgVal>> = HashMap::new();
        for ci in first_clone_idx..n_fns {
            if !eligible[ci] || !has_any_call[ci] {
                continue;
            }
            let mut spec_map = HashMap::new();
            for (pi, target) in param_target[ci].iter().enumerate() {
                if let Target::Unique(val) = *target {
                    spec_map.insert(pi, val);
                }
            }
            if !spec_map.is_empty() {
                specs_by_fn.insert(ci, spec_map);
            }
        }
        if specs_by_fn.is_empty() {
            break;
        }

        let mut modified_fids: Vec<usize> = specs_by_fn.keys().copied().collect();
        modified_fids.sort_unstable();
        let mut body_modified_fids: Vec<usize> = Vec::new();
        for &ci in &modified_fids {
            all_modified.insert(ci);
            let spec_map = &specs_by_fn[&ci];
            let f = &mut program.functions[ci];
            let mut slot_remap: HashMap<SlotId, SlotId> = HashMap::new();
            let mut new_locals = Vec::with_capacity(f.locals.len());
            let mut new_param_count = 0usize;
            for (old_idx, mut loc) in std::mem::take(&mut f.locals).into_iter().enumerate() {
                if old_idx < f.param_count && spec_map.contains_key(&old_idx) {
                    continue;
                }
                let new_slot = new_locals.len() as SlotId;
                slot_remap.insert(loc.id, new_slot);
                loc.id = new_slot;
                if old_idx < f.param_count {
                    new_param_count += 1;
                }
                new_locals.push(loc);
            }
            f.locals = new_locals;
            f.param_count = new_param_count;
            f.specialize_params.retain_mut(|p| {
                if let Some(&ns) = slot_remap.get(&(*p as SlotId)) {
                    *p = ns as usize;
                    true
                } else {
                    false
                }
            });

            let mut spec_addr_vals: HashMap<ValueId, CloneArgVal> = HashMap::new();
            let mut next_val = f.next_val;
            for bb in &f.blocks {
                for inst in &bb.insts {
                    if let Some(d) = inst.dst() {
                        next_val = next_val.max(d + 1);
                    }
                    if let IrInst::AddrLocal { dst, slot } = inst
                        && let Some(&val) = spec_map.get(&(*slot as usize))
                    {
                        spec_addr_vals.insert(*dst, val);
                    }
                }
            }

            let emit_clone_arg = |out: &mut Vec<IrInst>,
                                  next_val: &mut ValueId,
                                  dst: ValueId,
                                  ty: IrType,
                                  v: CloneArgVal| {
                match v {
                    CloneArgVal::GlobalAddr(gid, off) => {
                        emit_static_addr_insts(out, next_val, dst, gid, off);
                    }
                    CloneArgVal::ConstInt(val) => {
                        out.push(IrInst::ConstInt { dst, ty, val });
                    }
                    CloneArgVal::ConstBool(val) => {
                        out.push(IrInst::ConstBool { dst, val });
                    }
                }
            };

            let mut body_changed = false;
            for bb in &mut f.blocks {
                let mut new_insts = Vec::with_capacity(bb.insts.len());
                for inst in std::mem::take(&mut bb.insts) {
                    match inst {
                        IrInst::AddrLocal { slot, .. }
                            if spec_map.contains_key(&(slot as usize)) =>
                        {
                            body_changed = true;
                        }
                        IrInst::LoadLocal { dst, slot, ty }
                            if spec_map.contains_key(&(slot as usize)) =>
                        {
                            let v = spec_map[&(slot as usize)];
                            emit_clone_arg(&mut new_insts, &mut next_val, dst, ty, v);
                            body_changed = true;
                        }
                        IrInst::LoadPtr { dst, addr, ty, .. }
                            if spec_addr_vals.contains_key(&addr) =>
                        {
                            let v = spec_addr_vals[&addr];
                            emit_clone_arg(&mut new_insts, &mut next_val, dst, ty, v);
                            body_changed = true;
                        }
                        mut other => {
                            match &mut other {
                                IrInst::LoadLocal { slot, .. }
                                | IrInst::StoreLocal { slot, .. }
                                | IrInst::AddrLocal { slot, .. } => {
                                    if let Some(&ns) = slot_remap.get(slot) {
                                        *slot = ns;
                                    }
                                }
                                _ => {}
                            }
                            new_insts.push(other);
                        }
                    }
                }
                bb.insts = new_insts;
            }
            f.next_val = next_val;
            if body_changed {
                body_modified_fids.push(ci);
            }
        }

        for (caller_idx, caller) in program.functions.iter_mut().enumerate() {
            let mut touched = false;
            for bb in &mut caller.blocks {
                for inst in &mut bb.insts {
                    if let IrInst::Call { func, args, .. } = inst
                        && let Some(spec_map) = specs_by_fn.get(&(*func as usize))
                    {
                        let mut kept = Vec::with_capacity(args.len());
                        for (pi, &a) in args.iter().enumerate() {
                            if !spec_map.contains_key(&pi) {
                                kept.push(a);
                            }
                        }
                        *args = kept;
                        touched = true;
                    }
                }
            }
            if touched {
                all_modified.insert(caller_idx);
            }
        }

        let goal = program.opt_goal;
        for &ci in &body_modified_fids {
            let fn_goal = program.functions[ci].opt_goal.unwrap_or(goal);
            optimize_function_for_goal(&mut program.functions[ci], cfg, fn_goal);
        }
    }

    all_modified
}

fn resolve_fn_clone_invariants(f: &crate::IrFunction) -> HashMap<ValueId, CloneArgVal> {
    let mut vals: HashMap<ValueId, CloneArgVal> = HashMap::new();
    let mut slot_store_count: HashMap<SlotId, usize> = HashMap::new();
    let mut slot_addr_taken: HashSet<SlotId> = HashSet::new();
    let mut slot_single_val: HashMap<SlotId, ValueId> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    slot_addr_taken.insert(*slot);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let c = slot_store_count.entry(*slot).or_default();
                    *c += 1;
                    if *c == 1 {
                        slot_single_val.insert(*slot, *val);
                    } else {
                        slot_single_val.remove(slot);
                    }
                }
                _ => {}
            }
        }
    }
    let mut slot_vals: HashMap<SlotId, CloneArgVal> = HashMap::new();

    for _ in 0..8 {
        let mut changed = false;
        for bb in &f.blocks {
            for inst in &bb.insts {
                let res = match inst {
                    IrInst::AddrGlobal { dst, global } => {
                        Some((*dst, CloneArgVal::GlobalAddr(*global, 0)))
                    }
                    IrInst::ConstInt { dst, val, .. } => Some((*dst, CloneArgVal::ConstInt(*val))),
                    IrInst::ConstBool { dst, val } => Some((*dst, CloneArgVal::ConstBool(*val))),
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => match vals.get(base) {
                        Some(&CloneArgVal::GlobalAddr(g, off)) => off
                            .checked_add(*byte_offset)
                            .map(|n| (*dst, CloneArgVal::GlobalAddr(g, n))),
                        _ => None,
                    },
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty: IrType::Ref { .. },
                        to_ty: IrType::Ref { .. },
                    } => vals.get(val).copied().map(|a| (*dst, a)),
                    IrInst::LoadLocal { dst, slot, .. } => {
                        slot_vals.get(slot).copied().map(|a| (*dst, a))
                    }
                    IrInst::Phi { dst, incoming, .. } if !incoming.is_empty() => {
                        let first = incoming[0].1;
                        vals.get(&first).copied().and_then(|a| {
                            incoming
                                .iter()
                                .all(|&(_, v)| vals.get(&v) == Some(&a))
                                .then_some((*dst, a))
                        })
                    }
                    _ => None,
                };
                if let Some((dst, target)) = res
                    && vals.insert(dst, target) != Some(target)
                {
                    changed = true;
                }
            }
        }
        for (&slot, &val) in &slot_single_val {
            if (slot as usize) >= f.param_count
                && !slot_addr_taken.contains(&slot)
                && let Some(&target) = vals.get(&val)
                && slot_vals.insert(slot, target) != Some(target)
            {
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    vals
}

fn collect_readonly_clone_params(f: &crate::IrFunction) -> (Vec<bool>, HashMap<ValueId, usize>) {
    let mut ro = vec![false; f.param_count];
    for (pi, loc) in f.locals.iter().enumerate().take(f.param_count) {
        if matches!(
            loc.ty,
            IrType::Ref { .. } | IrType::Int(_) | IrType::Enum { .. } | IrType::Bool
        ) {
            ro[pi] = true;
        }
    }
    let mut addr_vals: HashMap<ValueId, usize> = HashMap::new();
    let mut param_vals: HashMap<ValueId, usize> = HashMap::new();
    for bb in &f.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } if (*slot as usize) < f.param_count => {
                    ro[*slot as usize] = false;
                }
                IrInst::AddrLocal { dst, slot } if (*slot as usize) < f.param_count => {
                    if ro[*slot as usize] {
                        addr_vals.insert(*dst, *slot as usize);
                    }
                }
                IrInst::LoadLocal { dst, slot, .. } if (*slot as usize) < f.param_count => {
                    if ro[*slot as usize] {
                        param_vals.insert(*dst, *slot as usize);
                    }
                }
                _ => {}
            }
        }
    }
    if !addr_vals.is_empty() {
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } if addr_vals.contains_key(addr) => {
                        param_vals.insert(*dst, addr_vals[addr]);
                    }
                    _ => {
                        inst.for_each_use(|v| {
                            if let Some(&pi) = addr_vals.get(&v) {
                                ro[pi] = false;
                            }
                        });
                    }
                }
            }
            match &bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if let Some(&pi) = addr_vals.get(v) {
                        ro[pi] = false;
                    }
                }
                Terminator::Switch(sw) => {
                    if let Some(&pi) = addr_vals.get(&sw.discr) {
                        ro[pi] = false;
                    }
                }
                _ => {}
            }
        }
    }
    (ro, param_vals)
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
                LocalSlot::new(0, "mode".into(), u8t.clone(), false),
                LocalSlot::new(1, "x".into(), u8t.clone(), false),
            ],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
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
            ..Default::default()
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
            locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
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
            ..Default::default()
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
    fn cold_caller_only_specializes_explicit_requests() {
        let mut prog = IrProgram {
            functions: vec![make_branching_callee(), make_caller()],
            opt_goal: OptGoal::Speed,
            ..Default::default()
        };
        prog.functions[1].is_cold = true;
        assert_eq!(
            specialize_call_contexts(&mut prog, &OptConfig::default()),
            0
        );
        prog.functions[0].specialize_params = vec![0];
        assert_eq!(
            specialize_call_contexts(&mut prog, &OptConfig::default()),
            2
        );
        verify_program(&prog).unwrap();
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
        prog.functions[0].specialize_params = vec![0];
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
        prog.functions[0].source_file = Some(5);
        prog.functions[0].opt_goal = Some(OptGoal::Speed);
        prog.functions[0].space = Some("SramCode".into());
        prog.functions[0].space_recursive = true;
        prog.functions[0].is_cold = true;
        prog.functions[0].has_enum_match = true;
        prog.functions[0].track_caller = true;
        // Slot 0 is specialized away; slot 1 is remapped to slot 0 in clones.
        prog.functions[0].locals[0].space = Some("Dropped".into());
        prog.functions[0].locals[1].space = Some("XData".into());
        prog.functions[0].locals[1].range = Some((0, 100));

        let created = specialize_call_contexts(&mut prog, &OptConfig::default());
        assert_eq!(created, 2);
        for clone_id in [2u32, 3u32] {
            let c = &prog.functions[clone_id as usize];
            assert_eq!(c.source_file, Some(5));
            assert_eq!(c.space.as_deref(), Some("SramCode"));
            assert!(c.space_recursive);
            assert!(c.is_cold);
            assert!(c.has_enum_match);
            assert!(c.track_caller);
            assert_eq!(c.local_space(0), Some("XData"));
            assert_eq!(c.local_range(0), Some((0, 100)));
        }
    }

    #[test]
    fn specializes_singleton_static_ref_params_and_skips_multi_target_and_overlay_mismatch() {
        let u16t = IrType::Int(IntType::U16);
        let ref_u16 = IrType::Ref {
            inner: Box::new(u16t.clone()),
            mutable: true,
        };
        let make_callee = |id: u32, name: &str| IrFunction {
            id,
            name: name.into(),
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "p".into(), ref_u16.clone(), false),
                LocalSlot::new(1, "n".into(), u16t.clone(), false),
            ],
            ret_ty: u16t.clone(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: ref_u16.clone(),
                    },
                    IrInst::LoadPtr {
                        dst: 1,
                        addr: 0,
                        ty: u16t.clone(),
                        volatile: false,
                    },
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 1,
                        ty: u16t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u16t.clone(),
                        lhs: 1,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::StorePtr {
                        addr: 0,
                        val: 3,
                        ty: u16t.clone(),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(3)),
            }],
            next_val: 4,
            ..Default::default()
        };

        let make_global = |name: &str, owner: Option<(u32, u8)>| crate::IrGlobal {
            name: name.into(),
            ty: u16t.clone(),
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: None,
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: owner,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: Vec::new(),
        };

        let caller = IrFunction {
            id: 3,
            name: "main".into(),
            is_pub: true,
            ret_ty: u16t.clone(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::FieldAddr {
                        dst: 1,
                        base: 0,
                        byte_offset: 4,
                    },
                    IrInst::AddrGlobal { dst: 2, global: 1 },
                    IrInst::AddrGlobal { dst: 3, global: 2 },
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u16t.clone(),
                        val: 7,
                    },
                    // fn 0: always receives &G0 + 4 -> specialized!
                    IrInst::Call {
                        dst: Some(5),
                        func: 0,
                        args: vec![1, 4],
                        site_id: None,
                    },
                    // fn 1: receives G0 and G1 -> multi-target, must NOT specialize.
                    IrInst::Call {
                        dst: Some(6),
                        func: 1,
                        args: vec![0, 5],
                        site_id: None,
                    },
                    IrInst::Call {
                        dst: Some(7),
                        func: 1,
                        args: vec![2, 6],
                        site_id: None,
                    },
                    // fn 2 (unowned): receives overlay-owned G2 -> must NOT specialize before clone.
                    IrInst::Call {
                        dst: Some(8),
                        func: 2,
                        args: vec![3, 7],
                        site_id: None,
                    },
                ],
                term: Terminator::Return(Some(8)),
            }],
            next_val: 9,
            ..Default::default()
        };

        let mut prog = IrProgram {
            globals: vec![
                make_global("G0", None),
                make_global("G1", None),
                make_global("G2_OVL", Some((0, 1))),
            ],
            functions: vec![
                make_callee(0, "singleton_sub"),
                make_callee(1, "multi_target"),
                make_callee(2, "unowned_ovl_arg"),
                caller,
            ],
            opt_goal: OptGoal::Size,
            ..Default::default()
        };

        let specialized = specialize_singleton_ref_params(&mut prog, &OptConfig::z80(), false);
        assert_eq!(specialized, 1, "only singleton_sub should specialize");
        assert_eq!(prog.functions[0].param_count, 1);
        assert_eq!(prog.functions[1].param_count, 2);
        assert_eq!(prog.functions[2].param_count, 2);
        let has_addr_g0 = prog.functions[0]
            .blocks
            .iter()
            .flat_map(|b| b.insts.iter())
            .any(|i| matches!(i, IrInst::AddrGlobal { global: 0, .. }));
        assert!(has_addr_g0, "singleton_sub must reference AddrGlobal(0)");
        verify_program(&prog).expect("program must verify after singleton ref specialization");
    }
}
