//! Phase 3 Stage A: Cluster-local parallel MIR inlining (`aun-ir::inline::cluster_inline`).
//!
//! Partitions the program via [`crate::cluster::partition_program`] and runs intra-cluster
//! inlining + per-caller cleanup in parallel across all disjoint clusters before the global
//! cross-cluster inlining stage. Each cluster only clones its own member functions and merges
//! results back in canonical cluster-ID order, guaranteeing bit-for-bit determinism across
//! `--jobs 1` and `--jobs N`.

use std::collections::{HashMap, HashSet};

use super::{
    callee_has_inlineable_call, caller_ref_param_origin_slots, compute_fn_placements,
    compute_loop_hot_info, count_direct_calls, count_hot_direct_calls, fn_inst_cost_with,
    inline_one_call_site, is_leaf_fn_with, repeated_readers, should_inline_site,
};
use crate::cluster::ClusterPlan;
use crate::cost_model::TargetCostModel;
use crate::opt::{self, OptConfig};
use crate::{BlockId, InlineHint, IrFunction, IrInst, IrProgram, SlotId, ValueId};

type PriorityKey = (
    bool,
    bool,
    usize,
    usize,
    std::cmp::Reverse<usize>,
    usize,
    usize,
    usize,
);
type InlineCandidate = (PriorityKey, usize, usize, usize, usize, bool, usize);

struct ClusterInlineResult {
    modified_fns: Vec<(usize, IrFunction)>,
    new_local_ranges: Vec<((u32, SlotId), (i64, i64))>,
    updated_call_sites: Vec<((u32, BlockId, usize), u16)>,
    inlined_callees: Vec<u32>,
    spent_dup_budget: usize,
}

/// Runs Stage A cluster-local parallel inlining across all clusters in `plan`.
/// Returns `(any_changed, total_spent_dup_budget)` and records inlined callee IDs.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_cluster_local_inlining(
    program: &mut IrProgram,
    plan: &ClusterPlan,
    cfg: &OptConfig,
    cost_model: &dyn TargetCostModel,
    addr_taken: &HashSet<u32>,
    machine_fns: &HashSet<u32>,
    isr_roots: &HashSet<u32>,
    remaining_dup_budget: usize,
    inlined_callees: &mut HashSet<u32>,
) -> (bool, usize) {
    let _t = crate::timings::phase("ir::inline_cluster_local");
    let policy = &cfg.inline_policy;
    if policy.max_inline_rounds == 0 || plan.clusters.is_empty() {
        return (false, 0);
    }

    let n = program.functions.len();
    let call_counts = count_direct_calls(program);
    let hot_info = compute_loop_hot_info(program);
    let hot_call_counts = count_hot_direct_calls(program, &hot_info);
    let repeated = repeated_readers::find(program, policy);
    let placements = compute_fn_placements(program, addr_taken, isr_roots);

    let snapshot_metrics: Vec<(usize, usize, bool, bool)> =
        crate::parallel::par_map_indexed(&program.functions, |_, s| {
            let cost = fn_inst_cost_with(s, cost_model);
            let body_bytes = cost_model.fn_body_bytes(s);
            let is_leaf = is_leaf_fn_with(s, cost_model);
            let has_inlineable = callee_has_inlineable_call(
                program,
                s,
                &call_counts,
                &program.functions,
                addr_taken,
                machine_fns,
                isr_roots,
                &hot_info.callees,
                policy,
                cost_model,
            );
            (cost, body_bytes, is_leaf, has_inlineable)
        });
    let snapshot_costs: Vec<usize> = snapshot_metrics.iter().map(|m| m.0).collect();
    let snapshot_body_bytes: Vec<usize> = snapshot_metrics.iter().map(|m| m.1).collect();
    let snapshot_is_leaf: Vec<bool> = snapshot_metrics.iter().map(|m| m.2).collect();
    let snapshot_has_inlineable_call: Vec<bool> = snapshot_metrics.iter().map(|m| m.3).collect();

    let total_cluster_insts: usize = plan
        .clusters
        .iter()
        .map(|c| c.total_insts)
        .sum::<usize>()
        .max(1);
    let min_cluster_budget = (policy.max_tiny_leaf_insts * 4).min(remaining_dup_budget);

    // Run intra-cluster inlining + per-caller cleanup completely in parallel across clusters.
    let cluster_results: Vec<ClusterInlineResult> =
        crate::parallel::par_map_indexed(&plan.clusters, |cid, cluster| {
            let local_n = cluster.functions.len();
            if local_n < 2 {
                return ClusterInlineResult {
                    modified_fns: Vec::new(),
                    new_local_ranges: Vec::new(),
                    updated_call_sites: Vec::new(),
                    inlined_callees: Vec::new(),
                    spent_dup_budget: 0,
                };
            }

            let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity(local_n);
            let mut local_fns: Vec<IrFunction> = Vec::with_capacity(local_n);
            let mut local_fn_ids: HashSet<u32> = HashSet::with_capacity(local_n);
            for (li, &g_idx) in cluster.functions.iter().enumerate() {
                global_to_local.insert(g_idx, li);
                let f = program.functions[g_idx].clone();
                local_fn_ids.insert(f.id);
                local_fns.push(f);
            }

            // Extract only `local_ranges` entries belonging to functions in this cluster.
            let mut local_ranges: HashMap<(u32, SlotId), (i64, i64)> = program
                .local_ranges
                .iter()
                .filter(|((fid, _), _)| local_fn_ids.contains(fid))
                .map(|(&k, &v)| (k, v))
                .collect();
            let orig_range_count = local_ranges.len();

            let mut local_remaining_calls: Vec<usize> = cluster
                .functions
                .iter()
                .map(|&g_idx| call_counts[g_idx])
                .collect();
            let mut local_inlined_dup_insts: Vec<usize> = vec![0usize; local_n];
            let mut local_loop_bbs: Vec<HashSet<crate::BlockId>> = cluster
                .functions
                .iter()
                .map(|&g_idx| hot_info.loop_bbs[g_idx].clone())
                .collect();
            let mut local_loop_depth: Vec<HashMap<crate::BlockId, usize>> = cluster
                .functions
                .iter()
                .map(|&g_idx| hot_info.loop_depth[g_idx].clone())
                .collect();
            let mut local_ref_vals: Vec<HashSet<ValueId>> = local_fns
                .iter()
                .map(caller_ref_param_origin_slots)
                .collect();
            let mut modified_local: Vec<bool> = vec![false; local_n];

            // Intra-cluster caller adjacency for targeted dirty re-scanning.
            let mut local_callers_of: Vec<Vec<usize>> = vec![Vec::new(); local_n];
            for (li, f) in local_fns.iter().enumerate() {
                let mut seen = HashSet::new();
                for bb in &f.blocks {
                    for inst in &bb.insts {
                        if let IrInst::Call { func, .. } = inst
                            && let Some(&callee_li) = global_to_local.get(&(*func as usize))
                            && callee_li != li
                            && seen.insert(callee_li)
                        {
                            local_callers_of[callee_li].push(li);
                        }
                    }
                }
            }

            let proportional =
                remaining_dup_budget.saturating_mul(cluster.total_insts) / total_cluster_insts;
            let initial_local_budget = proportional
                .max(min_cluster_budget)
                .min(remaining_dup_budget);
            let mut local_budget = initial_local_budget;
            let mut local_inlined_callees: HashSet<u32> = HashSet::new();

            let compute_local_best = |caller_li: usize,
                                      caller_fn: &IrFunction,
                                      loop_bbs: &[HashSet<crate::BlockId>],
                                      loop_depth: &[HashMap<crate::BlockId, usize>],
                                      rem_calls: &[usize],
                                      dup_insts: &[usize],
                                      budget: usize,
                                      caller_ref_set: &HashSet<ValueId>|
             -> Option<InlineCandidate> {
                if caller_fn.blocks.is_empty() {
                    return None;
                }
                let caller_idx = cluster.functions[caller_li];
                let caller_cost = fn_inst_cost_with(caller_fn, cost_model);
                let mut best: Option<InlineCandidate> = None;
                for (bi, bb) in caller_fn.blocks.iter().enumerate() {
                    let is_hot_site =
                        loop_bbs[caller_li].contains(&bb.id) || hot_info.loop_hot_fns[caller_idx];
                    let site_bb_depth = loop_depth[caller_li].get(&bb.id).copied().unwrap_or(0);
                    let site_depth = site_bb_depth + usize::from(hot_info.loop_hot_fns[caller_idx]);
                    for (ii, inst) in bb.insts.iter().enumerate() {
                        let IrInst::Call { func, args, .. } = inst else {
                            continue;
                        };
                        let callee_idx = *func as usize;
                        if callee_idx >= n
                            || callee_idx == caller_idx
                            || plan.cluster_of(callee_idx) != cid
                        {
                            continue;
                        }
                        let Some(&callee_li) = global_to_local.get(&callee_idx) else {
                            continue;
                        };
                        let callee = &program.functions[callee_idx];
                        let caller_snap = &program.functions[caller_idx];
                        if let Some(space) = program.fn_spaces.get(&callee.id)
                            && (program.fn_spaces.get(&caller_snap.id) != Some(space)
                                || (program.fn_spaces_recursive.contains(&callee.id)
                                    && !program.fn_spaces_recursive.contains(&caller_snap.id)))
                        {
                            continue;
                        }
                        if !loop_bbs[caller_li].is_empty()
                            && !hot_info.loop_bbs[callee_idx].is_empty()
                            && callee.inline_hint != InlineHint::Always
                        {
                            continue;
                        }
                        let callee_cost = snapshot_costs[callee_idx];
                        let callee_is_leaf = snapshot_is_leaf[callee_idx];
                        let count = call_counts[callee_idx];
                        let hot_count = hot_call_counts[callee_idx];
                        if !should_inline_site(
                            program,
                            caller_fn,
                            caller_cost,
                            placements[caller_idx],
                            bb.id,
                            ii,
                            callee,
                            placements[callee_idx],
                            &placements,
                            callee_cost,
                            snapshot_body_bytes[callee_idx],
                            callee_is_leaf,
                            snapshot_has_inlineable_call[callee_idx],
                            repeated.contains(&(caller_idx, callee_idx)),
                            args,
                            count,
                            hot_count,
                            rem_calls[callee_li],
                            dup_insts[callee_li],
                            is_hot_site,
                            budget,
                            addr_taken,
                            machine_fns,
                            isr_roots,
                            &hot_info.callees,
                            caller_ref_set,
                            policy,
                            cost_model,
                        ) {
                            continue;
                        }
                        let hot_dup_sites = if count == 1 {
                            0
                        } else if hot_count == count {
                            hot_count.saturating_sub(1)
                        } else {
                            hot_count
                        };
                        let key: PriorityKey = (
                            !repeated.contains(&(caller_idx, callee_idx)),
                            !callee_is_leaf,
                            callee_cost,
                            hot_dup_sites,
                            std::cmp::Reverse(site_depth),
                            caller_idx,
                            bi,
                            ii,
                        );
                        if best.as_ref().is_none_or(|(bk, ..)| key < *bk) {
                            best = Some((
                                key,
                                caller_li,
                                bi,
                                ii,
                                callee_li,
                                is_hot_site,
                                site_bb_depth,
                            ));
                        }
                    }
                }
                best
            };

            let mut caller_best: Vec<Option<InlineCandidate>> = (0..local_n)
                .map(|li| {
                    compute_local_best(
                        li,
                        &local_fns[li],
                        &local_loop_bbs,
                        &local_loop_depth,
                        &local_remaining_calls,
                        &local_inlined_dup_insts,
                        local_budget,
                        &local_ref_vals[li],
                    )
                })
                .collect();
            let mut dirty_flags = vec![false; local_n];
            let mut dirty_list: Vec<usize> = Vec::new();
            let mut local_call_sites = program.call_site_ids.clone();

            loop {
                let mut best: Option<InlineCandidate> = None;
                for cand in caller_best.iter().flatten() {
                    if best.as_ref().is_none_or(|b| cand.0 < b.0) {
                        best = Some(*cand);
                    }
                }
                let Some((_, caller_li, bi, ii, callee_li, was_hot_site, site_bb_depth)) = best
                else {
                    break;
                };
                let callee_idx = cluster.functions[callee_li];
                let callee = &program.functions[callee_idx];
                let callee_cost = snapshot_costs[callee_idx];
                let count = call_counts[callee_idx];
                let prev_budget = local_budget;
                local_remaining_calls[callee_li] =
                    local_remaining_calls[callee_li].saturating_sub(1);
                if count != 1
                    && callee_cost > policy.max_tiny_leaf_insts
                    && callee.inline_hint != InlineHint::Always
                    && local_remaining_calls[callee_li] > 0
                {
                    local_budget = local_budget.saturating_sub(callee_cost);
                    local_inlined_dup_insts[callee_li] += callee_cost;
                }
                local_inlined_callees.insert(callee.id);
                let track_caller_site = if program.track_caller_fns.contains(&callee.id) {
                    let cid = local_fns[caller_li].id;
                    let cbb = local_fns[caller_li].blocks[bi].id;
                    local_call_sites.remove(&(cid, cbb, ii))
                } else {
                    None
                };
                let added_bbs = inline_one_call_site(
                    &mut local_fns[caller_li],
                    callee,
                    bi,
                    ii,
                    &mut local_ranges,
                    Some(&mut local_call_sites),
                    track_caller_site,
                );
                for bb in &callee.blocks {
                    for inst in &bb.insts {
                        if let IrInst::Call { func, .. } = inst
                            && let Some(&sub_li) = global_to_local.get(&(*func as usize))
                            && sub_li != caller_li
                            && !local_callers_of[sub_li].contains(&caller_li)
                        {
                            local_callers_of[sub_li].push(caller_li);
                        }
                    }
                }
                if was_hot_site {
                    local_loop_bbs[caller_li].extend(added_bbs.iter().copied());
                }
                if site_bb_depth > 0 {
                    for bb_id in added_bbs {
                        local_loop_depth[caller_li]
                            .entry(bb_id)
                            .or_insert(site_bb_depth);
                    }
                }
                local_ref_vals[caller_li] = caller_ref_param_origin_slots(&local_fns[caller_li]);
                modified_local[caller_li] = true;

                dirty_list.clear();
                let mut mark_dirty = |li: usize| {
                    if !dirty_flags[li] {
                        dirty_flags[li] = true;
                        dirty_list.push(li);
                    }
                };
                mark_dirty(caller_li);
                for &li in &local_callers_of[callee_li] {
                    mark_dirty(li);
                }
                if local_budget < prev_budget {
                    for (li, cand) in caller_best.iter().enumerate() {
                        if let Some(&(_, _, _, _, cand_callee_li, _, _)) = cand.as_ref()
                            && snapshot_costs[cluster.functions[cand_callee_li]] > local_budget
                        {
                            mark_dirty(li);
                        }
                    }
                }
                for &li in &dirty_list {
                    dirty_flags[li] = false;
                    caller_best[li] = compute_local_best(
                        li,
                        &local_fns[li],
                        &local_loop_bbs,
                        &local_loop_depth,
                        &local_remaining_calls,
                        &local_inlined_dup_insts,
                        local_budget,
                        &local_ref_vals[li],
                    );
                }
            }

            let mut modified_fns = Vec::new();
            let mut modified_fn_ids: HashSet<u32> = HashSet::new();
            for (li, mut func) in local_fns.into_iter().enumerate() {
                if modified_local[li] {
                    let goal = program.fn_opt_goal(func.id);
                    opt::optimize_function_for_goal(&mut func, cfg, goal);
                    modified_fn_ids.insert(func.id);
                    modified_fns.push((cluster.functions[li], func));
                }
            }
            let new_local_ranges = if local_ranges.len() > orig_range_count {
                let mut v: Vec<_> = local_ranges.into_iter().collect();
                v.sort_unstable_by_key(|&(k, _)| k);
                v
            } else {
                Vec::new()
            };
            let mut updated_call_sites: Vec<((u32, BlockId, usize), u16)> =
                if modified_fn_ids.is_empty() {
                    Vec::new()
                } else {
                    local_call_sites
                        .into_iter()
                        .filter(|&((fid, _, _), _)| modified_fn_ids.contains(&fid))
                        .collect()
                };
            updated_call_sites.sort_unstable_by_key(|&(k, _)| k);
            let mut inlined_vec: Vec<u32> = local_inlined_callees.into_iter().collect();
            inlined_vec.sort_unstable();
            ClusterInlineResult {
                modified_fns,
                new_local_ranges,
                updated_call_sites,
                inlined_callees: inlined_vec,
                spent_dup_budget: initial_local_budget.saturating_sub(local_budget),
            }
        });

    let mut any_changed = false;
    let mut total_spent = 0usize;
    let mut modified_call_site_fns: HashSet<u32> = HashSet::new();
    let mut merged_call_sites: Vec<((u32, BlockId, usize), u16)> = Vec::new();
    for res in cluster_results {
        total_spent = total_spent.saturating_add(res.spent_dup_budget);
        for cid_fn in res.inlined_callees {
            inlined_callees.insert(cid_fn);
        }
        for (k, v) in res.new_local_ranges {
            program.local_ranges.entry(k).or_insert(v);
        }
        for (g_idx, func) in res.modified_fns {
            modified_call_site_fns.insert(func.id);
            program.functions[g_idx] = func;
            any_changed = true;
        }
        merged_call_sites.extend(res.updated_call_sites);
    }
    if !modified_call_site_fns.is_empty() {
        program
            .call_site_ids
            .retain(|&(fid, _, _), _| !modified_call_site_fns.contains(&fid));
        for (k, v) in merged_call_sites {
            program.call_site_ids.insert(k, v);
        }
    }

    if any_changed {
        let remaining_calls = count_direct_calls(program);
        for f in &mut program.functions {
            if inlined_callees.contains(&f.id)
                && !f.blocks.is_empty()
                && !f.is_pub
                && f.export_name.is_none()
                && f.name != "main"
                && !f.is_test
                && f.interrupt_source.is_none()
                && !isr_roots.contains(&f.id)
                && !addr_taken.contains(&f.id)
                && !machine_fns.contains(&f.id)
                && remaining_calls[f.id as usize] == 0
            {
                f.blocks.clear();
                f.locals.clear();
                f.param_count = 0;
                f.next_val = 0;
            }
        }
    }

    (any_changed, total_spent)
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use crate::cluster::{
        ClusterOptMode, parse_cluster_opt_mode, should_use_cluster_opt, with_cluster_opt_mode,
    };
    use crate::cost_model::DefaultCostModel;
    use crate::opt::OptConfig;
    use crate::{
        ArithMode, BasicBlock, InlineHint, IntType, IrBinOp, IrFunction, IrInst, IrProgram, IrType,
        Terminator,
    };

    fn make_helper_and_caller(
        base_id: u32,
        overlay: Option<(u32, u8)>,
    ) -> (IrFunction, IrFunction) {
        let u8_ty = IrType::Int(IntType::U8);
        let helper = IrFunction {
            id: base_id,
            name: format!("helper_{base_id}"),
            is_pub: false,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: Vec::new(),
            ret_ty: u8_ty.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: overlay,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8_ty.clone(),
                        val: 41,
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8_ty.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(2)),
            }],
            next_val: 3,
        };
        let caller = IrFunction {
            id: base_id + 1,
            name: format!("caller_{base_id}"),
            is_pub: true,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: Vec::new(),
            ret_ty: u8_ty,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: overlay,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![IrInst::Call {
                    dst: Some(0),
                    func: base_id,
                    args: Vec::new(),
                }],
                term: Terminator::Return(Some(0)),
            }],
            next_val: 1,
        };
        (helper, caller)
    }

    #[test]
    fn cluster_opt_mode_parse_and_auto_threshold() {
        assert_eq!(parse_cluster_opt_mode("auto"), Ok(ClusterOptMode::Auto));
        assert_eq!(parse_cluster_opt_mode("ON"), Ok(ClusterOptMode::On));
        assert_eq!(parse_cluster_opt_mode("off"), Ok(ClusterOptMode::Off));
        assert!(parse_cluster_opt_mode("invalid").is_err());

        assert!(!should_use_cluster_opt(ClusterOptMode::Off, 100, 8));
        assert!(should_use_cluster_opt(ClusterOptMode::On, 4, 2));
        assert!(!should_use_cluster_opt(ClusterOptMode::Auto, 10, 4));
        assert!(!should_use_cluster_opt(ClusterOptMode::Auto, 64, 1));
        assert!(should_use_cluster_opt(ClusterOptMode::Auto, 32, 2));
    }

    #[test]
    fn cluster_local_inlining_is_valid_and_matches_across_job_counts() {
        let mut base = IrProgram::default();
        for cluster_i in 0..4u8 {
            let (h, c) = make_helper_and_caller(u32::from(cluster_i) * 2, Some((0, cluster_i)));
            base.functions.push(h);
            base.functions.push(c);
        }

        let cost_model = DefaultCostModel {
            ptr_bytes: 2,
            native_wide_arith: false,
        };
        let run_with_jobs = |jobs: usize| {
            let mut prog = base.clone();
            crate::parallel::set_jobs(jobs);
            with_cluster_opt_mode(ClusterOptMode::On, || {
                crate::inline::inline_functions_with_cost_model(
                    &mut prog,
                    &OptConfig::default(),
                    &cost_model,
                );
            });
            crate::verify::verify_program(&prog).expect("cluster-inlined MIR must verify");
            prog
        };

        let p1 = run_with_jobs(1);
        let p4 = run_with_jobs(4);
        crate::parallel::set_jobs(0);

        // Every cluster-private helper should have been inlined into its caller and cleared.
        for cluster_i in 0..4usize {
            assert!(
                p1.functions[cluster_i * 2].blocks.is_empty(),
                "cluster {cluster_i} helper should be inlined and cleared"
            );
            assert!(
                !p1.functions[cluster_i * 2 + 1]
                    .blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i, IrInst::Call { .. })),
                "cluster {cluster_i} caller should have no remaining call"
            );
        }
        assert_eq!(
            format!("{p1:?}"),
            format!("{p4:?}"),
            "cluster-local inlining must be bit-for-bit deterministic across --jobs 1 and 4"
        );
    }

    #[test]
    fn cluster_local_inlining_merges_updated_call_site_ids() {
        let mut prog = IrProgram::default();
        let u8_ty = IrType::Int(IntType::U8);

        // Helper 0 in cluster 0 has a branch on a parameter so `simplify_cfg` keeps the
        // continuation block distinct after inlining, letting us verify exact shifted
        // `(fn_id, bb_id, inst_idx)` coordinates for the surviving `#[track_caller]` call.
        let mut h0 = make_helper_and_caller(0, Some((0, 0))).0;
        h0.param_count = 1;
        h0.locals = vec![crate::LocalSlot {
            id: 0,
            name: "p".into(),
            ty: u8_ty.clone(),
            mutable: false,
        }];
        h0.blocks = vec![
            BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8_ty.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8_ty.clone(),
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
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
                insts: vec![IrInst::ConstInt {
                    dst: 3,
                    ty: u8_ty.clone(),
                    val: 10,
                }],
                term: Terminator::Return(Some(3)),
            },
            BasicBlock {
                id: 2,
                insts: vec![IrInst::ConstInt {
                    dst: 4,
                    ty: u8_ty.clone(),
                    val: 20,
                }],
                term: Terminator::Return(Some(4)),
            },
        ];
        h0.next_val = 5;

        // A second callee in cluster 0 that is marked #[track_caller] and will NOT be inlined
        // (InlineHint::Never), called right after `h0` in `c0`'s entry block.
        let mut tc_callee = make_helper_and_caller(2, Some((0, 0))).0;
        tc_callee.id = 2;
        tc_callee.name = "tc_callee".into();
        tc_callee.inline_hint = InlineHint::Never;

        let mut c0 = make_helper_and_caller(0, Some((0, 0))).1;
        c0.id = 1;
        c0.param_count = 1;
        c0.locals = vec![crate::LocalSlot {
            id: 0,
            name: "x".into(),
            ty: u8_ty.clone(),
            mutable: false,
        }];
        c0.blocks[0].insts = vec![
            IrInst::LoadLocal {
                dst: 0,
                slot: 0,
                ty: u8_ty.clone(),
            },
            IrInst::Call {
                dst: Some(1),
                func: 0,
                args: vec![0],
            },
            IrInst::Call {
                dst: Some(2),
                func: 2,
                args: Vec::new(),
            },
            IrInst::BinOp {
                dst: 3,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: u8_ty,
                lhs: 1,
                rhs: 2,
                site_id: 0,
            },
        ];
        c0.blocks[0].term = Terminator::Return(Some(3));
        c0.next_val = 4;

        // Second disjoint cluster so partitioning yields >= 2 clusters.
        let (h1, c1) = make_helper_and_caller(3, Some((0, 1)));

        prog.functions = vec![h0, c0, tc_callee, h1, c1];
        prog.track_caller_fns.insert(2);
        // `Call { func: 2 }` is originally at inst index 2 of block 0 in caller 1.
        prog.call_site_ids.insert((1, 0, 2), 77);
        // Also ensure an untouched function's call_site_ids entry is preserved.
        prog.call_site_ids.insert((99, 0, 0), 88);

        let cost_model = DefaultCostModel {
            ptr_bytes: 2,
            native_wide_arith: false,
        };
        with_cluster_opt_mode(ClusterOptMode::On, || {
            crate::inline::inline_functions_with_cost_model(
                &mut prog,
                &OptConfig::default(),
                &cost_model,
            );
        });

        let (call_bb, call_idx) = prog.functions[1]
            .blocks
            .iter()
            .find_map(|bb| {
                bb.insts.iter().enumerate().find_map(|(idx, inst)| {
                    matches!(inst, IrInst::Call { func: 2, .. }).then_some((bb.id, idx))
                })
            })
            .expect("call to InlineHint::Never track_caller callee must remain");

        assert_ne!(
            (call_bb, call_idx),
            (0, 2),
            "call should have moved into a continuation block after inlining h0"
        );
        assert_eq!(
            prog.call_site_ids.get(&(1, call_bb, call_idx)),
            Some(&77),
            "shifted call_site_ids entry must be merged back into program.call_site_ids: {:?}",
            prog.call_site_ids
        );
        assert!(
            !prog.call_site_ids.contains_key(&(1, 0, 2)),
            "stale pre-inline call_site_ids entry must be removed"
        );
        assert_eq!(prog.call_site_ids.get(&(99, 0, 0)), Some(&88));
    }
}
