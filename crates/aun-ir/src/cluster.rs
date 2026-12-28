//! Call-graph auto-clustering and compact per-function summaries (`aun-ir::cluster`).
//!
//! Partitions an [`IrProgram`] deterministically in $O(F + E)$ into low-cut clusters:
//! 1. **HSM Overlay State clusters** (`ClusterKind::OverlayState`) for mutually exclusive
//!    overlay state code and its exclusive private helpers.
//! 2. **ISR subgraph clusters** (`ClusterKind::Isr`) for interrupt handlers and helpers
//!    exclusively reachable from a single interrupt source.
//! 3. **Bounded Resident SCC clusters** (`ClusterKind::Resident`) formed by condensing
//!    strongly connected components (Tarjan's algorithm) and greedily packing call-adjacent
//!    SCCs up to bounded size limits.
//!
//! Also computes compact per-function [`FnSummary`] records in parallel so global WPO and
//! backend placement passes can inspect whole-program structure without rescanning bodies.

use crate::call_graph::{AddrTakenTargets, build_call_graph, mark_reachable};
use crate::{IrInst, IrProgram};
use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU8, Ordering};

/// Default maximum number of functions packed into a single `Resident` cluster.
pub const DEFAULT_MAX_CLUSTER_FNS: usize = 32;
/// Default maximum total MIR instructions packed into a single `Resident` cluster.
pub const DEFAULT_MAX_CLUSTER_INSTS: usize = 2048;
/// Minimum function count for `ClusterOptMode::Auto` to activate cluster-local MIR passes.
pub const AUTO_CLUSTER_OPT_MIN_FNS: usize = 32;

/// Controls whether Phase 3 cluster-local parallel MIR optimization (e.g. cluster-local
/// inlining before cross-cluster inlining) is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClusterOptMode {
    /// Activate when the program has at least 2 clusters and >= `AUTO_CLUSTER_OPT_MIN_FNS` functions.
    #[default]
    Auto,
    /// Always run cluster-local optimization (useful for testing and benchmarking).
    On,
    /// Disable cluster-local scoping and use the global whole-program priority queue.
    Off,
}

// 0 = unset, 1 = Auto, 2 = On, 3 = Off.
static GLOBAL_CLUSTER_OPT: AtomicU8 = AtomicU8::new(0);

thread_local! {
    static TLS_CLUSTER_OPT: Cell<u8> = const { Cell::new(0) };
}

fn encode_mode(mode: ClusterOptMode) -> u8 {
    match mode {
        ClusterOptMode::Auto => 1,
        ClusterOptMode::On => 2,
        ClusterOptMode::Off => 3,
    }
}

fn decode_mode(raw: u8) -> Option<ClusterOptMode> {
    match raw {
        1 => Some(ClusterOptMode::Auto),
        2 => Some(ClusterOptMode::On),
        3 => Some(ClusterOptMode::Off),
        _ => None,
    }
}

/// Parses `--cluster-opt` / `AUN_CLUSTER_OPT` (`auto`, `on`, `off`).
pub fn parse_cluster_opt_mode(val: &str) -> Result<ClusterOptMode, String> {
    match val.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(ClusterOptMode::Auto),
        "on" | "1" | "true" => Ok(ClusterOptMode::On),
        "off" | "0" | "false" => Ok(ClusterOptMode::Off),
        other => Err(format!(
            "invalid `--cluster-opt` value `{other}` (expected `auto`, `on`, or `off`)"
        )),
    }
}

/// Sets the process-wide cluster optimization mode (from CLI `--cluster-opt`).
pub fn set_cluster_opt_mode(mode: ClusterOptMode) {
    GLOBAL_CLUSTER_OPT.store(encode_mode(mode), Ordering::Relaxed);
}

/// Returns the active cluster optimization mode for the current thread/process.
/// Priority: thread-local override (`with_cluster_opt_mode`) > process-wide CLI override >
/// `AUN_CLUSTER_OPT` environment variable > `ClusterOptMode::Auto`.
pub fn active_cluster_opt_mode() -> ClusterOptMode {
    if let Some(m) = TLS_CLUSTER_OPT.with(|c| decode_mode(c.get())) {
        return m;
    }
    if let Some(m) = decode_mode(GLOBAL_CLUSTER_OPT.load(Ordering::Relaxed)) {
        return m;
    }
    if let Ok(v) = std::env::var("AUN_CLUSTER_OPT")
        && let Ok(m) = parse_cluster_opt_mode(&v)
    {
        return m;
    }
    ClusterOptMode::Auto
}

/// Runs `f` with a scoped thread-local [`ClusterOptMode`] override.
pub fn with_cluster_opt_mode<R>(mode: ClusterOptMode, f: impl FnOnce() -> R) -> R {
    struct Reset(u8);
    impl Drop for Reset {
        fn drop(&mut self) {
            TLS_CLUSTER_OPT.with(|c| c.set(self.0));
        }
    }
    let prev = TLS_CLUSTER_OPT.with(|c| {
        let old = c.get();
        c.set(encode_mode(mode));
        old
    });
    let _guard = Reset(prev);
    f()
}

/// Decides whether cluster-local MIR optimization should run for a program with
/// `fn_count` functions partitioned into `cluster_count` clusters.
pub fn should_use_cluster_opt(mode: ClusterOptMode, fn_count: usize, cluster_count: usize) -> bool {
    match mode {
        ClusterOptMode::On => cluster_count >= 1 && fn_count >= 2,
        ClusterOptMode::Off => false,
        ClusterOptMode::Auto => cluster_count >= 2 && fn_count >= AUTO_CLUSTER_OPT_MIN_FNS,
    }
}

/// Category of an automatically discovered compilation/optimization cluster.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClusterKind {
    /// Functions owned exclusively by an HSM overlay state `(machine_id, state_id)`.
    OverlayState { machine_id: u32, state_id: u8 },
    /// Functions exclusively reachable from an interrupt source (e.g. `"irq"`, `"nmi"`).
    Isr { source: String },
    /// Resident functions grouped by SCC and call-graph affinity.
    Resident { index: usize },
}

/// Compact per-function summary computed in parallel for $O(F + E)$ global analyses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnSummary {
    pub fn_id: u32,
    pub inst_count: usize,
    pub block_count: usize,
    pub is_leaf: bool,
    pub has_asm: bool,
    pub has_indirect_call: bool,
    pub is_addr_taken: bool,
    pub direct_callees: Vec<usize>,
    pub caller_count: usize,
    pub cluster_id: usize,
}

/// A single low-cut cluster of functions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Cluster {
    pub id: usize,
    pub kind: ClusterKind,
    /// Canonical sorted indices into `program.functions`.
    pub functions: Vec<usize>,
    pub total_insts: usize,
    pub internal_edges: usize,
    pub cut_edges: usize,
}

/// Whole-program auto-clustering result and per-function summary table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClusterPlan {
    pub clusters: Vec<Cluster>,
    /// Maps `fn_idx -> cluster_id` for every function in `program.functions`.
    pub fn_to_cluster: Vec<usize>,
    /// Compact summaries indexed by `fn_idx`.
    pub summaries: Vec<FnSummary>,
    pub total_edges: usize,
    pub total_cut_edges: usize,
}

impl ClusterPlan {
    /// Returns the cluster ID containing `fn_idx`.
    pub fn cluster_of(&self, fn_idx: usize) -> usize {
        self.fn_to_cluster[fn_idx]
    }

    /// Returns `true` if `a` and `b` belong to the same cluster.
    pub fn is_same_cluster(&self, a: usize, b: usize) -> bool {
        self.fn_to_cluster.get(a) == self.fn_to_cluster.get(b)
    }

    /// Formats a concise one-line summary suitable for `--timings` diagnostics.
    pub fn summary_line(&self) -> String {
        let mut n_overlay = 0usize;
        let mut n_isr = 0usize;
        let mut n_resident = 0usize;
        for c in &self.clusters {
            match c.kind {
                ClusterKind::OverlayState { .. } => n_overlay += 1,
                ClusterKind::Isr { .. } => n_isr += 1,
                ClusterKind::Resident { .. } => n_resident += 1,
            }
        }
        format!(
            "{} fns -> {} clusters ({} overlay, {} isr, {} resident), cut {}/{} edges",
            self.summaries.len(),
            self.clusters.len(),
            n_overlay,
            n_isr,
            n_resident,
            self.total_cut_edges,
            self.total_edges
        )
    }
}

/// Partitions `program` into deterministic low-cut clusters using default size limits.
pub fn partition_program(program: &IrProgram) -> ClusterPlan {
    partition_program_with_limits(program, DEFAULT_MAX_CLUSTER_FNS, DEFAULT_MAX_CLUSTER_INSTS)
}

/// Partitions `program` into deterministic low-cut clusters with explicit resident size limits.
pub fn partition_program_with_limits(
    program: &IrProgram,
    max_cluster_fns: usize,
    max_cluster_insts: usize,
) -> ClusterPlan {
    let n = program.functions.len();
    let max_cluster_fns = max_cluster_fns.max(1);
    let max_cluster_insts = max_cluster_insts.max(1);

    let callees = build_call_graph(program);
    let addr_taken = AddrTakenTargets::collect(program);
    let addr_taken_set: BTreeSet<usize> = addr_taken.all_non_isr.iter().copied().collect();

    // Compute per-function raw summaries in parallel.
    let mut summaries: Vec<FnSummary> =
        crate::parallel::par_map_indexed(&program.functions, |idx, f| {
            let mut inst_count = 0usize;
            let mut has_call = false;
            let mut has_asm = false;
            let mut has_indirect_call = false;
            for bb in &f.blocks {
                inst_count += bb.insts.len();
                for inst in &bb.insts {
                    match inst {
                        IrInst::Call { .. }
                        | IrInst::ExternCall { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. } => {
                            has_call = true;
                        }
                        IrInst::CallIndirect { .. } => {
                            has_call = true;
                            has_indirect_call = true;
                        }
                        IrInst::InlineAsm(_) => {
                            has_asm = true;
                        }
                        _ => {}
                    }
                }
            }
            let mut direct_callees = callees[idx].clone();
            direct_callees.sort_unstable();
            direct_callees.dedup();
            FnSummary {
                fn_id: f.id,
                inst_count,
                block_count: f.blocks.len(),
                is_leaf: !has_call && !has_asm,
                has_asm,
                has_indirect_call,
                is_addr_taken: addr_taken_set.contains(&idx),
                direct_callees,
                caller_count: 0,
                cluster_id: 0,
            }
        });

    for idx in 0..n {
        let targets = summaries[idx].direct_callees.clone();
        for c in targets {
            if c < n {
                summaries[c].caller_count += 1;
            }
        }
    }

    if n == 0 {
        return ClusterPlan {
            clusters: Vec::new(),
            fn_to_cluster: Vec::new(),
            summaries,
            total_edges: 0,
            total_cut_edges: 0,
        };
    }

    // Step 1: Identify HSM overlay-state ownership via the shared overlay analyzer.
    let overlay_owner = crate::inline::overlay_owners(program, &callees);
    let mut assigned: Vec<Option<ClusterKind>> = vec![None; n];
    for (idx, owner) in overlay_owner.into_iter().enumerate() {
        if let Some((machine_id, state_id)) = owner {
            assigned[idx] = Some(ClusterKind::OverlayState {
                machine_id,
                state_id,
            });
        }
    }

    // Step 2: Identify functions exclusively reachable from a single ISR source.
    let mut non_isr_reach = vec![false; n];
    for (idx, f) in program.functions.iter().enumerate() {
        if f.is_test || program.is_isr_root(f) || f.interrupt_source.is_some() {
            continue;
        }
        let is_non_isr_root = f.name == "main"
            || program.entry_fn == Some(f.id)
            || program.pre_init_fn == Some(f.id)
            || f.is_pub
            || f.export_name.is_some()
            || addr_taken_set.contains(&idx);
        if is_non_isr_root {
            mark_reachable(idx, &callees, &mut non_isr_reach);
        }
    }
    let mut isr_roots_by_source: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, f) in program.functions.iter().enumerate() {
        if f.is_test {
            continue;
        }
        if program.is_isr_root(f) || f.interrupt_source.is_some() {
            let source = f.interrupt_source.clone().unwrap_or_else(|| f.name.clone());
            isr_roots_by_source.entry(source).or_default().push(idx);
        }
    }
    let mut isr_owner: Vec<Option<Option<&str>>> = vec![None; n];
    for (source, roots) in &isr_roots_by_source {
        let mut reach = vec![false; n];
        for &r in roots {
            mark_reachable(r, &callees, &mut reach);
        }
        for idx in 0..n {
            if !reach[idx] {
                continue;
            }
            isr_owner[idx] = match isr_owner[idx] {
                None => Some(Some(source.as_str())),
                Some(Some(prev)) if prev == source.as_str() => Some(Some(source.as_str())),
                _ => Some(None), // Shared across multiple ISR sources -> keep resident.
            };
        }
    }
    for idx in 0..n {
        if assigned[idx].is_none()
            && !non_isr_reach[idx]
            && let Some(Some(source)) = isr_owner[idx]
        {
            assigned[idx] = Some(ClusterKind::Isr {
                source: source.to_string(),
            });
        }
    }

    // Collect overlay and ISR groups deterministically.
    let mut grouped: BTreeMap<ClusterKind, Vec<usize>> = BTreeMap::new();
    let mut resident_fns: Vec<usize> = Vec::new();
    for (idx, kind) in assigned.into_iter().enumerate() {
        if let Some(k) = kind {
            grouped.entry(k).or_default().push(idx);
        } else {
            resident_fns.push(idx);
        }
    }

    // Step 3: Partition remaining resident functions via Tarjan SCC + affinity packing.
    let resident_clusters = pack_resident_clusters(
        &resident_fns,
        &summaries,
        max_cluster_fns,
        max_cluster_insts,
    );

    let mut clusters: Vec<Cluster> = Vec::with_capacity(grouped.len() + resident_clusters.len());
    let mut fn_to_cluster = vec![0usize; n];

    for (kind, mut fns) in grouped {
        fns.sort_unstable();
        let cid = clusters.len();
        let total_insts = fns.iter().map(|&i| summaries[i].inst_count).sum();
        for &i in &fns {
            fn_to_cluster[i] = cid;
            summaries[i].cluster_id = cid;
        }
        clusters.push(Cluster {
            id: cid,
            kind,
            functions: fns,
            total_insts,
            internal_edges: 0,
            cut_edges: 0,
        });
    }

    for (res_idx, mut fns) in resident_clusters.into_iter().enumerate() {
        fns.sort_unstable();
        let cid = clusters.len();
        let total_insts = fns.iter().map(|&i| summaries[i].inst_count).sum();
        for &i in &fns {
            fn_to_cluster[i] = cid;
            summaries[i].cluster_id = cid;
        }
        clusters.push(Cluster {
            id: cid,
            kind: ClusterKind::Resident { index: res_idx },
            functions: fns,
            total_insts,
            internal_edges: 0,
            cut_edges: 0,
        });
    }

    // Step 4: Tally internal and cross-cluster cut edges.
    let mut total_edges = 0usize;
    let mut total_cut_edges = 0usize;
    for (u, sum) in summaries.iter().enumerate() {
        let cu = fn_to_cluster[u];
        for &v in &sum.direct_callees {
            if v >= n {
                continue;
            }
            total_edges += 1;
            if fn_to_cluster[v] == cu {
                clusters[cu].internal_edges += 1;
            } else {
                clusters[cu].cut_edges += 1;
                total_cut_edges += 1;
            }
        }
    }

    ClusterPlan {
        clusters,
        fn_to_cluster,
        summaries,
        total_edges,
        total_cut_edges,
    }
}

/// Computes strongly connected components (Tarjan's algorithm) over `resident_fns` and packs
/// them greedily into bounded clusters maximizing intra-cluster call-edge affinity.
fn pack_resident_clusters(
    resident_fns: &[usize],
    summaries: &[FnSummary],
    max_fns: usize,
    max_insts: usize,
) -> Vec<Vec<usize>> {
    if resident_fns.is_empty() {
        return Vec::new();
    }
    let m = resident_fns.len();
    let mut global_to_local: HashMap<usize, usize> = HashMap::with_capacity(m);
    for (li, &gi) in resident_fns.iter().enumerate() {
        global_to_local.insert(gi, li);
    }

    // Build local directed adjacency (sorted for determinism) and undirected adjacency for affinity.
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); m];
    let mut undir: Vec<Vec<usize>> = vec![Vec::new(); m];
    for (li, &gi) in resident_fns.iter().enumerate() {
        for &callee in &summaries[gi].direct_callees {
            if let Some(&lj) = global_to_local.get(&callee) {
                adj[li].push(lj);
                if li != lj {
                    undir[li].push(lj);
                    undir[lj].push(li);
                }
            }
        }
    }
    for e in &mut undir {
        e.sort_unstable();
        e.dedup();
    }

    // Iterative Tarjan's SCC so deep call graphs never overflow the host stack.
    let mut index_counter = 0usize;
    let mut indices = vec![usize::MAX; m];
    let mut lowlink = vec![0usize; m];
    let mut on_stack = vec![false; m];
    let mut tarjan_stack: Vec<usize> = Vec::with_capacity(m);
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    for start in 0..m {
        if indices[start] != usize::MAX {
            continue;
        }
        // Frame: (node, next_edge_idx)
        let mut dfs: Vec<(usize, usize)> = vec![(start, 0)];
        indices[start] = index_counter;
        lowlink[start] = index_counter;
        index_counter += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;

        while let Some((v, ei)) = dfs.last_mut() {
            let v_node = *v;
            if *ei < adj[v_node].len() {
                let w = adj[v_node][*ei];
                *ei += 1;
                if indices[w] == usize::MAX {
                    indices[w] = index_counter;
                    lowlink[w] = index_counter;
                    index_counter += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    dfs.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v_node] = lowlink[v_node].min(indices[w]);
                }
            } else {
                if lowlink[v_node] == indices[v_node] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v_node {
                            break;
                        }
                    }
                    comp.sort_unstable();
                    sccs.push(comp);
                }
                let finished = v_node;
                dfs.pop();
                if let Some((parent, _)) = dfs.last() {
                    lowlink[*parent] = lowlink[*parent].min(lowlink[finished]);
                }
            }
        }
    }

    // Tarjan emits SCCs in reverse topological order (callees before callers). Reverse so
    // callers seed clusters and their private/leaf helpers naturally pack into them.
    sccs.reverse();

    let mut bins: Vec<Vec<usize>> = Vec::new();
    let mut bin_insts: Vec<usize> = Vec::new();
    let mut local_to_bin: Vec<Option<usize>> = vec![None; m];

    for comp in sccs {
        let comp_insts: usize = comp
            .iter()
            .map(|&li| summaries[resident_fns[li]].inst_count)
            .sum();

        // Score already-open bins by undirected call affinity to `comp`.
        let mut affinity: HashMap<usize, usize> = HashMap::new();
        for &li in &comp {
            for &nb in &undir[li] {
                if let Some(b) = local_to_bin[nb] {
                    *affinity.entry(b).or_insert(0) += 1;
                }
            }
        }

        let mut best_bin: Option<(usize, usize)> = None; // (affinity_score, bin_idx)
        for (b_idx, score) in affinity {
            if bins[b_idx].len() + comp.len() <= max_fns
                && bin_insts[b_idx] + comp_insts <= max_insts
                && best_bin.is_none_or(|(best_score, best_i)| {
                    (score, std::cmp::Reverse(b_idx)) > (best_score, std::cmp::Reverse(best_i))
                })
            {
                best_bin = Some((score, b_idx));
            }
        }

        let target_bin = if let Some((_, b_idx)) = best_bin {
            b_idx
        } else {
            bins.push(Vec::new());
            bin_insts.push(0);
            bins.len() - 1
        };

        for &li in &comp {
            local_to_bin[li] = Some(target_bin);
            bins[target_bin].push(resident_fns[li]);
        }
        bin_insts[target_bin] += comp_insts;
    }

    bins
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, InlineHint, IntType, IrFunction, IrType, Terminator};

    fn make_fn(id: u32, name: &str, callees: &[u32], extra_nops: usize) -> IrFunction {
        let mut insts = Vec::new();
        let mut next_val = 0u32;
        for &c in callees {
            insts.push(IrInst::Call {
                dst: None,
                func: c,
                args: Vec::new(),
                site_id: None,
            });
        }
        for _ in 0..extra_nops {
            insts.push(IrInst::ConstInt {
                dst: next_val,
                ty: IrType::Int(IntType::U8),
                val: 1,
            });
            next_val += 1;
        }
        IrFunction {
            id,
            name: name.to_string(),
            is_pub: name == "main",
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: Vec::new(),
            ret_ty: IrType::Unit,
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
                insts,
                term: Terminator::Return(None),
            }],
            next_val,
            ..Default::default()
        }
    }

    #[test]
    fn partitions_isr_and_bounded_resident_sccs_deterministically() {
        let mut prog = IrProgram::default();
        // 0: main -> calls 1 (sub_a) and 3 (sub_b)
        // 1: sub_a <-> 2: sub_a_helper (SCC of size 2)
        // 3: sub_b -> 4: sub_b_leaf
        // 5: isr_tick (ISR) -> 6: isr_helper (ISR-exclusive)
        prog.functions.push(make_fn(0, "main", &[1, 3], 4));
        prog.functions.push(make_fn(1, "sub_a", &[2], 4));
        prog.functions.push(make_fn(2, "sub_a_helper", &[1], 4));
        prog.functions.push(make_fn(3, "sub_b", &[4], 4));
        prog.functions.push(make_fn(4, "sub_b_leaf", &[], 4));
        let mut isr = make_fn(5, "isr_tick", &[6], 4);
        isr.interrupt_source = Some("irq".to_string());
        prog.functions.push(isr);
        prog.functions.push(make_fn(6, "isr_helper", &[], 4));

        // Limit resident clusters to 3 functions so sub_a SCC and sub_b stay well-grouped.
        let prev_jobs = crate::parallel::jobs();
        crate::parallel::set_jobs(1);
        let plan_1 = partition_program_with_limits(&prog, 3, 256);
        crate::parallel::set_jobs(4);
        let plan_4 = partition_program_with_limits(&prog, 3, 256);
        crate::parallel::set_jobs(prev_jobs);
        assert_eq!(
            plan_1, plan_4,
            "auto-clustering must be bit-identical across job counts"
        );

        // ISR root and its exclusive helper are placed in an Isr cluster.
        assert_eq!(plan_1.cluster_of(5), plan_1.cluster_of(6));
        assert_eq!(
            plan_1.clusters[plan_1.cluster_of(5)].kind,
            ClusterKind::Isr {
                source: "irq".to_string()
            }
        );

        // Mutually recursive SCC (1, 2) must stay in the same Resident cluster.
        assert_eq!(plan_1.cluster_of(1), plan_1.cluster_of(2));
        // sub_b and its leaf helper (3, 4) pack together.
        assert_eq!(plan_1.cluster_of(3), plan_1.cluster_of(4));
        // Summaries match direct call counts.
        assert!(plan_1.summaries[4].is_leaf);
        assert!(!plan_1.summaries[0].is_leaf);
        assert_eq!(plan_1.summaries[6].caller_count, 1);
    }
}
