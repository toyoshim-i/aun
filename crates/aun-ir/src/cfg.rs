//! Control-flow graph, Cooper-Harvey-Kennedy dominator tree, dominance frontier,
//! and natural loop detection for `aun-ir`.

use crate::{BlockId, BranchHint, IrFunction, IrInst, SlotId, Terminator, ValueId};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

impl Terminator {
    /// Visits every distinct or listed successor block target of this terminator.
    pub fn for_each_succ(&self, mut f: impl FnMut(BlockId)) {
        match self {
            Terminator::Goto(t) => f(*t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                f(*then_bb);
                if *else_bb != *then_bb {
                    f(*else_bb);
                }
            }
            Terminator::Switch(sw) => {
                let mut seen = Vec::with_capacity(sw.cases.len() + 1);
                for &(_, tgt) in &sw.cases {
                    if !seen.contains(&tgt) {
                        seen.push(tgt);
                        f(tgt);
                    }
                }
                if !seen.contains(&sw.default_bb) {
                    f(sw.default_bb);
                }
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    /// Visits every mutable successor block reference of this terminator (including duplicates).
    pub fn for_each_succ_mut(&mut self, mut f: impl FnMut(&mut BlockId)) {
        match self {
            Terminator::Goto(t) => f(t),
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                f(then_bb);
                f(else_bb);
            }
            Terminator::Switch(sw) => {
                for (_, tgt) in &mut sw.cases {
                    f(tgt);
                }
                f(&mut sw.default_bb);
            }
            Terminator::Return(_) | Terminator::Unreachable => {}
        }
    }

    /// Visits every SSA value read by this terminator.
    pub fn for_each_use(&self, mut f: impl FnMut(ValueId)) {
        match self {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => f(*v),
            Terminator::Switch(sw) => f(sw.discr),
            Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
        }
    }

    /// Returns true if `val` is read by this terminator.
    pub fn uses_val(&self, val: ValueId) -> bool {
        let mut found = false;
        self.for_each_use(|u| {
            if u == val {
                found = true;
            }
        });
        found
    }

    /// Remaps every SSA value read by this terminator via `f`.
    pub fn remap_uses(&mut self, mut f: impl FnMut(ValueId) -> ValueId) {
        match self {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => *v = f(*v),
            Terminator::Switch(sw) => sw.discr = f(sw.discr),
            Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
        }
    }
}

/// A natural loop identified by a back-edge `latch -> header` where `header` dominates `latch`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NaturalLoop {
    pub header: BlockId,
    pub latch: BlockId,
    pub body: BTreeSet<BlockId>,
}

#[derive(Debug, Clone)]
struct DomTree {
    idom_idx: Vec<Option<usize>>,
    dom_children: Vec<Vec<BlockId>>,
}

/// Control-flow and on-demand dominance/loop analysis for a single `IrFunction`.
///
/// Building a [`Cfg`] only computes edges, reachability, and RPO in $O(V + E)$.
/// The dominator tree, dominance frontiers, and natural loops are computed lazily
/// on first query and cached inside [`OnceLock`] cells.
#[derive(Debug, Clone)]
pub struct Cfg {
    id_to_idx: HashMap<BlockId, usize>,
    idx_to_id: Vec<BlockId>,
    entry_idx: Option<usize>,
    reachable: Vec<bool>,
    rpo_indices: Vec<usize>,
    rpo_ids: Vec<BlockId>,
    rpo_num: Vec<Option<usize>>,
    succ_indices: Vec<Vec<usize>>,
    pred_indices: Vec<Vec<usize>>,
    succs: Vec<Vec<BlockId>>,
    preds: Vec<Vec<BlockId>>,
    dom: OnceLock<DomTree>,
    df: OnceLock<Vec<Vec<BlockId>>>,
    loops: OnceLock<Vec<NaturalLoop>>,
}

impl Cfg {
    /// Builds the control-flow graph, reachability, and RPO for `func`.
    /// Dominators, dominance frontiers, and natural loops are computed lazily on demand.
    pub fn build(func: &IrFunction) -> Self {
        let num_blocks = func.blocks.len();
        let mut id_to_idx = HashMap::with_capacity(num_blocks);
        let mut idx_to_id = Vec::with_capacity(num_blocks);
        for (idx, bb) in func.blocks.iter().enumerate() {
            id_to_idx.insert(bb.id, idx);
            idx_to_id.push(bb.id);
        }

        let entry_idx = id_to_idx
            .get(&0)
            .copied()
            .or(if num_blocks > 0 { Some(0) } else { None });

        let mut succ_indices = vec![Vec::new(); num_blocks];
        let mut pred_indices = vec![Vec::new(); num_blocks];
        let mut succs = vec![Vec::new(); num_blocks];
        let mut preds = vec![Vec::new(); num_blocks];

        for (idx, bb) in func.blocks.iter().enumerate() {
            bb.term.for_each_succ(|target| {
                if let Some(&t_idx) = id_to_idx.get(&target) {
                    succ_indices[idx].push(t_idx);
                    succs[idx].push(target);
                    pred_indices[t_idx].push(idx);
                    preds[t_idx].push(bb.id);
                }
            });
        }

        // Iterative DFS to compute reachability and postorder.
        let mut reachable = vec![false; num_blocks];
        let mut postorder = Vec::with_capacity(num_blocks);
        if let Some(entry) = entry_idx {
            let mut stack: Vec<(usize, usize)> = Vec::new();
            reachable[entry] = true;
            stack.push((entry, 0));
            while let Some((node, next_edge)) = stack.last_mut() {
                let u = *node;
                if *next_edge < succ_indices[u].len() {
                    let v = succ_indices[u][*next_edge];
                    *next_edge += 1;
                    if !reachable[v] {
                        reachable[v] = true;
                        stack.push((v, 0));
                    }
                } else {
                    postorder.push(u);
                    stack.pop();
                }
            }
        }

        postorder.reverse();
        let rpo_indices = postorder;
        let rpo_ids: Vec<BlockId> = rpo_indices.iter().map(|&idx| idx_to_id[idx]).collect();
        let mut rpo_num = vec![None; num_blocks];
        for (pos, &idx) in rpo_indices.iter().enumerate() {
            rpo_num[idx] = Some(pos);
        }

        Self {
            id_to_idx,
            idx_to_id,
            entry_idx,
            reachable,
            rpo_indices,
            rpo_ids,
            rpo_num,
            succ_indices,
            pred_indices,
            succs,
            preds,
            dom: OnceLock::new(),
            df: OnceLock::new(),
            loops: OnceLock::new(),
        }
    }

    fn dom_tree(&self) -> &DomTree {
        self.dom.get_or_init(|| {
            let num_blocks = self.idx_to_id.len();
            // Cooper-Harvey-Kennedy iterative dominator algorithm.
            let mut idom_idx: Vec<Option<usize>> = vec![None; num_blocks];
            if let Some(entry) = self.entry_idx {
                idom_idx[entry] = Some(entry);
                let mut changed = true;
                while changed {
                    changed = false;
                    for &b in self.rpo_indices.iter().skip(1) {
                        let mut new_idom: Option<usize> = None;
                        for &p in &self.pred_indices[b] {
                            if idom_idx[p].is_some() {
                                new_idom = Some(match new_idom {
                                    None => p,
                                    Some(cur) => intersect(p, cur, &idom_idx, &self.rpo_num),
                                });
                            }
                        }
                        if new_idom.is_some() && idom_idx[b] != new_idom {
                            idom_idx[b] = new_idom;
                            changed = true;
                        }
                    }
                }
            }
            let mut dom_children = vec![Vec::new(); num_blocks];
            for &b in self.rpo_indices.iter().skip(1) {
                if let Some(parent) = idom_idx[b] {
                    dom_children[parent].push(self.idx_to_id[b]);
                }
            }
            DomTree {
                idom_idx,
                dom_children,
            }
        })
    }

    fn df_table(&self) -> &[Vec<BlockId>] {
        self.df.get_or_init(|| {
            let num_blocks = self.idx_to_id.len();
            let idom_idx = &self.dom_tree().idom_idx;
            let mut df_sets: Vec<BTreeSet<BlockId>> = vec![BTreeSet::new(); num_blocks];
            for &b in &self.rpo_indices {
                let reach_preds: Vec<usize> = self.pred_indices[b]
                    .iter()
                    .copied()
                    .filter(|&p| self.reachable[p])
                    .collect();
                if reach_preds.len() >= 2 {
                    let b_idom = idom_idx[b].expect("reachable join node must have idom");
                    let b_id = self.idx_to_id[b];
                    for p in reach_preds {
                        let mut runner = p;
                        while runner != b_idom {
                            df_sets[runner].insert(b_id);
                            runner = idom_idx[runner].expect("dominator chain must reach entry");
                        }
                    }
                }
            }
            df_sets
                .into_iter()
                .map(|s| s.into_iter().collect())
                .collect()
        })
    }

    pub fn block_idx(&self, bb: BlockId) -> Option<usize> {
        self.id_to_idx.get(&bb).copied()
    }

    pub fn num_blocks(&self) -> usize {
        self.idx_to_id.len()
    }

    pub fn entry_block(&self) -> Option<BlockId> {
        self.entry_idx.map(|idx| self.idx_to_id[idx])
    }

    pub fn is_reachable(&self, bb: BlockId) -> bool {
        self.id_to_idx
            .get(&bb)
            .is_some_and(|&idx| self.reachable[idx])
    }

    /// Reachable blocks in Reverse Postorder.
    pub fn rpo(&self) -> &[BlockId] {
        &self.rpo_ids
    }

    /// RPO position of a reachable block (`0` for the entry block).
    pub fn rpo_pos(&self, bb: BlockId) -> Option<usize> {
        self.id_to_idx.get(&bb).and_then(|&idx| self.rpo_num[idx])
    }

    /// Dense block indices in Reverse Postorder.
    pub fn rpo_indices(&self) -> &[usize] {
        &self.rpo_indices
    }

    pub fn succs(&self, bb: BlockId) -> &[BlockId] {
        self.id_to_idx.get(&bb).map_or(&[], |&idx| &self.succs[idx])
    }

    pub fn preds(&self, bb: BlockId) -> &[BlockId] {
        self.id_to_idx.get(&bb).map_or(&[], |&idx| &self.preds[idx])
    }

    pub fn reachable_preds(&self, bb: BlockId) -> Vec<BlockId> {
        self.preds(bb)
            .iter()
            .copied()
            .filter(|&p| self.is_reachable(p))
            .collect()
    }

    /// Immediate strict dominator of `bb`, or `None` for the entry block and unreachable blocks.
    pub fn idom(&self, bb: BlockId) -> Option<BlockId> {
        let idx = *self.id_to_idx.get(&bb)?;
        if Some(idx) == self.entry_idx || !self.reachable[idx] {
            return None;
        }
        self.dom_tree().idom_idx[idx].map(|parent| self.idx_to_id[parent])
    }

    /// Direct children of `bb` in the dominator tree.
    pub fn dom_children(&self, bb: BlockId) -> &[BlockId] {
        self.id_to_idx
            .get(&bb)
            .map_or(&[], |&idx| &self.dom_tree().dom_children[idx])
    }

    /// Dominance frontier of `bb`.
    pub fn df(&self, bb: BlockId) -> &[BlockId] {
        self.id_to_idx
            .get(&bb)
            .map_or(&[], |&idx| &self.df_table()[idx])
    }

    /// Returns `true` if reachable block `a` dominates reachable block `b`.
    pub fn dominates(&self, a: BlockId, b: BlockId) -> bool {
        let Some(&a_idx) = self.id_to_idx.get(&a) else {
            return false;
        };
        let Some(&b_idx) = self.id_to_idx.get(&b) else {
            return false;
        };
        dominates_idx(
            a_idx,
            b_idx,
            self.entry_idx,
            &self.reachable,
            &self.dom_tree().idom_idx,
        )
    }

    /// Returns `true` if `a != b` and `a` dominates `b`.
    pub fn strictly_dominates(&self, a: BlockId, b: BlockId) -> bool {
        a != b && self.dominates(a, b)
    }

    pub fn natural_loops(&self) -> &[NaturalLoop] {
        self.loops.get_or_init(|| {
            let idom_idx = &self.dom_tree().idom_idx;
            let mut loops = Vec::new();
            for &latch in &self.rpo_indices {
                for &header in &self.succ_indices[latch] {
                    if dominates_idx(header, latch, self.entry_idx, &self.reachable, idom_idx) {
                        let mut body_idx = BTreeSet::new();
                        body_idx.insert(header);
                        body_idx.insert(latch);
                        if latch != header {
                            let mut worklist = vec![latch];
                            while let Some(node) = worklist.pop() {
                                for &p in &self.pred_indices[node] {
                                    if self.reachable[p] && body_idx.insert(p) {
                                        worklist.push(p);
                                    }
                                }
                            }
                        }
                        let body: BTreeSet<BlockId> =
                            body_idx.into_iter().map(|i| self.idx_to_id[i]).collect();
                        loops.push(NaturalLoop {
                            header: self.idx_to_id[header],
                            latch: self.idx_to_id[latch],
                            body,
                        });
                    }
                }
            }
            loops.sort_by_key(|lp| {
                let h_rpo = self
                    .id_to_idx
                    .get(&lp.header)
                    .and_then(|&i| self.rpo_num[i])
                    .unwrap_or(usize::MAX);
                let l_rpo = self
                    .id_to_idx
                    .get(&lp.latch)
                    .and_then(|&i| self.rpo_num[i])
                    .unwrap_or(usize::MAX);
                (h_rpo, l_rpo)
            });
            loops
        })
    }

    /// Whether `to` is reachable from `from` without passing through `avoid`.
    pub fn reaches_avoiding(&self, from: BlockId, to: BlockId, avoid: BlockId) -> bool {
        let mut stack = vec![from];
        let mut seen: HashSet<BlockId> = HashSet::new();
        while let Some(b) = stack.pop() {
            if b == to {
                return true;
            }
            if b == avoid || !seen.insert(b) {
                continue;
            }
            stack.extend(self.succs(b).iter().copied());
        }
        false
    }

    /// Computes the nearest common dominator of a slice of reachable blocks.
    pub fn dom_lca(&self, blocks: &[BlockId]) -> Option<BlockId> {
        let mut cur = *blocks.first()?;
        if !self.is_reachable(cur) {
            return None;
        }
        for &b in blocks.iter().skip(1) {
            if !self.is_reachable(b) {
                return None;
            }
            let mut a = cur;
            let mut c = b;
            while a != c {
                let ra = self.rpo_pos(a)?;
                let rc = self.rpo_pos(c)?;
                if ra > rc {
                    a = self.idom(a)?;
                } else {
                    c = self.idom(c)?;
                }
            }
            cur = a;
        }
        Some(cur)
    }

    /// Computes static per-block execution weights with loop-depth scaling and
    /// loop-conditional arm discounting (#250, #252, #560).
    ///
    /// Natural loops sharing the same header (e.g. a `while` loop with early
    /// `continue` back-edges) are merged so `loop_depth` is not double-counted
    /// and cold arms that fail to dominate every loop latch are discounted.
    ///
    /// Blocks at loop depth `d` receive base weight `1 << (d + 1).min(4)`.
    /// Blocks inside conditional arms of their innermost natural loop (neither
    /// the loop header nor dominating all loop latches) are discounted by half
    /// (minimum 1) relative to unconditional loop-body / latch blocks.
    pub fn block_weights(&self, func: &IrFunction) -> Vec<usize> {
        let loop_info = crate::analysis::LoopInfo::compute(self, func);
        func.blocks
            .iter()
            .enumerate()
            .map(|(bi, bb)| {
                let bw = 1usize << (loop_info.depth(bi) + 1).min(4);
                if let Some(lp) = loop_info.innermost(bi)
                    && bb.id != lp.header
                    && !lp.latches.iter().all(|&l| self.dominates(bb.id, l))
                {
                    (bw / 2).max(1)
                } else {
                    bw
                }
            })
            .collect()
    }
}

/// Blocks that cannot be reached without taking an explicitly unlikely edge.
/// A shared continuation stays warm if any unhinted or likely path reaches it.
pub(crate) fn hinted_cold_blocks(f: &IrFunction) -> HashSet<BlockId> {
    if f.branch_hints.is_empty() || f.blocks.is_empty() {
        return HashSet::new();
    }
    let by_id: HashMap<_, _> = f.blocks.iter().map(|b| (b.id, b)).collect();
    let mut cold: HashSet<_> = by_id.keys().copied().collect();
    let mut work = vec![f.blocks[0].id];
    while let Some(id) = work.pop() {
        if !cold.remove(&id) {
            continue;
        }
        let term = &by_id[&id].term;
        if let (
            Terminator::Branch {
                then_bb, else_bb, ..
            },
            Some(hint),
        ) = (term, f.branch_hints.get(&id))
        {
            work.push(match hint {
                BranchHint::Likely => *then_bb,
                BranchHint::Unlikely => *else_bb,
            });
        } else {
            term.for_each_succ(|succ| work.push(succ));
        }
    }
    cold
}

/// Computes a greedy trace-based basic-block emission order that places the hot
/// non-exit continuation immediately after each branch so taken branches become
/// 0-cycle fallthroughs (#327).
///
/// Shared across backends (`aun-arm`, `aun-aarch64`, etc.) so branch hints,
/// cold side-arm deferral, and single-predecessor fallthroughs work uniformly.
pub fn compute_bb_emit_order(func: &IrFunction) -> Vec<usize> {
    let n = func.blocks.len();
    if n <= 2 {
        return (0..n).collect();
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let cfg = Cfg::build(func);
    let mut loop_depth = vec![0usize; n];
    for lp in cfg.natural_loops() {
        for &bid in &lp.body {
            if let Some(&bi) = id_to_idx.get(&bid) {
                loop_depth[bi] += 1;
            }
        }
    }
    let mut in_deg = vec![0usize; n];
    for blk in &func.blocks {
        blk.term.for_each_succ(|t| {
            if let Some(&ti) = id_to_idx.get(&t) {
                in_deg[ti] += 1;
            }
        });
    }

    let mut placed = vec![false; n];
    let mut order = Vec::with_capacity(n);
    let mut seed = 0usize;
    while order.len() < n {
        while seed < n && placed[seed] {
            seed += 1;
        }
        if seed >= n {
            break;
        }
        let mut cur = seed;
        while !placed[cur] {
            placed[cur] = true;
            order.push(cur);
            let blk = &func.blocks[cur];
            let next_cand = match blk.term {
                Terminator::Goto(t) => id_to_idx.get(&t).copied().filter(|&ti| !placed[ti]),
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    let ti = id_to_idx.get(&then_bb).copied().filter(|&x| !placed[x]);
                    let ei = id_to_idx.get(&else_bb).copied().filter(|&x| !placed[x]);
                    match (ti, ei) {
                        (Some(t), Some(e)) => {
                            // 1. Explicit branch hints take top priority.
                            if let Some(&hint) = func.branch_hints.get(&blk.id) {
                                match hint {
                                    BranchHint::Likely => Some(t),
                                    BranchHint::Unlikely => Some(e),
                                }
                            } else {
                                // 2. If one arm immediately jumps to the other (e.g. cold
                                //    side-arm `bb26 -> Goto(bb27)`), fall through to the
                                //    continuation (`bb27`) and place the side-arm out of line.
                                let t_jumps_to_e = matches!(
                                    func.blocks[t].term,
                                    Terminator::Goto(g) if g == else_bb
                                );
                                let e_jumps_to_t = matches!(
                                    func.blocks[e].term,
                                    Terminator::Goto(g) if g == then_bb
                                );
                                if t_jumps_to_e && !e_jumps_to_t {
                                    Some(e)
                                } else if e_jumps_to_t && !t_jumps_to_e {
                                    Some(t)
                                } else {
                                    // 2.5. Inside a loop, keep the in-loop continuation as
                                    //      fallthrough over a loop-exiting arm (e.g. an early
                                    //      `return` or `break`) so the hot loop body avoids a
                                    //      taken branch over the cold exit block (#937).
                                    let cur_d = loop_depth[cur];
                                    let t_in_loop = cur_d > 0 && loop_depth[t] >= cur_d;
                                    let e_in_loop = cur_d > 0 && loop_depth[e] >= cur_d;
                                    if e_in_loop && !t_in_loop {
                                        Some(e)
                                    } else if t_in_loop && !e_in_loop {
                                        Some(t)
                                    } else if in_deg[e] <= 1 && in_deg[t] > 1 {
                                        // 3. Prefer single-predecessor forward continuations over
                                        //    high-in-degree merge/loop-continue/exit blocks,
                                        //    preserving natural `then`-first order on ties so
                                        //    saturating-clamp patterns stay contiguous (#327).
                                        Some(e)
                                    } else {
                                        Some(t)
                                    }
                                }
                            }
                        }
                        (Some(t), None) => Some(t),
                        (None, Some(e)) => Some(e),
                        (None, None) => None,
                    }
                }
                _ => None,
            };
            if let Some(nxt) = next_cand {
                cur = nxt;
            } else {
                break;
            }
        }
    }
    order
}

/// Block-level backward liveness and occupancy analysis for a set of `LocalSlot`s (#252).
///
/// Shared across backends (e.g., Z80 disjoint `IX`/`IY` pointer reuse) to query
/// `live_in`, `live_out`, active block sets, and pairwise block-level disjointness.
#[derive(Debug, Clone)]
pub struct LocalSlotLiveness {
    pub live_in: Vec<HashSet<SlotId>>,
    pub live_out: Vec<HashSet<SlotId>>,
    pub touch_bbs: HashMap<SlotId, HashSet<usize>>,
}

impl LocalSlotLiveness {
    /// Computes backward CFG liveness for all `LocalSlot`s in `slots`.
    pub fn compute(cfg: &Cfg, func: &IrFunction, slots: &HashSet<SlotId>) -> Self {
        Self::compute_filtered(cfg, func, |slot| slots.contains(&slot))
    }

    /// Computes backward CFG liveness for all non-escaped `LocalSlot`s (`!escaped[slot]`).
    pub fn compute_non_escaped(cfg: &Cfg, func: &IrFunction, escaped: &[bool]) -> Self {
        Self::compute_filtered(cfg, func, |slot| {
            let s = slot as usize;
            s >= escaped.len() || !escaped[s]
        })
    }

    fn compute_filtered(
        cfg: &Cfg,
        func: &IrFunction,
        mut include_slot: impl FnMut(SlotId) -> bool,
    ) -> Self {
        let n_bbs = func.blocks.len();
        let mut use_sets: Vec<HashSet<SlotId>> = vec![HashSet::new(); n_bbs];
        let mut def_sets: Vec<HashSet<SlotId>> = vec![HashSet::new(); n_bbs];
        let mut touch_bbs: HashMap<SlotId, HashSet<usize>> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { slot, .. } if include_slot(*slot) => {
                        touch_bbs.entry(*slot).or_default().insert(bi);
                        if !def_sets[bi].contains(slot) {
                            use_sets[bi].insert(*slot);
                        }
                    }
                    IrInst::StoreLocal { slot, .. } if include_slot(*slot) => {
                        touch_bbs.entry(*slot).or_default().insert(bi);
                        def_sets[bi].insert(*slot);
                    }
                    _ => {}
                }
            }
        }
        let mut live_in: Vec<HashSet<SlotId>> = vec![HashSet::new(); n_bbs];
        let mut live_out: Vec<HashSet<SlotId>> = vec![HashSet::new(); n_bbs];
        loop {
            let mut changed = false;
            for &bi in cfg.rpo_indices().iter().rev() {
                let mut out: HashSet<SlotId> = HashSet::new();
                for &succ_id in cfg.succs(func.blocks[bi].id) {
                    if let Some(&sbi) = cfg.id_to_idx.get(&succ_id) {
                        out.extend(live_in[sbi].iter().copied());
                    }
                }
                let mut ins = use_sets[bi].clone();
                for &s in &out {
                    if !def_sets[bi].contains(&s) {
                        ins.insert(s);
                    }
                }
                if out != live_out[bi] {
                    live_out[bi] = out;
                    changed = true;
                }
                if ins != live_in[bi] {
                    live_in[bi] = ins;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        Self {
            live_in,
            live_out,
            touch_bbs,
        }
    }

    /// Returns all basic-block indices where `slot` is live (`live_in`, `live_out`, or touched).
    pub fn active_blocks(&self, slot: SlotId) -> HashSet<usize> {
        let mut bbs: HashSet<usize> = self.touch_bbs.get(&slot).cloned().unwrap_or_default();
        for bi in 0..self.live_in.len() {
            if self.live_in[bi].contains(&slot) || self.live_out[bi].contains(&slot) {
                bbs.insert(bi);
            }
        }
        bbs
    }

    /// Returns `true` if `slot_a` and `slot_b` occupy strictly disjoint sets of basic blocks.
    pub fn are_disjoint(&self, slot_a: SlotId, slot_b: SlotId) -> bool {
        let a = self.active_blocks(slot_a);
        let b = self.active_blocks(slot_b);
        a.is_disjoint(&b)
    }
}

fn intersect(
    mut b1: usize,
    mut b2: usize,
    idom: &[Option<usize>],
    rpo_num: &[Option<usize>],
) -> usize {
    while b1 != b2 {
        while rpo_num[b1].expect("reachable") > rpo_num[b2].expect("reachable") {
            b1 = idom[b1].expect("idom exists");
        }
        while rpo_num[b2].expect("reachable") > rpo_num[b1].expect("reachable") {
            b2 = idom[b2].expect("idom exists");
        }
    }
    b1
}

fn dominates_idx(
    a_idx: usize,
    b_idx: usize,
    entry_idx: Option<usize>,
    reachable: &[bool],
    idom_idx: &[Option<usize>],
) -> bool {
    let Some(entry) = entry_idx else {
        return false;
    };
    if !reachable[a_idx] || !reachable[b_idx] {
        return false;
    }
    if a_idx == b_idx || a_idx == entry {
        return true;
    }
    let mut cur = b_idx;
    while cur != entry {
        if cur == a_idx {
            return true;
        }
        let Some(parent) = idom_idx[cur] else {
            return false;
        };
        cur = parent;
    }
    cur == a_idx
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, IrType};

    fn make_fn(blocks: Vec<BasicBlock>) -> IrFunction {
        IrFunction {
            id: 0,
            name: "test".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: vec![],
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: std::collections::HashMap::new(),
            blocks,
            next_val: 1,
            ..Default::default()
        }
    }

    #[test]
    fn diamond_cfg_domtree_and_df() {
        // bb0 -> bb1 | bb2; bb1 -> bb3; bb2 -> bb3; bb3 -> return
        let func = make_fn(vec![
            BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ]);

        let cfg = Cfg::build(&func);
        // Lazy verification: building Cfg computes only graph + RPO; dom/df/loops stay empty.
        assert!(cfg.dom.get().is_none());
        assert!(cfg.df.get().is_none());
        assert!(cfg.loops.get().is_none());

        assert_eq!(cfg.idom(0), None);
        assert!(cfg.dom.get().is_none());
        assert_eq!(cfg.idom(1), Some(0));
        assert!(cfg.dom.get().is_some());
        assert!(cfg.df.get().is_none());
        assert!(cfg.loops.get().is_none());
        assert_eq!(cfg.idom(2), Some(0));
        assert_eq!(cfg.idom(3), Some(0));

        assert!(cfg.dominates(0, 3));
        assert!(!cfg.dominates(1, 3));
        assert!(!cfg.dominates(2, 3));

        assert_eq!(cfg.df(0), &[] as &[BlockId]);
        assert_eq!(cfg.df(1), &[3]);
        assert_eq!(cfg.df(2), &[3]);
        assert_eq!(cfg.df(3), &[] as &[BlockId]);
        assert!(cfg.natural_loops().is_empty());
    }

    #[test]
    fn loop_cfg_domtree_df_and_natural_loop() {
        // bb0 -> bb1 (header)
        // bb1 -> bb2 (body) | bb3 (exit)
        // bb2 -> bb1 (latch back-edge)
        // bb3 -> return
        let func = make_fn(vec![
            BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ]);

        let cfg = Cfg::build(&func);
        // Lazy verification: building Cfg computes only graph + RPO; dom/df/loops stay empty.
        assert!(cfg.dom.get().is_none());
        assert!(cfg.df.get().is_none());
        assert!(cfg.loops.get().is_none());

        assert_eq!(cfg.idom(0), None);
        assert!(cfg.dom.get().is_none());
        assert_eq!(cfg.idom(1), Some(0));
        assert!(cfg.dom.get().is_some());
        assert!(cfg.df.get().is_none());
        assert!(cfg.loops.get().is_none());
        assert_eq!(cfg.idom(2), Some(1));
        assert_eq!(cfg.idom(3), Some(1));

        assert_eq!(cfg.df(1), &[1]);
        assert_eq!(cfg.df(2), &[1]);

        let loops = cfg.natural_loops();
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].header, 1);
        assert_eq!(loops[0].latch, 2);
        assert_eq!(loops[0].body, BTreeSet::from([1, 2]));
    }

    #[test]
    fn block_weights_discount_loop_conditional_arm_and_slot_liveness_tracks_disjointness() {
        // bb0 -> bb1 (loop header)
        // bb1 -> bb2 (cond arm, does not dominate latch bb3) | bb3 (latch)
        // bb2 -> bb3
        // bb3 -> bb1 | bb4 (exit)
        // bb4 -> return
        // slot 0 lives only in bb0..bb3 (loop 1), slot 1 lives only in bb4 (disjoint).
        let u8t = IrType::Int(crate::IntType::U8);
        let func = make_fn(vec![
            BasicBlock {
                id: 0,
                insts: vec![IrInst::StoreLocal {
                    slot: 0,
                    val: 0,
                    ty: u8t.clone(),
                }],
                term: Terminator::Goto(1),
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 2,
                    else_bb: 3,
                },
            },
            BasicBlock {
                id: 2,
                insts: vec![IrInst::LoadLocal {
                    dst: 1,
                    slot: 0,
                    ty: u8t.clone(),
                }],
                term: Terminator::Goto(3),
            },
            BasicBlock {
                id: 3,
                insts: vec![],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 1,
                    else_bb: 4,
                },
            },
            BasicBlock {
                id: 4,
                insts: vec![
                    IrInst::StoreLocal {
                        slot: 1,
                        val: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 2,
                        slot: 1,
                        ty: u8t,
                    },
                ],
                term: Terminator::Return(None),
            },
        ]);
        let cfg = Cfg::build(&func);
        let weights = cfg.block_weights(&func);
        assert_eq!(weights[0], 2); // depth 0
        assert_eq!(weights[1], 4); // depth 1 header
        assert_eq!(weights[2], 2); // depth 1 conditional arm (discounted)
        assert_eq!(weights[3], 4); // depth 1 latch
        assert_eq!(weights[4], 2); // depth 0 exit

        let slots = HashSet::from([0, 1]);
        let live = LocalSlotLiveness::compute(&cfg, &func, &slots);
        assert!(live.are_disjoint(0, 1));
        assert!(live.live_in[1].contains(&0));
        assert!(!live.live_in[4].contains(&0));
    }

    #[test]
    fn bb_emit_order_respects_hints_and_defers_side_arm() {
        // bb0 branches to side-arm bb1 (-> bb2) or continuation bb2 (-> ret).
        let mut func = make_fn(vec![
            BasicBlock {
                id: 0,
                insts: vec![],
                term: Terminator::Branch {
                    cond: 0,
                    then_bb: 1,
                    else_bb: 2,
                },
            },
            BasicBlock {
                id: 1,
                insts: vec![],
                term: Terminator::Goto(2),
            },
            BasicBlock {
                id: 2,
                insts: vec![],
                term: Terminator::Return(None),
            },
        ]);
        // Without hint, side-arm bb1 is deferred after continuation bb2.
        assert_eq!(compute_bb_emit_order(&func), vec![0, 2, 1]);
        func.branch_hints.insert(0, BranchHint::Unlikely);
        assert_eq!(hinted_cold_blocks(&func), HashSet::from([1]));
        // With Likely hint on bb0, then_bb (bb1) comes first.
        func.branch_hints.insert(0, BranchHint::Likely);
        assert!(hinted_cold_blocks(&func).is_empty());
        assert_eq!(compute_bb_emit_order(&func), vec![0, 1, 2]);
    }
}
