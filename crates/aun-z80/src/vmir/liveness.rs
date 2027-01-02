//! CFG, loop-depth weighting, exact virtual-register liveness, rematerialization analysis,
//! interference/affinity graph, and post-allocation frame-slot interval analysis for [`VmirFunction`].

use super::*;
use std::cmp::Reverse;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

/// Compact dense bitset over `0..n` for deterministic $O(N/64)$ liveness and interference ops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitSet {
    words: Vec<u64>,
}

impl BitSet {
    pub fn new(n_bits: usize) -> Self {
        Self {
            words: vec![0; n_bits.div_ceil(64)],
        }
    }

    pub fn insert(&mut self, idx: usize) -> bool {
        let w = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let prev = self.words[w];
        self.words[w] = prev | bit;
        (prev & bit) == 0
    }

    pub fn remove(&mut self, idx: usize) -> bool {
        let w = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let prev = self.words[w];
        self.words[w] = prev & !bit;
        (prev & bit) != 0
    }

    pub fn contains(&self, idx: usize) -> bool {
        let w = idx >> 6;
        if w >= self.words.len() {
            return false;
        }
        (self.words[w] & (1u64 << (idx & 63))) != 0
    }

    pub fn union_with(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for (dst, &src) in self.words.iter_mut().zip(&other.words) {
            let next = *dst | src;
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    /// Sets `self = use_set | (out_set & !def_set)` word-by-word; returns `true` if `self` changed.
    pub fn assign_use_or_out_minus_def(
        &mut self,
        use_set: &Self,
        out_set: &Self,
        def_set: &Self,
    ) -> bool {
        let mut changed = false;
        for (((dst, &u), &o), &d) in self
            .words
            .iter_mut()
            .zip(&use_set.words)
            .zip(&out_set.words)
            .zip(&def_set.words)
        {
            let next = u | (o & !d);
            if next != *dst {
                *dst = next;
                changed = true;
            }
        }
        changed
    }

    pub fn count(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    pub fn iter(&self) -> impl Iterator<Item = usize> + '_ {
        self.words
            .iter()
            .enumerate()
            .flat_map(|(wi, &w)| BitWordIter {
                base: wi << 6,
                word: w,
            })
    }
}

struct BitWordIter {
    base: usize,
    word: u64,
}

impl Iterator for BitWordIter {
    type Item = usize;

    fn next(&mut self) -> Option<usize> {
        if self.word == 0 {
            return None;
        }
        let tz = self.word.trailing_zeros() as usize;
        self.word &= self.word - 1;
        Some(self.base + tz)
    }
}

/// Blocks of one natural loop.
#[derive(Debug, Clone)]
pub struct NatLoop {
    pub header: usize,
    /// Nesting depth of the header; outermost loops have depth 1.
    pub depth: u32,
    pub body: Vec<usize>,
    pub in_loop: Vec<bool>,
}

/// Control-flow graph, dominator tree, and natural loop nesting depths of a [`VmirFunction`].
#[derive(Debug, Clone)]
pub struct VmirCfg {
    pub block_idx: HashMap<VBlockId, usize>,
    pub preds: Vec<Vec<usize>>,
    pub succs: Vec<Vec<usize>>,
    /// Reachable block indices in reverse post-order (`rpo[0] == 0` when non-empty).
    pub rpo: Vec<usize>,
    /// Immediate dominator (`idom[0] == Some(0)`, `None` for unreachable blocks).
    pub idom: Vec<Option<usize>>,
    /// Natural loop nesting depth per block index.
    pub loop_depth: Vec<u32>,
    /// Natural loops, innermost first.
    pub loops: Vec<NatLoop>,
}

impl VmirCfg {
    pub fn build(func: &VmirFunction) -> Self {
        let n = func.blocks.len();
        let block_idx: HashMap<VBlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let mut succs = vec![Vec::new(); n];
        let mut preds = vec![Vec::new(); n];
        for (bi, bb) in func.blocks.iter().enumerate() {
            bb.term.for_each_succ(|sid| {
                if let Some(&si) = block_idx.get(&sid) {
                    if !succs[bi].contains(&si) {
                        succs[bi].push(si);
                    }
                    if !preds[si].contains(&bi) {
                        preds[si].push(bi);
                    }
                }
            });
        }

        // Compute RPO via iterative DFS from entry block 0.
        let mut visited = vec![false; n];
        let mut postorder = Vec::with_capacity(n);
        if n > 0 {
            let mut stack: Vec<(usize, usize)> = vec![(0, 0)];
            visited[0] = true;
            while let Some((u, next_si)) = stack.pop() {
                if next_si < succs[u].len() {
                    stack.push((u, next_si + 1));
                    let v = succs[u][next_si];
                    if !visited[v] {
                        visited[v] = true;
                        stack.push((v, 0));
                    }
                } else {
                    postorder.push(u);
                }
            }
        }
        postorder.reverse();
        let rpo = postorder;

        let mut rpo_num = vec![usize::MAX; n];
        for (pos, &bi) in rpo.iter().enumerate() {
            rpo_num[bi] = pos;
        }

        // Cooper-Harvey-Kennedy iterative dominator tree.
        let mut idom = vec![None; n];
        if n > 0 {
            idom[0] = Some(0);
            let intersect = |mut b1: usize, mut b2: usize, idom: &[Option<usize>]| -> usize {
                while b1 != b2 {
                    while rpo_num[b1] > rpo_num[b2] {
                        b1 = idom[b1].unwrap();
                    }
                    while rpo_num[b2] > rpo_num[b1] {
                        b2 = idom[b2].unwrap();
                    }
                }
                b1
            };
            let mut changed = true;
            while changed {
                changed = false;
                for &b in rpo.iter().skip(1) {
                    let mut new_idom = None;
                    for &p in &preds[b] {
                        if idom[p].is_some() {
                            new_idom = Some(match new_idom {
                                None => p,
                                Some(cur) => intersect(p, cur, &idom),
                            });
                        }
                    }
                    if new_idom.is_some() && idom[b] != new_idom {
                        idom[b] = new_idom;
                        changed = true;
                    }
                }
            }
        }

        // Natural loop detection: every back-edge `u -> h` where `h` dominates `u`.
        let dominates = |h: usize, mut u: usize| -> bool {
            if idom[u].is_none() || idom[h].is_none() {
                return false;
            }
            loop {
                if u == h {
                    return true;
                }
                let p = idom[u].unwrap();
                if p == u {
                    return false;
                }
                u = p;
            }
        };

        // Group back-edges by header so multi-latch loops increment depth once per loop.
        let mut header_latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &u in &rpo {
            for &h in &succs[u] {
                if dominates(h, u) {
                    header_latches.entry(h).or_default().push(u);
                }
            }
        }

        let mut loop_depth = vec![0u32; n];
        let mut loops = Vec::with_capacity(header_latches.len());
        for (h, latches) in header_latches {
            let mut in_loop = vec![false; n];
            in_loop[h] = true;
            let mut wl = VecDeque::new();
            for latch in latches {
                if !in_loop[latch] {
                    in_loop[latch] = true;
                    wl.push_back(latch);
                }
            }
            while let Some(curr) = wl.pop_front() {
                for &p in &preds[curr] {
                    if idom[p].is_some() && !in_loop[p] {
                        in_loop[p] = true;
                        wl.push_back(p);
                    }
                }
            }
            let body: Vec<usize> = (0..n).filter(|&b| in_loop[b]).collect();
            for &bi in &body {
                loop_depth[bi] = loop_depth[bi].saturating_add(1);
            }
            loops.push(NatLoop {
                header: h,
                depth: 0,
                body,
                in_loop,
            });
        }
        for lp in &mut loops {
            lp.depth = loop_depth[lp.header];
        }
        loops.sort_by_key(|lp| (Reverse(lp.depth), lp.header));

        Self {
            block_idx,
            preds,
            succs,
            rpo,
            idom,
            loop_depth,
            loops,
        }
    }

    /// The only reachable block outside `lp` that branches to its header.
    pub fn outside_pred(&self, lp: &NatLoop) -> Option<usize> {
        let mut outside = self.preds[lp.header]
            .iter()
            .copied()
            .filter(|&p| !lp.in_loop[p] && self.idom[p].is_some());
        let first = outside.next()?;
        outside.next().is_none().then_some(first)
    }

    pub fn block_weight(&self, bi: usize) -> u64 {
        10u64.saturating_pow(self.loop_depth[bi].min(6))
    }
}

/// Cheaply rematerializable defining operation for a single-def virtual register.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RematOp {
    Const8(u8),
    ConstHi8(SymExpr),
    Const16(SymExpr),
    FrameAddr(FrameSlotId, i16),
    LoadMem8(SymExpr),
    LoadMem16(SymExpr),
}

/// Exact per-block liveness and spill-cost statistics for a [`VmirFunction`].
#[derive(Debug, Clone)]
pub struct VmirLiveness {
    pub live_in: Vec<BitSet>,
    pub live_out: Vec<BitSet>,
    pub use_weight: Vec<u64>,
    pub def_weight: Vec<u64>,
    pub def_count: Vec<u32>,
    pub remat: Vec<Option<RematOp>>,
}

impl VmirLiveness {
    pub fn compute(func: &VmirFunction, cfg: &VmirCfg) -> Self {
        let nb = func.blocks.len();
        let nv = func.vregs.len();
        let mut bb_use = vec![BitSet::new(nv); nb];
        let mut bb_def = vec![BitSet::new(nv); nb];
        let mut use_weight = vec![0u64; nv];
        let mut def_weight = vec![0u64; nv];
        let mut def_count = vec![0u32; nv];
        let mut remat: Vec<Option<RematOp>> = vec![None; nv];
        let has_mem_writes = func.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| {
                matches!(
                    inst,
                    VmirInst::StoreMem8 { .. }
                        | VmirInst::StoreMem16 { .. }
                        | VmirInst::StoreInd8 { .. }
                        | VmirInst::StoreInd16 { .. }
                        | VmirInst::RmwInd { .. }
                        | VmirInst::Call { .. }
                        | VmirInst::CallInd { .. }
                        | VmirInst::InlineAsm { .. }
                        | VmirInst::PortIn { .. }
                        | VmirInst::PortOut { .. }
                        | VmirInst::PortInReg { .. }
                        | VmirInst::PortOutReg { .. }
                        | VmirInst::VolatileBegin
                        | VmirInst::VolatileEnd
                        | VmirInst::Ldi
                        | VmirInst::Ldir
                        | VmirInst::Di
                        | VmirInst::Ei
                )
            })
        });

        for &(v, _) in &func.entry_params {
            let vi = v.0 as usize;
            if nb > 0 && vi < nv {
                bb_def[0].insert(vi);
                def_count[vi] = def_count[vi].saturating_add(1);
                def_weight[vi] = def_weight[vi].saturating_add(cfg.block_weight(0));
            }
        }

        for (bi, bb) in func.blocks.iter().enumerate() {
            let w = cfg.block_weight(bi);
            let mut in_volatile = 0usize;
            for inst in &bb.insts {
                match inst {
                    VmirInst::VolatileBegin => in_volatile = in_volatile.saturating_add(1),
                    VmirInst::VolatileEnd => in_volatile = in_volatile.saturating_sub(1),
                    _ => {}
                }
                inst.for_each_use(|v| {
                    let vi = v.0 as usize;
                    if !bb_def[bi].contains(vi) {
                        bb_use[bi].insert(vi);
                    }
                    use_weight[vi] = use_weight[vi].saturating_add(w);
                });
                let remat_op = match inst {
                    VmirInst::Const8 { val, .. } => Some(RematOp::Const8(*val)),
                    VmirInst::ConstHi8 { addr, .. } => Some(RematOp::ConstHi8(addr.clone())),
                    VmirInst::Const16 { val, .. } => Some(RematOp::Const16(val.clone())),
                    VmirInst::FrameAddr { slot, offset, .. } => {
                        Some(RematOp::FrameAddr(*slot, *offset))
                    }
                    VmirInst::LoadMem8 { addr, .. } if !has_mem_writes && in_volatile == 0 => {
                        Some(RematOp::LoadMem8(addr.clone()))
                    }
                    VmirInst::LoadMem16 { addr, .. } if !has_mem_writes && in_volatile == 0 => {
                        Some(RematOp::LoadMem16(addr.clone()))
                    }
                    _ => None,
                };
                inst.for_each_def(|v| {
                    let vi = v.0 as usize;
                    bb_def[bi].insert(vi);
                    def_count[vi] = def_count[vi].saturating_add(1);
                    def_weight[vi] = def_weight[vi].saturating_add(w);
                    if def_count[vi] == 1 {
                        remat[vi] = remat_op.clone();
                    } else {
                        remat[vi] = None;
                    }
                });
            }
            bb.term.for_each_use(|v| {
                let vi = v.0 as usize;
                if !bb_def[bi].contains(vi) {
                    bb_use[bi].insert(vi);
                }
                use_weight[vi] = use_weight[vi].saturating_add(w);
            });
            bb.term.for_each_def(|v| {
                let vi = v.0 as usize;
                bb_def[bi].insert(vi);
                def_count[vi] = def_count[vi].saturating_add(1);
                def_weight[vi] = def_weight[vi].saturating_add(w);
                remat[vi] = None;
            });
        }

        // Propagate rematerializability across single-def register copies (`LoadMem8 -> Mov8`,
        // `Const8 -> Mov8`, etc.) so spilled copies rematerialize directly without frame RAM.
        for _ in 0..4 {
            let mut propagated = false;
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } = inst {
                        let di = dst.0 as usize;
                        let si = src.0 as usize;
                        if di < nv
                            && si < nv
                            && def_count[di] == 1
                            && def_count[si] == 1
                            && remat[di].is_none()
                            && let Some(op) = remat[si].clone()
                        {
                            remat[di] = Some(op);
                            propagated = true;
                        }
                    }
                }
            }
            if !propagated {
                break;
            }
        }

        let mut live_in = vec![BitSet::new(nv); nb];
        let mut live_out = vec![BitSet::new(nv); nb];
        let max_iters = (cfg.rpo.len() * 4).max(64);
        for _ in 0..max_iters {
            let mut changed = false;
            for &bi in cfg.rpo.iter().rev() {
                for &si in &cfg.succs[bi] {
                    changed |= live_out[bi].union_with(&live_in[si]);
                }
                changed |= live_in[bi].assign_use_or_out_minus_def(
                    &bb_use[bi],
                    &live_out[bi],
                    &bb_def[bi],
                );
            }
            if !changed {
                break;
            }
        }

        Self {
            live_in,
            live_out,
            use_weight,
            def_weight,
            def_count,
            remat,
        }
    }

    pub fn total_weight(&self, v: VReg) -> u64 {
        let i = v.0 as usize;
        self.use_weight[i].saturating_add(self.def_weight[i])
    }

    pub fn is_rematerializable(&self, v: VReg) -> Option<&RematOp> {
        let i = v.0 as usize;
        if self.def_count.get(i).copied() == Some(1) {
            self.remat.get(i).and_then(|o| o.as_ref())
        } else {
            None
        }
    }
}

/// Sparse sorted adjacency list for interference graphs ($O(V + E)$ memory per `AGENTS.md` §3).
#[derive(Debug, Clone)]
pub struct SparseAdj {
    lists: Vec<Vec<u32>>,
}

impl SparseAdj {
    pub fn new(n: usize) -> Self {
        Self {
            lists: vec![Vec::new(); n],
        }
    }

    pub fn push_edge_unsorted(&mut self, a: usize, b: usize) {
        if a != b {
            self.lists[a].push(b as u32);
            self.lists[b].push(a as u32);
        }
    }

    pub fn finalize(&mut self) {
        for adj in &mut self.lists {
            adj.sort_unstable();
            adj.dedup();
        }
    }

    pub fn insert_sorted(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let target = b as u32;
        let list = &mut self.lists[a];
        if let Err(pos) = list.binary_search(&target) {
            list.insert(pos, target);
        }
    }

    pub fn contains(&self, a: usize, b: usize) -> bool {
        self.lists[a].binary_search(&(b as u32)).is_ok()
    }

    pub fn neighbors(&self, a: usize) -> impl Iterator<Item = usize> + '_ {
        self.lists[a].iter().map(|&x| x as usize)
    }

    pub fn slice(&self, a: usize) -> &[u32] {
        &self.lists[a]
    }

    /// Contracts `drop` into `keep`, maintaining strictly sorted, deduplicated live-root
    /// adjacency lists across the entire graph without leaving stale non-root IDs.
    pub fn merge_roots(&mut self, keep: usize, drop: usize, merge_buf: &mut Vec<u32>) {
        if keep == drop {
            return;
        }
        let keep_u32 = keep as u32;
        let drop_u32 = drop as u32;
        let drop_list = std::mem::take(&mut self.lists[drop]);

        for &n_u32 in &drop_list {
            let n = n_u32 as usize;
            if n == keep || n == drop {
                continue;
            }
            let list = &mut self.lists[n];
            if let Ok(drop_pos) = list.binary_search(&drop_u32) {
                match list.binary_search(&keep_u32) {
                    Ok(_) => {
                        list.remove(drop_pos);
                    }
                    Err(ins_pos) => {
                        if ins_pos < drop_pos {
                            list.copy_within(ins_pos..drop_pos, ins_pos + 1);
                            list[ins_pos] = keep_u32;
                        } else if ins_pos > drop_pos + 1 {
                            let target_pos = ins_pos - 1;
                            list.copy_within((drop_pos + 1)..ins_pos, drop_pos);
                            list[target_pos] = keep_u32;
                        } else {
                            list[drop_pos] = keep_u32;
                        }
                    }
                }
            } else if let Err(ins_pos) = list.binary_search(&keep_u32) {
                list.insert(ins_pos, keep_u32);
            }
        }

        merge_buf.clear();
        let keep_list = &self.lists[keep];
        merge_buf.reserve(keep_list.len() + drop_list.len());
        let (mut i, mut j) = (0usize, 0usize);
        while i < keep_list.len() && j < drop_list.len() {
            let a = keep_list[i];
            let b = drop_list[j];
            let val = match a.cmp(&b) {
                std::cmp::Ordering::Less => {
                    i += 1;
                    a
                }
                std::cmp::Ordering::Greater => {
                    j += 1;
                    b
                }
                std::cmp::Ordering::Equal => {
                    i += 1;
                    j += 1;
                    a
                }
            };
            if val != keep_u32 && val != drop_u32 {
                merge_buf.push(val);
            }
        }
        for &val in &keep_list[i..] {
            if val != keep_u32 && val != drop_u32 {
                merge_buf.push(val);
            }
        }
        for &val in &drop_list[j..] {
            if val != keep_u32 && val != drop_u32 {
                merge_buf.push(val);
            }
        }
        std::mem::swap(&mut self.lists[keep], merge_buf);
    }
}

/// Interference graph, clobber masks, coalescing affinities, and same-bank affinities.
#[derive(Debug, Clone)]
pub struct InterferenceGraph {
    pub adj: SparseAdj,
    /// Physical registers clobbered *while* each vreg is live across an instruction.
    pub clobber_mask: Vec<RegMask>,
    /// Physical registers clobbered across instructions *before* subtracting `caller_save` pairs
    /// provisioned on `VmirInst::Call`. Preserves intrinsic call-clobber facts for shadow-bank
    /// cost models across regalloc retry iterations.
    pub raw_clobber_mask: Vec<RegMask>,
    /// Weighted `Call`/`CallInd`/`InlineAsm` crossings per vreg.
    pub call_crossings: Vec<u64>,
    /// Soft copy-coalescing edges `(u, v, weight)`.
    pub copy_edges: Vec<(VReg, VReg, u64)>,
    /// Mandatory two-address tied pairs `(dst, lhs)` that must share the same physical register.
    pub hard_tied_pairs: Vec<(VReg, VReg)>,
    /// Pair split/join affinities `(pair_vreg, hi_vreg, lo_vreg, weight)`.
    pub pair_edges: Vec<(VReg, VReg, VReg, u64)>,
    /// Operands co-used in the same instruction (minimizes `ex af, af'` / `exx` flips in 4.4.3c).
    pub same_bank_edges: Vec<(VReg, VReg, u64)>,
    /// Bytes parked next to each other, which one `push` covers when they are halves of one pair.
    pub parked_together: Vec<(VReg, VReg, u64)>,
}

impl InterferenceGraph {
    pub fn build(func: &VmirFunction, cfg: &VmirCfg, liveness: &VmirLiveness) -> Self {
        let nv = func.vregs.len();
        let mut adj = SparseAdj::new(nv);
        let mut clobber_mask = vec![RegMask::NONE; nv];
        let mut raw_clobber_mask = vec![RegMask::NONE; nv];
        let mut call_crossings = vec![0u64; nv];
        let mut copy_edges = Vec::new();
        let mut hard_tied_pairs = Vec::new();
        let mut pair_edges = Vec::new();
        let mut same_bank_edges = Vec::new();
        let mut parked_together = Vec::new();

        let add_edge = |adj: &mut SparseAdj, a: usize, b: usize| {
            adj.push_edge_unsorted(a, b);
        };

        let mut defs: Vec<usize> = Vec::new();
        let mut tied_pairs: Vec<(VReg, VReg)> = Vec::new();
        for &bi in &cfg.rpo {
            let bb = &func.blocks[bi];
            let w = cfg.block_weight(bi);
            let mut live = liveness.live_out[bi].clone();

            for pair in bb.insts.windows(2) {
                if let [VmirInst::SaveByte(outer), VmirInst::SaveByte(inner)] = *pair {
                    parked_together.push((outer, inner, w));
                }
            }

            // Terminator effects.
            if let VmirTerm::Djnz {
                counter_in,
                counter_out,
                ..
            } = bb.term
            {
                let co = counter_out.0 as usize;
                let ci = counter_in.0 as usize;
                for v in live.iter() {
                    if v != ci {
                        add_edge(&mut adj, co, v);
                    }
                }
                hard_tied_pairs.push((counter_out, counter_in));
                copy_edges.push((counter_out, counter_in, w.saturating_mul(4)));
                live.remove(co);
                live.insert(ci);
            } else {
                bb.term.for_each_use(|v| {
                    live.insert(v.0 as usize);
                });
            }

            // Walk instructions in reverse.
            for inst in bb.insts.iter().rev() {
                defs.clear();
                inst.for_each_def(|v| defs.push(v.0 as usize));

                // Determine copy/tied exception source (standard Chaitin-Briggs rule).
                let mov_src = match inst {
                    VmirInst::Mov8 { src, .. } | VmirInst::Mov16 { src, .. } => {
                        Some(src.0 as usize)
                    }
                    _ => None,
                };
                tied_pairs.clear();
                inst.for_each_tied_pair(|d, s| tied_pairs.push((d, s)));

                // Record hard-tied pairs (instructions where Z80 requires `loc(dst) == loc(lhs)`).
                let is_hard_tied = matches!(
                    inst,
                    VmirInst::Alu8 { dst: Some(_), .. }
                        | VmirInst::Add16 { .. }
                        | VmirInst::AdcHl { .. }
                        | VmirInst::SbcHl { .. }
                        | VmirInst::Neg { .. }
                        | VmirInst::Cpl { .. }
                        | VmirInst::Rlca { .. }
                        | VmirInst::Rrca { .. }
                        | VmirInst::Rla { .. }
                        | VmirInst::Rra { .. }
                );
                if is_hard_tied {
                    for &(d, s) in &tied_pairs {
                        hard_tied_pairs.push((d, s));
                        copy_edges.push((d, s, w.saturating_mul(4)));
                    }
                } else {
                    for &(d, s) in &tied_pairs {
                        copy_edges.push((d, s, w.saturating_mul(2)));
                    }
                }
                if let VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } = inst {
                    copy_edges.push((*dst, *src, w));
                }

                // Pair split/join affinities and same-bank affinities.
                match inst {
                    VmirInst::PairSplit { hi, lo, src } => {
                        pair_edges.push((*src, *hi, *lo, w.saturating_mul(2)));
                        same_bank_edges.push((*src, *hi, w));
                        same_bank_edges.push((*src, *lo, w));
                    }
                    VmirInst::PairJoin { dst, hi, lo } => {
                        pair_edges.push((*dst, *hi, *lo, w.saturating_mul(2)));
                        same_bank_edges.push((*dst, *hi, w));
                        same_bank_edges.push((*dst, *lo, w));
                    }
                    VmirInst::Alu8 {
                        lhs,
                        rhs: VOp8::VReg(r),
                        ..
                    } => same_bank_edges.push((*lhs, *r, w)),
                    VmirInst::Alu8 {
                        lhs,
                        rhs: VOp8::Ind { base, .. },
                        ..
                    } => same_bank_edges.push((*lhs, *base, w)),
                    VmirInst::Add16 { lhs, rhs, .. }
                    | VmirInst::AdcHl { lhs, rhs, .. }
                    | VmirInst::SbcHl { lhs, rhs, .. } => same_bank_edges.push((*lhs, *rhs, w)),
                    VmirInst::LoadInd8 { dst, base, .. }
                    | VmirInst::LoadInd16 { dst, base, .. } => {
                        same_bank_edges.push((*dst, *base, w));
                    }
                    VmirInst::StoreInd8 {
                        base,
                        src: VOp8::VReg(s),
                        ..
                    }
                    | VmirInst::StoreInd16 { base, src: s, .. } => {
                        same_bank_edges.push((*base, *s, w));
                    }
                    _ => {}
                }

                // Multi-def instructions: all defs interfere with each other.
                for i in 0..defs.len() {
                    for j in (i + 1)..defs.len() {
                        add_edge(&mut adj, defs[i], defs[j]);
                    }
                }

                // Defs interfere with everything live AFTER this instruction (except move src).
                for &d in &defs {
                    for v in live.iter() {
                        if mov_src == Some(v) {
                            continue;
                        }
                        add_edge(&mut adj, d, v);
                    }
                }

                // Remove defs from live set; remaining live values are live *across* `inst`.
                for &d in &defs {
                    live.remove(d);
                }

                let extra = inst.extra_clobbers();
                let raw_extra = match inst {
                    VmirInst::Call { caller_save, .. } => extra.union(*caller_save),
                    _ => extra,
                };
                let is_call_like = matches!(
                    inst,
                    VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
                );
                if raw_extra != RegMask::NONE || is_call_like {
                    for v in live.iter() {
                        clobber_mask[v] = clobber_mask[v].union(extra);
                        raw_clobber_mask[v] = raw_clobber_mask[v].union(raw_extra);
                        if is_call_like {
                            call_crossings[v] = call_crossings[v].saturating_add(w);
                        }
                    }
                }

                inst.for_each_use(|u| {
                    live.insert(u.0 as usize);
                });
            }

            // Entry parameters are simultaneously defined at block 0 entry.
            if bi == 0 && !func.entry_params.is_empty() {
                for i in 0..func.entry_params.len() {
                    let vi = func.entry_params[i].0.0 as usize;
                    for j in (i + 1)..func.entry_params.len() {
                        let vj = func.entry_params[j].0.0 as usize;
                        add_edge(&mut adj, vi, vj);
                    }
                    for v in live.iter() {
                        add_edge(&mut adj, vi, v);
                    }
                }
            }
        }

        adj.finalize();
        Self {
            adj,
            clobber_mask,
            raw_clobber_mask,
            call_crossings,
            copy_edges,
            hard_tied_pairs,
            pair_edges,
            parked_together,
            same_bank_edges,
        }
    }
}

/// Computes compact byte offsets for all [`VmirFunction::live_frame_slots`] using post-regalloc
/// instruction-range liveness so *Uchiguri* allocates RAM strictly for slots that actually survived
/// register allocation, reusing byte offsets across non-overlapping spill/local slots. A slot that
/// is also reached through its address stays alone, because those accesses do not name it.
pub fn pack_live_frame_slots(func: &VmirFunction) -> (HashMap<FrameSlotId, u16>, u16) {
    let live_slots = func.live_frame_slots();
    if live_slots.is_empty() {
        return (HashMap::new(), 0);
    }
    let cfg = VmirCfg::build(func);
    let mut min_pos: HashMap<FrameSlotId, usize> = HashMap::new();
    let mut max_pos: HashMap<FrameSlotId, usize> = HashMap::new();
    let mut bb_pos: HashMap<usize, (usize, usize)> = HashMap::new();
    let mut pointed_to: HashSet<FrameSlotId> = HashSet::new();

    let mut pos = 0usize;
    for &bi in &cfg.rpo {
        let start = pos;
        for inst in &func.blocks[bi].insts {
            if let Some(sid) = inst.referenced_frame_slot() {
                if matches!(inst, VmirInst::FrameAddr { .. }) {
                    pointed_to.insert(sid);
                }
                min_pos
                    .entry(sid)
                    .and_modify(|m| *m = (*m).min(pos))
                    .or_insert(pos);
                max_pos
                    .entry(sid)
                    .and_modify(|m| *m = (*m).max(pos))
                    .or_insert(pos);
            }
            pos += 1;
        }
        bb_pos.insert(bi, (start, pos));
        pos += 1;
    }

    // Extend intervals across any loop whose blocks overlap the slot's span.
    let mut loop_spans: Vec<(usize, usize)> = Vec::new();
    for (bi, &depth) in cfg.loop_depth.iter().enumerate() {
        if depth > 0
            && let Some(&span) = bb_pos.get(&bi)
        {
            loop_spans.push(span);
        }
    }
    // Group contiguous loop blocks conservatively into overall loop envelope per header depth.
    if !loop_spans.is_empty() {
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for &(s, e) in &loop_spans {
            lo = lo.min(s);
            hi = hi.max(e);
        }
        for &sid in &live_slots {
            if let (Some(&s), Some(&e)) = (min_pos.get(&sid), max_pos.get(&sid)) {
                let crosses = (s < lo && e >= lo) || (s <= hi && e > hi) || (s >= lo && e <= hi);
                if crosses {
                    min_pos.insert(sid, s.min(lo));
                    max_pos.insert(sid, e.max(hi));
                }
            }
        }
    }

    let mut offsets: HashMap<FrameSlotId, u16> = HashMap::new();
    let mut dedicated_end = 0u16;
    let mut colorable: Vec<(usize, usize, u16, FrameSlotId)> = Vec::new();

    for sid in live_slots {
        let info = &func.frame_slots[sid.0 as usize];
        let sz = info.size.max(1);
        if info.addr_taken || pointed_to.contains(&sid) {
            offsets.insert(sid, dedicated_end);
            dedicated_end = dedicated_end.wrapping_add(sz);
        } else if let (Some(&lo), Some(&hi)) = (min_pos.get(&sid), max_pos.get(&sid)) {
            colorable.push((lo, hi, sz, sid));
        } else {
            offsets.insert(sid, dedicated_end);
            dedicated_end = dedicated_end.wrapping_add(sz);
        }
    }

    colorable.sort_by_key(|&(lo, hi, _, sid)| (lo, hi, sid));
    let mut placed: Vec<(u16, u16, usize, usize)> = Vec::new();
    let mut total_end = dedicated_end;

    for (lo, hi, sz, sid) in colorable {
        let mut cand = dedicated_end;
        loop {
            let cand_end = cand.wrapping_add(sz);
            let conflict = placed
                .iter()
                .find(|&&(po, pe, plo, phi)| lo <= phi && hi >= plo && cand < pe && cand_end > po)
                .copied();
            if let Some((_, pe, _, _)) = conflict {
                cand = pe;
            } else {
                offsets.insert(sid, cand);
                placed.push((cand, cand_end, lo, hi));
                total_end = total_end.max(cand_end);
                break;
            }
        }
    }

    (offsets, total_end)
}
#[inline]
pub(super) fn vreg_phys_mask(func: &VmirFunction, v: VReg) -> RegMask {
    func.allocated.get(&v).map_or(RegMask::NONE, |l| l.mask())
}

/// Registers `inst` reads and overwrites.
pub(super) fn inst_phys_rw(func: &VmirFunction, inst: &VmirInst) -> (RegMask, RegMask) {
    let (mut r, mut w) = (RegMask::NONE, RegMask::NONE);
    inst.for_each_use(|v| r = r.union(vreg_phys_mask(func, v)));
    inst.for_each_def(|v| w = w.union(vreg_phys_mask(func, v)));
    match inst {
        VmirInst::Call {
            args,
            rets,
            clobbers,
            ..
        }
        | VmirInst::CallInd {
            args,
            rets,
            clobbers,
            ..
        } => {
            for &(_, loc) in args {
                r = r.union(loc.mask());
            }
            for &(_, loc) in rets {
                w = w.union(loc.mask());
            }
            w = w.union(*clobbers);
        }
        VmirInst::InlineAsm {
            uses,
            defs,
            clobbers,
            ..
        } => {
            for &(_, loc) in uses {
                r = r.union(loc.mask());
            }
            for &(_, loc) in defs {
                w = w.union(loc.mask());
            }
            w = w.union(*clobbers);
        }
        VmirInst::Ldi | VmirInst::Ldir => {
            let m = RegMask::HL.union(RegMask::DE).union(RegMask::BC);
            r = r.union(m);
            w = w.union(m);
        }
        VmirInst::ExDeHl => {
            let m = RegMask::DE.union(RegMask::HL);
            r = r.union(m);
            w = w.union(m);
        }
        VmirInst::PushAf(RegBank::Main) => {
            r = r.union(RegMask::A);
        }
        VmirInst::PushAf(RegBank::Alt) => {
            r = r.union(RegMask::A_ALT);
        }
        VmirInst::PopAf(RegBank::Main) => {
            w = w.union(RegMask::A);
        }
        VmirInst::PopAf(RegBank::Alt) => {
            w = w.union(RegMask::A_ALT);
        }
        _ => {}
    }
    (r, w)
}

/// Registers `term` reads and overwrites.
pub(super) fn term_phys_rw(func: &VmirFunction, term: &VmirTerm) -> (RegMask, RegMask) {
    let (mut r, mut w) = (RegMask::NONE, RegMask::NONE);
    term.for_each_use(|v| r = r.union(vreg_phys_mask(func, v)));
    term.for_each_def(|v| w = w.union(vreg_phys_mask(func, v)));
    if let VmirTerm::Ret { vals, .. } = term {
        for &(_, loc) in vals {
            r = r.union(loc.mask());
        }
    }
    (r, w)
}

/// Computes exact per-block physical `RegMask` `live_out` directly from `func.allocated`
/// (immune to `eliminate_redundant_moves` removing same-register `Mov` definitions, in $O(B + I)$
/// 16-bit bitops).
pub(super) fn compute_phys_reg_liveness(func: &VmirFunction, vcfg: &VmirCfg) -> Vec<RegMask> {
    let nb = func.blocks.len();
    let mut bb_use = vec![RegMask::NONE; nb];
    let mut bb_def = vec![RegMask::NONE; nb];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            let (r, w) = inst_phys_rw(func, inst);
            bb_use[bi] = bb_use[bi].union(RegMask(r.0 & !bb_def[bi].0));
            bb_def[bi] = bb_def[bi].union(w);
        }
        let (tr, tw) = term_phys_rw(func, &bb.term);
        bb_use[bi] = bb_use[bi].union(RegMask(tr.0 & !bb_def[bi].0));
        bb_def[bi] = bb_def[bi].union(tw);
    }
    let mut live_in = vec![RegMask::NONE; nb];
    let mut live_out = vec![RegMask::NONE; nb];
    let max_iters = (vcfg.rpo.len() * 4).max(64);
    for _ in 0..max_iters {
        let mut changed = false;
        for &bi in vcfg.rpo.iter().rev() {
            let mut out = live_out[bi];
            for &si in &vcfg.succs[bi] {
                out = out.union(live_in[si]);
            }
            let next_in = bb_use[bi].union(RegMask(out.0 & !bb_def[bi].0));
            if out != live_out[bi] || next_in != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = next_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live_out
}
