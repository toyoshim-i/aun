//! Unified per-function analysis cache (`FunctionAnalyses`) and canonical middle-end
//! analyses (`LoopInfo`, `SsaLiveness`, `AliasAnalysis`) for `aun-ir`.
//!
//! Centralizes analyses that were previously recomputed ad hoc across passes:
//! - [`FunctionAnalyses`]: caches [`Cfg`], [`LoopInfo`], escaped slots, [`LocalSlotLiveness`],
//!   [`SsaLiveness`], and [`AliasAnalysis`] with granular invalidation (`invalidate_cfg`,
//!   `invalidate_insts`, `invalidate_values`, `invalidate_all`).
//! - [`LoopInfo`]: merges natural loops sharing a header into canonical loop regions with
//!   per-block loop depth and innermost-loop queries.
//! - [`SsaLiveness`]: backward CFG liveness for SSA [`ValueId`]s respecting `Phi` edge semantics.
//! - [`AliasAnalysis`]: pointer-origin tracking and *Uchiguri* resident/state-overlay aliasing.

use crate::cfg::{Cfg, LocalSlotLiveness};
use crate::{
    BlockId, DataLayout, IrFunction, IrGlobal, IrInst, IrType, MachineDef, SlotId, StructDef,
    Terminator, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Merged natural loop grouping all back-edges that share a single loop `header`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MergedLoop {
    pub header: BlockId,
    pub latches: Vec<BlockId>,
    pub body: BTreeSet<BlockId>,
    /// Lowest common dominator of all `latches` (blocks dominating `spine_lca` lie on the
    /// unconditional loop spine).
    pub spine_lca: Option<BlockId>,
}

/// Canonical per-function natural loop hierarchy summary.
#[derive(Debug, Clone)]
pub struct LoopInfo {
    pub loops: Vec<MergedLoop>,
    pub loop_depth: Vec<u32>,
    pub innermost_loop_idx: Vec<Option<usize>>,
}

impl LoopInfo {
    /// Computes merged natural loops, per-block loop depths, and innermost loop indices from `cfg`.
    pub fn compute(cfg: &Cfg, func: &IrFunction) -> Self {
        let n = func.blocks.len();
        let mut by_header: HashMap<BlockId, usize> = HashMap::new();
        let mut loops: Vec<MergedLoop> = Vec::new();
        for nl in cfg.natural_loops() {
            if let Some(&idx) = by_header.get(&nl.header) {
                if !loops[idx].latches.contains(&nl.latch) {
                    loops[idx].latches.push(nl.latch);
                }
                loops[idx].body.extend(nl.body.iter().copied());
            } else {
                let idx = loops.len();
                by_header.insert(nl.header, idx);
                loops.push(MergedLoop {
                    header: nl.header,
                    latches: vec![nl.latch],
                    body: nl.body.clone(),
                    spine_lca: None,
                });
            }
        }

        for lp in &mut loops {
            lp.spine_lca = cfg.dom_lca(&lp.latches);
        }

        let mut loop_depth = vec![0u32; n];
        let mut innermost_loop_idx: Vec<Option<usize>> = vec![None; n];
        for (li, lp) in loops.iter().enumerate() {
            let len = lp.body.len();
            for &bid in &lp.body {
                if let Some(bi) = cfg.block_idx(bid) {
                    loop_depth[bi] = loop_depth[bi].saturating_add(1);
                    let replace = match innermost_loop_idx[bi] {
                        None => true,
                        Some(prev) => {
                            (len, lp.header) < (loops[prev].body.len(), loops[prev].header)
                        }
                    };
                    if replace {
                        innermost_loop_idx[bi] = Some(li);
                    }
                }
            }
        }

        Self {
            loops,
            loop_depth,
            innermost_loop_idx,
        }
    }

    pub fn depth(&self, block_idx: usize) -> u32 {
        self.loop_depth.get(block_idx).copied().unwrap_or(0)
    }

    pub fn is_in_loop(&self, block_idx: usize) -> bool {
        self.depth(block_idx) > 0
    }

    pub fn innermost(&self, block_idx: usize) -> Option<&MergedLoop> {
        self.innermost_loop_idx
            .get(block_idx)
            .copied()
            .flatten()
            .map(|i| &self.loops[i])
    }
}

/// Block-level backward liveness for SSA [`ValueId`]s, honoring `Phi` incoming edge semantics
/// (a `Phi` destination is defined on block entry; its incoming operand `(pred, v)` is live-out
/// of `pred`, not live-in of the `Phi`'s block).
#[derive(Debug, Clone)]
pub struct SsaLiveness {
    pub live_in: Vec<HashSet<ValueId>>,
    pub live_out: Vec<HashSet<ValueId>>,
}

impl SsaLiveness {
    pub fn compute(cfg: &Cfg, func: &IrFunction) -> Self {
        let n = func.blocks.len();
        let mut bb_use: Vec<HashSet<ValueId>> = vec![HashSet::new(); n];
        let mut bb_def: Vec<HashSet<ValueId>> = vec![HashSet::new(); n];
        let mut phi_defs: Vec<HashSet<ValueId>> = vec![HashSet::new(); n];
        // Edge-specific Phi uses: `(pred_idx, succ_idx) -> Vec<ValueId>`.
        let mut phi_edge_uses: HashMap<(usize, usize), Vec<ValueId>> = HashMap::new();

        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for inst in &bb.insts {
                if let IrInst::Phi { dst, incoming, .. } = inst {
                    phi_defs[bi].insert(*dst);
                    bb_def[bi].insert(*dst);
                    for &(pred_id, val) in incoming {
                        if let Some(p_idx) = cfg.block_idx(pred_id) {
                            phi_edge_uses.entry((p_idx, bi)).or_default().push(val);
                        }
                    }
                    continue;
                }
                inst.for_each_use(|v| {
                    if !bb_def[bi].contains(&v) {
                        bb_use[bi].insert(v);
                    }
                });
                if let Some(d) = inst.dst() {
                    bb_def[bi].insert(d);
                }
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && !bb_def[bi].contains(&v)
            {
                bb_use[bi].insert(v);
            }
        }

        let mut live_in: Vec<HashSet<ValueId>> = vec![HashSet::new(); n];
        let mut live_out: Vec<HashSet<ValueId>> = vec![HashSet::new(); n];
        loop {
            let mut changed = false;
            for &bi in cfg.rpo_indices().iter().rev() {
                let mut out: HashSet<ValueId> = HashSet::new();
                for &succ_id in cfg.succs(func.blocks[bi].id) {
                    if let Some(si) = cfg.block_idx(succ_id) {
                        for &v in &live_in[si] {
                            if !phi_defs[si].contains(&v) {
                                out.insert(v);
                            }
                        }
                        if let Some(edge_vals) = phi_edge_uses.get(&(bi, si)) {
                            out.extend(edge_vals.iter().copied());
                        }
                    }
                }
                let mut ins = bb_use[bi].clone();
                for &v in &out {
                    if !bb_def[bi].contains(&v) {
                        ins.insert(v);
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

        Self { live_in, live_out }
    }
}

/// Root identity of a pointer value derived from a local slot load or opaque SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtrValRoot {
    UnmodSlot(SlotId),
    BlockSlotEpoch(SlotId, u32),
    Ssa(ValueId),
}

/// Provenance and optional constant byte offset of a pointer SSA value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PtrOrigin {
    Global(u32, Option<u16>),
    Local(SlotId, Option<u16>),
    Val(PtrValRoot, Option<u16>),
    Unknown,
}

/// Safe byte-size lookup for `ty` under `layout`, returning `None` if an aggregate references
/// an out-of-range struct/machine ID (e.g. synthetic unit-test IR).
pub fn type_size_opt(
    ty: &IrType,
    structs: &[StructDef],
    machines: &[MachineDef],
    layout: DataLayout,
) -> Option<u16> {
    match ty {
        IrType::Struct(id) if (*id as usize) >= structs.len() => None,
        IrType::Machine(id) if (*id as usize) >= machines.len() => None,
        IrType::Array { elem, .. } | IrType::Pool { elem, .. } | IrType::Queue { elem, .. } => {
            type_size_opt(elem, structs, machines, layout)?;
            Some(ty.byte_size_with_layout(structs, machines, layout))
        }
        _ => Some(ty.byte_size_with_layout(structs, machines, layout)),
    }
}

/// Marks every local slot that escapes or has its address taken via `IrInst::AddrLocal`.
pub fn collect_escaped_slots(func: &IrFunction) -> Vec<bool> {
    let mut escaped = func.escaped_locals();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                let s = *slot as usize;
                if s < escaped.len() {
                    escaped[s] = true;
                }
            }
        }
    }
    escaped
}

/// Computes pointer-provenance origins across the function (when `intra_block_idx == None`)
/// or within a single basic block (`Some(bi)` without building a CFG).
pub fn compute_ptr_origins(
    func: &IrFunction,
    escaped: &[bool],
    intra_block_idx: Option<usize>,
) -> HashMap<ValueId, PtrOrigin> {
    if let Some(bi) = intra_block_idx {
        compute_ptr_origins_blocks(func, escaped, &[bi], true)
    } else {
        let cfg = Cfg::build(func);
        compute_ptr_origins_with_cfg(func, &cfg, escaped)
    }
}

/// Computes whole-function pointer-provenance origins reusing an already-built [`Cfg`].
pub fn compute_ptr_origins_with_cfg(
    func: &IrFunction,
    cfg: &Cfg,
    escaped: &[bool],
) -> HashMap<ValueId, PtrOrigin> {
    compute_ptr_origins_blocks(func, escaped, cfg.rpo_indices(), false)
}

fn compute_ptr_origins_blocks(
    func: &IrFunction,
    escaped: &[bool],
    blocks_to_scan: &[usize],
    intra_block: bool,
) -> HashMap<ValueId, PtrOrigin> {
    let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut written_slots: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_vals.insert(*dst, *val);
                }
                IrInst::StoreLocal { slot, .. } => {
                    written_slots.insert(*slot);
                }
                _ => {}
            }
        }
    }
    let mut origins: HashMap<ValueId, PtrOrigin> = HashMap::new();

    for &bi in blocks_to_scan {
        let mut slot_epochs: HashMap<SlotId, u32> = HashMap::new();
        let mut slot_origins: HashMap<SlotId, PtrOrigin> = HashMap::new();
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    origins.insert(*dst, PtrOrigin::Global(*global, Some(0)));
                }
                IrInst::AddrLocal { dst, slot } => {
                    origins.insert(*dst, PtrOrigin::Local(*slot, Some(0)));
                }
                IrInst::LoadLocal { dst, slot, .. } => {
                    let s = *slot as usize;
                    let is_esc = s < escaped.len() && escaped[s];
                    if intra_block
                        && !is_esc
                        && let Some(&orig) = slot_origins.get(slot)
                    {
                        origins.insert(*dst, orig);
                    } else {
                        let root = if intra_block && !is_esc {
                            let ep = slot_epochs.get(slot).copied().unwrap_or(0);
                            PtrValRoot::BlockSlotEpoch(*slot, ep)
                        } else if !is_esc && !written_slots.contains(slot) {
                            PtrValRoot::UnmodSlot(*slot)
                        } else {
                            PtrValRoot::Ssa(*dst)
                        };
                        origins.insert(*dst, PtrOrigin::Val(root, Some(0)));
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    if intra_block {
                        let ep = slot_epochs.entry(*slot).or_insert(0);
                        *ep += 1;
                        let s = *slot as usize;
                        let is_esc = s < escaped.len() && escaped[s];
                        if !is_esc && let Some(&orig) = origins.get(val) {
                            slot_origins.insert(*slot, orig);
                        } else {
                            slot_origins.remove(slot);
                        }
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    let parent = origins
                        .get(base)
                        .copied()
                        .unwrap_or(PtrOrigin::Val(PtrValRoot::Ssa(*base), Some(0)));
                    let next = match parent {
                        PtrOrigin::Global(g, o) => {
                            PtrOrigin::Global(g, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Local(s, o) => {
                            PtrOrigin::Local(s, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Val(r, o) => {
                            PtrOrigin::Val(r, o.and_then(|v| v.checked_add(*byte_offset)))
                        }
                        PtrOrigin::Unknown => PtrOrigin::Unknown,
                    };
                    origins.insert(*dst, next);
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    let const_off = const_vals
                        .get(index)
                        .copied()
                        .filter(|&c| *len == 0 || (c >= 0 && (c as u32) < *len))
                        .and_then(|c| u16::try_from(c).ok())
                        .and_then(|i| i.checked_mul(*elem_size));
                    let parent = origins
                        .get(base)
                        .copied()
                        .unwrap_or(PtrOrigin::Val(PtrValRoot::Ssa(*base), Some(0)));
                    let next = match parent {
                        PtrOrigin::Global(g, o) => PtrOrigin::Global(
                            g,
                            o.and_then(|v| const_off.and_then(|k| v.checked_add(k))),
                        ),
                        PtrOrigin::Local(s, o) => PtrOrigin::Local(
                            s,
                            o.and_then(|v| const_off.and_then(|k| v.checked_add(k))),
                        ),
                        PtrOrigin::Val(r, o) => PtrOrigin::Val(
                            r,
                            o.and_then(|v| const_off.and_then(|k| v.checked_add(k))),
                        ),
                        PtrOrigin::Unknown => PtrOrigin::Unknown,
                    };
                    origins.insert(*dst, next);
                }
                IrInst::Cast { dst, val, .. } => {
                    if let Some(&o) = origins.get(val) {
                        origins.insert(*dst, o);
                    }
                }
                _ => {}
            }
        }
    }
    origins
}

/// Checks whether two optional `[offset, offset + size)` spans may overlap.
pub fn ranges_overlap_opt(
    o1: Option<u16>,
    s1: Option<u16>,
    o2: Option<u16>,
    s2: Option<u16>,
) -> bool {
    let (Some(a), Some(sa), Some(b), Some(sb)) = (o1, s1, o2, s2) else {
        return true;
    };
    let a_end = (a as u32) + (sa.max(1) as u32);
    let b_end = (b as u32) + (sb.max(1) as u32);
    (a as u32) < b_end && (b as u32) < a_end
}

fn states_are_ancestor_descendant(machines: &[MachineDef], mid: u32, s1: u8, s2: u8) -> bool {
    let Some(mdef) = machines.get(mid as usize) else {
        return false;
    };
    let is_ancestor = |anc: u8, mut cur: u8| -> bool {
        for _ in 0..mdef.states.len() {
            let Some(st) = mdef.states.get(cur as usize) else {
                return false;
            };
            let Some(p) = st.parent else {
                return false;
            };
            if p == anc {
                return true;
            }
            cur = p;
        }
        false
    };
    is_ancestor(s1, s2) || is_ancestor(s2, s1)
}

/// Conservative alias test between two pointer values `(a1, s1)` and `(a2, s2)`, respecting
/// *Uchiguri* resident vs mutually-exclusive sibling `state_buffer` overlay semantics (#595).
pub fn ptr_may_alias(
    origins: &HashMap<ValueId, PtrOrigin>,
    a1: ValueId,
    s1: Option<u16>,
    a2: ValueId,
    s2: Option<u16>,
    globals: &[IrGlobal],
    machines: &[MachineDef],
) -> bool {
    let o1 = origins.get(&a1).copied().unwrap_or(PtrOrigin::Unknown);
    let o2 = origins.get(&a2).copied().unwrap_or(PtrOrigin::Unknown);
    match (o1, o2) {
        (PtrOrigin::Global(g1, off1), PtrOrigin::Global(g2, off2)) => {
            if g1 == g2 {
                ranges_overlap_opt(off1, s1, off2, s2)
            } else {
                let disjoint = match (globals.get(g1 as usize), globals.get(g2 as usize)) {
                    (Some(ga), Some(gb))
                        if ga.fixed_addr.is_none()
                            && !ga.is_extern
                            && gb.fixed_addr.is_none()
                            && !gb.is_extern =>
                    {
                        match (ga.owner_state, gb.owner_state) {
                            // Resident globals never overlap any other resident or state-scoped
                            // global in Uchiguri layout (#595).
                            (None, _) | (_, None) => true,
                            // Distinct globals in different machines, the same state, or an
                            // ancestor/descendant pair are simultaneously live and never share
                            // storage; only mutually exclusive sibling states can overlap.
                            (Some((m1, st1)), Some((m2, st2))) => {
                                m1 != m2
                                    || st1 == st2
                                    || states_are_ancestor_descendant(machines, m1, st1, st2)
                            }
                        }
                    }
                    _ => false,
                };
                !disjoint
            }
        }
        (PtrOrigin::Local(l1, off1), PtrOrigin::Local(l2, off2)) => {
            l1 == l2 && ranges_overlap_opt(off1, s1, off2, s2)
        }
        (PtrOrigin::Global(..), PtrOrigin::Local(..))
        | (PtrOrigin::Local(..), PtrOrigin::Global(..)) => false,
        (PtrOrigin::Val(r1, off1), PtrOrigin::Val(r2, off2)) if r1 == r2 => {
            ranges_overlap_opt(off1, s1, off2, s2)
        }
        _ => true,
    }
}

/// Returns `true` if `addr` may alias escaped local `slot`.
pub fn escaped_slot_may_alias(
    origins: &HashMap<ValueId, PtrOrigin>,
    addr: ValueId,
    slot: SlotId,
) -> bool {
    match origins.get(&addr).copied().unwrap_or(PtrOrigin::Unknown) {
        PtrOrigin::Global(..) => false,
        PtrOrigin::Local(s, _) => s == slot,
        _ => true,
    }
}

/// Cached function-level pointer provenance and alias-query facade.
#[derive(Debug, Clone)]
pub struct AliasAnalysis {
    pub origins: HashMap<ValueId, PtrOrigin>,
}

impl AliasAnalysis {
    pub fn compute(func: &IrFunction, cfg: &Cfg, escaped: &[bool]) -> Self {
        Self {
            origins: compute_ptr_origins_with_cfg(func, cfg, escaped),
        }
    }

    pub fn origin(&self, val: ValueId) -> PtrOrigin {
        self.origins
            .get(&val)
            .copied()
            .unwrap_or(PtrOrigin::Unknown)
    }

    pub fn may_alias(
        &self,
        a1: ValueId,
        s1: Option<u16>,
        a2: ValueId,
        s2: Option<u16>,
        globals: &[IrGlobal],
        machines: &[MachineDef],
    ) -> bool {
        ptr_may_alias(&self.origins, a1, s1, a2, s2, globals, machines)
    }

    pub fn escaped_slot_may_alias(&self, addr: ValueId, slot: SlotId) -> bool {
        escaped_slot_may_alias(&self.origins, addr, slot)
    }
}

/// On-demand per-function analysis cache (`AnalysisManager`) shared across middle-end passes.
#[derive(Debug, Default)]
pub struct FunctionAnalyses {
    cfg: Option<Cfg>,
    loop_info: Option<LoopInfo>,
    escaped_slots: Option<Vec<bool>>,
    slot_liveness: Option<LocalSlotLiveness>,
    ssa_liveness: Option<SsaLiveness>,
    alias: Option<AliasAnalysis>,
}

impl FunctionAnalyses {
    pub fn new() -> Self {
        Self::default()
    }

    /// Drops every cached analysis (use after arbitrary function mutations).
    pub fn invalidate_all(&mut self) {
        self.cfg = None;
        self.loop_info = None;
        self.escaped_slots = None;
        self.slot_liveness = None;
        self.ssa_liveness = None;
        self.alias = None;
    }

    /// Drops CFG-dependent analyses while retaining `escaped_slots` if unchanged.
    pub fn invalidate_cfg(&mut self) {
        self.cfg = None;
        self.loop_info = None;
        self.slot_liveness = None;
        self.ssa_liveness = None;
        self.alias = None;
    }

    /// Drops instruction/slot/value analyses while keeping `Cfg` and `LoopInfo` cached
    /// (valid whenever a pass mutates instructions without changing block terminators or edges).
    pub fn invalidate_insts(&mut self) {
        self.escaped_slots = None;
        self.slot_liveness = None;
        self.ssa_liveness = None;
        self.alias = None;
    }

    /// Drops SSA value analyses while keeping `Cfg`, `LoopInfo`, `escaped_slots`, and `slot_liveness`.
    pub fn invalidate_values(&mut self) {
        self.ssa_liveness = None;
        self.alias = None;
    }

    pub fn cfg(&mut self, func: &IrFunction) -> &Cfg {
        self.cfg.get_or_insert_with(|| Cfg::build(func))
    }

    pub fn loop_info(&mut self, func: &IrFunction) -> &LoopInfo {
        if self.loop_info.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| Cfg::build(func));
            self.loop_info = Some(LoopInfo::compute(cfg, func));
        }
        self.loop_info.as_ref().unwrap()
    }

    pub fn escaped_slots(&mut self, func: &IrFunction) -> &[bool] {
        self.escaped_slots
            .get_or_insert_with(|| collect_escaped_slots(func))
    }

    pub fn slot_liveness(&mut self, func: &IrFunction) -> &LocalSlotLiveness {
        if self.slot_liveness.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| Cfg::build(func));
            let escaped = self
                .escaped_slots
                .get_or_insert_with(|| collect_escaped_slots(func));
            self.slot_liveness = Some(LocalSlotLiveness::compute_non_escaped(cfg, func, escaped));
        }
        self.slot_liveness.as_ref().unwrap()
    }

    pub fn ssa_liveness(&mut self, func: &IrFunction) -> &SsaLiveness {
        if self.ssa_liveness.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| Cfg::build(func));
            self.ssa_liveness = Some(SsaLiveness::compute(cfg, func));
        }
        self.ssa_liveness.as_ref().unwrap()
    }

    pub fn alias(&mut self, func: &IrFunction) -> &AliasAnalysis {
        if self.alias.is_none() {
            let cfg = self.cfg.get_or_insert_with(|| Cfg::build(func));
            let escaped = self
                .escaped_slots
                .get_or_insert_with(|| collect_escaped_slots(func));
            self.alias = Some(AliasAnalysis::compute(func, cfg, escaped));
        }
        self.alias.as_ref().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, IntType};

    #[test]
    fn ssa_liveness_handles_phi_edge_semantics_and_analysis_manager_caches_cfg() {
        // bb0: v0 = 1; v1 = 2; br v0 ? bb1 : bb2
        // bb1: goto bb3
        // bb2: goto bb3
        // bb3: v2 = phi [(bb1, v0), (bb2, v1)]; return v2
        let u8t = IrType::Int(IntType::U8);
        let func = IrFunction {
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: u8t.clone(),
                            val: 2,
                        },
                    ],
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
                    insts: vec![IrInst::Phi {
                        dst: 2,
                        ty: u8t,
                        incoming: vec![(1, 0), (2, 1)],
                    }],
                    term: Terminator::Return(Some(2)),
                },
            ],
            next_val: 3,
            ..IrFunction::default()
        };

        let mut am = FunctionAnalyses::new();
        {
            let live = am.ssa_liveness(&func);
            // v0 is live-out of bb1 (for Phi) but NOT bb2; v1 is live-out of bb2 but NOT bb1.
            assert!(live.live_out[1].contains(&0));
            assert!(!live.live_out[1].contains(&1));
            assert!(live.live_out[2].contains(&1));
            assert!(!live.live_out[2].contains(&0));
            // Both v0 and v1 are live-out of bb0.
            assert!(live.live_out[0].contains(&0) && live.live_out[0].contains(&1));
            // Phi destination v2 is defined at bb3 entry, so NOT live-in of bb3.
            assert!(!live.live_in[3].contains(&2));
        }
        // Invalidating instructions keeps cached Cfg intact.
        am.invalidate_insts();
        assert!(am.cfg.is_some());
        assert!(am.ssa_liveness.is_none());
        assert_eq!(am.loop_info(&func).loops.len(), 0);
    }
}
