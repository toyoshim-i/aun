//! Priority graph-coloring, conservative coalescing, and Z80 bank/pair legality checks.

use super::super::liveness::{InterferenceGraph, SparseAdj, VmirCfg, VmirLiveness};
use super::super::*;
use super::bank_plan::BankPlan;
use super::{PhysLocCandidates, RegAllocConfig, candidates_for_class};
use std::cmp::Ordering;
use std::collections::HashMap;

/// Union-find over `0..n` virtual registers for coalescing bundles.
pub(super) struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    pub(super) fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    pub(super) fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> usize {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return ra;
        }
        if ra < rb {
            self.parent[rb] = ra;
            ra
        } else {
            self.parent[ra] = rb;
            rb
        }
    }
}

type ColorOutcome = (HashMap<VReg, PhysLoc>, Vec<VReg>, u32);

pub(super) fn color_graph(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    graph: &InterferenceGraph,
    cfg: &RegAllocConfig,
) -> Result<ColorOutcome, String> {
    let nv = func.vregs.len();
    let mut uf = UnionFind::new(nv);
    let mut b_class: Vec<RegClass> = func.vregs.iter().map(|v| v.class).collect();
    let mut b_clob: Vec<RegMask> = graph.clobber_mask.clone();
    let mut b_adj: SparseAdj = graph.adj.clone();
    let mut merge_buf: Vec<u32> = Vec::new();
    let mut coalesced = 0u32;

    let try_merge = |u: usize,
                     v: usize,
                     mandatory: bool,
                     uf: &mut UnionFind,
                     b_class: &mut [RegClass],
                     b_clob: &mut [RegMask],
                     b_adj: &mut SparseAdj,
                     merge_buf: &mut Vec<u32>|
     -> bool {
        let ru = uf.find(u);
        let rv = uf.find(v);
        if ru == rv {
            return true;
        }
        if b_adj.contains(ru, rv) {
            return false;
        }
        let Some(new_cls) = b_class[ru].intersect(b_class[rv]) else {
            return false;
        };
        let new_clob = b_clob[ru].union(b_clob[rv]);
        if !mandatory {
            // Conservative coalescing (George/Briggs adapted for Z80's irregular register classes):
            // never create an uncolorable bundle or starve a tight neighbor (`Fixed`/`Acc8`/`B8`/`Hl16`).
            let cands = candidates_for_class(new_cls, cfg, false);
            let mut avail_cands = PhysLocCandidates::new();
            for &c in cands.iter() {
                if !c.mask().intersects(new_clob) {
                    avail_cands.push(c);
                }
            }
            if avail_cands.is_empty() {
                return false;
            }
            let avail = avail_cands.len();
            let is_fixed_like = matches!(
                new_cls,
                RegClass::Fixed8(_)
                    | RegClass::Fixed16(_)
                    | RegClass::Acc8
                    | RegClass::B8
                    | RegClass::Hl16
            );
            let avail_mask = avail_cands
                .iter()
                .fold(RegMask::NONE, |acc, c| acc.union(c.mask()));
            let primary_mask = avail_cands[0].mask();
            let fixed_pair_mask = match new_cls {
                RegClass::Fixed8(PhysReg8::B | PhysReg8::C) => RegMask::BC,
                RegClass::Fixed8(PhysReg8::D | PhysReg8::E) => RegMask::DE,
                RegClass::Fixed8(PhysReg8::H | PhysReg8::L) => RegMask::HL,
                RegClass::Fixed8(PhysReg8::BAlt | PhysReg8::CAlt) => RegMask::BC_ALT,
                RegClass::Fixed8(PhysReg8::DAlt | PhysReg8::EAlt) => RegMask::DE_ALT,
                RegClass::Fixed8(PhysReg8::HAlt | PhysReg8::LAlt) => RegMask::HL_ALT,
                RegClass::Fixed16(rr) => rr.mask(),
                _ => RegMask::NONE,
            };
            let class_tightened = b_class[ru] != new_cls || b_class[rv] != new_cls;
            let mut merged_deg = 0usize;
            let mut tight_overlap_nbs = 0usize;
            let mut has_16bit_pair_conflict = false;
            let mut check_nb = |rn: usize| -> bool {
                merged_deg += 1;
                if is_fixed_like {
                    let nb_cands = candidates_for_class(b_class[rn], cfg, false);
                    if fixed_pair_mask != RegMask::NONE
                        && b_class[rn].width() == VRegWidth::W16
                        && nb_cands
                            .iter()
                            .any(|c| c.mask().intersects(fixed_pair_mask))
                    {
                        has_16bit_pair_conflict = true;
                    }
                    if avail == 1 {
                        let nb_left = nb_cands
                            .iter()
                            .filter(|c| {
                                !c.mask().intersects(b_clob[rn])
                                    && !c.mask().intersects(primary_mask)
                            })
                            .count();
                        if nb_left == 0 {
                            return false;
                        }
                    }
                    // Never force a tight (`Fixed`/`Acc8`/`B8`/`Hl16`) neighbor into spills or
                    // shadow-bank thrashing by eagerly coalescing a wider bundle into a narrow
                    // `Acc8`/`B8`/`Hl16`/`Fixed` class.
                    if matches!(
                        b_class[rn],
                        RegClass::Fixed8(_)
                            | RegClass::Fixed16(_)
                            | RegClass::Acc8
                            | RegClass::B8
                            | RegClass::Hl16
                    ) && nb_cands.iter().any(|c| c.mask().intersects(avail_mask))
                    {
                        tight_overlap_nbs += 1;
                        if avail == 1 || class_tightened || tight_overlap_nbs >= avail {
                            return false;
                        }
                    }
                }
                true
            };
            let mut ru_only = 0usize;
            let mut rv_only = 0usize;
            let u_adj = b_adj.slice(ru);
            let v_adj = b_adj.slice(rv);
            let (mut i, mut j) = (0usize, 0usize);
            while i < u_adj.len() && j < v_adj.len() {
                let a = u_adj[i];
                let b = v_adj[j];
                let rn = match a.cmp(&b) {
                    Ordering::Less => {
                        ru_only += 1;
                        i += 1;
                        a as usize
                    }
                    Ordering::Greater => {
                        rv_only += 1;
                        j += 1;
                        b as usize
                    }
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                        a as usize
                    }
                };
                if !check_nb(rn) {
                    return false;
                }
            }
            for &n_u32 in &u_adj[i..] {
                ru_only += 1;
                if !check_nb(n_u32 as usize) {
                    return false;
                }
            }
            for &n_u32 in &v_adj[j..] {
                rv_only += 1;
                if !check_nb(n_u32 as usize) {
                    return false;
                }
            }
            // Subset-coalescing (exact George specialization): if merging `rv` into `ru` adds
            // zero new edges and zero tighter class/clobber constraints to `ru` (or vice versa),
            // it strictly reduces move count without ever hurting colorability!
            // Coalescing into `Fixed8`/`Fixed16` is also safe whenever no interfering 16-bit pair
            // overlaps the pinned register's pair (avoiding 16-bit pointer starvation in loops
            // while keeping straight-line ABI params like `D` pinned without extra moves).
            let subset_safe = (rv_only == 0 && new_cls == b_class[ru] && new_clob == b_clob[ru])
                || (ru_only == 0 && new_cls == b_class[rv] && new_clob == b_clob[rv]);
            let fixed_pair_safe = matches!(new_cls, RegClass::Fixed8(_) | RegClass::Fixed16(_))
                && !has_16bit_pair_conflict;
            if !subset_safe && !fixed_pair_safe && merged_deg >= avail {
                return false;
            }
        }

        let keep = uf.union(ru, rv);
        let drop = if keep == ru { rv } else { ru };
        b_class[keep] = new_cls;
        b_clob[keep] = new_clob;
        b_adj.merge_roots(keep, drop, merge_buf);
        true
    };

    // 1. Hard-merge mandatory two-address pairs (`Alu8`, `Add16`, `AdcHl`, `SbcHl`, `Djnz`, etc.).
    for &(d, s) in &graph.hard_tied_pairs {
        if try_merge(
            d.0 as usize,
            s.0 as usize,
            true,
            &mut uf,
            &mut b_class,
            &mut b_clob,
            &mut b_adj,
            &mut merge_buf,
        ) {
            coalesced += 1;
        }
    }

    // 2. Soft-merge weighted copy edges (heaviest loops first).
    let mut edges = graph.copy_edges.clone();
    edges.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    for (u, v, _) in edges {
        if try_merge(
            u.0 as usize,
            v.0 as usize,
            false,
            &mut uf,
            &mut b_class,
            &mut b_clob,
            &mut b_adj,
            &mut merge_buf,
        ) {
            coalesced += 1;
        }
    }

    // Group active vregs into bundles keyed by dense root index.
    let mut used_vreg = vec![false; nv];
    for &(v, _) in &func.entry_params {
        used_vreg[v.0 as usize] = true;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_def(|v| used_vreg[v.0 as usize] = true);
            inst.for_each_use(|v| used_vreg[v.0 as usize] = true);
        }
        bb.term.for_each_def(|v| used_vreg[v.0 as usize] = true);
        bb.term.for_each_use(|v| used_vreg[v.0 as usize] = true);
    }

    let mut members: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut active_root = vec![false; nv];
    let mut roots: Vec<usize> = Vec::new();
    for (vi, &active) in used_vreg.iter().enumerate() {
        if active {
            let r = uf.find(vi);
            if !active_root[r] {
                active_root[r] = true;
                roots.push(r);
            }
            members[r].push(vi);
        }
    }

    // Precompute bundle stats for deterministic priority ordering.
    let mut b_weight: Vec<u64> = vec![0; nv];
    let mut b_hint: Vec<Option<PhysLoc>> = vec![None; nv];
    let mut b_remat: Vec<bool> = vec![false; nv];
    let mut b_unspillable: Vec<bool> = vec![false; nv];
    let mut b_deg: Vec<usize> = vec![0; nv];
    let mut b_neighbors: Vec<Vec<usize>> = vec![Vec::new(); nv];

    for &r in &roots {
        let mut w = 0u64;
        let mut hint = None;
        let mut all_remat = true;
        let mut any_unspillable = false;
        for &m in &members[r] {
            w = w.saturating_add(liveness.total_weight(VReg(m as u32)));
            if hint.is_none() {
                hint = func.vregs[m].hint;
            }
            if liveness.is_rematerializable(VReg(m as u32)).is_none() {
                all_remat = false;
            }
            if func.vregs[m].unspillable {
                any_unspillable = true;
            }
        }
        // `b_adj.slice(r)` is already strictly sorted, deduplicated, self-loop-free, and
        // contains only live roots thanks to `SparseAdj::merge_roots`.
        let nvec: Vec<usize> = b_adj
            .slice(r)
            .iter()
            .map(|&n| n as usize)
            .filter(|&n| active_root[n])
            .collect();
        b_deg[r] = nvec.len();
        b_neighbors[r] = nvec;
        b_weight[r] = w;
        b_remat[r] = all_remat && !any_unspillable;
        b_unspillable[r] = any_unspillable;
        b_hint[r] = hint;
    }

    // Build root-level copy, pair, and same-bank affinity lookup tables.
    let mut copy_aff: Vec<Vec<(usize, u64)>> = vec![Vec::new(); nv];
    for &(u, v, w) in &graph.copy_edges {
        let ru = uf.find(u.0 as usize);
        let rv = uf.find(v.0 as usize);
        if ru != rv {
            copy_aff[ru].push((rv, w));
            copy_aff[rv].push((ru, w));
        }
    }
    let mut bank_aff: Vec<Vec<(usize, u64)>> = vec![Vec::new(); nv];
    for &(u, v, w) in &graph.same_bank_edges {
        let ru = uf.find(u.0 as usize);
        let rv = uf.find(v.0 as usize);
        if ru != rv {
            bank_aff[ru].push((rv, w));
            bank_aff[rv].push((ru, w));
        }
    }

    // Precompute PairSplit/PairJoin constraints and index them by root (preserving exact
    // per-edge bonus accumulation and ordering without deduping distinct edges).
    let mut pair_rel: Vec<(usize, usize, usize, u64)> = Vec::with_capacity(graph.pair_edges.len());
    let mut pair_indices_by_root: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for &(p, hi, lo, w) in &graph.pair_edges {
        let rp = uf.find(p.0 as usize);
        let rhi = uf.find(hi.0 as usize);
        let rlo = uf.find(lo.0 as usize);
        let idx = pair_rel.len();
        pair_rel.push((rp, rhi, rlo, w));
        pair_indices_by_root[rp].push(idx);
        if rhi != rp {
            pair_indices_by_root[rhi].push(idx);
        }
        if rlo != rp && rlo != rhi {
            pair_indices_by_root[rlo].push(idx);
        }
    }

    // Also detect `Add16` rhs compatibility constraints (`add ix, hl` is illegal on Z80!),
    // same-GPR-bank operand pairs for multi-GPR non-copy instructions (`LoadInd8`/`StoreInd8`,
    // `PairSplit`/`PairJoin`), and same-AF-bank operand pairs (`Alu8` lhs/rhs, `PairSplit`/`PairJoin`)
    // because Z80 cannot read `A` and `A'` in the same instruction.
    let mut add16_rels_by_root: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv];
    let mut same_gpr_nbs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut same_af_nbs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let push_sym = |adj: &mut [Vec<usize>], a: usize, b: usize| {
        if a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    };
    for bb in &func.blocks {
        for inst in &bb.insts {
            match *inst {
                VmirInst::Add16 { dst, rhs, .. }
                | VmirInst::AdcHl { dst, rhs, .. }
                | VmirInst::SbcHl { dst, rhs, .. } => {
                    let rd = uf.find(dst.0 as usize);
                    let rr = uf.find(rhs.0 as usize);
                    add16_rels_by_root[rd].push((rd, rr));
                    if rr != rd {
                        add16_rels_by_root[rr].push((rd, rr));
                    }
                    push_sym(&mut same_gpr_nbs, rd, rr);
                }
                VmirInst::Inc8 { dst, src }
                | VmirInst::Dec8 { dst, src }
                | VmirInst::Shift8 { dst, src, .. }
                | VmirInst::Set { dst, src, .. }
                | VmirInst::Res { dst, src, .. } => {
                    let rd = uf.find(dst.0 as usize);
                    let rs = uf.find(src.0 as usize);
                    push_sym(&mut same_gpr_nbs, rd, rs);
                    push_sym(&mut same_af_nbs, rd, rs);
                }
                VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src } => {
                    let rd = uf.find(dst.0 as usize);
                    let rs = uf.find(src.0 as usize);
                    push_sym(&mut same_gpr_nbs, rd, rs);
                }
                VmirInst::Alu8 {
                    lhs,
                    rhs: VOp8::VReg(r),
                    ..
                } => {
                    let rl = uf.find(lhs.0 as usize);
                    let rr = uf.find(r.0 as usize);
                    push_sym(&mut same_af_nbs, rl, rr);
                }
                VmirInst::LoadInd8 { dst, base, .. } => {
                    let rd = uf.find(dst.0 as usize);
                    let rb = uf.find(base.0 as usize);
                    push_sym(&mut same_gpr_nbs, rd, rb);
                }
                VmirInst::StoreInd8 {
                    base,
                    src: VOp8::VReg(s),
                    ..
                } => {
                    let rb = uf.find(base.0 as usize);
                    let rs = uf.find(s.0 as usize);
                    push_sym(&mut same_gpr_nbs, rb, rs);
                }
                VmirInst::PairSplit { hi, lo, src } => {
                    let rs = uf.find(src.0 as usize);
                    let rhi = uf.find(hi.0 as usize);
                    let rlo = uf.find(lo.0 as usize);
                    push_sym(&mut same_gpr_nbs, rs, rhi);
                    push_sym(&mut same_gpr_nbs, rs, rlo);
                    push_sym(&mut same_gpr_nbs, rhi, rlo);
                    push_sym(&mut same_af_nbs, rhi, rlo);
                }
                VmirInst::PairJoin { dst, hi, lo } => {
                    let rd = uf.find(dst.0 as usize);
                    let rhi = uf.find(hi.0 as usize);
                    let rlo = uf.find(lo.0 as usize);
                    push_sym(&mut same_gpr_nbs, rd, rhi);
                    push_sym(&mut same_gpr_nbs, rd, rlo);
                    push_sym(&mut same_gpr_nbs, rhi, rlo);
                    push_sym(&mut same_af_nbs, rhi, rlo);
                }
                _ => {}
            }
        }
    }
    for list in &mut add16_rels_by_root {
        list.sort_unstable();
        list.dedup();
    }
    for list in &mut same_gpr_nbs {
        list.sort_unstable();
        list.dedup();
    }
    for list in &mut same_af_nbs {
        list.sort_unstable();
        list.dedup();
    }

    roots.sort_by(|&a, &b| {
        let ua = !b_unspillable[a];
        let ub = !b_unspillable[b];
        let ta = b_class[a].priority_tier();
        let tb = b_class[b].priority_tier();
        let sa = {
            let w = b_weight[a].max(1);
            let adj_w = if b_remat[a] { (w / 4).max(1) } else { w };
            adj_w.saturating_mul(100) / (b_deg[a] as u64 + 1)
        };
        let sb = {
            let w = b_weight[b].max(1);
            let adj_w = if b_remat[b] { (w / 4).max(1) } else { w };
            adj_w.saturating_mul(100) / (b_deg[b] as u64 + 1)
        };
        ua.cmp(&ub)
            .then_with(|| ta.cmp(&tb))
            .then_with(|| sb.cmp(&sa))
            .then_with(|| a.cmp(&b))
    });

    let bank_plan = if cfg.allowed_shadow_mask != RegMask::NONE {
        Some(BankPlan::build(func, vcfg, liveness, &mut uf))
    } else {
        None
    };

    let mut root_color: Vec<Option<PhysLoc>> = vec![None; nv];
    let mut spilled_roots: Vec<usize> = Vec::new();

    for &r in &roots {
        let mut forbidden = b_clob[r];
        for &n in &b_neighbors[r] {
            if let Some(nloc) = root_color[n] {
                forbidden = forbidden.union(nloc.mask());
            }
        }
        let prefer_acc = b_hint[r]
            .is_some_and(|h| matches!(h, PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt)))
            || b_deg[r] <= 2;
        let cands = candidates_for_class(b_class[r], cfg, prefer_acc);

        let mut best: Option<(i64, usize, PhysLoc)> = None;
        for (idx, &cand) in cands.iter().enumerate() {
            if cand.mask().intersects(forbidden) {
                continue;
            }
            if !pair_legality_ok(r, cand, &pair_rel, &pair_indices_by_root[r], &root_color) {
                continue;
            }
            if !add16_legality_ok(r, cand, &add16_rels_by_root[r], &root_color) {
                continue;
            }
            if !same_gpr_bank_ok(cand, &same_gpr_nbs[r], &root_color) {
                continue;
            }
            if !same_af_bank_ok(cand, &same_af_nbs[r], &root_color) {
                continue;
            }
            // Never place a non-Acc8 bundle in `A'` if it has a loop-hot `Mov8` edge to Main `A`:
            // Z80 has no direct `A <-> A'` move, so bouncing through `push af; ex af, af'; pop af`
            // plus conditional split-edge trampolines is strictly worse than a RAM spill.
            if cand == PhysLoc::Reg8(PhysReg8::AAlt)
                && !matches!(b_class[r], RegClass::Acc8 | RegClass::Fixed8(_))
                && copy_aff[r]
                    .iter()
                    .any(|&(n, w)| w >= 10 && root_color[n] == Some(PhysLoc::Reg8(PhysReg8::A)))
            {
                continue;
            }
            let mut score: i64 = if bank_plan.is_some() {
                10_000 - (idx as i64) * 5
            } else {
                1000 - (idx as i64) * 10
            };
            let is_outer_carried = bank_plan
                .as_ref()
                .is_some_and(|p| p.outer_carried_shadow.contains(&r))
                && !matches!(b_class[r], RegClass::Fixed8(_) | RegClass::Fixed16(_));
            if b_hint[r] == Some(cand) {
                // For outer-loop values carried across a GPR-saturated inner loop, do not let a
                // one-time depth-0 entry/exit Main hint override parking in Shadow GPR bank.
                if is_outer_carried && !cand.mask().intersects(RegMask::SHADOW_ALL) {
                    score += 200;
                } else {
                    score += 10_000;
                }
            }
            for &(n, w) in &copy_aff[r] {
                if let Some(nloc) = root_color[n] {
                    let wc = w.min(1000) as i64;
                    if bank_plan.is_some() {
                        if nloc == cand {
                            score += wc * 80;
                        } else {
                            let cross_gpr = matches!(
                                (nloc.gpr_bank(), cand.gpr_bank()),
                                (Some(RegBank::Main), Some(RegBank::Alt))
                                    | (Some(RegBank::Alt), Some(RegBank::Main))
                            );
                            let cross_af = matches!(
                                (nloc.af_bank(), cand.af_bank()),
                                (Some(RegBank::Main), Some(RegBank::Alt))
                                    | (Some(RegBank::Alt), Some(RegBank::Main))
                            );
                            if cross_gpr || cross_af {
                                // Cross-bank Mov16 (`push; exx; pop; exx` = 29T) and Mov8
                                // (`ld a,r; exx; ld r',a; exx` = 16-38T) are dramatically
                                // costlier than intra-bank `ld r, r` (4-8T).
                                let pen = if matches!(cand, PhysLoc::Reg16(_)) {
                                    200
                                } else {
                                    150
                                };
                                score -= wc * pen;
                            } else if nloc.gpr_bank().is_some()
                                && nloc.gpr_bank() == cand.gpr_bank()
                                && nloc.gpr_bank() != Some(RegBank::Shared)
                            {
                                score += wc * 20;
                            }
                        }
                    } else if nloc == cand {
                        score += wc * 4;
                    }
                }
            }
            // PairSplit / PairJoin half bonus: matching the exact hi/lo register eliminates a mov!
            for &pidx in &pair_indices_by_root[r] {
                let (rp, rhi, rlo, w) = pair_rel[pidx];
                let bonus = (w.min(1000) as i64) * if bank_plan.is_some() { 60 } else { 5 };
                if r == rp
                    && let PhysLoc::Reg16(pr) = cand
                    && let Some((ph, pl)) = pr.halves()
                {
                    if root_color[rhi] == Some(PhysLoc::Reg8(ph)) {
                        score += bonus;
                    }
                    if root_color[rlo] == Some(PhysLoc::Reg8(pl)) {
                        score += bonus;
                    }
                } else if r == rhi
                    && let Some(PhysLoc::Reg16(pr)) = root_color[rp]
                    && let Some((ph, _)) = pr.halves()
                    && cand == PhysLoc::Reg8(ph)
                {
                    score += bonus;
                } else if r == rlo
                    && let Some(PhysLoc::Reg16(pr)) = root_color[rp]
                    && let Some((_, pl)) = pr.halves()
                    && cand == PhysLoc::Reg8(pl)
                {
                    score += bonus;
                }
            }
            // Bank-cohesive temporal & loop-partitioning scoring (active only when shadow regs
            // are enabled, keeping `--no-shadow-regs` / `using(shadow)` / SM83 bit-for-bit stable).
            if let Some(plan) = bank_plan.as_ref() {
                let cand_gpr_bank = cand.gpr_bank().filter(|&b| b != RegBank::Shared);
                let mut has_alt_nb = false;
                if let Some(cb) = cand_gpr_bank {
                    if let Some(taffs) = plan.temporal_gpr_aff.get(&r) {
                        for &(n, w) in taffs {
                            if let Some(nloc) = root_color[n]
                                && let Some(nb) = nloc.gpr_bank().filter(|&b| b != RegBank::Shared)
                            {
                                let wc = w.min(1000) as i64;
                                if nb == cb {
                                    score += wc * 40;
                                    if cb == RegBank::Alt {
                                        has_alt_nb = true;
                                    }
                                } else {
                                    score -= wc * 40;
                                }
                            }
                        }
                    }
                    for &(n, w) in &bank_aff[r] {
                        if let Some(nloc) = root_color[n]
                            && let Some(nb) = nloc.gpr_bank().filter(|&b| b != RegBank::Shared)
                        {
                            let wc = w.min(1000) as i64;
                            if nb == cb {
                                score += wc * if cb == RegBank::Alt { 40 } else { 20 };
                                if cb == RegBank::Alt {
                                    has_alt_nb = true;
                                }
                            } else {
                                score -= wc * 20;
                            }
                        }
                    }
                    if cb == RegBank::Alt
                        && let Some(&aw) = plan.main_anchor_w.get(&r)
                    {
                        score -= (aw.min(1000) as i64) * 40;
                    }
                }
                if cand.mask().intersects(RegMask::SHADOW_ALL) {
                    if is_outer_carried && cand_gpr_bank == Some(RegBank::Alt) {
                        // Park outer-loop state cleanly in Shadow GPRs so the deeper inner loop
                        // keeps 100% of Main GPRs free with zero inner-loop `exx`.
                        score += 800;
                    } else if b_remat[r] && b_weight[r] <= 2 && !has_alt_nb {
                        // Strongly discourage bouncing a single-use constant into Alt bank inside
                        // a Main-bank block (avoids 2-4 `exx` transitions around one instruction).
                        score -= 6_000;
                    } else {
                        score -= 600;
                    }
                }
            }
            if (cfg.save_ix_if_used && cand == PhysLoc::Reg16(PhysReg16::IX))
                || (cfg.save_iy_if_used && cand == PhysLoc::Reg16(PhysReg16::IY))
            {
                // Callee-saved `IX`/`IY` pay `push`/`pop` (4B/29T) plus DD/FD-prefix costs on
                // every access: use them freely for `Index16` (`disp != 0`), but prefer shadow
                // GPRs (`exx` + `(hl)` = 21T vs `(ix+0)` = 29T) before paying `push ix|iy` for
                // non-indexed values — while still preferring `IX`/`IY` over spilling to RAM.
                if b_class[r] == RegClass::Index16 {
                    score -= 40;
                } else {
                    score -= if bank_plan.is_some() { 1_200 } else { 3_000 };
                }
            }
            if bank_plan.is_some()
                && matches!(cand, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
                && b_class[r] != RegClass::Index16
            {
                // Every non-indexed `(ix+0)`/`(iy+0)` (+12T, +2B) and `inc/dec ix|iy` (+4T, +1B)
                // pays DD/FD prefix overhead relative to main/shadow GPR pairs (`(hl)/(de)/(bc)`).
                score -= (b_weight[r].min(1000) as i64) * 80;
            }
            // Prefer HL/DE/BC over IX/IY for low-weight non-indexed pointers so one-shot
            // `disp == 0` pointers do not pay `push hl; pop iy` + DD/FD prefix overhead.
            if matches!(cand, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
                && b_class[r] != RegClass::Index16
                && b_weight[r] <= 4
            {
                score -= 120;
            }
            if best.is_none_or(|(bs, _, _)| score > bs) {
                best = Some((score, idx, cand));
            }
        }

        if let Some((_, _, chosen)) = best {
            root_color[r] = Some(chosen);
        } else {
            spilled_roots.push(r);
        }
    }

    if !spilled_roots.is_empty() {
        // Choose spill victims: never spill an `unspillable` tiny spill-temp bundle; when an
        // unspillable or fixed/tight bundle fails to color, spill its cheapest spillable neighbor!
        let mut victims = Vec::new();
        for &sr in &spilled_roots {
            let adj_weight = |n: usize| -> u64 {
                let w = b_weight[n];
                if b_remat[n] { w / 4 } else { w }
            };
            let must_delegate = b_unspillable[sr]
                || matches!(
                    b_class[sr],
                    RegClass::Fixed8(_) | RegClass::Fixed16(_) | RegClass::Acc8 | RegClass::B8
                );
            let sr_cand_mask = candidates_for_class(b_class[sr], cfg, false)
                .iter()
                .fold(RegMask::NONE, |acc, &c| acc.union(c.mask()));
            let blocks_sr = |n: usize| -> bool {
                if let Some(nloc) = root_color[n]
                    && nloc.mask().intersects(sr_cand_mask)
                {
                    return true;
                }
                same_gpr_nbs[sr].binary_search(&n).is_ok()
                    || same_af_nbs[sr].binary_search(&n).is_ok()
                    || add16_rels_by_root[sr]
                        .iter()
                        .any(|&(a, b)| (a == sr && b == n) || (b == sr && a == n))
                    || pair_indices_by_root[sr].iter().any(|&pidx| {
                        let (p, hi, lo, _) = pair_rel[pidx];
                        (p == sr && (hi == n || lo == n))
                            || ((hi == sr || lo == sr) && (p == n || hi == n || lo == n))
                    })
            };
            let pick_from = |require_blocker: bool, skip_narrow: bool, skip_chosen: bool| {
                b_neighbors[sr]
                    .iter()
                    .copied()
                    .filter(|&n| {
                        !b_unspillable[n]
                            && (!skip_chosen || !victims.contains(&n))
                            && !matches!(b_class[n], RegClass::Fixed8(_) | RegClass::Fixed16(_))
                            && (!skip_narrow
                                || !matches!(
                                    b_class[n],
                                    RegClass::Acc8 | RegClass::B8 | RegClass::Hl16
                                ))
                            && (!require_blocker || blocks_sr(n))
                    })
                    .min_by_key(|&n| (adj_weight(n), n))
            };
            if must_delegate {
                if let Some(cheapest_nb) = pick_from(true, true, true)
                    .or_else(|| pick_from(true, false, true))
                    .or_else(|| pick_from(false, true, true))
                    .or_else(|| pick_from(false, false, true))
                    .or_else(|| pick_from(true, true, false))
                    .or_else(|| pick_from(true, false, false))
                    .or_else(|| pick_from(false, true, false))
                    .or_else(|| pick_from(false, false, false))
                {
                    victims.push(cheapest_nb);
                    continue;
                }
            } else if let Some(cheapest_nb) =
                pick_from(true, true, true).or_else(|| pick_from(true, true, false))
                && adj_weight(cheapest_nb) < adj_weight(sr)
            {
                // Chaitin-Briggs spill cost rule: when a hot lower-tier bundle (e.g. a loop
                // accumulator in `Any8`) is blocked by cooler neighbors, spill the strictly
                // cheaper blocking neighbor instead of spilling the hot accumulator.
                victims.push(cheapest_nb);
                continue;
            }
            if !b_unspillable[sr] {
                victims.push(sr);
            }
        }
        victims.sort_unstable();
        victims.dedup();
        let mut spill_vregs = Vec::new();
        for vr in victims {
            for &m in &members[vr] {
                spill_vregs.push(VReg(m as u32));
            }
        }
        spill_vregs.sort_unstable();
        spill_vregs.dedup();
        if spill_vregs.is_empty() {
            return Err(format!(
                "VMIR uncolorable unspillable conflict in `{}` (spilled_roots={spilled_roots:?})",
                func.name
            ));
        }
        return Ok((HashMap::new(), spill_vregs, coalesced));
    }

    let mut allocated = HashMap::with_capacity(nv);
    for &r in &roots {
        let loc = root_color[r].expect("every unspilled root has a color");
        for &m in &members[r] {
            allocated.insert(VReg(m as u32), loc);
        }
    }
    Ok((allocated, Vec::new(), coalesced))
}

fn pair_legality_ok(
    r: usize,
    cand: PhysLoc,
    pair_rel: &[(usize, usize, usize, u64)],
    pair_indices: &[usize],
    root_color: &[Option<PhysLoc>],
) -> bool {
    for &idx in pair_indices {
        let (rp, rhi, rlo, _) = pair_rel[idx];
        let p_loc = if r == rp { Some(cand) } else { root_color[rp] };
        let hi_loc = if r == rhi {
            Some(cand)
        } else {
            root_color[rhi]
        };
        let lo_loc = if r == rlo {
            Some(cand)
        } else {
            root_color[rlo]
        };
        if let (Some(PhysLoc::Reg16(pr)), Some(PhysLoc::Reg8(h)), Some(PhysLoc::Reg8(l))) =
            (p_loc, hi_loc, lo_loc)
            && let Some((ph, pl)) = pr.halves()
            && h.base_lir() == pl.base_lir()
            && l.base_lir() == ph.base_lir()
        {
            return false;
        }
    }
    true
}

fn same_af_bank_ok(cand: PhysLoc, same_af_nbs: &[usize], root_color: &[Option<PhysLoc>]) -> bool {
    let Some(cb) = cand.af_bank() else {
        return true;
    };
    for &other in same_af_nbs {
        if let Some(oloc) = root_color[other]
            && let Some(ob) = oloc.af_bank()
            && ob != cb
        {
            return false;
        }
    }
    true
}

fn same_gpr_bank_ok(cand: PhysLoc, same_gpr_nbs: &[usize], root_color: &[Option<PhysLoc>]) -> bool {
    let Some(cb) = cand.gpr_bank() else {
        return true;
    };
    if cb == RegBank::Shared {
        return true;
    }
    for &other in same_gpr_nbs {
        if let Some(oloc) = root_color[other]
            && let Some(ob) = oloc.gpr_bank()
            && ob != RegBank::Shared
            && ob != cb
        {
            return false;
        }
    }
    true
}

fn add16_legality_ok(
    r: usize,
    cand: PhysLoc,
    add16_rels: &[(usize, usize)],
    root_color: &[Option<PhysLoc>],
) -> bool {
    for &(rd, rr) in add16_rels {
        let d_loc = if r == rd { Some(cand) } else { root_color[rd] };
        let r_loc = if r == rr { Some(cand) } else { root_color[rr] };
        if let (Some(PhysLoc::Reg16(d)), Some(PhysLoc::Reg16(rhs))) = (d_loc, r_loc) {
            let ok = match d {
                PhysReg16::HL => matches!(rhs, PhysReg16::BC | PhysReg16::DE | PhysReg16::HL),
                PhysReg16::HLAlt => {
                    matches!(rhs, PhysReg16::BCAlt | PhysReg16::DEAlt | PhysReg16::HLAlt)
                }
                PhysReg16::IX => matches!(
                    rhs,
                    PhysReg16::BC
                        | PhysReg16::DE
                        | PhysReg16::BCAlt
                        | PhysReg16::DEAlt
                        | PhysReg16::IX
                ),
                PhysReg16::IY => matches!(
                    rhs,
                    PhysReg16::BC
                        | PhysReg16::DE
                        | PhysReg16::BCAlt
                        | PhysReg16::DEAlt
                        | PhysReg16::IY
                ),
                _ => false,
            };
            if !ok {
                return false;
            }
        }
    }
    true
}
