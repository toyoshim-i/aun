//! Priority graph-coloring, conservative coalescing, and Z80 bank/pair legality checks.

use super::super::liveness::{InterferenceGraph, SparseAdj, VmirCfg, VmirLiveness};
use super::super::*;
use super::bank_plan::{BankPlan, ShadowBundleProfile};
use super::{PhysLocCandidates, RegAllocConfig, ShadowScope, candidates_for_class};
use std::cmp::{Ordering, Reverse};
use std::collections::{HashMap, VecDeque};

/// T-states of `push ix`/`pop ix`, and of a pair copied with `push`/`pop`.
const SAVE_IX_T: u64 = 29;
const COPY_IX_T: u64 = 25;

/// The copies without those between `IX`, as an argument, and a pointer that is stepped so often
/// that the prefix of each access and step costs more than the copy.
fn copies_outside_ix(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    copies: &[(VReg, VReg, u64)],
    save_ix: bool,
) -> Vec<(VReg, VReg, u64)> {
    let nv = func.vregs.len();
    let mut stepped = vec![false; nv];
    let mut source: Vec<Option<VReg>> = vec![None; nv];
    let mut prefixes = vec![0u64; nv];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let w = vcfg.block_weight(bi);
        for inst in &bb.insts {
            match *inst {
                VmirInst::Mov16 { dst, src } if source[dst.0 as usize].is_none() => {
                    source[dst.0 as usize] = Some(src);
                    continue;
                }
                VmirInst::Add16 { dst, .. }
                | VmirInst::Inc16 { dst, .. }
                | VmirInst::Dec16 { dst, .. } => prefixes[dst.0 as usize] += 4 * w,
                _ => {
                    if let Some((base, _)) = super::super::opt::pointer::mem_base(inst) {
                        prefixes[base.0 as usize] += 12 * w;
                    }
                }
            }
            inst.for_each_def(|v| stepped[v.0 as usize] = true);
        }
    }
    let ix = PhysLoc::Reg16(PhysReg16::IX);
    let arrives = |v: VReg| {
        let origin = source[v.0 as usize].unwrap_or(v);
        !stepped[v.0 as usize]
            && !stepped[origin.0 as usize]
            && func.entry_params.contains(&(origin, ix))
    };
    let leaves = |v: VReg| func.vregs[v.0 as usize].class == RegClass::Fixed16(PhysReg16::IX);
    let apart = |fixed: VReg, v: VReg, w: u64| {
        let saving = if arrives(fixed) {
            if save_ix { SAVE_IX_T } else { 0 }
        } else if leaves(fixed) {
            0
        } else {
            return false;
        };
        stepped[v.0 as usize]
            && func.vregs[v.0 as usize].class == RegClass::Ptr16
            && prefixes[v.0 as usize] + saving > COPY_IX_T * w
    };
    copies
        .iter()
        .copied()
        .filter(|&(a, b, w)| !(apart(a, b, w) || apart(b, a, w)))
        .collect()
}

#[inline]
fn pair_half_role_and_partner(r: PhysReg8) -> Option<(bool, PhysReg8)> {
    match r {
        PhysReg8::B => Some((true, PhysReg8::C)),
        PhysReg8::C => Some((false, PhysReg8::B)),
        PhysReg8::D => Some((true, PhysReg8::E)),
        PhysReg8::E => Some((false, PhysReg8::D)),
        PhysReg8::H => Some((true, PhysReg8::L)),
        PhysReg8::L => Some((false, PhysReg8::H)),
        PhysReg8::BAlt => Some((true, PhysReg8::CAlt)),
        PhysReg8::CAlt => Some((false, PhysReg8::BAlt)),
        PhysReg8::DAlt => Some((true, PhysReg8::EAlt)),
        PhysReg8::EAlt => Some((false, PhysReg8::DAlt)),
        PhysReg8::HAlt => Some((true, PhysReg8::LAlt)),
        PhysReg8::LAlt => Some((false, PhysReg8::HAlt)),
        _ => None,
    }
}

/// Values that learn from one colored value which register would save them a copy.
const MAX_WISH_REACH: usize = 8;

/// The pair that fits a register held as a whole pair, as its high half or as its low half.
fn pair_of_member(loc: PhysLoc, whole: bool, hi: bool, lo: bool) -> Option<PhysReg16> {
    [PhysReg16::HL, PhysReg16::DE, PhysReg16::BC]
        .into_iter()
        .find(|p| {
            let (h, l) = p.halves().unwrap();
            whole && loc == PhysLoc::Reg16(*p)
                || hi && loc == PhysLoc::Reg8(h)
                || lo && loc == PhysLoc::Reg8(l)
        })
}

#[inline]
fn is_gpr16_only_class(c: RegClass) -> bool {
    matches!(
        c,
        RegClass::Hl16
            | RegClass::BcDe16
            | RegClass::Gpr16
            | RegClass::Fixed16(
                PhysReg16::BC
                    | PhysReg16::DE
                    | PhysReg16::HL
                    | PhysReg16::BCAlt
                    | PhysReg16::DEAlt
                    | PhysReg16::HLAlt
            )
    )
}

#[inline]
fn is_idx_loc(loc: PhysLoc) -> bool {
    matches!(loc, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
}

#[inline]
fn expand_to_pair_mask(m: RegMask) -> RegMask {
    let mut out = m;
    for pair in [
        RegMask::BC,
        RegMask::DE,
        RegMask::HL,
        RegMask::BC_ALT,
        RegMask::DE_ALT,
        RegMask::HL_ALT,
    ] {
        if m.intersects(pair) {
            out = out.union(pair);
        }
    }
    out
}

/// Computes per-block weights discounting conditional arms inside loops that do not execute on
/// every iteration (i.e. blocks in natural loop `L(h)` that fail to dominate all latches of `h`,
/// which is equivalent to not post-dominating `h` along paths to loop back-edges).
fn compute_eff_block_weights(vcfg: &VmirCfg) -> Vec<u64> {
    let nb = vcfg.loop_depth.len();
    let mut eff_w: Vec<u64> = (0..nb).map(|bi| vcfg.block_weight(bi)).collect();
    if nb == 0 || !vcfg.loop_depth.iter().any(|&d| d > 0) {
        return eff_w;
    }

    let dominates = |h: usize, mut u: usize| -> bool {
        if vcfg.idom[u].is_none() || vcfg.idom[h].is_none() {
            return false;
        }
        loop {
            if u == h {
                return true;
            }
            let p = vcfg.idom[u].unwrap();
            if p == u {
                return false;
            }
            u = p;
        }
    };

    let mut latches_by_hdr: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for &u in &vcfg.rpo {
        for &h in &vcfg.succs[u] {
            if dominates(h, u) {
                latches_by_hdr[h].push(u);
            }
        }
    }

    let mut in_loop = vec![false; nb];
    let mut members: Vec<usize> = Vec::new();
    let mut wl: VecDeque<usize> = VecDeque::new();
    for (h, latches) in latches_by_hdr.iter().enumerate() {
        if latches.is_empty() {
            continue;
        }
        members.clear();
        in_loop[h] = true;
        members.push(h);
        for &latch in latches {
            if !in_loop[latch] {
                in_loop[latch] = true;
                members.push(latch);
                wl.push_back(latch);
            }
        }
        while let Some(curr) = wl.pop_front() {
            for &p in &vcfg.preds[curr] {
                if vcfg.idom[p].is_some() && !in_loop[p] {
                    in_loop[p] = true;
                    members.push(p);
                    wl.push_back(p);
                }
            }
        }
        for &bi in &members {
            if !latches.iter().all(|&l| dominates(bi, l)) {
                eff_w[bi] = (eff_w[bi] / 2).max(1);
            }
            in_loop[bi] = false;
        }
    }
    eff_w
}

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

/// Summary of shadow-register activity observed during [`color_graph`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ShadowColorInfo {
    pub influenced: bool,
    pub has_outer_carried: bool,
    pub has_depth0_shadow: bool,
    pub has_loop_shadow: bool,
    pub has_call_shadow: bool,
}

type ColorOutcome = (HashMap<VReg, PhysLoc>, Vec<VReg>, u32, ShadowColorInfo);

pub(super) fn color_graph(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    graph: &InterferenceGraph,
    cfg: &RegAllocConfig,
) -> Result<ColorOutcome, String> {
    let nv = func.vregs.len();
    let eff_block_w = compute_eff_block_weights(vcfg);
    let mut uf = UnionFind::new(nv);
    let mut b_class: Vec<RegClass> = func.vregs.iter().map(|v| v.class).collect();
    let mut b_clob: Vec<RegMask> = graph.clobber_mask.clone();
    let mut b_raw_clob: Vec<RegMask> = graph.raw_clobber_mask.clone();
    let mut b_adj: SparseAdj = graph.adj.clone();
    let mut b_has_unsp: Vec<bool> = func.vregs.iter().map(|v| v.unspillable).collect();
    let mut b_all_unsp: Vec<bool> = b_has_unsp.clone();
    let mut b_ind_base: Vec<bool> = vec![false; nv];
    let mut b_static_gpr_use: Vec<bool> = vec![false; nv];
    let mut b_vreg_max_depth: Vec<u32> = vec![0; nv];

    // Precompute per-vreg indirect-base and GPR16-use flags before coalescing so heterogeneous
    // Briggs knows that non-pointer `Any16` scalars cannot compete for `IX`/`IY`.
    for &(v, loc) in &func.entry_params {
        if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
            b_static_gpr_use[v.0 as usize] = true;
        }
    }
    for (bi, bb) in func.blocks.iter().enumerate() {
        let d = vcfg.loop_depth[bi];
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                let vi = v.0 as usize;
                b_vreg_max_depth[vi] = b_vreg_max_depth[vi].max(d);
            });
            inst.for_each_def(|v| {
                let vi = v.0 as usize;
                b_vreg_max_depth[vi] = b_vreg_max_depth[vi].max(d);
            });
            match inst {
                VmirInst::LoadInd8 { base, .. }
                | VmirInst::LoadInd16 { base, .. }
                | VmirInst::StoreInd16 { base, .. } => {
                    b_ind_base[base.0 as usize] = true;
                }
                VmirInst::StoreInd8 { base, src, .. } => {
                    b_ind_base[base.0 as usize] = true;
                    if let VOp8::Ind { base: ib, .. } = *src {
                        b_ind_base[ib.0 as usize] = true;
                    }
                }
                VmirInst::Alu8 {
                    rhs: VOp8::Ind { base, .. },
                    ..
                }
                | VmirInst::Bit {
                    target: VOp8::Ind { base, .. },
                    ..
                }
                | VmirInst::RmwInd { base, .. } => {
                    b_ind_base[base.0 as usize] = true;
                }
                VmirInst::Mov16 { dst, src } => {
                    let di = dst.0 as usize;
                    let si = src.0 as usize;
                    if is_gpr16_only_class(func.vregs[si].class) {
                        b_static_gpr_use[di] = true;
                    }
                    if is_gpr16_only_class(func.vregs[di].class) {
                        b_static_gpr_use[si] = true;
                    }
                }
                VmirInst::PairSplit { src, .. } => b_static_gpr_use[src.0 as usize] = true,
                VmirInst::PairJoin { dst, .. } => b_static_gpr_use[dst.0 as usize] = true,
                VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
                    b_static_gpr_use[dst.0 as usize] = true;
                    b_static_gpr_use[lhs.0 as usize] = true;
                    b_static_gpr_use[rhs.0 as usize] = true;
                }
                VmirInst::Add16 { lhs, rhs, .. } if rhs != lhs => {
                    b_static_gpr_use[rhs.0 as usize] = true;
                }
                VmirInst::Call { args, rets, .. }
                | VmirInst::InlineAsm {
                    uses: args,
                    defs: rets,
                    ..
                } => {
                    for &(v, loc) in args.iter().chain(rets.iter()) {
                        if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
                            b_static_gpr_use[v.0 as usize] = true;
                        }
                    }
                }
                VmirInst::CallInd {
                    target,
                    helper,
                    args,
                    rets,
                    ..
                } => {
                    if helper.starts_with("__aun_jp_iy") {
                        b_ind_base[target.0 as usize] = true;
                    } else {
                        b_static_gpr_use[target.0 as usize] = true;
                    }
                    for &(v, loc) in args.iter().chain(rets.iter()) {
                        if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
                            b_static_gpr_use[v.0 as usize] = true;
                        }
                    }
                }
                _ => {}
            }
        }
        bb.term.for_each_use(|v| {
            let vi = v.0 as usize;
            b_vreg_max_depth[vi] = b_vreg_max_depth[vi].max(d);
        });
        bb.term.for_each_def(|v| {
            let vi = v.0 as usize;
            b_vreg_max_depth[vi] = b_vreg_max_depth[vi].max(d);
        });
        match &bb.term {
            VmirTerm::JpInd(v) => b_ind_base[v.0 as usize] = true,
            VmirTerm::Ret { vals, .. } => {
                for &(v, loc) in vals {
                    if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
                        b_static_gpr_use[v.0 as usize] = true;
                    }
                }
            }
            _ => {}
        }
    }

    let mut merge_buf: Vec<u32> = Vec::new();
    let mut coalesced = 0u32;
    let shadow_enabled = cfg.allowed_shadow_mask != RegMask::NONE;
    let mut shadow_influenced = false;
    let main_cfg = RegAllocConfig {
        allowed_shadow_mask: RegMask::NONE,
        ..*cfg
    };

    let mut try_merge = |u: usize,
                         v: usize,
                         mandatory: bool,
                         uf: &mut UnionFind,
                         b_class: &mut [RegClass],
                         b_clob: &mut [RegMask],
                         b_raw_clob: &mut [RegMask],
                         b_adj: &mut SparseAdj,
                         b_has_unsp: &mut [bool],
                         b_all_unsp: &mut [bool],
                         b_ind_base: &mut [bool],
                         b_static_gpr_use: &mut [bool],
                         b_vreg_max_depth: &mut [u32],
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
        if !mandatory && (b_has_unsp[ru] || b_has_unsp[rv]) && !(b_all_unsp[ru] && b_all_unsp[rv]) {
            return false;
        }
        let Some(new_cls) = b_class[ru].intersect(b_class[rv]) else {
            return false;
        };
        let new_clob = b_clob[ru].union(b_clob[rv]);
        let new_raw_clob = b_raw_clob[ru].union(b_raw_clob[rv]);
        if !mandatory {
            // Generalized heterogeneous Briggs/George coalescing for Z80's irregular register
            // classes: count interfering neighbors ONLY when their legal candidate mask intersects
            // `avail_mask`, never starving tight neighbors (`Fixed`/`Acc8`/`B8`/`Hl16`).
            // Restrict coalescing's candidate count to Main when the active shadow strategy already
            // forbids shadow admission for this merged bundle.
            let merged_max_depth = b_vreg_max_depth[ru].max(b_vreg_max_depth[rv]);
            let coal_shadow_forbid = shadow_enabled
                && !matches!(new_cls, RegClass::Fixed8(_) | RegClass::Fixed16(_))
                && (!cfg.strategy.shadow_coalesce
                    || cfg.strategy.shadow_scope == ShadowScope::OuterOnly
                    || (cfg.strategy.shadow_scope == ShadowScope::LoopsOnly
                        && merged_max_depth == 0)
                    || (!cfg.strategy.shadow_over_calls
                        && candidates_for_class(new_cls, &main_cfg, false)
                            .iter()
                            .all(|&c| is_idx_loc(c) || c.mask().intersects(new_raw_clob))));
            let coal_cfg = if coal_shadow_forbid { &main_cfg } else { cfg };
            let cands = candidates_for_class(new_cls, coal_cfg, false);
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
            let mut ru_only = 0usize;
            let mut rv_only = 0usize;
            let mut tight_overlap_nbs = 0usize;
            let mut has_16bit_pair_conflict = false;
            let mut blocks_deeper_loop_nb = false;
            let fixed8_gpr_mask = match new_cls {
                RegClass::Fixed8(r @ (PhysReg8::B | PhysReg8::C | PhysReg8::D | PhysReg8::E))
                    if b_vreg_max_depth[ru] == 0 && b_vreg_max_depth[rv] == 0 =>
                {
                    let non_fixed_side = if matches!(b_class[ru], RegClass::Fixed8(_)) {
                        2u8
                    } else if matches!(b_class[rv], RegClass::Fixed8(_)) {
                        1u8
                    } else {
                        0u8
                    };
                    (non_fixed_side != 0).then_some((non_fixed_side, r.mask()))
                }
                _ => None,
            };
            let mut check_nb = |rn: usize, side: u8| -> bool {
                if let Some((nf_side, rmask)) = fixed8_gpr_mask
                    && (side == nf_side || side == 0)
                    && b_vreg_max_depth[rn] > 0
                    && b_class[rn].width() == VRegWidth::W8
                    && !b_clob[rn].intersects(rmask)
                {
                    blocks_deeper_loop_nb = true;
                }
                let nb_cands = candidates_for_class(b_class[rn], cfg, false);
                let rn_vetoes_idx = b_class[rn] == RegClass::Any16
                    && !b_ind_base[rn]
                    && b_static_gpr_use[rn]
                    && !b_all_unsp[rn]
                    && (b_vreg_max_depth[rn] > 0
                        || cfg.save_ix_if_used
                        || cfg.save_iy_if_used
                        || nb_cands.iter().any(|c| {
                            matches!(c, PhysLoc::Reg16(rr) if rr.is_gpr_bank())
                                && !c.mask().intersects(b_clob[rn])
                        }));
                let rn_cand_ok = |c: PhysLoc| -> bool {
                    if c.mask().intersects(b_clob[rn]) {
                        return false;
                    }
                    !(rn_vetoes_idx && is_idx_loc(c))
                };
                let mut nb_avail_mask = RegMask::NONE;
                for &c in nb_cands.iter() {
                    if rn_cand_ok(c) {
                        nb_avail_mask = nb_avail_mask.union(c.mask());
                    }
                }
                if nb_avail_mask.intersects(avail_mask) {
                    let weight = if new_cls.width() == VRegWidth::W8
                        && b_class[rn].width() == VRegWidth::W16
                    {
                        let mut max_hit = 0usize;
                        for &nc in nb_cands.iter() {
                            if rn_cand_ok(nc) {
                                let hit = (nc.mask().0 & avail_mask.0).count_ones() as usize;
                                if hit > max_hit {
                                    max_hit = hit;
                                }
                            }
                        }
                        max_hit.max(1)
                    } else {
                        1
                    };
                    // A neighbor with few neighbors of its own finds a register anyway.
                    if !cfg.strategy.eager_copies || b_adj.slice(rn).len() >= avail {
                        merged_deg += weight;
                    }
                    if side == 1 {
                        ru_only += 1;
                    } else if side == 2 {
                        rv_only += 1;
                    }
                }
                if is_fixed_like {
                    if fixed_pair_mask != RegMask::NONE
                        && b_class[rn].width() == VRegWidth::W16
                        && nb_avail_mask.intersects(fixed_pair_mask)
                    {
                        has_16bit_pair_conflict = true;
                    }
                    if avail == 1 {
                        let nb_left = nb_cands
                            .iter()
                            .filter(|&&c| rn_cand_ok(c) && !c.mask().intersects(primary_mask))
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
                    ) && nb_avail_mask.intersects(avail_mask)
                    {
                        tight_overlap_nbs += 1;
                        if avail == 1 || class_tightened || tight_overlap_nbs >= avail {
                            return false;
                        }
                    }
                }
                true
            };
            let u_adj = b_adj.slice(ru);
            let v_adj = b_adj.slice(rv);
            let (mut i, mut j) = (0usize, 0usize);
            while i < u_adj.len() && j < v_adj.len() {
                let a = u_adj[i];
                let b = v_adj[j];
                let (rn, side) = match a.cmp(&b) {
                    Ordering::Less => {
                        i += 1;
                        (a as usize, 1u8)
                    }
                    Ordering::Greater => {
                        j += 1;
                        (b as usize, 2u8)
                    }
                    Ordering::Equal => {
                        i += 1;
                        j += 1;
                        (a as usize, 0u8)
                    }
                };
                if !check_nb(rn, side) {
                    return false;
                }
            }
            for &n_u32 in &u_adj[i..] {
                if !check_nb(n_u32 as usize, 1) {
                    return false;
                }
            }
            for &n_u32 in &v_adj[j..] {
                if !check_nb(n_u32 as usize, 2) {
                    return false;
                }
            }
            // Subset-coalescing (exact George specialization): if merging `rv` into `ru` adds
            // zero new color-conflicting edges and zero tighter class/clobber constraints to `ru`
            // (or vice versa), it strictly reduces move count without ever hurting colorability.
            // Coalescing into `Fixed8`/`Fixed16` is also safe whenever no interfering 16-bit pair
            // overlaps the pinned register's pair.
            let subset_safe = (rv_only == 0 && new_cls == b_class[ru] && new_clob == b_clob[ru])
                || (ru_only == 0 && new_cls == b_class[rv] && new_clob == b_clob[rv]);
            let fixed_pair_safe = matches!(new_cls, RegClass::Fixed8(_) | RegClass::Fixed16(_))
                && !has_16bit_pair_conflict
                && !blocks_deeper_loop_nb;
            if !subset_safe && !fixed_pair_safe && (blocks_deeper_loop_nb || merged_deg >= avail) {
                return false;
            }
            if shadow_enabled {
                let main_avail = avail_cands
                    .iter()
                    .filter(|c| !c.mask().intersects(RegMask::SHADOW_ALL))
                    .count();
                if main_avail < avail
                    && (!subset_safe && merged_deg >= main_avail
                        || main_avail == 0
                        || (is_fixed_like && main_avail == 1))
                {
                    shadow_influenced = true;
                }
            }
        }

        let keep = uf.union(ru, rv);
        let drop = if keep == ru { rv } else { ru };
        b_class[keep] = new_cls;
        b_clob[keep] = new_clob;
        b_raw_clob[keep] = new_raw_clob;
        b_has_unsp[keep] |= b_has_unsp[drop];
        b_all_unsp[keep] &= b_all_unsp[drop];
        b_ind_base[keep] |= b_ind_base[drop];
        b_static_gpr_use[keep] |= b_static_gpr_use[drop];
        b_vreg_max_depth[keep] = b_vreg_max_depth[keep].max(b_vreg_max_depth[drop]);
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
            &mut b_raw_clob,
            &mut b_adj,
            &mut b_has_unsp,
            &mut b_all_unsp,
            &mut b_ind_base,
            &mut b_static_gpr_use,
            &mut b_vreg_max_depth,
            &mut merge_buf,
        ) {
            coalesced += 1;
        }
    }

    // 2. Soft-merge weighted copy edges (heaviest loops first).
    let copies = copies_outside_ix(func, vcfg, &graph.copy_edges, cfg.save_ix_if_used);
    let mut edges = copies.clone();
    edges.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    if !cfg.strategy.coalesce {
        edges.clear();
    }
    for (u, v, _) in edges {
        if try_merge(
            u.0 as usize,
            v.0 as usize,
            false,
            &mut uf,
            &mut b_class,
            &mut b_clob,
            &mut b_raw_clob,
            &mut b_adj,
            &mut b_has_unsp,
            &mut b_all_unsp,
            &mut b_ind_base,
            &mut b_static_gpr_use,
            &mut b_vreg_max_depth,
            &mut merge_buf,
        ) {
            coalesced += 1;
        }
    }

    // Group active vregs into bundles keyed by dense root index and compute conditional-arm
    // discounted weights + per-vreg spill-member stats in a single O(I) pass.
    let mut used_vreg = vec![false; nv];
    let mut vreg_eff_weight = vec![0u64; nv];
    let mut orig_use_count = vec![0u32; nv];
    let mut orig_def_count = vec![0u32; nv];
    let mut is_chain_def = vec![false; nv];
    let mut is_load_mem16_def = vec![false; nv];
    let mut is_multi_block = vec![false; nv];
    for bi in 0..func.blocks.len() {
        for vi in liveness.live_in[bi].iter() {
            is_multi_block[vi] = true;
        }
        for vi in liveness.live_out[bi].iter() {
            is_multi_block[vi] = true;
        }
    }
    let entry_w = eff_block_w.first().copied().unwrap_or(1);
    for &(v, _) in &func.entry_params {
        let vi = v.0 as usize;
        used_vreg[vi] = true;
        orig_def_count[vi] = orig_def_count[vi].saturating_add(1);
        vreg_eff_weight[vi] = vreg_eff_weight[vi].saturating_add(entry_w);
    }
    for (bi, bb) in func.blocks.iter().enumerate() {
        let w = eff_block_w[bi];
        for inst in &bb.insts {
            let chain_inst = matches!(
                inst,
                VmirInst::Mov8 { .. }
                    | VmirInst::Mov16 { .. }
                    | VmirInst::Inc8 { .. }
                    | VmirInst::Dec8 { .. }
                    | VmirInst::Inc16 { .. }
                    | VmirInst::Dec16 { .. }
                    | VmirInst::Add16 { .. }
                    | VmirInst::Alu8 { dst: Some(_), .. }
                    | VmirInst::Shift8 { .. }
                    | VmirInst::Set { .. }
                    | VmirInst::Res { .. }
                    | VmirInst::Neg { .. }
                    | VmirInst::Cpl { .. }
                    | VmirInst::Rlca { .. }
                    | VmirInst::Rrca { .. }
                    | VmirInst::Rla { .. }
                    | VmirInst::Rra { .. }
            );
            inst.for_each_def(|v| {
                let vi = v.0 as usize;
                used_vreg[vi] = true;
                orig_def_count[vi] = orig_def_count[vi].saturating_add(1);
                vreg_eff_weight[vi] = vreg_eff_weight[vi].saturating_add(w);
                if orig_def_count[vi] == 1 {
                    is_chain_def[vi] = chain_inst;
                    is_load_mem16_def[vi] = matches!(inst, VmirInst::LoadMem16 { .. });
                } else {
                    is_chain_def[vi] = false;
                    is_load_mem16_def[vi] = false;
                }
            });
            inst.for_each_use(|v| {
                let vi = v.0 as usize;
                used_vreg[vi] = true;
                orig_use_count[vi] = orig_use_count[vi].saturating_add(1);
                vreg_eff_weight[vi] = vreg_eff_weight[vi].saturating_add(w);
            });
        }
        bb.term.for_each_def(|v| {
            let vi = v.0 as usize;
            used_vreg[vi] = true;
            orig_def_count[vi] = orig_def_count[vi].saturating_add(1);
            vreg_eff_weight[vi] = vreg_eff_weight[vi].saturating_add(w);
            is_chain_def[vi] = false;
            is_load_mem16_def[vi] = false;
        });
        bb.term.for_each_use(|v| {
            let vi = v.0 as usize;
            used_vreg[vi] = true;
            orig_use_count[vi] = orig_use_count[vi].saturating_add(1);
            vreg_eff_weight[vi] = vreg_eff_weight[vi].saturating_add(w);
        });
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
    let mut b_access_cnt: Vec<u32> = vec![0; nv];
    let mut b_max_depth: Vec<u32> = vec![0; nv];
    let mut b_is_multi_block: Vec<bool> = vec![false; nv];
    let mut b_hint: Vec<Option<PhysLoc>> = vec![None; nv];
    let mut b_remat: Vec<bool> = vec![false; nv];
    let mut b_remat_load_mem16: Vec<bool> = vec![false; nv];
    let mut b_unspillable: Vec<bool> = vec![false; nv];
    let mut b_single_use_load_mem16: Vec<bool> = vec![false; nv];
    let mut b_deg: Vec<usize> = vec![0; nv];
    let mut b_neighbors: Vec<Vec<usize>> = vec![Vec::new(); nv];

    for &r in &roots {
        let mut w = 0u64;
        let mut access_cnt = 0u32;
        let mut max_d = 0u32;
        let mut any_multi_block = false;
        let mut hint = None;
        let mut all_remat = true;
        let mut all_remat_load_mem16 = true;
        let mut any_unspillable = false;
        let mut all_unspillable = true;
        for &m in &members[r] {
            w = w.saturating_add(vreg_eff_weight[m]);
            access_cnt = access_cnt
                .saturating_add(orig_def_count[m])
                .saturating_add(orig_use_count[m]);
            max_d = max_d.max(b_vreg_max_depth[m]);
            any_multi_block |= is_multi_block[m];
            if hint.is_none() {
                hint = func.vregs[m].hint;
            }
            // Only discount cheap non-memory remats (`Const8`/`Const16`/`FrameAddr`) in coloring
            // priority and spill cost: `LoadMem8`/`LoadMem16` remat costs 13-20T/3-4B per reload
            // (identical to a RAM spill) and must compete at full loop weight (`spill.rs` still
            // rematerializes them without allocating a duplicate RAM slot if they do spill).
            if !matches!(
                liveness.is_rematerializable(VReg(m as u32)),
                Some(
                    super::super::liveness::RematOp::Const8(_)
                        | super::super::liveness::RematOp::ConstHi8(_)
                        | super::super::liveness::RematOp::Const16(_)
                        | super::super::liveness::RematOp::FrameAddr(_, _)
                )
            ) {
                all_remat = false;
            }
            if !matches!(
                liveness.is_rematerializable(VReg(m as u32)),
                Some(super::super::liveness::RematOp::LoadMem16(_))
            ) {
                all_remat_load_mem16 = false;
            }
            if func.vregs[m].unspillable {
                any_unspillable = true;
            } else {
                all_unspillable = false;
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
        b_access_cnt[r] = access_cnt;
        b_max_depth[r] = max_d;
        b_is_multi_block[r] = any_multi_block;
        b_remat[r] = all_remat && !any_unspillable;
        b_remat_load_mem16[r] = all_remat_load_mem16 && !any_unspillable;
        b_unspillable[r] = all_unspillable;
        b_single_use_load_mem16[r] = members[r].len() == 1
            && is_load_mem16_def[members[r][0]]
            && orig_def_count[members[r][0]] == 1
            && orig_use_count[members[r][0]] == 1
            && !b_remat[r];
        b_hint[r] = hint;
    }

    // Build root-level copy, pair, and same-bank affinity lookup tables.
    let mut copy_aff: Vec<Vec<(usize, u64)>> = vec![Vec::new(); nv];
    for &(u, v, w) in &copies {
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

    let mut parked_with: Vec<Vec<(usize, u64)>> = vec![Vec::new(); nv];
    for &(u, v, w) in &graph.parked_together {
        let (ru, rv) = (uf.find(u.0 as usize), uf.find(v.0 as usize));
        if ru != rv {
            parked_with[ru].push((rv, w));
            parked_with[rv].push((ru, w));
        }
    }

    // Also detect `Add16` rhs compatibility constraints (`add ix, hl` is illegal on Z80!),
    // same-GPR-bank operand pairs for multi-GPR non-copy instructions (`LoadInd*`/`StoreInd*`,
    // `PairSplit`/`PairJoin`), same-AF-bank operand pairs (`Alu8` lhs/rhs, `PairSplit`/`PairJoin`),
    // direct 16-bit memory ops (`HL` 16T/3B vs `ED`-prefixed `DE`/`BC` 20T/4B), and per-bundle
    // index-base / GPR16-copy profiles for the non-pointer `IX`/`IY` veto.
    let mut add16_rels_by_root: Vec<Vec<(usize, usize)>> = vec![Vec::new(); nv];
    let mut same_gpr_nbs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut same_af_nbs: Vec<Vec<usize>> = vec![Vec::new(); nv];
    let mut hl_mem16_w: Vec<u64> = vec![0; nv];
    let mut shift_a_w: Vec<u64> = vec![0; nv];
    let mut b_is_ind_base: Vec<bool> = vec![false; nv];
    let mut b_has_direct_gpr_op: Vec<bool> = vec![false; nv];
    let mut b_has_inplace_idx_arith: Vec<bool> = vec![false; nv];
    let mut mov16_edges: Vec<Vec<(usize, u64, u32, bool)>> = vec![Vec::new(); nv];
    let push_sym = |adj: &mut [Vec<usize>], a: usize, b: usize| {
        if a != b {
            adj[a].push(b);
            adj[b].push(a);
        }
    };
    for &(v, loc) in &func.entry_params {
        if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
            b_has_direct_gpr_op[uf.find(v.0 as usize)] = true;
        }
    }
    for (bi, bb) in func.blocks.iter().enumerate() {
        let w = eff_block_w[bi];
        let depth = vcfg.loop_depth[bi];
        for inst in &bb.insts {
            match *inst {
                VmirInst::Mov16 { dst, src } => {
                    let rd = uf.find(dst.0 as usize);
                    let rs = uf.find(src.0 as usize);
                    if rd != rs {
                        mov16_edges[rd].push((rs, w, depth, true));
                        mov16_edges[rs].push((rd, w, depth, false));
                    }
                }
                VmirInst::LoadFrame16 { dst, .. } | VmirInst::LoadMem16 { dst, .. } => {
                    let rd = uf.find(dst.0 as usize);
                    hl_mem16_w[rd] = hl_mem16_w[rd].saturating_add(w);
                }
                VmirInst::StoreFrame16 { src, .. } | VmirInst::StoreMem16 { src, .. } => {
                    let rs = uf.find(src.0 as usize);
                    hl_mem16_w[rs] = hl_mem16_w[rs].saturating_add(w);
                }
                VmirInst::Add16 { dst, lhs, rhs } => {
                    let rd = uf.find(dst.0 as usize);
                    let rl = uf.find(lhs.0 as usize);
                    let rr = uf.find(rhs.0 as usize);
                    add16_rels_by_root[rd].push((rd, rr));
                    if rr != rd {
                        add16_rels_by_root[rr].push((rd, rr));
                    }
                    push_sym(&mut same_gpr_nbs, rd, rr);
                    if rd == rl {
                        b_has_inplace_idx_arith[rd] = true;
                    }
                    if rr != rl {
                        b_has_direct_gpr_op[rr] = true;
                    }
                }
                VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
                    let rd = uf.find(dst.0 as usize);
                    let rl = uf.find(lhs.0 as usize);
                    let rr = uf.find(rhs.0 as usize);
                    add16_rels_by_root[rd].push((rd, rr));
                    if rr != rd {
                        add16_rels_by_root[rr].push((rd, rr));
                    }
                    push_sym(&mut same_gpr_nbs, rd, rr);
                    b_has_direct_gpr_op[rd] = true;
                    b_has_direct_gpr_op[rl] = true;
                    b_has_direct_gpr_op[rr] = true;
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
                    if let VmirInst::Shift8 {
                        op: ShiftOp::Sla | ShiftOp::Rlc | ShiftOp::Rrc,
                        ..
                    } = inst
                    {
                        shift_a_w[rd] = shift_a_w[rd].saturating_add(w);
                    }
                }
                VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src } => {
                    let rd = uf.find(dst.0 as usize);
                    let rs = uf.find(src.0 as usize);
                    push_sym(&mut same_gpr_nbs, rd, rs);
                    if rd == rs {
                        b_has_inplace_idx_arith[rd] = true;
                    }
                }
                VmirInst::Alu8 { lhs, rhs, .. } => match rhs {
                    VOp8::VReg(r) => {
                        let rl = uf.find(lhs.0 as usize);
                        let rr = uf.find(r.0 as usize);
                        push_sym(&mut same_af_nbs, rl, rr);
                    }
                    VOp8::Ind { base, .. } => {
                        b_is_ind_base[uf.find(base.0 as usize)] = true;
                    }
                    VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
                },
                VmirInst::Bit {
                    target: VOp8::Ind { base, .. },
                    ..
                }
                | VmirInst::RmwInd { base, .. } => {
                    b_is_ind_base[uf.find(base.0 as usize)] = true;
                }
                VmirInst::LoadInd8 { dst, base, .. } => {
                    let rd = uf.find(dst.0 as usize);
                    let rb = uf.find(base.0 as usize);
                    b_is_ind_base[rb] = true;
                    push_sym(&mut same_gpr_nbs, rd, rb);
                }
                VmirInst::LoadInd16 { dst, base, disp } => {
                    let rd = uf.find(dst.0 as usize);
                    let rb = uf.find(base.0 as usize);
                    b_is_ind_base[rb] = true;
                    if disp == 0 {
                        push_sym(&mut same_gpr_nbs, rd, rb);
                    }
                }
                VmirInst::StoreInd8 { base, src, .. } => {
                    let rb = uf.find(base.0 as usize);
                    b_is_ind_base[rb] = true;
                    match src {
                        VOp8::VReg(s) => {
                            let rs = uf.find(s.0 as usize);
                            push_sym(&mut same_gpr_nbs, rb, rs);
                        }
                        VOp8::Ind { base: ib, .. } => {
                            b_is_ind_base[uf.find(ib.0 as usize)] = true;
                        }
                        VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
                    }
                }
                VmirInst::StoreInd16 { base, src, disp } => {
                    let rb = uf.find(base.0 as usize);
                    let rs = uf.find(src.0 as usize);
                    b_is_ind_base[rb] = true;
                    if disp == 0 {
                        push_sym(&mut same_gpr_nbs, rb, rs);
                    }
                }
                VmirInst::PairSplit { hi, lo, src } => {
                    let rs = uf.find(src.0 as usize);
                    let rhi = uf.find(hi.0 as usize);
                    let rlo = uf.find(lo.0 as usize);
                    b_has_direct_gpr_op[rs] = true;
                    push_sym(&mut same_gpr_nbs, rs, rhi);
                    push_sym(&mut same_gpr_nbs, rs, rlo);
                    push_sym(&mut same_gpr_nbs, rhi, rlo);
                    push_sym(&mut same_af_nbs, rhi, rlo);
                }
                VmirInst::PairJoin { dst, hi, lo } => {
                    let rd = uf.find(dst.0 as usize);
                    let rhi = uf.find(hi.0 as usize);
                    let rlo = uf.find(lo.0 as usize);
                    b_has_direct_gpr_op[rd] = true;
                    push_sym(&mut same_gpr_nbs, rd, rhi);
                    push_sym(&mut same_gpr_nbs, rd, rlo);
                    push_sym(&mut same_gpr_nbs, rhi, rlo);
                    push_sym(&mut same_af_nbs, rhi, rlo);
                }
                VmirInst::Call {
                    ref args, ref rets, ..
                }
                | VmirInst::InlineAsm {
                    uses: ref args,
                    defs: ref rets,
                    ..
                } => {
                    for &(v, loc) in args.iter().chain(rets.iter()) {
                        if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
                            b_has_direct_gpr_op[uf.find(v.0 as usize)] = true;
                        }
                    }
                }
                VmirInst::CallInd {
                    target,
                    ref helper,
                    ref args,
                    ref rets,
                    ..
                } => {
                    if helper.starts_with("__aun_jp_iy") {
                        b_is_ind_base[uf.find(target.0 as usize)] = true;
                    } else {
                        b_has_direct_gpr_op[uf.find(target.0 as usize)] = true;
                    }
                    for &(v, loc) in args.iter().chain(rets.iter()) {
                        if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
                            b_has_direct_gpr_op[uf.find(v.0 as usize)] = true;
                        }
                    }
                }
                _ => {}
            }
        }
        match &bb.term {
            VmirTerm::JpInd(v) => b_is_ind_base[uf.find(v.0 as usize)] = true,
            VmirTerm::Ret { vals, .. } => {
                for &(v, loc) in vals {
                    if !is_idx_loc(loc) && func.vregs[v.0 as usize].width == VRegWidth::W16 {
                        b_has_direct_gpr_op[uf.find(v.0 as usize)] = true;
                    }
                }
            }
            _ => {}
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

    // Reserve tier-first ordering strictly for tight hardware-pinned classes (`Fixed*`, `Acc8`,
    // `B8`, `Hl16`, `Index16`, tiers 0-1). Broad classes (`Ptr16`/`BcDe16`/`Gpr16`/`Any16`/
    // `Gpr8`/`Any8`) sort by loop-weighted accesses, optionally dampened by degree so loop IVs
    // outrank short-lived intra-block or conditional-arm temps.
    let eff_tier = |c: RegClass| -> u8 {
        let t = c.priority_tier();
        if t <= 1 { t } else { 2 }
    };
    let priority_score = |r: usize| -> u64 {
        let w = b_weight[r].max(1);
        let adj_w = if b_remat[r] { (w / 4).max(1) } else { w };
        if !cfg.strategy.favor_short_ranges {
            return adj_w;
        }
        let depth_boost = 1u64 << b_max_depth[r].min(4);
        adj_w.saturating_mul(100).saturating_mul(depth_boost) / ((b_deg[r] as u64).isqrt() + 1)
    };
    roots.sort_by(|&a, &b| {
        let ua = !b_unspillable[a];
        let ub = !b_unspillable[b];
        let ta = eff_tier(b_class[a]);
        let tb = eff_tier(b_class[b]);
        let sa = priority_score(a);
        let sb = priority_score(b);
        ua.cmp(&ub)
            .then_with(|| ta.cmp(&tb))
            .then_with(|| sb.cmp(&sa))
            .then_with(|| b_class[a].priority_tier().cmp(&b_class[b].priority_tier()))
            .then_with(|| a.cmp(&b))
    });

    let mut shadow_info = ShadowColorInfo::default();
    let bank_plan = if shadow_enabled {
        let plan = BankPlan::build(func, vcfg, liveness, &eff_block_w, &mut uf);
        if !plan.outer_carried_shadow.is_empty() {
            shadow_influenced = true;
            shadow_info.has_outer_carried = true;
        }
        Some(plan)
    } else {
        None
    };

    // Shared cost-based candidate veto used identically in both coloring and spill-victim search:
    // 1. `IX`/`IY` theft veto for non-pointer `Any16` scalars (`push; pop` = 50T/iter >
    //    32T/iter RAM spill, and evicts real `Index16` struct pointers).
    // 2. Shadow-bank admission veto (`BankPlan::vetoes_shadow_cand`) balancing Z80 cross-bank
    //    moves / `exx` / `ex af, af'` against rematerialization, `stack_split`, and RAM spills.
    let cand_vetoed = |r: usize,
                       cand: PhysLoc,
                       root_color: &[Option<PhysLoc>],
                       bank_plan: Option<&BankPlan>|
     -> bool {
        if b_unspillable[r] {
            return false;
        }
        if cand.mask().intersects(RegMask::SHADOW_ALL) {
            if let Some(plan) = bank_plan {
                let is_fixed = matches!(b_class[r], RegClass::Fixed8(_) | RegClass::Fixed16(_));
                let is_outer_carried = plan.outer_carried_shadow.contains(&r);
                let main_gpr_clobbered = candidates_for_class(b_class[r], &main_cfg, false)
                    .iter()
                    .all(|&c| is_idx_loc(c) || c.mask().intersects(b_raw_clob[r]));
                if !is_fixed {
                    match cfg.strategy.shadow_scope {
                        ShadowScope::All => {}
                        ShadowScope::LoopsOnly if b_max_depth[r] == 0 && !is_outer_carried => {
                            return true;
                        }
                        ShadowScope::OuterOnly if !is_outer_carried => {
                            return true;
                        }
                        _ => {}
                    }
                    if !cfg.strategy.shadow_over_calls && main_gpr_clobbered && !is_outer_carried {
                        return true;
                    }
                }
                let prof = ShadowBundleProfile {
                    root: r,
                    class: b_class[r],
                    weight: b_weight[r],
                    access_cnt: b_access_cnt[r],
                    max_depth: b_max_depth[r],
                    remat: b_remat[r],
                    remat_load_mem16: b_remat_load_mem16[r],
                    single_use_load_mem16: b_single_use_load_mem16[r],
                    main_gpr_clobbered,
                    size_mode: func.size_mode,
                };
                if plan.vetoes_shadow_cand(
                    &prof,
                    cand,
                    root_color,
                    &copy_aff,
                    &bank_aff,
                    &mov16_edges,
                ) {
                    return true;
                }
            }
            return false;
        }
        if is_idx_loc(cand)
            && matches!(b_class[r], RegClass::Any16 | RegClass::Ptr16)
            && !b_is_ind_base[r]
        {
            let is_ptr_cls = b_class[r] == RegClass::Ptr16;
            let mut idx_match_w = 0u64;
            let mut gpr_in_w = 0u64;
            let mut gpr_out_w = 0u64;
            let mut has_loop_gpr_copy = false;
            for &(other, w, depth, is_in) in &mov16_edges[r] {
                if root_color[other] == Some(cand) {
                    idx_match_w = idx_match_w.saturating_add(w);
                    continue;
                }
                let other_is_gpr = match root_color[other] {
                    Some(PhysLoc::Reg16(rr)) => rr.is_gpr_bank(),
                    None => {
                        is_gpr16_only_class(b_class[other])
                            || (matches!(b_class[other], RegClass::Any16 | RegClass::Ptr16)
                                && !b_is_ind_base[other])
                    }
                    _ => false,
                };
                if other_is_gpr {
                    if is_in {
                        gpr_in_w = gpr_in_w.saturating_add(w);
                    } else {
                        gpr_out_w = gpr_out_w.saturating_add(w);
                    }
                    if depth > 0 {
                        has_loop_gpr_copy = true;
                    }
                }
            }
            let has_gpr_copy = gpr_in_w > 0 || gpr_out_w > 0;
            let has_gpr_round_trip = gpr_in_w > 0 && gpr_out_w > 0;
            let only_inplace_idx = b_has_inplace_idx_arith[r]
                && !b_has_direct_gpr_op[r]
                && !has_loop_gpr_copy
                && !has_gpr_round_trip;
            let needs_callee_save = (cand == PhysLoc::Reg16(PhysReg16::IX) && cfg.save_ix_if_used)
                || (cand == PhysLoc::Reg16(PhysReg16::IY) && cfg.save_iy_if_used);
            let has_unclobbered_gpr16 = candidates_for_class(b_class[r], &main_cfg, false)
                .iter()
                .any(|c| {
                    matches!(c, PhysLoc::Reg16(rr) if rr.is_gpr_bank())
                        && !c.mask().intersects(b_clob[r])
                });
            let free_depth0_call_bridge = b_max_depth[r] == 0
                && !needs_callee_save
                && !has_unclobbered_gpr16
                && !b_has_direct_gpr_op[r]
                && !b_remat[r];
            let veto = if is_ptr_cls {
                // `Ptr16` only has `[HL, IX, IY]`; only veto `IX`/`IY` on non-indirect `Ptr16`
                // when it round-trips through GPRs in a loop or forces a callee-saved `push/pop`.
                idx_match_w == 0 && has_gpr_round_trip && (b_max_depth[r] > 0 || needs_callee_save)
            } else if idx_match_w > 0 && !has_gpr_copy {
                false
            } else if b_has_direct_gpr_op[r] {
                true
            } else if has_gpr_copy {
                !only_inplace_idx && !free_depth0_call_bridge
            } else {
                false
            };
            if veto {
                return true;
            }
        }
        false
    };

    let mut root_color: Vec<Option<PhysLoc>> = vec![None; nv];
    let mut root_forbidden: Vec<RegMask> = b_clob.clone();
    // Registers that neighbors without a choice take sooner or later.
    let mut doomed: Vec<RegMask> = vec![RegMask::NONE; nv];
    for &r in &roots {
        if cfg.strategy.spare_last_pair
            && let RegClass::Fixed8(_) | RegClass::Fixed16(_) | RegClass::B8 = b_class[r]
        {
            let mut sole: Option<PhysLoc> = None;
            let mut count = 0u8;
            let mut main_count = 0u8;
            for &c in candidates_for_class(b_class[r], cfg, false).iter() {
                if !cand_vetoed(r, c, &root_color, bank_plan.as_ref()) {
                    if !c.mask().intersects(RegMask::SHADOW_ALL) {
                        main_count += 1;
                    }
                    sole = Some(c);
                    count += 1;
                    if count > 1 && (!shadow_enabled || main_count > 1) {
                        break;
                    }
                }
            }
            if shadow_enabled && main_count == 1 && count > 1 && !b_neighbors[r].is_empty() {
                shadow_influenced = true;
            }
            if count == 1
                && let Some(only) = sole
            {
                for &n in &b_neighbors[r] {
                    doomed[n] = doomed[n].union(only.mask());
                }
            }
        }
    }
    // Registers that would save each uncolored root a copy, because the other end has them.
    let mut wanted: Vec<Vec<(RegMask, u64)>> = vec![Vec::new(); nv];
    let mut ix_used = false;
    let mut iy_used = false;
    let mut spilled_roots: Vec<usize> = Vec::new();

    for &r in &roots {
        let forbidden = root_forbidden[r];
        let prefer_acc = b_hint[r]
            .is_some_and(|h| matches!(h, PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt)))
            || b_deg[r] <= 2;
        let cands = candidates_for_class(b_class[r], cfg, prefer_acc);

        // Precompute colors/pairs already forbidden to uncolored non-remat neighbors of `r` so
        // short-lived `BcDe16`/`Gpr8`/`Any8` temps prefer reusing an already-blocked register or
        // pair (`DE`) over consuming a clean pair (`BC`), and never steal the last surviving
        // register of an uncolored constrained 16-bit neighbor (e.g. `BcDe16` whose `BC` is
        // already blocked by a `B8` DJNZ counter).
        let mut uncolored_blocked_16 = RegMask::NONE;
        let mut uncolored_blocked_8 = RegMask::NONE;
        let mut fatal_for_uncolored_16 = RegMask::NONE;
        let mut uncolored_hl_pressure_w = 0u64;
        let mut uncolored_has_16 = false;
        let mut uncolored_has_8 = false;
        if matches!(
            b_class[r],
            RegClass::BcDe16 | RegClass::Gpr8 | RegClass::Any8
        ) {
            for &u in &b_neighbors[r] {
                if root_color[u].is_none() && !b_remat[u] {
                    let f = root_forbidden[u];
                    if b_class[u].width() == VRegWidth::W16 {
                        uncolored_has_16 = true;
                        uncolored_blocked_16 = uncolored_blocked_16.union(expand_to_pair_mask(f));
                        let hl_is_last_main_gpr16 = !f.intersects(RegMask::HL)
                            && f.intersects(RegMask::BC)
                            && f.intersects(RegMask::DE)
                            && candidates_for_class(b_class[u], cfg, false)
                                .iter()
                                .any(|c| *c == PhysLoc::Reg16(PhysReg16::HL));
                        if b_class[r].width() == VRegWidth::W8
                            && (matches!(b_class[u], RegClass::Hl16 | RegClass::Ptr16)
                                || hl_mem16_w[u] > 0
                                || hl_is_last_main_gpr16)
                        {
                            uncolored_hl_pressure_w =
                                uncolored_hl_pressure_w.saturating_add(b_weight[u].max(1));
                        }
                        let spared = match b_class[u] {
                            RegClass::BcDe16 | RegClass::Gpr16 => true,
                            RegClass::Any16 => cfg.strategy.spare_last_pair,
                            _ => false,
                        };
                        if spared && b_max_depth[u] >= b_max_depth[r] {
                            let f = f.union(doomed[u]);
                            let mut sole: Option<RegMask> = None;
                            let mut count = 0u8;
                            let mut main_count = 0u8;
                            for &uc in candidates_for_class(b_class[u], cfg, false).iter() {
                                if !uc.mask().intersects(f)
                                    && !is_idx_loc(uc)
                                    && same_gpr_bank_ok(uc, &same_gpr_nbs[u], &root_color)
                                    && !cand_vetoed(u, uc, &root_color, bank_plan.as_ref())
                                {
                                    if !uc.mask().intersects(RegMask::SHADOW_ALL) {
                                        main_count += 1;
                                    }
                                    sole = Some(uc.mask());
                                    count += 1;
                                    if count > 1 && (!shadow_enabled || main_count > 1) {
                                        break;
                                    }
                                }
                            }
                            if shadow_enabled && main_count == 1 && count > 1 {
                                shadow_influenced = true;
                            }
                            if count == 1
                                && let Some(m) = sole
                            {
                                fatal_for_uncolored_16 = fatal_for_uncolored_16.union(m);
                            }
                        }
                    } else {
                        uncolored_has_8 = true;
                        uncolored_blocked_8 = uncolored_blocked_8.union(f);
                    }
                }
            }
        } else if b_unspillable[r] && b_class[r] == RegClass::Ptr16 {
            // Avoid letting a spill-inserted unspillable `Ptr16` temporary steal `HL`/`HL'` from
            // an uncolored live `Hl16` / `Fixed16(HL|HL')` neighbor when a free `IX`/`IY` can
            // serve it instead (only when the neighbor is in a loop or index-save cost is sunk).
            for &u in &b_neighbors[r] {
                if root_color[u].is_none() && (b_max_depth[u] > 0 || ix_used || iy_used) {
                    match b_class[u] {
                        RegClass::Hl16 | RegClass::Ptr16 => {
                            fatal_for_uncolored_16 =
                                fatal_for_uncolored_16.union(RegMask::HL.union(RegMask::HL_ALT));
                        }
                        RegClass::Fixed16(PhysReg16::HL)
                        | RegClass::Fixed8(PhysReg8::H | PhysReg8::L) => {
                            fatal_for_uncolored_16 = fatal_for_uncolored_16.union(RegMask::HL);
                        }
                        RegClass::Fixed16(PhysReg16::HLAlt)
                        | RegClass::Fixed8(PhysReg8::HAlt | PhysReg8::LAlt) => {
                            fatal_for_uncolored_16 = fatal_for_uncolored_16.union(RegMask::HL_ALT);
                        }
                        _ => {}
                    }
                }
            }
        }

        let rivals: Vec<(RegMask, u64)> = b_neighbors[r]
            .iter()
            .filter(|_| cfg.strategy.yield_to_copies || cfg.strategy.keep_index_arguments)
            .filter(|&&u| root_color[u].is_none())
            .flat_map(|&u| {
                let taken = root_forbidden[u];
                wanted[u].iter().filter(move |w| !w.0.intersects(taken))
            })
            .copied()
            .collect();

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
            if cand_vetoed(r, cand, &root_color, bank_plan.as_ref()) {
                continue;
            }
            if cfg.strategy.keep_index_arguments
                && is_idx_loc(cand)
                && !b_unspillable[r]
                && b_class[r] != RegClass::Index16
                && rivals.iter().any(|w| w.0 == cand.mask())
            {
                continue;
            }
            let mut score: i64 = 10_000 - (idx as i64) * 5;
            if fatal_for_uncolored_16.intersects(cand.mask()) {
                // Strongly avoid causing a guaranteed spill of an uncolored 16-bit neighbor
                // just to win a copy-affinity move.
                score -= 200_000;
            }
            // Taking the register a neighbor would share with its copy source costs that copy.
            for &(mask, w) in &rivals {
                if mask.intersects(cand.mask()) {
                    score -= w.min(1000) as i64 * 80;
                }
            }
            // Protect `HL` when 8-bit bundles interfere with uncolored `Hl16`/`Ptr16`/direct-mem16
            // neighbors so loop-carried 8-bit scalars prefer free `C`/`B` over stealing `H`/`L`
            // and forcing array/pointer ops into `IX`/`IY`.
            if uncolored_hl_pressure_w > 0
                && matches!(cand, PhysLoc::Reg8(PhysReg8::H | PhysReg8::L))
            {
                score -= (uncolored_hl_pressure_w.min(1000) as i64) * 40;
            }
            let is_outer_carried = bank_plan
                .as_ref()
                .is_some_and(|p| p.outer_carried_shadow.contains(&r))
                && !matches!(b_class[r], RegClass::Fixed8(_) | RegClass::Fixed16(_));
            if b_hint[r] == Some(cand) {
                // For outer-loop values carried across a GPR-saturated inner loop, do not let a
                // one-time depth-0 entry/exit Main hint override parking in Shadow GPR bank.
                if is_outer_carried && !cand.mask().intersects(RegMask::SHADOW_ALL) {
                    score += 200;
                } else if cfg.strategy.keep_arguments {
                    score += 10_000;
                } else {
                    score += 10;
                }
            }
            // Direct 16-bit memory encoding bonus: `ld hl,(nn)`/`ld (nn),hl` = 16T/3B vs
            // `ED`-prefixed `DE`/`BC` = 20T/4B. Skip when feeding a `BcDe16` copy consumer so
            // spill reloads do not steal `HL` from an adjacent `Add16`/`SbcHl` operand.
            if matches!(cand, PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt))
                && hl_mem16_w[r] > 0
                && !copy_aff[r]
                    .iter()
                    .any(|&(n, _)| b_class[n] == RegClass::BcDe16)
            {
                score += (hl_mem16_w[r].min(1000) as i64) * 25;
            }
            // Direct accumulator shift encoding bonus: `add a, a` / `rlca` / `rrca` = 1B / 4T
            // vs `CB`-prefixed GPR shifts = 2B / 8T (applies equally to `A` and `A'`).
            if matches!(cand, PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt)) && shift_a_w[r] > 0 {
                score += (shift_a_w[r].min(1000) as i64) * 15;
            }
            // Single-block transient `Gpr16` indirect pointer (`PairJoin` + `ld a, (rr)`) prefers
            // scratch `HL` over `BC`/`DE` so it does not consume two scalar loop registers (`B`/`C`)
            // when `HL` is free for addressing (#951).
            if matches!(cand, PhysLoc::Reg16(PhysReg16::HL | PhysReg16::HLAlt))
                && b_class[r] == RegClass::Gpr16
                && b_is_ind_base[r]
                && !b_is_multi_block[r]
            {
                score += 60;
            }
            // Keep single-block transient `Ptr16` pointers in `HL` rather than stealing `IX`/`IY`
            // from an uncolored loop-carried multi-block pointer neighbor.
            if is_idx_loc(cand)
                && b_class[r] == RegClass::Ptr16
                && !b_is_multi_block[r]
                && b_neighbors[r].iter().any(|&u| {
                    root_color[u].is_none()
                        && b_is_multi_block[u]
                        && b_is_ind_base[u]
                        && matches!(b_class[u], RegClass::Index16 | RegClass::Ptr16)
                })
            {
                score -= 50_000;
            }
            // Reuse-already-interfering-color tiebreaker for `BcDe16`/`Gpr8`/`Any8`.
            if cand.gpr_bank() == Some(RegBank::Main) {
                if uncolored_has_16 && uncolored_blocked_16.intersects(cand.mask()) {
                    score += 20;
                } else if uncolored_has_8 && uncolored_blocked_8.intersects(cand.mask()) {
                    score += 15;
                }
            }
            let mut matches_colored_idx_copy = false;
            for &(n, w) in &copy_aff[r] {
                // A register the other end cannot take either keeps the copy for good.
                if cfg.strategy.eager_copies
                    && root_color[n].is_none()
                    && root_forbidden[n].intersects(cand.mask())
                {
                    score -= w.min(1000) as i64 * 40;
                }
                if let Some(nloc) = root_color[n] {
                    let wc = w.min(1000) as i64;
                    if nloc == cand {
                        score += wc * 80;
                        if is_idx_loc(cand) {
                            matches_colored_idx_copy = true;
                        }
                    } else {
                        if is_idx_loc(nloc) || is_idx_loc(cand) {
                            // `push ix/iy; pop rr` = 25T/3-4B vs `ld r, r; ld r, r` = 8T/2B.
                            score -= wc * 150;
                        }
                        if bank_plan.is_some() {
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
                            } else if nloc.gpr_bank() == Some(RegBank::Alt)
                                && cand.gpr_bank() == Some(RegBank::Alt)
                            {
                                shadow_influenced = true;
                                score += wc * 20;
                            }
                        }
                    }
                }
            }
            // PairSplit / PairJoin half bonus: matching the exact hi/lo register eliminates a mov!
            for &pidx in &pair_indices_by_root[r] {
                let (rp, rhi, rlo, w) = pair_rel[pidx];
                let bonus = (w.min(1000) as i64) * 60;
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
                    && let Some((ph, pl)) = pr.halves()
                {
                    if cand == PhysLoc::Reg8(ph) {
                        score += bonus;
                    } else if cand == PhysLoc::Reg8(pl) && r != rlo {
                        score -= bonus;
                    }
                } else if r == rlo
                    && let Some(PhysLoc::Reg16(pr)) = root_color[rp]
                    && let Some((ph, pl)) = pr.halves()
                {
                    if cand == PhysLoc::Reg8(pl) {
                        score += bonus;
                    } else if cand == PhysLoc::Reg8(ph) {
                        score -= bonus;
                    }
                } else if root_color[rp].is_none()
                    && rhi != rlo
                    && let PhysLoc::Reg8(cr) = cand
                    && let Some((is_hi, _)) = pair_half_role_and_partner(cr)
                {
                    // When `rp` is not colored yet, align `rhi` to a high half (`B`/`D`/`H`) and
                    // `rlo` to the matching low half (`C`/`E`/`L`) so `pair_legality_ok` never
                    // rejects the natural 16-bit pair due to reversed `(E, D)` assignment.
                    // A half also speaks for a pair that is cheaper to load or store in `HL`.
                    if hl_mem16_w[rp] > 0
                        && !root_forbidden[rp].intersects(RegMask::HL)
                        && ((r == rhi && cr == PhysReg8::H) || (r == rlo && cr == PhysReg8::L))
                    {
                        score += (hl_mem16_w[rp].min(1000) as i64) * 25;
                    }
                    if r == rhi {
                        if let Some(PhysLoc::Reg8(sib)) = root_color[rlo]
                            && let Some((sib_hi, partner)) = pair_half_role_and_partner(sib)
                        {
                            if !sib_hi && cr == partner {
                                score += bonus;
                            } else if !is_hi {
                                score -= bonus / 2;
                            }
                        } else if is_hi {
                            score += bonus / 4;
                        } else {
                            score -= bonus / 4;
                        }
                    } else if r == rlo {
                        if let Some(PhysLoc::Reg8(sib)) = root_color[rhi]
                            && let Some((sib_hi, partner)) = pair_half_role_and_partner(sib)
                        {
                            if sib_hi && cr == partner {
                                score += bonus;
                            } else if is_hi {
                                score -= bonus / 2;
                            }
                        } else if !is_hi {
                            score += bonus / 4;
                        } else {
                            score -= bonus / 4;
                        }
                    }
                }
            }
            // The other half of a pair that is pushed anyway saves a `push`/`pop` of its own.
            if let PhysLoc::Reg8(half) = cand
                && let Some((_, partner)) = pair_half_role_and_partner(half)
            {
                for &(n, w) in &parked_with[r] {
                    if root_color[n] == Some(PhysLoc::Reg8(partner)) {
                        score += (w.min(1000) as i64) * 120;
                    }
                }
            }
            // Bank-cohesive temporal & loop-partitioning scoring (active only when shadow regs
            // are enabled). Uses mismatch-only penalties on `temporal_gpr_aff` / `bank_aff` so
            // `Any8` temporaries with zero-copy `A` affinity are never pulled into `B`/`C`/`D`/`E`
            // by Main-GPR temporal bonuses (`A` is bank-agnostic with respect to `exx`).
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
                                    if cb == RegBank::Alt {
                                        has_alt_nb = true;
                                    }
                                } else {
                                    score -= wc * 80;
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
                                if cb == RegBank::Alt {
                                    has_alt_nb = true;
                                }
                            } else {
                                score -= wc * if nb == RegBank::Alt { 60 } else { 40 };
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
            // Charge callee-save `push`/`pop` prologue penalty ONLY on the first bundle using
            // `IX`/`IY` (0 marginal cost once sunk!).
            // A pointer that merely stays in the register it arrived in needs no save.
            if !matches_colored_idx_copy
                && ((cfg.save_ix_if_used && !ix_used && cand == PhysLoc::Reg16(PhysReg16::IX))
                    || (cfg.save_iy_if_used && !iy_used && cand == PhysLoc::Reg16(PhysReg16::IY)))
            {
                if b_class[r] == RegClass::Index16 {
                    score -= 40;
                } else {
                    score -= 3_000;
                }
            }
            if !matches_colored_idx_copy && is_idx_loc(cand) && b_class[r] != RegClass::Index16 {
                // Every non-indexed `(ix+0)`/`(iy+0)` (+12T, +2B) and `inc/dec ix|iy` (+4T, +1B)
                // pays DD/FD prefix overhead relative to GPR pairs (`(hl)/(de)/(bc)`), in both
                // shadow-enabled and `--no-shadow-regs` modes.
                score -= (b_weight[r].min(1000) as i64) * 80;
            }
            // Prefer HL/DE/BC over IX/IY for low-weight non-indexed pointers so one-shot
            // `disp == 0` pointers do not pay `push hl; pop iy` + DD/FD prefix overhead.
            if !matches_colored_idx_copy
                && is_idx_loc(cand)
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
            if chosen.mask().intersects(RegMask::SHADOW_ALL) {
                shadow_influenced = true;
                if !matches!(b_class[r], RegClass::Fixed8(_) | RegClass::Fixed16(_)) {
                    let is_outer = bank_plan
                        .as_ref()
                        .is_some_and(|p| p.outer_carried_shadow.contains(&r));
                    if b_max_depth[r] == 0 && !is_outer {
                        shadow_info.has_depth0_shadow = true;
                    } else {
                        shadow_info.has_loop_shadow = true;
                    }
                    if !is_outer
                        && candidates_for_class(b_class[r], &main_cfg, false)
                            .iter()
                            .all(|&c| is_idx_loc(c) || c.mask().intersects(b_raw_clob[r]))
                    {
                        shadow_info.has_call_shadow = true;
                    }
                }
            }
            root_color[r] = Some(chosen);
            if chosen == PhysLoc::Reg16(PhysReg16::IX) {
                ix_used = true;
            } else if chosen == PhysLoc::Reg16(PhysReg16::IY) {
                iy_used = true;
            }
            let cmask = chosen.mask();
            for &(n, w) in &copy_aff[r] {
                if root_color[n].is_none() {
                    wanted[n].push((cmask, w));
                }
            }
            if let PhysLoc::Reg8(half) = chosen
                && let Some((_, partner)) = pair_half_role_and_partner(half)
            {
                for &(n, w) in &parked_with[r] {
                    if root_color[n].is_none() {
                        wanted[n].push((PhysLoc::Reg8(partner).mask(), w));
                    }
                }
            }
            // A pair and its halves want matching registers, also through further pairs.
            let mut reached = vec![r];
            let mut queue = Vec::new();
            if cfg.strategy.yield_to_pairs {
                queue.push((r, chosen));
            }
            while let Some((n, loc)) = queue.pop() {
                for &pidx in &pair_indices_by_root[n] {
                    let (rp, rhi, rlo, w) = pair_rel[pidx];
                    let Some(pair) = pair_of_member(loc, n == rp, n == rhi, n == rlo) else {
                        continue;
                    };
                    let Some((ph, pl)) = pair.halves() else {
                        continue;
                    };
                    for (m, want) in [
                        (rp, PhysLoc::Reg16(pair)),
                        (rhi, PhysLoc::Reg8(ph)),
                        (rlo, PhysLoc::Reg8(pl)),
                    ] {
                        if root_color[m].is_none()
                            && !root_forbidden[m].intersects(want.mask())
                            && reached.len() <= MAX_WISH_REACH
                            && !reached.contains(&m)
                        {
                            reached.push(m);
                            wanted[m].push((want.mask(), w));
                            queue.push((m, want));
                        }
                    }
                }
            }
            for &n in &b_neighbors[r] {
                root_forbidden[n] = root_forbidden[n].union(cmask);
            }
        } else {
            spilled_roots.push(r);
        }
    }

    if !spilled_roots.is_empty() {
        // Clobber-aware, complete-candidate Chaitin-Briggs victim selection in O(V + E):
        // never spill a pure-`unspillable` bundle; spill intrinsically clobbered spillable roots
        // immediately; otherwise evaluate complete candidate blocker sets across interference and
        // Z80 encoding constraints.
        struct CandChoice {
            cand_cost: u64,
            total_cost: u64,
            cand_idx: usize,
            blockers: Vec<usize>,
        }

        let adj_weight = |r: usize| -> u64 {
            if b_remat[r] {
                (b_weight[r] / 4).max(1)
            } else {
                b_weight[r].max(1)
            }
        };
        let spill_cost = |r: usize| -> u64 {
            let depth_boost = 1u64 << b_max_depth[r].min(4);
            adj_weight(r)
                .saturating_mul(100)
                .saturating_mul(depth_boost)
                / ((b_deg[r] as u64).isqrt() + 1)
        };
        let node_tier = |n: usize| -> u8 {
            if b_unspillable[n] {
                3
            } else if matches!(b_class[n], RegClass::Fixed8(_) | RegClass::Fixed16(_)) {
                2
            } else if matches!(b_class[n], RegClass::Acc8 | RegClass::B8 | RegClass::Hl16) {
                1
            } else {
                0
            }
        };
        let add_victim = |v: usize, in_victims: &mut [bool], victims: &mut Vec<usize>| {
            if !in_victims[v] {
                in_victims[v] = true;
                victims.push(v);
            }
        };

        let mut in_victims = vec![false; nv];
        let mut victims: Vec<usize> = Vec::new();
        let mut blockers: Vec<usize> = Vec::new();

        for &sr in &spilled_roots {
            if in_victims[sr] {
                continue;
            }
            let mut effective_cands = PhysLocCandidates::new();
            for &c in candidates_for_class(b_class[sr], cfg, false).iter() {
                if !c.mask().intersects(b_clob[sr]) {
                    effective_cands.push(c);
                }
            }
            if !b_unspillable[sr] && effective_cands.is_empty() {
                add_victim(sr, &mut in_victims, &mut victims);
                continue;
            }

            let mut already_freed = false;
            let mut best_by_tier: [Option<CandChoice>; 3] = [None, None, None];

            for (cand_idx, &cand) in effective_cands.iter().enumerate() {
                if cand_vetoed(sr, cand, &root_color, bank_plan.as_ref()) {
                    continue;
                }

                blockers.clear();
                let cmask = cand.mask();
                for &n in &b_neighbors[sr] {
                    if let Some(nloc) = root_color[n]
                        && nloc.mask().intersects(cmask)
                    {
                        blockers.push(n);
                    }
                }
                if let Some(cb) = cand.gpr_bank()
                    && cb != RegBank::Shared
                {
                    for &n in &same_gpr_nbs[sr] {
                        if let Some(oloc) = root_color[n]
                            && let Some(ob) = oloc.gpr_bank()
                            && ob != RegBank::Shared
                            && ob != cb
                        {
                            blockers.push(n);
                        }
                    }
                }
                if let Some(cb) = cand.af_bank() {
                    for &n in &same_af_nbs[sr] {
                        if let Some(oloc) = root_color[n]
                            && let Some(ob) = oloc.af_bank()
                            && ob != cb
                        {
                            blockers.push(n);
                        }
                    }
                }
                let mut cand_self_illegal = false;
                for &(rd, rr) in &add16_rels_by_root[sr] {
                    let d_loc = if sr == rd { Some(cand) } else { root_color[rd] };
                    let r_loc = if sr == rr { Some(cand) } else { root_color[rr] };
                    if let (Some(PhysLoc::Reg16(d)), Some(PhysLoc::Reg16(rhs))) = (d_loc, r_loc)
                        && !add16_pair_ok(d, rhs)
                    {
                        if rd == sr && rr == sr {
                            cand_self_illegal = true;
                            break;
                        }
                        if rd != sr {
                            blockers.push(rd);
                        }
                        if rr != sr {
                            blockers.push(rr);
                        }
                    }
                }
                if cand_self_illegal {
                    continue;
                }
                for &pidx in &pair_indices_by_root[sr] {
                    let (rp, rhi, rlo, _) = pair_rel[pidx];
                    let p_loc = if sr == rp { Some(cand) } else { root_color[rp] };
                    let hi_loc = if sr == rhi {
                        Some(cand)
                    } else {
                        root_color[rhi]
                    };
                    let lo_loc = if sr == rlo {
                        Some(cand)
                    } else {
                        root_color[rlo]
                    };
                    if let (
                        Some(PhysLoc::Reg16(pr)),
                        Some(PhysLoc::Reg8(h)),
                        Some(PhysLoc::Reg8(l)),
                    ) = (p_loc, hi_loc, lo_loc)
                        && let Some((ph, pl)) = pr.halves()
                        && h.base_lir() == pl.base_lir()
                        && l.base_lir() == ph.base_lir()
                    {
                        let others = if sr == rp {
                            [rhi, rlo]
                        } else if sr == rhi {
                            [rp, rlo]
                        } else {
                            [rp, rhi]
                        };
                        let chosen = if in_victims[others[0]] {
                            others[0]
                        } else if in_victims[others[1]] {
                            others[1]
                        } else {
                            let k0 = (node_tier(others[0]), spill_cost(others[0]), others[0]);
                            let k1 = (node_tier(others[1]), spill_cost(others[1]), others[1]);
                            if k0 <= k1 { others[0] } else { others[1] }
                        };
                        blockers.push(chosen);
                    }
                }

                blockers.sort_unstable();
                blockers.dedup();
                if blockers.is_empty() {
                    continue;
                }
                if blockers.iter().all(|&n| in_victims[n]) {
                    already_freed = true;
                    break;
                }

                let cand_tier = blockers.iter().map(|&n| node_tier(n)).max().unwrap_or(3);
                if cand_tier >= 3 {
                    continue;
                }

                let mut cand_cost = 0u64;
                let mut total_cost = 0u64;
                for &n in &blockers {
                    let c = spill_cost(n);
                    total_cost = total_cost.saturating_add(c);
                    if !in_victims[n] {
                        cand_cost = cand_cost.saturating_add(c);
                    }
                }
                let slot = &mut best_by_tier[cand_tier as usize];
                let better = match slot {
                    None => true,
                    Some(prev) => {
                        (cand_cost, total_cost, blockers.len(), cand_idx)
                            < (
                                prev.cand_cost,
                                prev.total_cost,
                                prev.blockers.len(),
                                prev.cand_idx,
                            )
                    }
                };
                if better {
                    *slot = Some(CandChoice {
                        cand_cost,
                        total_cost,
                        cand_idx,
                        blockers: blockers.clone(),
                    });
                }
            }

            if already_freed {
                continue;
            }

            if b_unspillable[sr] {
                if let Some(choice) = best_by_tier[0]
                    .as_ref()
                    .or(best_by_tier[1].as_ref())
                    .or(best_by_tier[2].as_ref())
                {
                    for &n in &choice.blockers {
                        add_victim(n, &mut in_victims, &mut victims);
                    }
                } else {
                    let fb = {
                        let mut best_fb: Option<(bool, u8, u64, usize)> = None;
                        let mut consider_fb = |n: usize| {
                            if n == sr || b_unspillable[n] {
                                return;
                            }
                            let key = (in_victims[n], node_tier(n), spill_cost(n), n);
                            if best_fb.is_none_or(|prev| key < prev) {
                                best_fb = Some(key);
                            }
                        };
                        for &n in &b_neighbors[sr] {
                            consider_fb(n);
                        }
                        for &n in &same_gpr_nbs[sr] {
                            consider_fb(n);
                        }
                        for &n in &same_af_nbs[sr] {
                            consider_fb(n);
                        }
                        for &(rd, rr) in &add16_rels_by_root[sr] {
                            consider_fb(rd);
                            consider_fb(rr);
                        }
                        for &pidx in &pair_indices_by_root[sr] {
                            let (rp, rhi, rlo, _) = pair_rel[pidx];
                            consider_fb(rp);
                            consider_fb(rhi);
                            consider_fb(rlo);
                        }
                        best_fb.map(|(_, _, _, n)| n)
                    };
                    if let Some(n) = fb {
                        add_victim(n, &mut in_victims, &mut victims);
                    }
                }
            } else {
                let max_tier = if matches!(
                    b_class[sr],
                    RegClass::Fixed8(_)
                        | RegClass::Fixed16(_)
                        | RegClass::Acc8
                        | RegClass::B8
                        | RegClass::Hl16
                ) {
                    1
                } else {
                    0
                };
                let best_choice = (0..=max_tier)
                    .filter_map(|tier| best_by_tier[tier].as_ref().map(|c| (tier, c)))
                    .min_by_key(|&(tier, c)| (c.total_cost, tier, c.cand_idx));
                if let Some((_, choice)) = best_choice
                    && choice.total_cost < spill_cost(sr)
                {
                    for &n in &choice.blockers {
                        add_victim(n, &mut in_victims, &mut victims);
                    }
                } else {
                    add_victim(sr, &mut in_victims, &mut victims);
                }
            }
        }
        victims.sort_unstable();
        let mut spill_vregs = Vec::new();
        for vr in victims {
            let spillable: Vec<usize> = members[vr]
                .iter()
                .copied()
                .filter(|&m| !func.vregs[m].unspillable)
                .collect();
            if spillable.is_empty() {
                continue;
            }
            if spillable.len() == 1 {
                spill_vregs.push(VReg(spillable[0] as u32));
                continue;
            }
            // Do not explode a coalesced bundle into separate frame slots for every member:
            // spill individually clobber-impossible member(s) if any, otherwise spill ONLY the
            // primary multi-block / highest-interference member so short-lived single-block 1-use
            // chain temporaries (`Inc16`/`Dec16`/`Mov16`) coalesce with its reload temporary.
            let mut clob_dead: Vec<usize> = Vec::new();
            for &m in &spillable {
                let any_ok = candidates_for_class(func.vregs[m].class, cfg, false)
                    .iter()
                    .any(|c| !c.mask().intersects(graph.clobber_mask[m]));
                if !any_ok {
                    clob_dead.push(m);
                }
            }
            if !clob_dead.is_empty() {
                for m in clob_dead {
                    spill_vregs.push(VReg(m as u32));
                }
            } else if let Some(&best_m) = spillable.iter().max_by_key(|&&m| {
                let short_1use_chain = !is_multi_block[m]
                    && orig_use_count[m] <= 1
                    && orig_def_count[m] <= 1
                    && is_chain_def[m];
                (
                    is_multi_block[m],
                    !short_1use_chain,
                    graph.adj.slice(m).len(),
                    Reverse(m),
                )
            }) {
                spill_vregs.push(VReg(best_m as u32));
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
        shadow_info.influenced = shadow_influenced;
        return Ok((HashMap::new(), spill_vregs, coalesced, shadow_info));
    }

    let mut allocated = HashMap::with_capacity(nv);
    for &r in &roots {
        let loc = root_color[r].expect("every unspilled root has a color");
        for &m in &members[r] {
            allocated.insert(VReg(m as u32), loc);
        }
    }
    shadow_info.influenced = shadow_influenced;
    Ok((allocated, Vec::new(), coalesced, shadow_info))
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

fn add16_pair_ok(d: PhysReg16, rhs: PhysReg16) -> bool {
    match d {
        PhysReg16::HL => matches!(rhs, PhysReg16::BC | PhysReg16::DE | PhysReg16::HL),
        PhysReg16::HLAlt => {
            matches!(rhs, PhysReg16::BCAlt | PhysReg16::DEAlt | PhysReg16::HLAlt)
        }
        PhysReg16::IX => matches!(
            rhs,
            PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt | PhysReg16::IX
        ),
        PhysReg16::IY => matches!(
            rhs,
            PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt | PhysReg16::IY
        ),
        _ => false,
    }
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
        if let (Some(PhysLoc::Reg16(d)), Some(PhysLoc::Reg16(rhs))) = (d_loc, r_loc)
            && !add16_pair_ok(d, rhs)
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
#[path = "color_tests.rs"]
mod tests;
