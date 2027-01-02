//! Z80 dual-bank cohesion and inner/outer loop bank-partitioning analysis for VMIR coloring.
//!
//! Computes three strictly $O(N)$ signals over coalesced bundles whenever shadow registers are
//! enabled (`cfg.allowed_shadow_mask != RegMask::NONE`):
//! 1. **Temporal GPR-bank cohesion** (`temporal_gpr_aff`): weighted adjacency between GPR-eligible
//!    bundles used in consecutive GPR-touching instructions within a basic block (looking through
//!    bank-agnostic `A`-only / `Shared` / immediate ops) and across intra-loop / back-edge CFG
//!    edges. Pulling co-executed bundles into the same GPR bank (`Main` or `Alt`) eliminates
//!    mid-loop `exx` ping-pong.
//! 2. **Main-bank anchor pressure** (`main_anchor_w`): weighted proximity to Main-only boundaries
//!    (function entry, `Call`/`CallInd`/`InlineAsm`, `Ldi`/`Ldir`, `PortIn`/`PortOut`, `Ret`, or
//!    Main-fixed GPR operands) so values interfacing directly with Main ABI stay in `Main`.
//! 3. **Inner/outer loop bank partitioning** (`outer_carried_shadow`): bundles carried passively
//!    (`live_in & live_out`, untouched) across a deeper inner loop whose total live+touched GPR
//!    byte demand exceeds the 6-byte Z80 Main GPR file (`B, C, D, E, H, L`). Parking outer-loop
//!    state in `Alt` (`BC'/DE'/HL'`) frees 100% of Main GPRs for the hot inner loop with zero
//!    `exx` inside the inner loop.

use super::super::liveness::{BitSet, VmirCfg, VmirLiveness};
use super::super::*;
use super::color::UnionFind;
use super::is_acc_class;
use std::collections::{HashMap, HashSet};

/// Capacity of the Z80 Main GPR register file (`B, C, D, E, H, L`) in 8-bit slots.
const MAIN_GPR_BYTE_SLOTS: u32 = 6;

/// Small fixed-capacity list of GPR-eligible virtual registers referenced by one instruction.
type SmallGprs = ([VReg; 3], usize);

#[derive(Debug, Default)]
pub(super) struct BankPlan {
    /// Weighted temporal adjacency between distinct bundle roots `(neighbor_root, weight)`.
    pub temporal_gpr_aff: HashMap<usize, Vec<(usize, u64)>>,
    /// Weighted proximity of each bundle root to Main-only ABI/hardware anchors.
    pub main_anchor_w: HashMap<usize, u64>,
    /// Bundles carried passively across a deeper, GPR-saturated inner loop (`> 6` byte-slots).
    pub outer_carried_shadow: HashSet<usize>,
    /// Root-indexed `Mov8` edges `(other_root, eff_weight, a_live)` for shadow admission costing.
    pub mov8_edges: Vec<Vec<(usize, u64, bool)>>,
}

/// Bundle-level summary passed to [`BankPlan::vetoes_shadow_cand`] for Z80 bank-vs-spill costing.
pub(super) struct ShadowBundleProfile {
    pub root: usize,
    pub class: RegClass,
    pub weight: u64,
    pub access_cnt: u32,
    pub max_depth: u32,
    pub remat: bool,
    pub remat_load_mem16: bool,
    pub single_use_load_mem16: bool,
    pub main_gpr_clobbered: bool,
    pub size_mode: bool,
}

fn push_unique_vreg((arr, len): &mut SmallGprs, v: VReg) {
    for prev in &arr[..*len] {
        if *prev == v {
            return;
        }
    }
    if *len < arr.len() {
        arr[*len] = v;
        *len += 1;
    }
}

fn is_gpr_bank_eligible(func: &VmirFunction, v: VReg) -> bool {
    let cls = func.vregs[v.0 as usize].class;
    !is_acc_class(cls) && cls != RegClass::Index16
}

fn is_main_fixed_gpr(cls: RegClass) -> bool {
    match cls {
        RegClass::Fixed8(r) => r.is_gpr_bank() && r.bank() == RegBank::Main,
        RegClass::Fixed16(r) => r.is_gpr_bank() && r.bank() == RegBank::Main,
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MainAnchorKind {
    None,
    /// Shadow-clean call (`clobbers & SHADOW_ALL == 0`, e.g. runtime `__aun_mul16`):
    /// still anchors local Main-bank ops, but never penalizes outer-loop-carried shadow state.
    ShadowCleanCall,
    /// True Main-bank anchor (`entry`, `Ret`, `Ldi`/`Ldir`, `InlineAsm`, shadow-clobbering call,
    /// or Main-fixed GPR operands).
    Hard,
}

fn inst_main_anchor_kind(func: &VmirFunction, inst: &VmirInst) -> MainAnchorKind {
    match inst {
        VmirInst::Call { clobbers, .. } | VmirInst::CallInd { clobbers, .. } => {
            if clobbers.intersects(RegMask::SHADOW_ALL) {
                MainAnchorKind::Hard
            } else {
                MainAnchorKind::ShadowCleanCall
            }
        }
        _ if inst.requires_main_bank() => MainAnchorKind::Hard,
        _ => {
            let mut has_main_fixed = false;
            inst.for_each_use(|v| {
                if is_main_fixed_gpr(func.vregs[v.0 as usize].class) {
                    has_main_fixed = true;
                }
            });
            inst.for_each_def(|v| {
                if is_main_fixed_gpr(func.vregs[v.0 as usize].class) {
                    has_main_fixed = true;
                }
            });
            if has_main_fixed {
                MainAnchorKind::Hard
            } else {
                MainAnchorKind::None
            }
        }
    }
}

fn inst_gpr_vregs(func: &VmirFunction, inst: &VmirInst) -> SmallGprs {
    let mut out: SmallGprs = ([VReg(0); 3], 0);
    inst.for_each_use(|v| {
        if is_gpr_bank_eligible(func, v) {
            push_unique_vreg(&mut out, v);
        }
    });
    inst.for_each_def(|v| {
        if is_gpr_bank_eligible(func, v) {
            push_unique_vreg(&mut out, v);
        }
    });
    out
}

fn vreg_gpr_byte_slots(func: &VmirFunction, vi: usize) -> u32 {
    let info = &func.vregs[vi];
    if is_acc_class(info.class) || info.class == RegClass::Index16 {
        return 0;
    }
    match info.width {
        VRegWidth::W8 => 1,
        VRegWidth::W16 => 2,
    }
}

/// Returns `true` when `(sh_b, sh_t)` is not strictly cheaper than `(alt_b, alt_t)` under the
/// same `(wb, wt)` objective used by `cost.rs::is_cheaper` (`(2, 1)` in size mode, `(1, 2)` in
/// speed mode).
fn shadow_loses_cost(sh_b: u32, sh_t: u64, alt_b: u32, alt_t: u64, size_mode: bool) -> bool {
    let (wb, wt) = if size_mode {
        (2u128, 1u128)
    } else {
        (1u128, 2u128)
    };
    let (sb, st) = (u128::from(sh_b), u128::from(sh_t));
    let (ab, at) = (u128::from(alt_b).max(1), u128::from(alt_t).max(1));
    wb * sb * at + wt * st * ab >= (wb + wt) * ab * at
}

impl BankPlan {
    pub(super) fn build(
        func: &VmirFunction,
        vcfg: &VmirCfg,
        liveness: &VmirLiveness,
        eff_block_w: &[u64],
        uf: &mut UnionFind,
    ) -> Self {
        let nb = func.blocks.len();
        let nv = func.vregs.len();
        let mut edge_weights: HashMap<(usize, usize), u64> = HashMap::new();
        let mut hard_main_anchor_w: HashMap<usize, u64> = HashMap::new();
        let mut clean_call_anchor_w: HashMap<usize, u64> = HashMap::new();
        let mut first_gprs: Vec<SmallGprs> = vec![([VReg(0); 3], 0); nb];
        let mut last_gprs: Vec<SmallGprs> = vec![([VReg(0); 3], 0); nb];
        let mut mov8_edges: Vec<Vec<(usize, u64, bool)>> = vec![Vec::new(); nv];

        for (bi, bb) in func.blocks.iter().enumerate() {
            let bw = eff_block_w[bi];
            let mut live = liveness.live_out[bi].clone();
            bb.term.for_each_def(|d| {
                live.remove(d.0 as usize);
            });
            bb.term.for_each_use(|u| {
                live.insert(u.0 as usize);
            });
            for inst in bb.insts.iter().rev() {
                if let VmirInst::Mov8 { dst, src } = *inst {
                    let rd = uf.find(dst.0 as usize);
                    let rs = uf.find(src.0 as usize);
                    if rd != rs {
                        let a_live = live.iter().any(|vi| {
                            vi != dst.0 as usize
                                && matches!(
                                    func.vregs[vi].class,
                                    RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
                                )
                        });
                        mov8_edges[rd].push((rs, bw, a_live));
                        mov8_edges[rs].push((rd, bw, a_live));
                    }
                }
                inst.for_each_def(|d| {
                    live.remove(d.0 as usize);
                });
                inst.for_each_use(|u| {
                    live.insert(u.0 as usize);
                });
            }
        }

        let mut max_use_depth: HashMap<usize, u32> = HashMap::new();
        let mut max_carried_depth: HashMap<usize, u32> = HashMap::new();
        let mut max_carried_pressure: HashMap<usize, u32> = HashMap::new();

        // Entry params reside at depth 0 and anchor Main-bank ABI values.
        for &(v, loc) in &func.entry_params {
            let rv = uf.find(v.0 as usize);
            max_use_depth.entry(rv).or_insert(0);
            if loc.gpr_bank() == Some(RegBank::Main) {
                *hard_main_anchor_w.entry(rv).or_insert(0) += 1;
            }
        }

        for &bi in &vcfg.rpo {
            let bb = &func.blocks[bi];
            let depth = vcfg.loop_depth[bi];
            let w = vcfg.block_weight(bi).min(1000);

            // Track touched vregs in this block for both loop-depth profiling and inner pressure.
            let mut bb_touched = BitSet::new(nv);
            let mut prev_gprs: SmallGprs = ([VReg(0); 3], 0);
            let mut prev_anchor = if bi == 0 {
                MainAnchorKind::Hard
            } else {
                MainAnchorKind::None
            };

            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    let vi = v.0 as usize;
                    bb_touched.insert(vi);
                    let r = uf.find(vi);
                    max_use_depth
                        .entry(r)
                        .and_modify(|d| *d = (*d).max(depth))
                        .or_insert(depth);
                });
                inst.for_each_def(|v| {
                    let vi = v.0 as usize;
                    bb_touched.insert(vi);
                    let r = uf.find(vi);
                    max_use_depth
                        .entry(r)
                        .and_modify(|d| *d = (*d).max(depth))
                        .or_insert(depth);
                });

                let anchor_kind = inst_main_anchor_kind(func, inst);
                if anchor_kind != MainAnchorKind::None {
                    let target_map = match anchor_kind {
                        MainAnchorKind::Hard => &mut hard_main_anchor_w,
                        MainAnchorKind::ShadowCleanCall => &mut clean_call_anchor_w,
                        MainAnchorKind::None => unreachable!(),
                    };
                    for &u in &prev_gprs.0[..prev_gprs.1] {
                        let ru = uf.find(u.0 as usize);
                        *target_map.entry(ru).or_insert(0) =
                            target_map.get(&ru).copied().unwrap_or(0).saturating_add(w);
                    }
                    prev_gprs = ([VReg(0); 3], 0);
                    prev_anchor = anchor_kind;
                    continue;
                }

                let cur_gprs = inst_gpr_vregs(func, inst);
                if cur_gprs.1 == 0 {
                    // Bank-agnostic instruction (e.g. `A`-only ALU or `Shared` index op): keep
                    // `prev_gprs` intact so surrounding GPR ops still see temporal cohesion.
                    continue;
                }
                if first_gprs[bi].1 == 0 {
                    first_gprs[bi] = cur_gprs;
                }
                if prev_anchor != MainAnchorKind::None {
                    let target_map = match prev_anchor {
                        MainAnchorKind::Hard => &mut hard_main_anchor_w,
                        MainAnchorKind::ShadowCleanCall => &mut clean_call_anchor_w,
                        MainAnchorKind::None => unreachable!(),
                    };
                    for &v in &cur_gprs.0[..cur_gprs.1] {
                        let rv = uf.find(v.0 as usize);
                        *target_map.entry(rv).or_insert(0) =
                            target_map.get(&rv).copied().unwrap_or(0).saturating_add(w);
                    }
                }
                for &u in &prev_gprs.0[..prev_gprs.1] {
                    let ru = uf.find(u.0 as usize);
                    for &v in &cur_gprs.0[..cur_gprs.1] {
                        let rv = uf.find(v.0 as usize);
                        if ru != rv {
                            let key = if ru < rv { (ru, rv) } else { (rv, ru) };
                            let entry = edge_weights.entry(key).or_insert(0);
                            *entry = entry.saturating_add(w);
                        }
                    }
                }
                prev_gprs = cur_gprs;
                prev_anchor = MainAnchorKind::None;
            }

            // Terminator effects on loop depth, temporal chain, and Main anchors.
            bb.term.for_each_use(|v| {
                let vi = v.0 as usize;
                bb_touched.insert(vi);
                let r = uf.find(vi);
                max_use_depth
                    .entry(r)
                    .and_modify(|d| *d = (*d).max(depth))
                    .or_insert(depth);
            });
            bb.term.for_each_def(|v| {
                let vi = v.0 as usize;
                bb_touched.insert(vi);
                let r = uf.find(vi);
                max_use_depth
                    .entry(r)
                    .and_modify(|d| *d = (*d).max(depth))
                    .or_insert(depth);
            });
            match bb.term {
                VmirTerm::Djnz { counter_in, .. } => {
                    let mut cur: SmallGprs = ([VReg(0); 3], 0);
                    push_unique_vreg(&mut cur, counter_in);
                    if first_gprs[bi].1 == 0 {
                        first_gprs[bi] = cur;
                    }
                    let rc = uf.find(counter_in.0 as usize);
                    for &u in &prev_gprs.0[..prev_gprs.1] {
                        let ru = uf.find(u.0 as usize);
                        if ru != rc {
                            let key = if ru < rc { (ru, rc) } else { (rc, ru) };
                            let entry = edge_weights.entry(key).or_insert(0);
                            *entry = entry.saturating_add(w);
                        }
                    }
                    prev_gprs = cur;
                }
                VmirTerm::Ret { .. } | VmirTerm::Reti => {
                    for &u in &prev_gprs.0[..prev_gprs.1] {
                        let ru = uf.find(u.0 as usize);
                        *hard_main_anchor_w.entry(ru).or_insert(0) = hard_main_anchor_w
                            .get(&ru)
                            .copied()
                            .unwrap_or(0)
                            .saturating_add(w);
                    }
                    prev_gprs = ([VReg(0); 3], 0);
                }
                _ => {}
            }
            last_gprs[bi] = prev_gprs;

            // Inner-loop passive-carrier detection: measure total GPR byte-slot demand in `bi`
            // (live-in union touched) and mark bundles live-through without any use/def in `bi`.
            if depth > 0 {
                let mut seen_roots: HashSet<usize> = HashSet::new();
                let mut gpr_byte_slots = 0u32;
                for vi in liveness.live_in[bi].iter() {
                    let r = uf.find(vi);
                    if seen_roots.insert(r) {
                        gpr_byte_slots += vreg_gpr_byte_slots(func, vi);
                    }
                }
                for vi in bb_touched.iter() {
                    let r = uf.find(vi);
                    if seen_roots.insert(r) {
                        gpr_byte_slots += vreg_gpr_byte_slots(func, vi);
                    }
                }
                if gpr_byte_slots > MAIN_GPR_BYTE_SLOTS {
                    for vi in liveness.live_in[bi].iter() {
                        if liveness.live_out[bi].contains(vi) && !bb_touched.contains(vi) {
                            let r = uf.find(vi);
                            max_carried_depth
                                .entry(r)
                                .and_modify(|d| *d = (*d).max(depth))
                                .or_insert(depth);
                            max_carried_pressure
                                .entry(r)
                                .and_modify(|p| *p = (*p).max(gpr_byte_slots))
                                .or_insert(gpr_byte_slots);
                        }
                    }
                }
            }
        }

        // Connect last GPR ops of a loop block to first GPR ops of intra-loop / header successors
        // so back-edges preserve bank continuity across loop iterations.
        for &bi in &vcfg.rpo {
            let src_gprs = last_gprs[bi];
            if src_gprs.1 == 0 {
                continue;
            }
            let d_bi = vcfg.loop_depth[bi];
            let w = vcfg.block_weight(bi).min(1000);
            for &si in &vcfg.succs[bi] {
                if vcfg.loop_depth[si] == 0 || d_bi < vcfg.loop_depth[si] {
                    continue;
                }
                let dst_gprs = first_gprs[si];
                for &u in &src_gprs.0[..src_gprs.1] {
                    let ru = uf.find(u.0 as usize);
                    for &v in &dst_gprs.0[..dst_gprs.1] {
                        let rv = uf.find(v.0 as usize);
                        if ru != rv {
                            let key = if ru < rv { (ru, rv) } else { (rv, ru) };
                            let entry = edge_weights.entry(key).or_insert(0);
                            *entry = entry.saturating_add(w);
                        }
                    }
                }
            }
        }

        let mut temporal_gpr_aff: HashMap<usize, Vec<(usize, u64)>> = HashMap::new();
        for ((a, b), w) in edge_weights {
            temporal_gpr_aff.entry(a).or_default().push((b, w));
            temporal_gpr_aff.entry(b).or_default().push((a, w));
        }
        for list in temporal_gpr_aff.values_mut() {
            list.sort_unstable_by_key(|&(n, _)| n);
        }

        let mut outer_carried_shadow = HashSet::new();
        for (&r, &cdepth) in &max_carried_depth {
            let udepth = max_use_depth.get(&r).copied().unwrap_or(0);
            let pressure = max_carried_pressure.get(&r).copied().unwrap_or(0);
            if cdepth > udepth && pressure > MAIN_GPR_BYTE_SLOTS {
                outer_carried_shadow.insert(r);
            }
        }

        // Shadow-clean calls (`clobbers & SHADOW_ALL == 0`, e.g. `__aun_mul16`) preserve Alt
        // registers completely; do not let them penalize outer-loop-carried values parked in Alt.
        let mut main_anchor_w = hard_main_anchor_w;
        for (r, cw) in clean_call_anchor_w {
            if !outer_carried_shadow.contains(&r) {
                let entry = main_anchor_w.entry(r).or_insert(0);
                *entry = entry.saturating_add(cw);
            }
        }

        Self {
            temporal_gpr_aff,
            main_anchor_w,
            outer_carried_shadow,
            mov8_edges,
        }
    }

    /// Returns `true` when assigning `cand` (a shadow register) to `prof` costs more in Z80
    /// cross-bank moves / `exx` / `ex af, af'` switches than letting `allocate_vregs` handle the
    /// bundle on the Main bank (via rematerialization, `stack_split`, or RAM spill).
    pub(super) fn vetoes_shadow_cand(
        &self,
        prof: &ShadowBundleProfile,
        cand: PhysLoc,
        root_color: &[Option<PhysLoc>],
        copy_aff: &[Vec<(usize, u64)>],
        bank_aff: &[Vec<(usize, u64)>],
        mov16_edges: &[Vec<(usize, u64, u32, bool)>],
    ) -> bool {
        let r = prof.root;
        if matches!(prof.class, RegClass::Fixed8(_) | RegClass::Fixed16(_)) {
            return false;
        }
        let is_outer_carried = self.outer_carried_shadow.contains(&r);

        // 1. Shadow accumulator `A'`: no direct `A <-> A'` move on Z80, and `ex af, af'` flips F.
        if cand == PhysLoc::Reg8(PhysReg8::AAlt) {
            if matches!(prof.class, RegClass::Acc8) {
                return false;
            }
            if copy_aff[r].iter().any(|&(n, w)| {
                w >= 10
                    && root_color[n].is_some_and(|l| {
                        matches!(
                            l,
                            PhysLoc::Reg8(
                                PhysReg8::A
                                    | PhysReg8::B
                                    | PhysReg8::C
                                    | PhysReg8::D
                                    | PhysReg8::E
                                    | PhysReg8::H
                                    | PhysReg8::L
                            )
                        )
                    })
            }) {
                return true;
            }
            if is_outer_carried {
                return false;
            }
            if prof.remat && prof.max_depth == 0 {
                return true;
            }
            let mut cross_cnt = 0u32;
            let mut gpr_cross_cnt = 0u32;
            for &(n, _, _) in &self.mov8_edges[r] {
                match root_color[n] {
                    Some(PhysLoc::Reg8(
                        PhysReg8::B
                        | PhysReg8::C
                        | PhysReg8::D
                        | PhysReg8::E
                        | PhysReg8::H
                        | PhysReg8::L,
                    )) => {
                        cross_cnt = cross_cnt.saturating_add(1);
                        gpr_cross_cnt = gpr_cross_cnt.saturating_add(1);
                    }
                    Some(PhysLoc::Reg8(PhysReg8::A)) => {
                        cross_cnt = cross_cnt.saturating_add(1);
                    }
                    _ => {}
                }
            }
            if cross_cnt > 0 {
                // Depth-0 call bridges: always veto Main-GPR <-> `A'` moves, and veto short
                // single-call `A` bridges (`access_cnt <= 3`, where `push af; call; pop af` = 2B
                // beats `ex af, af'` pairs), while keeping multi-call `A <-> A'` bridges eligible.
                if prof.main_gpr_clobbered
                    && prof.max_depth == 0
                    && (gpr_cross_cnt > 0 || prof.access_cnt <= 3)
                {
                    return true;
                }
                if prof.size_mode
                    && cross_cnt.saturating_mul(4) >= prof.access_cnt.saturating_mul(3)
                {
                    return true;
                }
            }
            return false;
        }

        let has_alt_nb = copy_aff[r]
            .iter()
            .chain(bank_aff[r].iter())
            .chain(
                self.temporal_gpr_aff
                    .get(&r)
                    .map(Vec::as_slice)
                    .unwrap_or(&[])
                    .iter(),
            )
            .any(|&(n, _)| root_color[n].and_then(|l| l.gpr_bank()) == Some(RegBank::Alt));

        // 2. 16-bit Shadow GPRs (`BC'` / `DE'` / `HL'`):
        //    Cross-bank Main GPR <-> Alt GPR `Mov16` or uncoalesced 2-address tied copy
        //    (`push rr; exx; pop rr'; exx`) costs 4B / 29T vs RAM spill (`ld (nn), hl` /
        //    `ld (nn), de`) ~3-4B / 16-20T, `stack_split` (`push rr; pop rr`) 2B / 21T, and
        //    rematerialization (`ld rr, nn`) 3B / 10T. `IX`/`IY` copies already pay 25T in Main
        //    and are not counted as Main GPR bank.
        if matches!(
            cand,
            PhysLoc::Reg16(PhysReg16::BCAlt | PhysReg16::DEAlt | PhysReg16::HLAlt)
        ) {
            let mut copy_cross_w = 0u64;
            for &(n, w) in &copy_aff[r] {
                if root_color[n].and_then(|l| l.gpr_bank()) == Some(RegBank::Main) {
                    copy_cross_w = copy_cross_w.saturating_add(w);
                }
            }
            let mut cross_w = 0u64;
            let mut cross_cnt = 0u32;
            let mut idx_mov_w = 0u64;
            let mut idx_mov_cnt = 0u32;
            for &(n, w, _, _) in &mov16_edges[r] {
                if let Some(nloc) = root_color[n] {
                    if nloc.gpr_bank() == Some(RegBank::Main) {
                        cross_w = cross_w.saturating_add(w);
                        cross_cnt = cross_cnt.saturating_add(1);
                    } else if matches!(nloc, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) {
                        idx_mov_w = idx_mov_w.saturating_add(w);
                        idx_mov_cnt = idx_mov_cnt.saturating_add(1);
                    }
                }
            }
            let direct_w = prof
                .weight
                .saturating_sub(cross_w)
                .saturating_sub(idx_mov_w);
            let direct_cnt = prof
                .access_cnt
                .saturating_sub(cross_cnt)
                .saturating_sub(idx_mov_cnt);

            // Catch loop-weighted cross-bank copies including uncoalesced 2-address tied pairs
            // (`SbcHl`/`Add16`/`AdcHl`) before `is_outer_carried` bypasses.
            if copy_cross_w > 0
                && copy_cross_w.saturating_mul(29) > prof.weight.max(1).saturating_mul(16)
            {
                return true;
            }
            // Only bypass the cross-bank-vs-RAM cost model for outer-loop values (`max_depth > 0`)
            // carried across a deeper inner loop: a depth-0 value accessed only outside all loops
            // has 0 inner-loop instructions in both Alt and RAM, so it must still beat RAM cost.
            if is_outer_carried && prof.max_depth > 0 {
                return cross_w > 0 && direct_w == 0;
            }
            // Rematerializable 16-bit constants (`ld rr, nn`: 3B / 10T) beat cross-bank Mov16
            // (4B / 29T) at every depth, and beat isolated depth-0 `exx` transitions.
            if prof.remat && (copy_cross_w > 0 || (prof.max_depth == 0 && !has_alt_nb)) {
                return true;
            }
            // Rematerializable `LoadMem16` has zero spill-store cost (the def is deleted on spill
            // and re-emitted directly as `ld rr, (nn)` = 3-4B / 16-20T at each use), strictly
            // beating `ld rr', (nn)` + cross-bank `exx; push; exx; pop` (4B / 29T) whenever there
            // are no direct Alt uses (`direct_cnt <= 1`, i.e. only the load def itself).
            if prof.remat_load_mem16 && cross_cnt > 0 && direct_cnt <= 1 {
                return true;
            }
            if prof.single_use_load_mem16
                && (copy_cross_w > 0 || (prof.max_depth == 0 && !has_alt_nb))
            {
                return true;
            }
            if cross_w > 0 {
                // Pure copy-only depth-0 call bridges (`push rr; pop rr` = 2B / 21T) beat two
                // cross-bank 16-bit moves (`2 * (4B / 29T)` = 8B / 58T).
                if prof.main_gpr_clobbered
                    && prof.max_depth == 0
                    && cross_cnt >= 2
                    && cross_cnt >= prof.access_cnt
                {
                    return true;
                }
                let direct_op_b = if has_alt_nb { 1u32 } else { 3u32 };
                let direct_op_t = if has_alt_nb { 6u64 } else { 14u64 };
                let idx_sh_b = if has_alt_nb { 3u32 } else { 4u32 };
                let idx_sh_t = if has_alt_nb { 25u64 } else { 29u64 };
                let sh_b = cross_cnt
                    .saturating_mul(4)
                    .saturating_add(idx_mov_cnt.saturating_mul(idx_sh_b))
                    .saturating_add(direct_cnt.saturating_mul(direct_op_b));
                let sh_t = cross_w
                    .saturating_mul(29)
                    .saturating_add(idx_mov_w.saturating_mul(idx_sh_t))
                    .saturating_add(direct_w.saturating_mul(direct_op_t));
                let (ram_direct_b, ram_direct_t) = if cand == PhysLoc::Reg16(PhysReg16::HLAlt) {
                    // `ld hl, (nn)` / `ld (nn), hl` has no ED prefix (3B / 16T).
                    (3u32, 16u64)
                } else {
                    (4u32, 22u64)
                };
                let ram_b = cross_cnt
                    .saturating_mul(3)
                    .saturating_add(idx_mov_cnt.saturating_mul(4))
                    .saturating_add(direct_cnt.saturating_mul(ram_direct_b));
                let ram_t = cross_w
                    .saturating_mul(16)
                    .saturating_add(idx_mov_w.saturating_mul(20))
                    .saturating_add(direct_w.saturating_mul(ram_direct_t));
                if shadow_loses_cost(sh_b, sh_t, ram_b, ram_t, prof.size_mode) {
                    return true;
                }
            }
            return false;
        }

        // 3. 8-bit Shadow GPRs (`B'` / `C'` / `D'` / `E'` / `H'` / `L'`):
        //    - Cross-bank GPR<->GPR `Mov8` with `A` live: 6B / 41T (`push af; ld a,r; exx; ld r',a; exx; pop af`)
        //    - Cross-bank GPR<->GPR `Mov8` with `A` dead: 4B / 16T (`ld a,r; exx; ld r',a; exx`)
        //    - `A` <-> Alt GPR or direct Alt op: 1B / 4T (batched) or 3B / 12T (isolated `exx...exx`)
        //    vs RAM spill (4B / 17T for GPR copy or op, 3B / 13T for A-load/store)
        //    and `stack_split` (2B / 21T per call bracket when crossing Main-clobbering calls).
        if matches!(
            cand,
            PhysLoc::Reg8(
                PhysReg8::BAlt
                    | PhysReg8::CAlt
                    | PhysReg8::DAlt
                    | PhysReg8::EAlt
                    | PhysReg8::HAlt
                    | PhysReg8::LAlt
            )
        ) {
            let mut c_live_w = 0u64;
            let mut c_dead_w = 0u64;
            let mut a_mov_w = 0u64;
            let mut c_live_cnt = 0u32;
            let mut c_dead_cnt = 0u32;
            let mut a_mov_cnt = 0u32;
            for &(n, w, a_live) in &self.mov8_edges[r] {
                match root_color[n] {
                    Some(PhysLoc::Reg8(
                        PhysReg8::B
                        | PhysReg8::C
                        | PhysReg8::D
                        | PhysReg8::E
                        | PhysReg8::H
                        | PhysReg8::L,
                    )) => {
                        if a_live {
                            c_live_w = c_live_w.saturating_add(w);
                            c_live_cnt = c_live_cnt.saturating_add(1);
                        } else {
                            c_dead_w = c_dead_w.saturating_add(w);
                            c_dead_cnt = c_dead_cnt.saturating_add(1);
                        }
                    }
                    Some(PhysLoc::Reg8(PhysReg8::A)) => {
                        a_mov_w = a_mov_w.saturating_add(w);
                        a_mov_cnt = a_mov_cnt.saturating_add(1);
                    }
                    _ => {}
                }
            }
            let cross_w = c_live_w.saturating_add(c_dead_w);
            let cross_cnt = c_live_cnt.saturating_add(c_dead_cnt);
            let non_mov_w = prof.weight.saturating_sub(cross_w.saturating_add(a_mov_w));
            let non_mov_cnt = prof
                .access_cnt
                .saturating_sub(cross_cnt.saturating_add(a_mov_cnt));

            if is_outer_carried {
                return cross_w > 0 && a_mov_w == 0 && non_mov_w == 0;
            }
            // Rematerializable 8-bit constants (`ld r, imm8`: 2B / 7T) beat cross-bank copies
            // and isolated depth-0 `exx` transitions.
            if prof.remat && (cross_w > 0 || (prof.max_depth == 0 && !has_alt_nb)) {
                return true;
            }

            let op_b = if has_alt_nb { 1u32 } else { 3u32 };
            let op_t = if has_alt_nb { 4u64 } else { 12u64 };
            let sh_b = c_live_cnt
                .saturating_mul(6)
                .saturating_add(c_dead_cnt.saturating_mul(4))
                .saturating_add(a_mov_cnt.saturating_add(non_mov_cnt).saturating_mul(op_b));
            let sh_t = c_live_w
                .saturating_mul(41)
                .saturating_add(c_dead_w.saturating_mul(16))
                .saturating_add(a_mov_w.saturating_add(non_mov_w).saturating_mul(op_t));

            // Call-crossing values whose traffic is dominated by Main-GPR copies (e.g. parameter
            // bridges across consecutive calls) can be parked on the stack (`push/pop`: 2B / 21T)
            // while staying in their Main ABI register with zero cross-bank copies. Do not apply
            // this to loop-active variables that only have a one-time depth-0 entry copy and do
            // most of their work directly in Alt.
            if prof.main_gpr_clobbered && !matches!(prof.class, RegClass::B8) {
                let depth_w = 10u64.pow(prof.max_depth.min(3));
                let split_b = 2u32.saturating_add(a_mov_cnt).saturating_add(non_mov_cnt);
                let split_t = 21u64
                    .saturating_mul(depth_w)
                    .saturating_add(a_mov_w.saturating_add(non_mov_w).saturating_mul(4));
                if cross_cnt >= 2 && cross_w >= a_mov_w.saturating_add(non_mov_w) {
                    if shadow_loses_cost(sh_b, sh_t, split_b, split_t, prof.size_mode) {
                        return true;
                    }
                } else if prof.size_mode
                    && prof.max_depth == 0
                    && !has_alt_nb
                    && non_mov_cnt == 0
                    && a_mov_cnt >= 2
                    && shadow_loses_cost(sh_b, sh_t, split_b, split_t, true)
                {
                    return true;
                }
            }

            // General comparison against static RAM spill under the same `(wb, wt)` objective
            // as `cost.rs::is_cheaper`.
            let ram_b = cross_cnt
                .saturating_mul(4)
                .saturating_add(a_mov_cnt.saturating_mul(3))
                .saturating_add(non_mov_cnt.saturating_mul(4));
            let ram_t = cross_w
                .saturating_mul(17)
                .saturating_add(a_mov_w.saturating_mul(13))
                .saturating_add(non_mov_w.saturating_mul(17));
            if shadow_loses_cost(sh_b, sh_t, ram_b, ram_t, prof.size_mode) {
                return true;
            }
            if prof.size_mode && prof.max_depth == 0 && sh_b >= ram_b {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vetoes_depth0_outer_carried_16bit_with_idx_and_main_copies() {
        let mut plan = BankPlan::default();
        plan.outer_carried_shadow.insert(0);
        let root_color = vec![
            None,
            Some(PhysLoc::Reg16(PhysReg16::BC)),
            Some(PhysLoc::Reg16(PhysReg16::IX)),
            Some(PhysLoc::Reg16(PhysReg16::HL)),
        ];
        let copy_aff = vec![vec![(1, 1), (3, 1)], vec![], vec![], vec![]];
        let bank_aff = vec![vec![]; 4];
        let mov16_edges = vec![
            vec![(1, 1, 0, false), (2, 1, 0, true), (3, 1, 0, true)],
            vec![],
            vec![],
            vec![],
        ];
        let depth0_prof = ShadowBundleProfile {
            root: 0,
            class: RegClass::Any16,
            weight: 3,
            access_cnt: 3,
            max_depth: 0,
            remat: false,
            remat_load_mem16: false,
            single_use_load_mem16: false,
            main_gpr_clobbered: true,
            size_mode: true,
        };
        assert!(plan.vetoes_shadow_cand(
            &depth0_prof,
            PhysLoc::Reg16(PhysReg16::DEAlt),
            &root_color,
            &copy_aff,
            &bank_aff,
            &mov16_edges,
        ));

        // Same outer-carried bundle with direct outer-loop Alt ops (`max_depth > 0`) stays allowed.
        let depth1_prof = ShadowBundleProfile {
            weight: 40,
            access_cnt: 5,
            max_depth: 1,
            ..depth0_prof
        };
        assert!(!plan.vetoes_shadow_cand(
            &depth1_prof,
            PhysLoc::Reg16(PhysReg16::DEAlt),
            &root_color,
            &copy_aff,
            &bank_aff,
            &mov16_edges,
        ));
    }

    #[test]
    fn vetoes_multi_use_remat_load_mem16_with_only_cross_bank_uses() {
        let plan = BankPlan::default();
        let root_color = vec![
            None,
            Some(PhysLoc::Reg16(PhysReg16::DE)),
            Some(PhysLoc::Reg16(PhysReg16::HL)),
        ];
        let copy_aff = vec![vec![(1, 1), (2, 1)], vec![], vec![]];
        let bank_aff = vec![vec![]; 3];
        let mov16_edges = vec![vec![(1, 1, 0, true), (2, 1, 0, true)], vec![], vec![]];
        let prof = ShadowBundleProfile {
            root: 0,
            class: RegClass::Any16,
            weight: 3,
            access_cnt: 3, // 1 LoadMem16 def + 2 cross-bank Main uses
            max_depth: 0,
            remat: false,
            remat_load_mem16: true,
            single_use_load_mem16: false,
            main_gpr_clobbered: true,
            size_mode: true,
        };
        assert!(plan.vetoes_shadow_cand(
            &prof,
            PhysLoc::Reg16(PhysReg16::DEAlt),
            &root_color,
            &copy_aff,
            &bank_aff,
            &mov16_edges,
        ));
    }
}
