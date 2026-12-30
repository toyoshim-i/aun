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

impl BankPlan {
    pub(super) fn build(
        func: &VmirFunction,
        vcfg: &VmirCfg,
        liveness: &VmirLiveness,
        uf: &mut UnionFind,
    ) -> Self {
        let nb = func.blocks.len();
        let nv = func.vregs.len();
        let mut edge_weights: HashMap<(usize, usize), u64> = HashMap::new();
        let mut hard_main_anchor_w: HashMap<usize, u64> = HashMap::new();
        let mut clean_call_anchor_w: HashMap<usize, u64> = HashMap::new();
        let mut first_gprs: Vec<SmallGprs> = vec![([VReg(0); 3], 0); nb];
        let mut last_gprs: Vec<SmallGprs> = vec![([VReg(0); 3], 0); nb];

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
        }
    }
}
