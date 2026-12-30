//! Unified Z80 priority graph-coloring register allocator on [`VmirFunction`].
//!
//! Allocates virtual registers across a single unified pool (`A, B, C, D, E, H, L, BC, DE, HL,
//! IX, IY` plus opt-in shadow registers enabled in Phase 4.4.3c) with:
//! - ABI & two-address pre-normalization (guaranteeing zero clobbered sources),
//! - Hard-tied coalescing + conservative soft copy coalescing + `PairSplit`/`PairJoin` half affinity,
//! - Sub-register interference tracking via 16-bit [`RegMask`],
//! - Cheap rematerialization (`Const8`/`Const16`/`FrameAddr`) before allocating RAM spill slots,
//! - `A`-busy aware 8-bit spill rewriting (`Alu8` direct `(hl)` folding + `FrameAddr`/`LoadInd8`),
//! - Post-allocation redundant copy elimination and exact 16-bit clobber computation.

mod bank_plan;
mod color;
mod normalize;
mod spill;

use super::liveness::{InterferenceGraph, VmirCfg, VmirLiveness};
use super::*;
use crate::features::Z80FeatureSet;
use color::color_graph;
use normalize::{
    enforce_inst_operand_classes, normalize_abi_boundaries, normalize_two_address_ops,
};
use spill::rewrite_spills;

/// Target capability & shadow-bank policy controlling [`allocate_vregs`].
#[derive(Debug, Clone, Copy)]
pub struct RegAllocConfig {
    /// `true` when `IX`/`IY` exist (`false` on `z80(sm83)`).
    pub has_index_regs: bool,
    /// `true` when `IX` is completely forbidden (e.g. target `reserved_regs(IX)`).
    pub reserved_ix: bool,
    /// `true` when `IX` is callee-saved: allocator may use `IX`, and lowering emits
    /// `push ix` / `pop ix` whenever `IX` is actually modified.
    pub save_ix_if_used: bool,
    /// `true` when `IY` is reserved by target `reserved_regs(IY)` or callers.
    pub reserved_iy: bool,
    /// `true` when `IY` is callee-saved: allocator may use `IY`, and lowering emits
    /// `push iy` / `pop iy` whenever `IY` is actually modified.
    pub save_iy_if_used: bool,
    /// Shadow registers permitted for allocation (`RegMask::NONE` in default / `--no-shadow-regs`).
    pub allowed_shadow_mask: RegMask,
}

impl RegAllocConfig {
    /// Standard Z80 main-bank-only configuration (zero shadow registers).
    pub const fn main_only(has_index_regs: bool, reserved_iy: bool) -> Self {
        Self {
            has_index_regs,
            reserved_ix: false,
            save_ix_if_used: false,
            reserved_iy,
            save_iy_if_used: false,
            allowed_shadow_mask: RegMask::NONE,
        }
    }

    /// Derives allocator capabilities from resolved [`Z80FeatureSet`] and reserved index flags.
    pub fn from_features(features: Z80FeatureSet, reserved_ix: bool, reserved_iy: bool) -> Self {
        let eff_shadow = if features.has_shadow_regs && !features.has_using_shadow_isr {
            features.allowed_shadow_mask
        } else {
            RegMask::NONE
        };
        Self {
            has_index_regs: features.has_index_regs,
            reserved_ix,
            save_ix_if_used: false,
            reserved_iy,
            save_iy_if_used: false,
            allowed_shadow_mask: eff_shadow,
        }
    }

    /// Derives allocator capabilities for a specific `func`, honoring per-function `#[allow_regs(...)]`
    /// and callee-saved `IX` preservation (`must_preserve_ix`) without banning `IX`.
    pub fn from_features_for_fn(
        features: Z80FeatureSet,
        func: &aun_ir::IrFunction,
        ix_reserved_by_target: bool,
        must_preserve_ix: bool,
        reserved_iy: bool,
    ) -> Self {
        Self {
            has_index_regs: features.has_index_regs,
            reserved_ix: ix_reserved_by_target,
            save_ix_if_used: !ix_reserved_by_target && must_preserve_ix && features.has_index_regs,
            reserved_iy,
            save_iy_if_used: !reserved_iy && features.has_index_regs,
            allowed_shadow_mask: features.fn_allowed_shadow_mask(func),
        }
    }
}

/// Diagnostic counters reported by [`allocate_vregs`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RegAllocStats {
    pub iterations: u32,
    pub spills: u32,
    pub remats: u32,
    pub coalesced_bundles: u32,
    pub eliminated_moves: u32,
    pub shadow_assigned: u32,
}

/// Runs unified register allocation on `func`, mutating it in-place (two-address normalization,
/// spill/remat rewrites, redundant move elimination, `allocated` map, and `clobber_mask`).
pub fn allocate_vregs(
    func: &mut VmirFunction,
    cfg: &RegAllocConfig,
) -> Result<RegAllocStats, String> {
    if func.blocks.is_empty() {
        return Ok(RegAllocStats::default());
    }
    if let Err(errs) = verify::verify_vmir(func, false) {
        return Err(format!(
            "pre-regalloc VMIR verification failed for `{}`:\n{}",
            func.name,
            errs.join("\n")
        ));
    }

    let mut stats = RegAllocStats::default();
    let has_cond_ret = func
        .blocks
        .iter()
        .any(|bb| matches!(bb.term, VmirTerm::Ret { cond: Some(_), .. }));
    let eff_cfg = if has_cond_ret && (cfg.save_ix_if_used || cfg.save_iy_if_used) {
        RegAllocConfig {
            reserved_ix: cfg.reserved_ix || cfg.save_ix_if_used,
            save_ix_if_used: false,
            reserved_iy: cfg.reserved_iy || cfg.save_iy_if_used,
            save_iy_if_used: false,
            ..*cfg
        }
    } else {
        *cfg
    };
    let cfg = &eff_cfg;
    normalize_abi_boundaries(func);
    let vcfg = VmirCfg::build(func);
    eliminate_dead_pure_defs(func, &vcfg);

    // Hard memory & iteration guardrails: bound the `SparseAdj` interference graph so
    // pathological spill graphs fail fast in <1ms and bounded RAM instead of growing unboundedly.
    const MAX_ITERS: u32 = 32;
    const MAX_VREGS: usize = 2048;
    let vreg_budget = (func.vregs.len().saturating_mul(6) + 256).min(MAX_VREGS);
    let mut last_spilled: Vec<VReg> = Vec::new();
    let mut offload_budget: u32 = 4;
    for iter in 0..MAX_ITERS {
        stats.iterations = iter + 1;
        enforce_inst_operand_classes(func, cfg);
        normalize_two_address_ops(func, cfg);
        if func.vregs.len() > vreg_budget {
            return Err(format!(
                "VMIR register allocation exceeded vreg budget ({} > {vreg_budget}) in `{}` at iter {}",
                func.vregs.len(),
                func.name,
                iter + 1
            ));
        }

        let liveness = VmirLiveness::compute(func, &vcfg);
        let graph = InterferenceGraph::build(func, &vcfg, &liveness);

        let (coloring, spilled, coalesced) = color_graph(func, &vcfg, &liveness, &graph, cfg)?;
        stats.coalesced_bundles = coalesced;

        if spilled.is_empty() {
            func.allocated = coloring;
            stats.eliminated_moves = eliminate_redundant_moves(func);
            stats.shadow_assigned = func
                .allocated
                .values()
                .filter(|loc| loc.mask().intersects(RegMask::SHADOW_ALL))
                .count() as u32;
            func.clobber_mask = func.compute_allocated_clobbers();
            if !func.is_isr && cfg.save_ix_if_used && func.clobber_mask.contains(RegMask::IX) {
                func.save_ix = true;
                func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IX.0);
            } else {
                func.save_ix = false;
            }
            if !func.is_isr && cfg.save_iy_if_used && func.clobber_mask.contains(RegMask::IY) {
                func.save_iy = true;
                func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IY.0);
            } else {
                func.save_iy = false;
            }
            if let Err(errs) = verify::verify_vmir(func, true) {
                return Err(format!(
                    "post-regalloc VMIR verification failed for `{}`:\n{}",
                    func.name,
                    errs.join("\n")
                ));
            }
            return Ok(stats);
        }

        if offload_budget > 0
            && try_offload_ptr_to_index_for_spill(func, &vcfg, &liveness, &graph, &spilled, cfg)
        {
            offload_budget -= 1;
            continue;
        }

        last_spilled = spilled.clone();
        rewrite_spills(func, &vcfg, &liveness, &spilled, &mut stats)?;
        eliminate_dead_pure_defs(func, &vcfg);
    }

    let detail: Vec<String> = last_spilled
        .iter()
        .take(8)
        .map(|v| format!("{v:?}({:?})", func.vregs[v.0 as usize].class))
        .collect();
    Err(format!(
        "VMIR register allocation exceeded {MAX_ITERS} spill iterations in `{}` (vregs={}, last_spilled=[{}])",
        func.name,
        func.vregs.len(),
        detail.join(", ")
    ))
}

pub(super) fn is_acc_class(c: RegClass) -> bool {
    matches!(
        c,
        RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
    )
}

pub(super) fn fixed_class_for(loc: PhysLoc) -> Option<RegClass> {
    match loc {
        PhysLoc::Reg8(r) => Some(RegClass::Fixed8(r)),
        PhysLoc::Reg16(r) => Some(RegClass::Fixed16(r)),
        PhysLoc::Frame(_) => None,
    }
}

/// Stack-allocated list of candidate physical locations (max 14 for `RegClass::Any8`),
/// eliminating heap allocations in hot coalescing and coloring loops.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PhysLocCandidates {
    buf: [PhysLoc; 14],
    len: u8,
}

impl PhysLocCandidates {
    #[inline]
    pub(crate) const fn new() -> Self {
        Self {
            buf: [PhysLoc::Reg8(PhysReg8::A); 14],
            len: 0,
        }
    }

    #[inline]
    pub(crate) fn push(&mut self, loc: PhysLoc) {
        debug_assert!((self.len as usize) < self.buf.len());
        self.buf[self.len as usize] = loc;
        self.len += 1;
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[PhysLoc] {
        &self.buf[..self.len as usize]
    }

    #[inline]
    pub(crate) const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub(crate) const fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub(crate) fn iter(&self) -> std::slice::Iter<'_, PhysLoc> {
        self.as_slice().iter()
    }
}

impl Default for PhysLocCandidates {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl std::ops::Deref for PhysLocCandidates {
    type Target = [PhysLoc];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Legal physical locations for `class` under `cfg`, in preference order (main bank before shadow).
pub(crate) fn candidates_for_class(
    class: RegClass,
    cfg: &RegAllocConfig,
    prefer_acc_first: bool,
) -> PhysLocCandidates {
    let mut out = PhysLocCandidates::new();
    let allow_shadow = |loc: PhysLoc| -> bool {
        let m = loc.mask();
        !m.intersects(RegMask::SHADOW_ALL) || cfg.allowed_shadow_mask.contains(m)
    };
    let allow_idx = |r: PhysReg16| -> bool {
        match r {
            PhysReg16::IX => cfg.has_index_regs && !cfg.reserved_ix,
            PhysReg16::IY => cfg.has_index_regs && !cfg.reserved_iy,
            _ => true,
        }
    };

    match class {
        RegClass::Fixed8(r) => {
            let loc = PhysLoc::Reg8(r);
            if allow_shadow(loc) {
                out.push(loc);
            }
        }
        RegClass::Fixed16(r) => {
            let loc = PhysLoc::Reg16(r);
            if allow_idx(r) && allow_shadow(loc) {
                out.push(loc);
            }
        }
        RegClass::Acc8 => {
            out.push(PhysLoc::Reg8(PhysReg8::A));
            let alt = PhysLoc::Reg8(PhysReg8::AAlt);
            if allow_shadow(alt) {
                out.push(alt);
            }
        }
        RegClass::B8 => {
            out.push(PhysLoc::Reg8(PhysReg8::B));
            let alt = PhysLoc::Reg8(PhysReg8::BAlt);
            if allow_shadow(alt) {
                out.push(alt);
            }
        }
        RegClass::Gpr8 => {
            // Pack short-lived 8-bit temps into `DE` (`E, D`) and `HL` (`L, H`) before touching
            // `C`, and keep `B` strictly last so leaf callees preserve `BC`/`B` (`DJNZ`) via IPRA
            // and 16-bit loop IVs keep `BC` free.
            for r in [
                PhysReg8::E,
                PhysReg8::D,
                PhysReg8::L,
                PhysReg8::H,
                PhysReg8::C,
                PhysReg8::B,
            ] {
                out.push(PhysLoc::Reg8(r));
            }
            for r in [
                PhysReg8::EAlt,
                PhysReg8::DAlt,
                PhysReg8::LAlt,
                PhysReg8::HAlt,
                PhysReg8::CAlt,
                PhysReg8::BAlt,
            ] {
                let loc = PhysLoc::Reg8(r);
                if allow_shadow(loc) {
                    out.push(loc);
                }
            }
        }
        RegClass::Any8 => {
            if prefer_acc_first {
                out.push(PhysLoc::Reg8(PhysReg8::A));
            }
            for r in [
                PhysReg8::E,
                PhysReg8::D,
                PhysReg8::L,
                PhysReg8::H,
                PhysReg8::C,
                PhysReg8::B,
            ] {
                out.push(PhysLoc::Reg8(r));
            }
            if !prefer_acc_first {
                out.push(PhysLoc::Reg8(PhysReg8::A));
            }
            // Shadow tier: shadow GPR halves first (`exx; ld a, r; exx` is 3B/12T with zero
            // scratch GPR needed), leaving `A'` last because Z80 cannot move `A <-> A'` directly
            // without clobbering a main GPR or `push/pop af`.
            for r in [
                PhysReg8::EAlt,
                PhysReg8::DAlt,
                PhysReg8::LAlt,
                PhysReg8::HAlt,
                PhysReg8::CAlt,
                PhysReg8::BAlt,
                PhysReg8::AAlt,
            ] {
                let loc = PhysLoc::Reg8(r);
                if allow_shadow(loc) {
                    out.push(loc);
                }
            }
        }
        RegClass::Hl16 => {
            out.push(PhysLoc::Reg16(PhysReg16::HL));
            let alt = PhysLoc::Reg16(PhysReg16::HLAlt);
            if allow_shadow(alt) {
                out.push(alt);
            }
        }
        RegClass::Index16 => {
            for r in [PhysReg16::IX, PhysReg16::IY] {
                if allow_idx(r) {
                    out.push(PhysLoc::Reg16(r));
                }
            }
        }
        RegClass::Ptr16 => {
            out.push(PhysLoc::Reg16(PhysReg16::HL));
            for r in [PhysReg16::IX, PhysReg16::IY] {
                if allow_idx(r) {
                    out.push(PhysLoc::Reg16(r));
                }
            }
            let alt = PhysLoc::Reg16(PhysReg16::HLAlt);
            if allow_shadow(alt) {
                out.push(alt);
            }
        }
        RegClass::BcDe16 => {
            for r in [PhysReg16::DE, PhysReg16::BC] {
                out.push(PhysLoc::Reg16(r));
            }
            for r in [PhysReg16::DEAlt, PhysReg16::BCAlt] {
                let loc = PhysLoc::Reg16(r);
                if allow_shadow(loc) {
                    out.push(loc);
                }
            }
        }
        RegClass::Gpr16 => {
            for r in [PhysReg16::DE, PhysReg16::BC, PhysReg16::HL] {
                out.push(PhysLoc::Reg16(r));
            }
            for r in [PhysReg16::DEAlt, PhysReg16::BCAlt, PhysReg16::HLAlt] {
                let loc = PhysLoc::Reg16(r);
                if allow_shadow(loc) {
                    out.push(loc);
                }
            }
        }
        RegClass::Any16 => {
            for r in [PhysReg16::DE, PhysReg16::BC, PhysReg16::HL] {
                out.push(PhysLoc::Reg16(r));
            }
            for r in [PhysReg16::IX, PhysReg16::IY] {
                if allow_idx(r) {
                    out.push(PhysLoc::Reg16(r));
                }
            }
            for r in [PhysReg16::DEAlt, PhysReg16::BCAlt, PhysReg16::HLAlt] {
                let loc = PhysLoc::Reg16(r);
                if allow_shadow(loc) {
                    out.push(loc);
                }
            }
        }
    }
    out
}

pub(super) fn is_pure_flagless_inst(inst: &VmirInst) -> bool {
    matches!(
        inst,
        VmirInst::Mov8 { .. }
            | VmirInst::Mov16 { .. }
            | VmirInst::Const8 { .. }
            | VmirInst::Const16 { .. }
            | VmirInst::FrameAddr { .. }
            | VmirInst::LoadFrame8 { .. }
            | VmirInst::LoadFrame16 { .. }
            | VmirInst::LoadMem8 { .. }
            | VmirInst::LoadMem16 { .. }
            | VmirInst::PairSplit { .. }
            | VmirInst::PairJoin { .. }
    )
}

/// Removes dead pure, flag-preserving definitions (`Const8`/`Const16`/`Mov*`/`FrameAddr`/
/// `LoadFrame*`/`PairSplit`/`PairJoin`) whose outputs are never read along any CFG path.
fn eliminate_dead_pure_defs(func: &mut VmirFunction, vcfg: &VmirCfg) {
    for _ in 0..2 {
        let liveness = VmirLiveness::compute(func, vcfg);
        let mut changed = false;
        let nb = func.blocks.len();
        for bi in 0..nb {
            let n_insts = func.blocks[bi].insts.len();
            if n_insts == 0 {
                continue;
            }
            let mut keep = vec![true; n_insts];
            let mut in_volatile_at = vec![false; n_insts];
            let mut in_volatile = 0usize;
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    VmirInst::VolatileBegin => {
                        in_volatile = in_volatile.saturating_add(1);
                        in_volatile_at[ii] = true;
                    }
                    VmirInst::VolatileEnd => {
                        in_volatile_at[ii] = true;
                        in_volatile = in_volatile.saturating_sub(1);
                    }
                    _ => {
                        in_volatile_at[ii] = in_volatile > 0;
                    }
                }
            }
            let mut live = liveness.live_out[bi].clone();
            func.blocks[bi].term.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            func.blocks[bi].term.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
            for ii in (0..n_insts).rev() {
                let inst = &func.blocks[bi].insts[ii];
                if !in_volatile_at[ii] && is_pure_flagless_inst(inst) {
                    let mut any_def = false;
                    let mut any_live = false;
                    inst.for_each_def(|d| {
                        any_def = true;
                        if live.contains(d.0 as usize) {
                            any_live = true;
                        }
                    });
                    if any_def && !any_live {
                        keep[ii] = false;
                        changed = true;
                        continue;
                    }
                }
                inst.for_each_def(|d| {
                    live.remove(d.0 as usize);
                });
                inst.for_each_use(|u| {
                    live.insert(u.0 as usize);
                });
            }
            if keep.iter().any(|&k| !k) {
                let old = std::mem::take(&mut func.blocks[bi].insts);
                func.blocks[bi].insts = old
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, inst)| keep[i].then_some(inst))
                    .collect();
            }
        }
        if !changed {
            break;
        }
    }
}

fn eliminate_redundant_moves(func: &mut VmirFunction) -> u32 {
    let mut removed = 0u32;
    for bb in &mut func.blocks {
        bb.insts.retain(|inst| match inst {
            VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src }
                if func.allocated.get(dst) == func.allocated.get(src) =>
            {
                removed += 1;
                false
            }
            _ => true,
        });
    }
    removed
}

/// Cost-driven `HL` vs `IX`/`IY` pointer offloading on spill: when an 8-bit/16-bit value (or a
/// loop-hot hoisted `Const16` stride) is about to spill because a `disp == 0` pointer occupies
/// `HL` while an index register (`IX` or `IY`) is free, checks exact Z80 weighted T-state
/// profitability and loop-depth dominance before promoting that pointer cluster to `Index16`.
/// Leaves `disp == 0` cursors in fast `HL` whenever there is no spill or the pointer runs in a
/// deeper loop than the spilled value (e.g. `issue823` inner-loop `ld (hl), imm; inc hl; djnz`).
fn try_offload_ptr_to_index_for_spill(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    graph: &InterferenceGraph,
    spilled: &[VReg],
    cfg: &RegAllocConfig,
) -> bool {
    use super::liveness::RematOp;
    use std::collections::HashSet;

    if !cfg.has_index_regs {
        return false;
    }
    let allow_ix = !cfg.reserved_ix;
    let allow_iy = !cfg.reserved_iy;
    let avail_idx_mask = RegMask(
        (if allow_ix { RegMask::IX.0 } else { 0 }) | (if allow_iy { RegMask::IY.0 } else { 0 }),
    );
    if avail_idx_mask == RegMask::NONE {
        return false;
    }

    let nv = func.vregs.len();
    let mut illegal_for_index: Vec<bool> = func
        .vregs
        .iter()
        .map(|info| info.class.intersect(RegClass::Index16).is_none())
        .collect();
    let mut is_deref_ptr = vec![false; nv];
    let mut deref_count = vec![0u32; nv];
    let mut read_w = vec![0u64; nv];
    let mut write_w = vec![0u64; nv];
    let mut max_depth = vec![0u32; nv];
    let mut own_overhead = vec![0u64; nv];

    // Identify vregs carried live across at least one natural-loop back-edge (`u -> h` where `h`
    // dominates `u`) and vregs live across any block boundary (`multi_block`), so single-block
    // one-shot `disp == 0` pointers (`PairJoin`/`Add16` -> 1 `LoadInd8`/`StoreInd8`) are rejected.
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
    let mut live_across_loop = vec![false; nv];
    let mut multi_block = vec![false; nv];
    for &bi in &vcfg.rpo {
        for vi in liveness.live_in[bi].iter() {
            multi_block[vi] = true;
        }
        for vi in liveness.live_out[bi].iter() {
            multi_block[vi] = true;
        }
        for &si in &vcfg.succs[bi] {
            if dominates(si, bi) {
                for vi in liveness.live_in[si].iter() {
                    if liveness.live_out[bi].contains(vi) {
                        live_across_loop[vi] = true;
                    }
                }
            }
        }
    }

    let is_index_loc = |loc: PhysLoc| matches!(loc, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY));
    for &(v, loc) in &func.entry_params {
        if !is_index_loc(loc) {
            illegal_for_index[v.0 as usize] = true;
        }
    }

    // Union-Find over 16-bit pointer-compatible copies/in-place updates (`Mov16`/`Inc16`/`Dec16`/
    // `Add16(dst, lhs)`).
    let mut parent: Vec<usize> = (0..nv).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            let p = parent[x];
            parent[x] = parent[p];
            x = p;
        }
        x
    };
    let union = |parent: &mut [usize], a: usize, b: usize| {
        let ra = find(parent, a);
        let rb = find(parent, b);
        if ra != rb {
            if ra < rb {
                parent[rb] = ra;
            } else {
                parent[ra] = rb;
            }
        }
    };

    // First pass: mark Index16-illegal instructions so Union-Find never merges illegal fixed regs.
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                VmirInst::PairSplit { src, .. } => illegal_for_index[src.0 as usize] = true,
                VmirInst::PairJoin { dst, .. } => illegal_for_index[dst.0 as usize] = true,
                VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
                    illegal_for_index[dst.0 as usize] = true;
                    illegal_for_index[lhs.0 as usize] = true;
                    illegal_for_index[rhs.0 as usize] = true;
                }
                VmirInst::Add16 { lhs, rhs, .. } if rhs != lhs => {
                    illegal_for_index[rhs.0 as usize] = true;
                }
                VmirInst::Call { args, rets, .. }
                | VmirInst::InlineAsm {
                    uses: args,
                    defs: rets,
                    ..
                } => {
                    for &(v, loc) in args.iter().chain(rets.iter()) {
                        if !is_index_loc(loc) {
                            illegal_for_index[v.0 as usize] = true;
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
                    if !helper.starts_with("__aun_jp_iy") {
                        illegal_for_index[target.0 as usize] = true;
                    }
                    for &(v, loc) in args.iter().chain(rets.iter()) {
                        if !is_index_loc(loc) {
                            illegal_for_index[v.0 as usize] = true;
                        }
                    }
                }
                _ => {}
            }
        }
        if let VmirTerm::Ret { vals, .. } = &bb.term {
            for &(v, loc) in vals {
                if !is_index_loc(loc) {
                    illegal_for_index[v.0 as usize] = true;
                }
            }
        }
    }

    // Second pass: merge pointer copy/step chains and accumulate exact per-vreg weights/overheads.
    let mut mov16_edges: Vec<(usize, usize, u64)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let w = vcfg.block_weight(bi);
        let d = vcfg.loop_depth[bi];
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                let vi = v.0 as usize;
                read_w[vi] = read_w[vi].saturating_add(w);
                max_depth[vi] = max_depth[vi].max(d);
            });
            inst.for_each_def(|v| {
                let vi = v.0 as usize;
                write_w[vi] = write_w[vi].saturating_add(w);
                max_depth[vi] = max_depth[vi].max(d);
            });
            match *inst {
                VmirInst::Mov16 { dst, src } => {
                    let di = dst.0 as usize;
                    let si = src.0 as usize;
                    if !illegal_for_index[di]
                        && !illegal_for_index[si]
                        && !graph.adj.contains(di, si)
                    {
                        union(&mut parent, di, si);
                    } else {
                        mov16_edges.push((di, si, w));
                    }
                }
                VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src } => {
                    let di = dst.0 as usize;
                    let si = src.0 as usize;
                    if !illegal_for_index[di]
                        && !illegal_for_index[si]
                        && !graph.adj.contains(di, si)
                    {
                        union(&mut parent, di, si);
                    } else {
                        mov16_edges.push((di, si, w));
                    }
                    own_overhead[di] = own_overhead[di].saturating_add(4 * w);
                }
                VmirInst::Add16 { dst, lhs, .. } => {
                    let di = dst.0 as usize;
                    let li = lhs.0 as usize;
                    if !illegal_for_index[di]
                        && !illegal_for_index[li]
                        && !graph.adj.contains(di, li)
                    {
                        union(&mut parent, di, li);
                    } else {
                        mov16_edges.push((di, li, w));
                    }
                    own_overhead[di] = own_overhead[di].saturating_add(4 * w);
                }
                VmirInst::LoadInd8 { base, disp: 0, .. } => {
                    let bi_v = base.0 as usize;
                    is_deref_ptr[bi_v] = true;
                    deref_count[bi_v] = deref_count[bi_v].saturating_add(1);
                    own_overhead[bi_v] = own_overhead[bi_v].saturating_add(12 * w);
                }
                VmirInst::StoreInd8 { base, disp: 0, src } => {
                    let bi_v = base.0 as usize;
                    is_deref_ptr[bi_v] = true;
                    deref_count[bi_v] = deref_count[bi_v].saturating_add(1);
                    let delta = if matches!(src, VOp8::Imm(_)) { 9 } else { 12 };
                    own_overhead[bi_v] = own_overhead[bi_v].saturating_add(delta * w);
                }
                VmirInst::Alu8 {
                    rhs: VOp8::Ind { base, disp: 0 },
                    ..
                }
                | VmirInst::Bit {
                    target: VOp8::Ind { base, disp: 0 },
                    ..
                } => {
                    let bi_v = base.0 as usize;
                    is_deref_ptr[bi_v] = true;
                    deref_count[bi_v] = deref_count[bi_v].saturating_add(1);
                    own_overhead[bi_v] = own_overhead[bi_v].saturating_add(12 * w);
                }
                VmirInst::Const16 { dst, .. }
                | VmirInst::FrameAddr { dst, .. }
                | VmirInst::LoadFrame16 { dst, .. }
                | VmirInst::LoadMem16 { dst, .. } => {
                    own_overhead[dst.0 as usize] =
                        own_overhead[dst.0 as usize].saturating_add(4 * w);
                }
                VmirInst::StoreFrame16 { src, .. } | VmirInst::StoreMem16 { src, .. } => {
                    own_overhead[src.0 as usize] =
                        own_overhead[src.0 as usize].saturating_add(4 * w);
                }
                _ => {}
            }
        }
        bb.term.for_each_use(|v| {
            let vi = v.0 as usize;
            read_w[vi] = read_w[vi].saturating_add(w);
            max_depth[vi] = max_depth[vi].max(d);
        });
        bb.term.for_each_def(|v| {
            let vi = v.0 as usize;
            write_w[vi] = write_w[vi].saturating_add(w);
            max_depth[vi] = max_depth[vi].max(d);
        });
    }

    // Group vregs by component root.
    let mut comp_members: Vec<Vec<usize>> = vec![Vec::new(); nv];
    for vi in 0..nv {
        let r = find(&mut parent, vi);
        comp_members[r].push(vi);
    }

    // Precompute spill benefit for each spilled vreg (real RAM spill OR loop-hot hoisted Const16).
    let spill_benefit_of = |s: VReg| -> Option<(u64, u32, u8)> {
        let si = s.0 as usize;
        let info = &func.vregs[si];
        if info.unspillable {
            return None;
        }
        match liveness.is_rematerializable(s) {
            None => {
                let per_access = match info.width {
                    VRegWidth::W8 => 9u64,
                    VRegWidth::W16 => 12u64,
                };
                let rw = read_w[si].saturating_add(write_w[si]);
                let bytes = match info.width {
                    VRegWidth::W8 => 1u8,
                    VRegWidth::W16 => 2u8,
                };
                Some((per_access.saturating_mul(rw), max_depth[si], bytes))
            }
            Some(RematOp::Const16(_)) if read_w[si] >= 10 => {
                // Hoisted loop Const16 stride (`ld de, imm16`) evicted by an interfering loop
                // scalar: un-hoisting it costs `10 * read_w` AND leaves the scalar still
                // interfering with `DE` at the `Add16` site.
                let mut benefit = 10u64.saturating_mul(read_w[si]);
                let mut best_depth = max_depth[si];
                let mut extra_rw8 = 0u64;
                for n in graph.adj.neighbors(si) {
                    if func.vregs[n].width == VRegWidth::W8
                        && !is_acc_class(func.vregs[n].class)
                        && liveness.is_rematerializable(VReg(n as u32)).is_none()
                        && read_w[n] >= 10
                        && write_w[n] >= 10
                    {
                        let b8 = 9u64.saturating_mul(read_w[n].saturating_add(write_w[n]));
                        if b8 > extra_rw8 {
                            extra_rw8 = b8;
                            best_depth = best_depth.max(max_depth[n]);
                        }
                    }
                }
                benefit = benefit.saturating_add(extra_rw8);
                Some((benefit, best_depth, 2u8))
            }
            _ => None,
        }
    };

    // Extra cross-component `Mov16` overhead (`push/pop` 25T vs `ld h,d; ld l,e` 8T = +17T).
    let mut comp_mov_overhead = vec![0u64; nv];
    for &(di, si, w) in &mov16_edges {
        let rd = find(&mut parent, di);
        let rs = find(&mut parent, si);
        if rd != rs {
            let d_idx = func.vregs[di].class == RegClass::Index16;
            let s_idx = func.vregs[si].class == RegClass::Index16;
            if !s_idx {
                comp_mov_overhead[rd] = comp_mov_overhead[rd].saturating_add(17 * w);
            }
            if !d_idx {
                comp_mov_overhead[rs] = comp_mov_overhead[rs].saturating_add(17 * w);
            }
        }
    }

    let is_already_index = |vi: usize| {
        matches!(
            func.vregs[vi].class,
            RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
        )
    };

    let mut candidates: Vec<(i64, u64, usize)> = Vec::new();
    for r in 0..nv {
        let members = &comp_members[r];
        if members.is_empty() {
            continue;
        }
        if members.iter().any(|&v| illegal_for_index[v]) {
            continue;
        }
        if !members.iter().any(|&v| is_deref_ptr[v]) {
            continue;
        }
        if members.iter().all(|&v| is_already_index(v)) {
            continue;
        }

        // Reject single-block one-shot `disp == 0` pointers (`PairJoin`/`Add16` -> 1 deref) and
        // per-iteration non-loop-carried pointers (`!live_across_loop`): promoting them pays
        // `push; pop` (+17..25T) + `(ix+0)` (+12T) on every hit and can bloat `Const16` loops.
        let comp_live_across_loop = members.iter().any(|&v| live_across_loop[v]);
        let comp_multi_block = members.iter().any(|&v| multi_block[v]);
        let comp_derefs: u32 = members.iter().map(|&v| deref_count[v]).sum();
        let comp_max_depth = members.iter().map(|&v| max_depth[v]).max().unwrap_or(0);
        if !comp_live_across_loop && (comp_max_depth > 0 || !comp_multi_block || comp_derefs <= 1) {
            continue;
        }

        // Check unclobbered index register availability against already-Index16 neighbors.
        let mut comp_clob = RegMask::NONE;
        let mut idx_nb_roots: HashSet<usize> = HashSet::new();
        for &v in members {
            comp_clob = comp_clob.union(graph.clobber_mask[v]);
            for n in graph.adj.neighbors(v) {
                if is_already_index(n) {
                    idx_nb_roots.insert(find(&mut parent, n));
                }
            }
        }
        let unclob = RegMask(avail_idx_mask.0 & !comp_clob.0);
        let unclob_count =
            usize::from(unclob.contains(RegMask::IX)) + usize::from(unclob.contains(RegMask::IY));
        if idx_nb_roots.len() >= unclob_count {
            continue;
        }

        // Collect interfering spilled vregs that benefit from releasing `HL` (2 GPR8 bytes).
        let mut inter_spills: Vec<(u64, u32, u8)> = Vec::new();
        for &s in spilled {
            let si = s.0 as usize;
            if members.iter().any(|&v| graph.adj.contains(v, si))
                && let Some(b) = spill_benefit_of(s)
            {
                inter_spills.push(b);
            }
        }
        if inter_spills.is_empty() {
            continue;
        }
        let max_spill_depth = inter_spills.iter().map(|&(_, d, _)| d).max().unwrap_or(0);
        if comp_max_depth > max_spill_depth {
            continue;
        }

        // Sum top benefit fitting within the 2 freed GPR8 slots (`H` + `L`).
        inter_spills.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        let mut total_benefit = 0u64;
        let mut freed_bytes = 0u8;
        for (b, _, sz) in inter_spills {
            if freed_bytes + sz <= 2 {
                total_benefit = total_benefit.saturating_add(b);
                freed_bytes += sz;
            }
        }

        let mut total_overhead = comp_mov_overhead[r];
        for &v in members {
            total_overhead = total_overhead.saturating_add(own_overhead[v]);
        }
        let needs_save = !func.is_isr
            && if idx_nb_roots.is_empty() {
                (allow_ix && cfg.save_ix_if_used) || (!allow_ix && allow_iy && cfg.save_iy_if_used)
            } else {
                allow_iy && cfg.save_iy_if_used
            };
        if needs_save {
            total_overhead = total_overhead.saturating_add(29);
        }

        if total_benefit > total_overhead {
            let gain = (total_benefit - total_overhead) as i64;
            candidates.push((gain, total_overhead, r));
        }
    }

    if candidates.is_empty() {
        return false;
    }
    candidates.sort_unstable_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let total_spill_weight = |sp: &[VReg]| -> u64 {
        sp.iter()
            .map(|&v| {
                let w = liveness.total_weight(v).max(1);
                if liveness.is_rematerializable(v).is_some() {
                    (w / 4).max(1)
                } else {
                    w
                }
            })
            .sum()
    };
    let orig_spill_w = total_spill_weight(spilled);

    // Speculatively apply the top candidate(s) and verify via `color_graph` that total spill
    // weight strictly decreases; otherwise roll back to original register classes.
    for &(_, _, chosen_r) in candidates.iter().take(2) {
        let saved_classes: Vec<(usize, RegClass)> = comp_members[chosen_r]
            .iter()
            .map(|&v| (v, func.vregs[v].class))
            .collect();
        for &v in &comp_members[chosen_r] {
            if let Some(inter) = func.vregs[v].class.intersect(RegClass::Index16) {
                func.vregs[v].class = inter;
            }
        }
        let improved = match color_graph(func, vcfg, liveness, graph, cfg) {
            Ok((_, new_spilled, _)) => total_spill_weight(&new_spilled) < orig_spill_w,
            Err(_) => false,
        };
        if improved {
            return true;
        }
        for (v, orig_cls) in saved_classes {
            func.vregs[v].class = orig_cls;
        }
    }
    false
}
