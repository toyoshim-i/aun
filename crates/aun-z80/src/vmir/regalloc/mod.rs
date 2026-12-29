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

    // Hard memory & iteration guardrails: bound the O(V^2/8) interference bitset matrix so
    // pathological spill graphs fail fast in <1ms and <2MB RAM instead of growing unboundedly.
    const MAX_ITERS: u32 = 32;
    const MAX_VREGS: usize = 2048;
    let vreg_budget = (func.vregs.len().saturating_mul(6) + 256).min(MAX_VREGS);
    let mut last_spilled: Vec<VReg> = Vec::new();
    for iter in 0..MAX_ITERS {
        stats.iterations = iter + 1;
        normalize_two_address_ops(func, cfg);
        enforce_inst_operand_classes(func, cfg);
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
            for r in [
                PhysReg8::C,
                PhysReg8::B,
                PhysReg8::E,
                PhysReg8::D,
                PhysReg8::L,
                PhysReg8::H,
            ] {
                out.push(PhysLoc::Reg8(r));
            }
            for r in [
                PhysReg8::CAlt,
                PhysReg8::BAlt,
                PhysReg8::EAlt,
                PhysReg8::DAlt,
                PhysReg8::LAlt,
                PhysReg8::HAlt,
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
                PhysReg8::C,
                PhysReg8::B,
                PhysReg8::E,
                PhysReg8::D,
                PhysReg8::L,
                PhysReg8::H,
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
                PhysReg8::CAlt,
                PhysReg8::BAlt,
                PhysReg8::EAlt,
                PhysReg8::DAlt,
                PhysReg8::LAlt,
                PhysReg8::HAlt,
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
