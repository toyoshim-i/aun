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

use super::liveness::{InterferenceGraph, RematOp, SparseAdj, VmirCfg, VmirLiveness};
use super::*;
use crate::features::Z80FeatureSet;
use std::collections::{HashMap, HashSet};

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
    eliminate_dead_pure_defs(func);

    // Hard memory & iteration guardrails: bound the O(V^2/8) interference bitset matrix so
    // pathological spill graphs fail fast in <1ms and <2MB RAM instead of growing unboundedly.
    const MAX_ITERS: u32 = 12;
    const MAX_VREGS: usize = 2048;
    let vreg_budget = (func.vregs.len().saturating_mul(6) + 256).min(MAX_VREGS);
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

        let vcfg = VmirCfg::build(func);
        let liveness = VmirLiveness::compute(func, &vcfg);
        let graph = InterferenceGraph::build(func, &vcfg, &liveness);

        let (coloring, spilled, coalesced) = color_graph(func, &liveness, &graph, cfg)?;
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
            if cfg.save_ix_if_used && func.clobber_mask.contains(RegMask::IX) {
                func.save_ix = true;
                func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IX.0);
            } else {
                func.save_ix = false;
            }
            if cfg.save_iy_if_used && func.clobber_mask.contains(RegMask::IY) {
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

        rewrite_spills(func, &vcfg, &liveness, &spilled, &mut stats)?;
        eliminate_dead_pure_defs(func);
    }

    Err(format!(
        "VMIR register allocation exceeded {MAX_ITERS} spill iterations in `{}`",
        func.name
    ))
}

fn tighten_class(func: &mut VmirFunction, v: VReg, req: RegClass) {
    let info = &mut func.vregs[v.0 as usize];
    if let Some(inter) = info.class.intersect(req) {
        info.class = inter;
    }
}

fn is_acc_class(c: RegClass) -> bool {
    matches!(
        c,
        RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
    )
}

/// Tightens every instruction operand's [`RegClass`] to satisfy Z80 hardware encoding rules,
/// inserting `Mov8`/`Mov16` decouplers whenever an instruction requires a class disjoint from
/// the operand's existing class (e.g. `Index16` vs `Gpr16` on a pointer also split or copied).
fn enforce_inst_operand_classes(func: &mut VmirFunction, cfg: &RegAllocConfig) {
    let mut updates: Vec<(VReg, RegClass)> = Vec::new();
    for &(v, loc) in &func.entry_params {
        match loc {
            PhysLoc::Reg8(r) => updates.push((v, RegClass::Fixed8(r))),
            PhysLoc::Reg16(r) => updates.push((v, RegClass::Fixed16(r))),
            PhysLoc::Frame(_) => {}
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match *inst {
                VmirInst::Alu8 { dst, lhs, rhs, .. } => {
                    updates.push((lhs, RegClass::Acc8));
                    if let Some(d) = dst {
                        updates.push((d, RegClass::Acc8));
                    }
                    match rhs {
                        VOp8::VReg(rv)
                            if rv != lhs && !is_acc_class(func.vregs[rv.0 as usize].class) =>
                        {
                            updates.push((rv, RegClass::Gpr8));
                        }
                        VOp8::Ind { base, disp } => {
                            updates.push((
                                base,
                                if disp != 0 {
                                    RegClass::Index16
                                } else {
                                    RegClass::Ptr16
                                },
                            ));
                        }
                        _ => {}
                    }
                }
                VmirInst::Neg { dst, src }
                | VmirInst::Cpl { dst, src }
                | VmirInst::Rlca { dst, src }
                | VmirInst::Rrca { dst, src }
                | VmirInst::Rla { dst, src }
                | VmirInst::Rra { dst, src } => {
                    updates.push((dst, RegClass::Acc8));
                    updates.push((src, RegClass::Acc8));
                }
                VmirInst::LoadFrame8 { dst, .. }
                | VmirInst::LoadMem8 { dst, .. }
                | VmirInst::PortIn { dst, .. } => updates.push((dst, RegClass::Acc8)),
                VmirInst::StoreFrame8 { src, .. }
                | VmirInst::StoreMem8 { src, .. }
                | VmirInst::PortOut { src, .. } => updates.push((src, RegClass::Acc8)),
                VmirInst::LoadInd8 { dst, base, disp } => {
                    if disp != 0 {
                        updates.push((base, RegClass::Index16));
                    } else if is_acc_class(func.vregs[dst.0 as usize].class)
                        || matches!(
                            func.vregs[base.0 as usize].class,
                            RegClass::Fixed16(
                                PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt
                            )
                        )
                    {
                        // `(bc)` / `(de)` are legal when dst is `A`/`A'`.
                        updates.push((base, RegClass::Any16));
                    } else {
                        updates.push((base, RegClass::Ptr16));
                    }
                }
                VmirInst::StoreInd8 { base, disp, src } => {
                    if disp != 0 {
                        updates.push((base, RegClass::Index16));
                    } else {
                        let is_acc_src = matches!(
                            src,
                            VOp8::VReg(v) if is_acc_class(func.vregs[v.0 as usize].class)
                        );
                        if !is_acc_src {
                            updates.push((base, RegClass::Ptr16));
                        }
                    }
                }
                VmirInst::LoadInd16 { dst, base, .. } => {
                    updates.push((dst, RegClass::Gpr16));
                    updates.push((base, RegClass::Index16));
                }
                VmirInst::StoreInd16 { base, src, .. } => {
                    updates.push((src, RegClass::Gpr16));
                    updates.push((base, RegClass::Index16));
                }
                VmirInst::Add16 { dst, lhs, rhs } => {
                    let dst_cls = if cfg.has_index_regs {
                        RegClass::Ptr16
                    } else {
                        RegClass::Hl16
                    };
                    updates.push((dst, dst_cls));
                    updates.push((lhs, dst_cls));
                    if rhs != lhs {
                        updates.push((rhs, RegClass::BcDe16));
                    } else {
                        updates.push((rhs, dst_cls));
                    }
                }
                VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
                    updates.push((dst, RegClass::Hl16));
                    updates.push((lhs, RegClass::Hl16));
                    if rhs != lhs {
                        updates.push((rhs, RegClass::BcDe16));
                    } else {
                        updates.push((rhs, RegClass::Hl16));
                    }
                }
                VmirInst::Bit {
                    target: VOp8::Ind { base, disp },
                    ..
                } => {
                    updates.push((
                        base,
                        if disp != 0 {
                            RegClass::Index16
                        } else {
                            RegClass::Ptr16
                        },
                    ));
                }
                VmirInst::PairSplit { src, .. } => updates.push((src, RegClass::Gpr16)),
                VmirInst::PairJoin { dst, .. } => updates.push((dst, RegClass::Gpr16)),
                _ => {}
            }
        }
        if let VmirTerm::Djnz {
            counter_in,
            counter_out,
            ..
        } = bb.term
        {
            updates.push((counter_in, RegClass::B8));
            updates.push((counter_out, RegClass::B8));
        }
        if let VmirTerm::JpInd(v) = bb.term {
            updates.push((v, RegClass::Ptr16));
        }
    }
    for (v, req) in updates {
        tighten_class(func, v, req);
    }

    // Decouple any operand whose tightened class is still disjoint from an instruction's required
    // class (e.g. a struct pointer used both in `(ix+d)` and in `PairSplit`/`StoreInd16`).
    let nb = func.blocks.len();
    for bi in 0..nb {
        let needs_fix = func.blocks[bi].insts.iter().any(|inst| match *inst {
            VmirInst::LoadInd8 { base, disp, .. } if disp != 0 => func.vregs[base.0 as usize]
                .class
                .intersect(RegClass::Index16)
                .is_none(),
            VmirInst::StoreInd8 { base, disp, .. } if disp != 0 => func.vregs[base.0 as usize]
                .class
                .intersect(RegClass::Index16)
                .is_none(),
            VmirInst::LoadInd16 { base, .. } => func.vregs[base.0 as usize]
                .class
                .intersect(RegClass::Index16)
                .is_none(),
            VmirInst::StoreInd16 { base, src, .. } => {
                func.vregs[base.0 as usize]
                    .class
                    .intersect(RegClass::Index16)
                    .is_none()
                    || func.vregs[src.0 as usize]
                        .class
                        .intersect(RegClass::Gpr16)
                        .is_none()
            }
            VmirInst::PairSplit { src, .. } => func.vregs[src.0 as usize]
                .class
                .intersect(RegClass::Gpr16)
                .is_none(),
            _ => false,
        });
        if !needs_fix {
            continue;
        }
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 2);
        for mut inst in old_insts {
            match &mut inst {
                VmirInst::LoadInd8 { base, disp, .. } | VmirInst::StoreInd8 { base, disp, .. }
                    if *disp != 0
                        && func.vregs[base.0 as usize]
                            .class
                            .intersect(RegClass::Index16)
                            .is_none() =>
                {
                    let orig = *base;
                    let tmp = func.new_vreg(RegClass::Index16);
                    new_insts.push(VmirInst::Mov16 {
                        dst: tmp,
                        src: orig,
                    });
                    *base = tmp;
                }
                VmirInst::LoadInd16 { base, .. }
                    if func.vregs[base.0 as usize]
                        .class
                        .intersect(RegClass::Index16)
                        .is_none() =>
                {
                    let orig = *base;
                    let tmp = func.new_vreg(RegClass::Index16);
                    new_insts.push(VmirInst::Mov16 {
                        dst: tmp,
                        src: orig,
                    });
                    *base = tmp;
                }
                VmirInst::StoreInd16 { base, src, .. } => {
                    if func.vregs[base.0 as usize]
                        .class
                        .intersect(RegClass::Index16)
                        .is_none()
                    {
                        let orig = *base;
                        let tmp = func.new_vreg(RegClass::Index16);
                        new_insts.push(VmirInst::Mov16 {
                            dst: tmp,
                            src: orig,
                        });
                        *base = tmp;
                    }
                    if func.vregs[src.0 as usize]
                        .class
                        .intersect(RegClass::Gpr16)
                        .is_none()
                    {
                        let orig = *src;
                        let tmp = func.new_vreg(RegClass::Gpr16);
                        new_insts.push(VmirInst::Mov16 {
                            dst: tmp,
                            src: orig,
                        });
                        *src = tmp;
                    }
                }
                VmirInst::PairSplit { src, .. }
                    if func.vregs[src.0 as usize]
                        .class
                        .intersect(RegClass::Gpr16)
                        .is_none() =>
                {
                    let orig = *src;
                    let tmp = func.new_vreg(RegClass::Gpr16);
                    new_insts.push(VmirInst::Mov16 {
                        dst: tmp,
                        src: orig,
                    });
                    *src = tmp;
                }
                _ => {}
            }
            new_insts.push(inst);
        }
        func.blocks[bi].insts = new_insts;
    }
}

fn fixed_class_for(loc: PhysLoc) -> Option<RegClass> {
    match loc {
        PhysLoc::Reg8(r) => Some(RegClass::Fixed8(r)),
        PhysLoc::Reg16(r) => Some(RegClass::Fixed16(r)),
        PhysLoc::Frame(_) => None,
    }
}

fn emit_mov(width: VRegWidth, dst: VReg, src: VReg) -> VmirInst {
    match width {
        VRegWidth::W8 => VmirInst::Mov8 { dst, src },
        VRegWidth::W16 => VmirInst::Mov16 { dst, src },
    }
}

/// Inserts decoupled fixed-class virtual registers at entry-param, `Call`, `CallInd`,
/// `InlineAsm`, and `Ret` ABI boundaries (with hints on user vregs so coalescing removes
/// zero-cost copies) so values crossing clobbering calls or multi-call sites never get trapped
/// in contradictory fixed-class constraints.
fn normalize_abi_boundaries(func: &mut VmirFunction) {
    // Decouple entry parameters into fixed-class entry vregs + initial moves at `bb0` start.
    if !func.entry_params.is_empty() && !func.blocks.is_empty() {
        let mut entry_moves = Vec::new();
        let mut entry_params = std::mem::take(&mut func.entry_params);
        for (v, loc) in &mut entry_params {
            if let Some(fcls) = fixed_class_for(*loc)
                && func.vregs[v.0 as usize].class != fcls
            {
                let orig = *v;
                if func.vregs[orig.0 as usize].hint.is_none() {
                    func.vregs[orig.0 as usize].hint = Some(*loc);
                }
                let tmp = func.new_vreg(fcls);
                entry_moves.push(emit_mov(fcls.width(), orig, tmp));
                *v = tmp;
            }
        }
        func.entry_params = entry_params;
        if !entry_moves.is_empty() {
            let old = std::mem::take(&mut func.blocks[0].insts);
            entry_moves.extend(old);
            func.blocks[0].insts = entry_moves;
        }
    }

    let nb = func.blocks.len();
    for bi in 0..nb {
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for mut inst in old_insts {
            let mut post_moves = Vec::new();
            match &mut inst {
                VmirInst::Call { args, rets, .. }
                | VmirInst::CallInd { args, rets, .. }
                | VmirInst::InlineAsm {
                    uses: args,
                    defs: rets,
                    ..
                } => {
                    for (v, loc) in args.iter_mut() {
                        if let Some(fcls) = fixed_class_for(*loc)
                            && func.vregs[v.0 as usize].class != fcls
                        {
                            let orig = *v;
                            if func.vregs[orig.0 as usize].hint.is_none() {
                                func.vregs[orig.0 as usize].hint = Some(*loc);
                            }
                            let tmp = func.new_vreg(fcls);
                            new_insts.push(emit_mov(fcls.width(), tmp, orig));
                            *v = tmp;
                        }
                    }
                    for (v, loc) in rets.iter_mut() {
                        if let Some(fcls) = fixed_class_for(*loc)
                            && func.vregs[v.0 as usize].class != fcls
                        {
                            let orig = *v;
                            if func.vregs[orig.0 as usize].hint.is_none() {
                                func.vregs[orig.0 as usize].hint = Some(*loc);
                            }
                            let tmp = func.new_vreg(fcls);
                            post_moves.push(emit_mov(fcls.width(), orig, tmp));
                            *v = tmp;
                        }
                    }
                }
                _ => {}
            }
            new_insts.push(inst);
            new_insts.extend(post_moves);
        }

        let mut term = std::mem::replace(&mut func.blocks[bi].term, VmirTerm::Unreachable);
        if let VmirTerm::Ret { vals, .. } = &mut term {
            for (v, loc) in vals.iter_mut() {
                if let Some(fcls) = fixed_class_for(*loc)
                    && func.vregs[v.0 as usize].class != fcls
                {
                    let orig = *v;
                    if func.vregs[orig.0 as usize].hint.is_none() {
                        func.vregs[orig.0 as usize].hint = Some(*loc);
                    }
                    let tmp = func.new_vreg(fcls);
                    new_insts.push(emit_mov(fcls.width(), tmp, orig));
                    *v = tmp;
                }
            }
        }
        func.blocks[bi].term = term;
        func.blocks[bi].insts = new_insts;
    }
}

/// Inserts a copy before any two-address hard-tied instruction (`Alu8`, `Add16`, `AdcHl`, `SbcHl`,
/// `Neg`, `Cpl`, rotates, `Djnz`) whenever `lhs` is still live after the instruction (and `lhs !=
/// dst`) or `lhs` has an incompatible register class with `dst` (or the op's required class).
/// Also decouples `Add16`/`AdcHl`/`SbcHl` `rhs` when `rhs != lhs` is constrained to `HL`/`IX`/`IY`
/// so Z80 never hits an uncolorable `add ix, hl` or `add hl, ix` conflict.
fn normalize_two_address_ops(func: &mut VmirFunction, cfg: &RegAllocConfig) {
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);
    let add16_dst_cls = if cfg.has_index_regs {
        RegClass::Ptr16
    } else {
        RegClass::Hl16
    };

    let nb = func.blocks.len();
    for bi in 0..nb {
        // Compute live-after for every instruction in `bi` via a quick reverse pass.
        let n_insts = func.blocks[bi].insts.len();
        let mut live = liveness.live_out[bi].clone();
        let mut djnz_needs_copy = false;
        if let VmirTerm::Djnz {
            counter_in,
            counter_out,
            ..
        } = func.blocks[bi].term
        {
            let ci = counter_in.0 as usize;
            let co = counter_out.0 as usize;
            if ci != co && live.contains(ci) {
                djnz_needs_copy = true;
            }
            live.remove(co);
            live.insert(ci);
        } else {
            func.blocks[bi].term.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }

        let mut need_pre_copy = vec![false; n_insts];
        let mut need_rhs_copy = vec![false; n_insts];
        for ii in (0..n_insts).rev() {
            let inst = &func.blocks[bi].insts[ii];
            let hard_req: Option<(VReg, VReg, RegClass)> = match *inst {
                VmirInst::Alu8 {
                    dst: Some(d), lhs, ..
                }
                | VmirInst::Neg { dst: d, src: lhs }
                | VmirInst::Cpl { dst: d, src: lhs }
                | VmirInst::Rlca { dst: d, src: lhs }
                | VmirInst::Rrca { dst: d, src: lhs }
                | VmirInst::Rla { dst: d, src: lhs }
                | VmirInst::Rra { dst: d, src: lhs } => Some((d, lhs, RegClass::Acc8)),
                VmirInst::Add16 { dst: d, lhs, rhs } => {
                    if rhs != lhs
                        && func.vregs[rhs.0 as usize]
                            .class
                            .intersect(RegClass::BcDe16)
                            .is_none()
                    {
                        need_rhs_copy[ii] = true;
                    }
                    Some((d, lhs, add16_dst_cls))
                }
                VmirInst::AdcHl { dst: d, lhs, rhs } | VmirInst::SbcHl { dst: d, lhs, rhs } => {
                    if rhs != lhs
                        && func.vregs[rhs.0 as usize]
                            .class
                            .intersect(RegClass::BcDe16)
                            .is_none()
                    {
                        need_rhs_copy[ii] = true;
                    }
                    Some((d, lhs, RegClass::Hl16))
                }
                _ => None,
            };
            if let Some((d, lhs, req_cls)) = hard_req {
                let di = d.0 as usize;
                let li = lhs.0 as usize;
                let d_eff = func.vregs[di].class.intersect(req_cls).unwrap_or(req_cls);
                let class_conflict = d_eff.intersect(func.vregs[li].class).is_none();
                if (li != di && live.contains(li)) || class_conflict {
                    need_pre_copy[ii] = true;
                }
            }
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }

        if need_pre_copy.iter().any(|&b| b) || need_rhs_copy.iter().any(|&b| b) || djnz_needs_copy {
            let old_insts = std::mem::take(&mut func.blocks[bi].insts);
            let mut new_insts = Vec::with_capacity(old_insts.len() + 2);
            for (ii, mut inst) in old_insts.into_iter().enumerate() {
                if need_pre_copy[ii] {
                    match &mut inst {
                        VmirInst::Alu8 {
                            dst: Some(d), lhs, ..
                        }
                        | VmirInst::Neg { dst: d, src: lhs }
                        | VmirInst::Cpl { dst: d, src: lhs }
                        | VmirInst::Rlca { dst: d, src: lhs }
                        | VmirInst::Rrca { dst: d, src: lhs }
                        | VmirInst::Rla { dst: d, src: lhs }
                        | VmirInst::Rra { dst: d, src: lhs } => {
                            let dcls = func.vregs[d.0 as usize]
                                .class
                                .intersect(RegClass::Acc8)
                                .unwrap_or(RegClass::Acc8);
                            let orig = *lhs;
                            let tmp = func.new_vreg(dcls);
                            new_insts.push(VmirInst::Mov8 {
                                dst: tmp,
                                src: orig,
                            });
                            *lhs = tmp;
                        }
                        VmirInst::Add16 { dst: d, lhs, .. } => {
                            let dcls = func.vregs[d.0 as usize]
                                .class
                                .intersect(add16_dst_cls)
                                .unwrap_or(add16_dst_cls);
                            let orig = *lhs;
                            let tmp = func.new_vreg(dcls);
                            new_insts.push(VmirInst::Mov16 {
                                dst: tmp,
                                src: orig,
                            });
                            *lhs = tmp;
                        }
                        VmirInst::AdcHl { dst: d, lhs, .. }
                        | VmirInst::SbcHl { dst: d, lhs, .. } => {
                            let dcls = func.vregs[d.0 as usize]
                                .class
                                .intersect(RegClass::Hl16)
                                .unwrap_or(RegClass::Hl16);
                            let orig = *lhs;
                            let tmp = func.new_vreg(dcls);
                            new_insts.push(VmirInst::Mov16 {
                                dst: tmp,
                                src: orig,
                            });
                            *lhs = tmp;
                        }
                        _ => {}
                    }
                }
                if need_rhs_copy[ii] {
                    match &mut inst {
                        VmirInst::Add16 { rhs, .. }
                        | VmirInst::AdcHl { rhs, .. }
                        | VmirInst::SbcHl { rhs, .. } => {
                            let orig = *rhs;
                            let tmp = func.new_vreg(RegClass::BcDe16);
                            new_insts.push(VmirInst::Mov16 {
                                dst: tmp,
                                src: orig,
                            });
                            *rhs = tmp;
                        }
                        _ => {}
                    }
                }
                new_insts.push(inst);
            }
            if djnz_needs_copy
                && let VmirTerm::Djnz {
                    counter_in,
                    counter_out,
                    ..
                } = func.blocks[bi].term
            {
                let dcls = func.vregs[counter_out.0 as usize].class;
                let tmp = func.new_vreg(dcls);
                new_insts.push(VmirInst::Mov8 {
                    dst: tmp,
                    src: counter_in,
                });
                if let VmirTerm::Djnz { counter_in: ci, .. } = &mut func.blocks[bi].term {
                    *ci = tmp;
                }
            }
            func.blocks[bi].insts = new_insts;
        }
    }
}

/// Union-find over `0..n` virtual registers for coalescing bundles.
struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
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

/// Legal physical locations for `class` under `cfg`, in preference order (main bank before shadow).
pub(crate) fn candidates_for_class(
    class: RegClass,
    cfg: &RegAllocConfig,
    prefer_acc_first: bool,
) -> Vec<PhysLoc> {
    let mut out = Vec::with_capacity(14);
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

type ColorOutcome = (HashMap<VReg, PhysLoc>, Vec<VReg>, u32);

fn color_graph(
    func: &VmirFunction,
    liveness: &VmirLiveness,
    graph: &InterferenceGraph,
    cfg: &RegAllocConfig,
) -> Result<ColorOutcome, String> {
    let nv = func.vregs.len();
    let mut uf = UnionFind::new(nv);
    let mut b_class: Vec<RegClass> = func.vregs.iter().map(|v| v.class).collect();
    let mut b_clob: Vec<RegMask> = graph.clobber_mask.clone();
    let mut b_adj: SparseAdj = graph.adj.clone();
    let mut coalesced = 0u32;

    let try_merge = |u: usize,
                     v: usize,
                     mandatory: bool,
                     uf: &mut UnionFind,
                     b_class: &mut [RegClass],
                     b_clob: &mut [RegMask],
                     b_adj: &mut SparseAdj|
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
            let avail_cands: Vec<PhysLoc> = cands
                .into_iter()
                .filter(|c| !c.mask().intersects(new_clob))
                .collect();
            let avail = avail_cands.len();
            if avail == 0 {
                return false;
            }
            let is_fixed_like = matches!(
                new_cls,
                RegClass::Fixed8(_)
                    | RegClass::Fixed16(_)
                    | RegClass::Acc8
                    | RegClass::B8
                    | RegClass::Hl16
            );
            let fixed_mask = if avail == 1 {
                avail_cands[0].mask()
            } else {
                RegMask::NONE
            };
            let mut merged_deg = 0usize;
            let mut check_nb = |rn: usize| -> bool {
                merged_deg += 1;
                if is_fixed_like && fixed_mask != RegMask::NONE {
                    let nb_cands = candidates_for_class(b_class[rn], cfg, false);
                    let nb_left = nb_cands
                        .iter()
                        .filter(|c| {
                            !c.mask().intersects(b_clob[rn]) && !c.mask().intersects(fixed_mask)
                        })
                        .count();
                    if nb_left == 0 {
                        return false;
                    }
                    // Even when shadow regs give `nb` an alternate candidate, never force an
                    // unrelated `Fixed`/`Acc8`/`B8`/`Hl16` neighbor off its primary register by
                    // eagerly coalescing a long-lived value into a fixed ABI register.
                    if matches!(
                        b_class[rn],
                        RegClass::Fixed8(_)
                            | RegClass::Fixed16(_)
                            | RegClass::Acc8
                            | RegClass::B8
                            | RegClass::Hl16
                    ) && nb_cands.iter().any(|c| c.mask().intersects(fixed_mask))
                    {
                        return false;
                    }
                }
                true
            };
            let mut ru_only = 0usize;
            let mut rv_only = 0usize;
            for n in b_adj.neighbors(ru) {
                if uf.find(n) == n {
                    if !b_adj.contains(rv, n) {
                        ru_only += 1;
                    }
                    if !check_nb(n) {
                        return false;
                    }
                }
            }
            for n in b_adj.neighbors(rv) {
                let rn = uf.find(n);
                if rn == n && !b_adj.contains(ru, rn) {
                    rv_only += 1;
                    if !check_nb(rn) {
                        return false;
                    }
                }
            }
            // Subset-coalescing (exact George specialization): if merging `rv` into `ru` adds
            // zero new edges and zero tighter class/clobber constraints to `ru` (or vice versa),
            // it strictly reduces move count without ever hurting colorability!
            let subset_safe = (rv_only == 0 && new_cls == b_class[ru] && new_clob == b_clob[ru])
                || (ru_only == 0 && new_cls == b_class[rv] && new_clob == b_clob[rv]);
            if !subset_safe
                && merged_deg >= avail
                && !matches!(new_cls, RegClass::Fixed8(_) | RegClass::Fixed16(_))
            {
                return false;
            }
        }

        let keep = uf.union(ru, rv);
        let drop = if keep == ru { rv } else { ru };
        b_class[keep] = new_cls;
        b_clob[keep] = new_clob;
        let drop_neighbors: Vec<usize> = b_adj.neighbors(drop).collect();
        for n in drop_neighbors {
            if n != keep {
                b_adj.insert_sorted(keep, n);
                b_adj.insert_sorted(n, keep);
            }
        }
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
        ) {
            coalesced += 1;
        }
    }

    // Group active vregs into bundles keyed by root.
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

    let mut members: HashMap<usize, Vec<usize>> = HashMap::new();
    for (vi, &active) in used_vreg.iter().enumerate() {
        if active {
            members.entry(uf.find(vi)).or_default().push(vi);
        }
    }

    let mut roots: Vec<usize> = members.keys().copied().collect();
    // Precompute bundle stats for deterministic priority ordering.
    let mut b_weight: HashMap<usize, u64> = HashMap::new();
    let mut b_hint: HashMap<usize, PhysLoc> = HashMap::new();
    let mut b_remat: HashMap<usize, bool> = HashMap::new();
    let mut b_unspillable: HashMap<usize, bool> = HashMap::new();
    let mut b_deg: HashMap<usize, usize> = HashMap::new();
    let mut b_neighbors: HashMap<usize, Vec<usize>> = HashMap::new();

    for &r in &roots {
        let mut w = 0u64;
        let mut hint = None;
        let mut all_remat = true;
        let mut any_unspillable = false;
        for &m in &members[&r] {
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
        let mut nset: HashSet<usize> = HashSet::new();
        for n in b_adj.neighbors(r) {
            let rn = uf.find(n);
            if rn != r && members.contains_key(&rn) {
                nset.insert(rn);
            }
        }
        let mut nvec: Vec<usize> = nset.into_iter().collect();
        nvec.sort_unstable();
        b_deg.insert(r, nvec.len());
        b_neighbors.insert(r, nvec);
        b_weight.insert(r, w);
        b_remat.insert(r, all_remat && !any_unspillable);
        b_unspillable.insert(r, any_unspillable);
        if let Some(h) = hint {
            b_hint.insert(r, h);
        }
    }

    // Build root-level copy, pair, and same-bank affinity lookup tables.
    let mut copy_aff: HashMap<usize, Vec<(usize, u64)>> = HashMap::new();
    for &(u, v, w) in &graph.copy_edges {
        let ru = uf.find(u.0 as usize);
        let rv = uf.find(v.0 as usize);
        if ru != rv {
            copy_aff.entry(ru).or_default().push((rv, w));
            copy_aff.entry(rv).or_default().push((ru, w));
        }
    }
    let mut bank_aff: HashMap<usize, Vec<(usize, u64)>> = HashMap::new();
    for &(u, v, w) in &graph.same_bank_edges {
        let ru = uf.find(u.0 as usize);
        let rv = uf.find(v.0 as usize);
        if ru != rv {
            bank_aff.entry(ru).or_default().push((rv, w));
            bank_aff.entry(rv).or_default().push((ru, w));
        }
    }

    // Precompute PairSplit/PairJoin constraints so we prefer matching halves and forbid cross-swaps.
    let mut pair_rel: Vec<(usize, usize, usize, u64)> = Vec::new();
    for &(p, hi, lo, w) in &graph.pair_edges {
        pair_rel.push((
            uf.find(p.0 as usize),
            uf.find(hi.0 as usize),
            uf.find(lo.0 as usize),
            w,
        ));
    }

    // Also detect `Add16` rhs compatibility constraints (`add ix, hl` is illegal on Z80!),
    // same-GPR-bank operand pairs for multi-GPR non-copy instructions (`LoadInd8`/`StoreInd8`,
    // `PairSplit`/`PairJoin`), and same-AF-bank operand pairs (`Alu8` lhs/rhs, `PairSplit`/`PairJoin`)
    // because Z80 cannot read `A` and `A'` in the same instruction.
    let mut add16_rels: Vec<(usize, usize)> = Vec::new();
    let mut same_gpr_rels: Vec<(usize, usize)> = Vec::new();
    let mut same_af_rels: Vec<(usize, usize)> = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match *inst {
                VmirInst::Add16 { dst, rhs, .. }
                | VmirInst::AdcHl { dst, rhs, .. }
                | VmirInst::SbcHl { dst, rhs, .. } => {
                    let rd = uf.find(dst.0 as usize);
                    let rr = uf.find(rhs.0 as usize);
                    add16_rels.push((rd, rr));
                    same_gpr_rels.push((rd, rr));
                }
                VmirInst::Inc8 { dst, src }
                | VmirInst::Dec8 { dst, src }
                | VmirInst::Shift8 { dst, src, .. }
                | VmirInst::Set { dst, src, .. }
                | VmirInst::Res { dst, src, .. } => {
                    let rd = uf.find(dst.0 as usize);
                    let rs = uf.find(src.0 as usize);
                    same_gpr_rels.push((rd, rs));
                    same_af_rels.push((rd, rs));
                }
                VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src } => {
                    same_gpr_rels.push((uf.find(dst.0 as usize), uf.find(src.0 as usize)));
                }
                VmirInst::Alu8 {
                    lhs,
                    rhs: VOp8::VReg(r),
                    ..
                } => {
                    same_af_rels.push((uf.find(lhs.0 as usize), uf.find(r.0 as usize)));
                }
                VmirInst::LoadInd8 { dst, base, .. } => {
                    same_gpr_rels.push((uf.find(dst.0 as usize), uf.find(base.0 as usize)));
                }
                VmirInst::StoreInd8 {
                    base,
                    src: VOp8::VReg(s),
                    ..
                } => {
                    same_gpr_rels.push((uf.find(base.0 as usize), uf.find(s.0 as usize)));
                }
                VmirInst::PairSplit { hi, lo, src } => {
                    let rs = uf.find(src.0 as usize);
                    let rhi = uf.find(hi.0 as usize);
                    let rlo = uf.find(lo.0 as usize);
                    same_gpr_rels.push((rs, rhi));
                    same_gpr_rels.push((rs, rlo));
                    same_gpr_rels.push((rhi, rlo));
                    same_af_rels.push((rhi, rlo));
                }
                VmirInst::PairJoin { dst, hi, lo } => {
                    let rd = uf.find(dst.0 as usize);
                    let rhi = uf.find(hi.0 as usize);
                    let rlo = uf.find(lo.0 as usize);
                    same_gpr_rels.push((rd, rhi));
                    same_gpr_rels.push((rd, rlo));
                    same_gpr_rels.push((rhi, rlo));
                    same_af_rels.push((rhi, rlo));
                }
                _ => {}
            }
        }
    }

    roots.sort_by(|&a, &b| {
        let ua = !b_unspillable[&a];
        let ub = !b_unspillable[&b];
        let ta = b_class[a].priority_tier();
        let tb = b_class[b].priority_tier();
        let sa = {
            let w = b_weight[&a].max(1);
            let adj_w = if b_remat[&a] { (w / 4).max(1) } else { w };
            adj_w.saturating_mul(100) / (b_deg[&a] as u64 + 1)
        };
        let sb = {
            let w = b_weight[&b].max(1);
            let adj_w = if b_remat[&b] { (w / 4).max(1) } else { w };
            adj_w.saturating_mul(100) / (b_deg[&b] as u64 + 1)
        };
        ua.cmp(&ub)
            .then_with(|| ta.cmp(&tb))
            .then_with(|| sb.cmp(&sa))
            .then_with(|| a.cmp(&b))
    });

    let mut root_color: HashMap<usize, PhysLoc> = HashMap::new();
    let mut spilled_roots: Vec<usize> = Vec::new();

    for &r in &roots {
        let mut forbidden = b_clob[r];
        for &n in &b_neighbors[&r] {
            if let Some(&nloc) = root_color.get(&n) {
                forbidden = forbidden.union(nloc.mask());
            }
        }
        let prefer_acc = b_hint
            .get(&r)
            .is_some_and(|h| matches!(h, PhysLoc::Reg8(PhysReg8::A | PhysReg8::AAlt)))
            || b_deg[&r] <= 2;
        let cands = candidates_for_class(b_class[r], cfg, prefer_acc);

        let mut best: Option<(i64, usize, PhysLoc)> = None;
        for (idx, &cand) in cands.iter().enumerate() {
            if cand.mask().intersects(forbidden) {
                continue;
            }
            if !pair_legality_ok(r, cand, &pair_rel, &root_color) {
                continue;
            }
            if !add16_legality_ok(r, cand, &add16_rels, &root_color) {
                continue;
            }
            if !same_gpr_bank_ok(r, cand, &same_gpr_rels, &root_color) {
                continue;
            }
            if !same_af_bank_ok(r, cand, &same_af_rels, &root_color) {
                continue;
            }
            let mut score: i64 = 1000 - (idx as i64) * 10;
            if b_hint.get(&r) == Some(&cand) {
                score += 10_000;
            }
            if let Some(affs) = copy_aff.get(&r) {
                for &(n, w) in affs {
                    if root_color.get(&n) == Some(&cand) {
                        score += (w.min(1000) as i64) * 4;
                    }
                }
            }
            // PairSplit / PairJoin half bonus: matching the exact hi/lo register eliminates a mov!
            for &(rp, rhi, rlo, w) in &pair_rel {
                let bonus = (w.min(1000) as i64) * 5;
                if r == rp
                    && let PhysLoc::Reg16(pr) = cand
                    && let Some((ph, pl)) = pr.halves()
                {
                    if root_color.get(&rhi) == Some(&PhysLoc::Reg8(ph)) {
                        score += bonus;
                    }
                    if root_color.get(&rlo) == Some(&PhysLoc::Reg8(pl)) {
                        score += bonus;
                    }
                } else if r == rhi
                    && let Some(&PhysLoc::Reg16(pr)) = root_color.get(&rp)
                    && let Some((ph, _)) = pr.halves()
                    && cand == PhysLoc::Reg8(ph)
                {
                    score += bonus;
                } else if r == rlo
                    && let Some(&PhysLoc::Reg16(pr)) = root_color.get(&rp)
                    && let Some((_, pl)) = pr.halves()
                    && cand == PhysLoc::Reg8(pl)
                {
                    score += bonus;
                }
            }
            // Shadow-bank penalty vs same-bank affinity (keeps main-only untouched, clusters alt ops).
            if cand.mask().intersects(RegMask::SHADOW_ALL) {
                let mut has_alt_nb = false;
                if let Some(baffs) = bank_aff.get(&r) {
                    for &(n, w) in baffs {
                        if let Some(&nloc) = root_color.get(&n)
                            && nloc.gpr_bank() == cand.gpr_bank()
                            && nloc.gpr_bank() == Some(RegBank::Alt)
                        {
                            score += (w.min(1000) as i64) * 2;
                            has_alt_nb = true;
                        }
                    }
                }
                if b_remat[&r] && b_weight[&r] <= 2 && !has_alt_nb {
                    // Strongly discourage bouncing a single-use constant into Alt bank inside
                    // a Main-bank block (avoids 2-4 `exx` transitions around one instruction).
                    score -= 6_000;
                } else {
                    score -= 2_500;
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
                    score -= 3_000;
                }
            }
            // Prefer HL/DE/BC over IX/IY for low-weight non-indexed pointers so one-shot
            // `disp == 0` pointers do not pay `push hl; pop iy` + DD/FD prefix overhead.
            if matches!(cand, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
                && b_class[r] != RegClass::Index16
                && b_weight[&r] <= 4
            {
                score -= 120;
            }
            if best.is_none_or(|(bs, _, _)| score > bs) {
                best = Some((score, idx, cand));
            }
        }

        if let Some((_, _, chosen)) = best {
            root_color.insert(r, chosen);
        } else {
            spilled_roots.push(r);
        }
    }

    if !spilled_roots.is_empty() {
        // Choose spill victims: never spill an `unspillable` tiny spill-temp bundle; when an
        // unspillable or fixed/tight bundle fails to color, spill its cheapest spillable neighbor!
        let mut victims = Vec::new();
        for &sr in &spilled_roots {
            let must_delegate = b_unspillable[&sr]
                || matches!(
                    b_class[sr],
                    RegClass::Fixed8(_) | RegClass::Fixed16(_) | RegClass::Acc8 | RegClass::B8
                );
            if must_delegate
                && let Some(&cheapest_nb) = b_neighbors[&sr]
                    .iter()
                    .filter(|&&n| {
                        !b_unspillable[&n]
                            && !matches!(b_class[n], RegClass::Fixed8(_) | RegClass::Fixed16(_))
                    })
                    .min_by_key(|&&n| {
                        let w = b_weight[&n];
                        let adj_w = if b_remat[&n] { w / 4 } else { w };
                        (adj_w, n)
                    })
            {
                victims.push(cheapest_nb);
                continue;
            }
            if !b_unspillable[&sr] {
                victims.push(sr);
            }
        }
        victims.sort_unstable();
        victims.dedup();
        let mut spill_vregs = Vec::new();
        for vr in victims {
            for &m in &members[&vr] {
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
    for (r, ms) in &members {
        let loc = root_color[r];
        for &m in ms {
            allocated.insert(VReg(m as u32), loc);
        }
    }
    Ok((allocated, Vec::new(), coalesced))
}

fn pair_legality_ok(
    r: usize,
    cand: PhysLoc,
    pair_rel: &[(usize, usize, usize, u64)],
    root_color: &HashMap<usize, PhysLoc>,
) -> bool {
    for &(rp, rhi, rlo, _) in pair_rel {
        let p_loc = if r == rp {
            Some(cand)
        } else {
            root_color.get(&rp).copied()
        };
        let hi_loc = if r == rhi {
            Some(cand)
        } else {
            root_color.get(&rhi).copied()
        };
        let lo_loc = if r == rlo {
            Some(cand)
        } else {
            root_color.get(&rlo).copied()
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

fn same_af_bank_ok(
    r: usize,
    cand: PhysLoc,
    same_af_rels: &[(usize, usize)],
    root_color: &HashMap<usize, PhysLoc>,
) -> bool {
    let Some(cb) = cand.af_bank() else {
        return true;
    };
    for &(a, b) in same_af_rels {
        let other = if r == a {
            root_color.get(&b).copied()
        } else if r == b {
            root_color.get(&a).copied()
        } else {
            None
        };
        if let Some(oloc) = other
            && let Some(ob) = oloc.af_bank()
            && ob != cb
        {
            return false;
        }
    }
    true
}

fn same_gpr_bank_ok(
    r: usize,
    cand: PhysLoc,
    same_gpr_rels: &[(usize, usize)],
    root_color: &HashMap<usize, PhysLoc>,
) -> bool {
    let Some(cb) = cand.gpr_bank() else {
        return true;
    };
    if cb == RegBank::Shared {
        return true;
    }
    for &(a, b) in same_gpr_rels {
        let other = if r == a {
            root_color.get(&b).copied()
        } else if r == b {
            root_color.get(&a).copied()
        } else {
            None
        };
        if let Some(oloc) = other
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
    root_color: &HashMap<usize, PhysLoc>,
) -> bool {
    for &(rd, rr) in add16_rels {
        let d_loc = if r == rd {
            Some(cand)
        } else {
            root_color.get(&rd).copied()
        };
        let r_loc = if r == rr {
            Some(cand)
        } else {
            root_color.get(&rr).copied()
        };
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

/// Rewrites every spilled virtual register via rematerialization or explicit abstract
/// `FrameSlotId` loads/stores (choosing `Alu8` `(hl)` folding or `FrameAddr`+`LoadInd8` whenever
/// `A` is occupied so zero hidden clobbers are introduced).
fn rewrite_spills(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    spilled: &[VReg],
    stats: &mut RegAllocStats,
) -> Result<(), String> {
    let spill_set: HashSet<VReg> = spilled.iter().copied().collect();
    let mut remat_map: HashMap<VReg, RematOp> = HashMap::new();
    let mut slot_map: HashMap<VReg, FrameSlotId> = HashMap::new();

    // Count actual uses so a dead spilled vreg never allocates a RAM spill slot.
    let mut use_counts: HashMap<VReg, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        bb.term.for_each_use(|u| {
            *use_counts.entry(u).or_insert(0) += 1;
        });
    }

    for &v in spilled {
        if use_counts.get(&v).copied().unwrap_or(0) == 0 {
            continue;
        }
        if let Some(op) = liveness.is_rematerializable(v) {
            remat_map.insert(v, op.clone());
            stats.remats += 1;
        } else {
            let sid = if let Some(home) = func.vregs[v.0 as usize].home_slot {
                home
            } else {
                let sz = match func.vregs[v.0 as usize].width {
                    VRegWidth::W8 => 1,
                    VRegWidth::W16 => 2,
                };
                func.new_frame_slot(sz, FrameSlotKind::Spill, format!("spill_v{}", v.0), false)
            };
            slot_map.insert(v, sid);
            stats.spills += 1;
        }
    }

    // If an entry parameter is spilled, store it into its frame slot at entry block 0.
    let mut entry_spills: Vec<(VReg, FrameSlotId, VRegWidth)> = Vec::new();
    let mut entry_params = std::mem::take(&mut func.entry_params);
    for (v, loc) in &mut entry_params {
        if let Some(&sid) = slot_map.get(v) {
            let w = func.vregs[v.0 as usize].width;
            let fcls = fixed_class_for(*loc).unwrap_or(func.vregs[v.0 as usize].class);
            let tmp = func.new_vreg(fcls);
            *v = tmp;
            entry_spills.push((tmp, sid, w));
        }
    }
    func.entry_params = entry_params;

    let nb = func.blocks.len();
    for bi in 0..nb {
        // Compute whether any `Acc8` vreg is live across each instruction in `bi`, and which
        // spilled defs are actually live after their defining instruction (preventing dead stores).
        let n_insts = func.blocks[bi].insts.len();
        let mut acc_live_after = vec![false; n_insts];
        let mut spilled_defs_live = vec![Vec::<VReg>::new(); n_insts];
        let mut live = liveness.live_out[bi].clone();
        func.blocks[bi].term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        func.blocks[bi].term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for ii in (0..n_insts).rev() {
            let inst = &func.blocks[bi].insts[ii];
            let mut has_acc = false;
            for vi in live.iter() {
                if !spill_set.contains(&VReg(vi as u32))
                    && matches!(
                        func.vregs[vi].class,
                        RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
                    )
                {
                    has_acc = true;
                    break;
                }
            }
            acc_live_after[ii] = has_acc;
            inst.for_each_def(|v| {
                if slot_map.contains_key(&v) && live.contains(v.0 as usize) {
                    spilled_defs_live[ii].push(v);
                }
            });
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }

        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);

        if bi == 0 {
            for (tmp, sid, w) in &entry_spills {
                emit_spill_store(func, &mut new_insts, *tmp, *sid, *w, false);
            }
        }

        for (ii, mut inst) in old_insts.into_iter().enumerate() {
            // Drop original definitions of rematerializable vregs (uses will rematerialize locally).
            let mut is_remat_def = false;
            inst.for_each_def(|d| {
                if remat_map.contains_key(&d) {
                    is_remat_def = true;
                }
            });
            if is_remat_def {
                continue;
            }

            // Special fast Z80 folding: `Alu8 { lhs, rhs: VOp8::VReg(v) }` with spilled or
            // global-remat `v != lhs` folds directly into `Imm(k)` / `FrameAddr`/`Const16` + `(hl)`.
            if let VmirInst::Alu8 {
                lhs,
                rhs: rhs @ VOp8::VReg(_),
                ..
            } = &mut inst
                && let VOp8::VReg(rv) = *rhs
                && rv != *lhs
            {
                if let Some(RematOp::Const8(k)) = remat_map.get(&rv) {
                    *rhs = VOp8::Imm(*k);
                } else if let Some(RematOp::LoadMem8(sym)) = remat_map.get(&rv) {
                    let v_ptr = func.new_unspillable_vreg(RegClass::Ptr16);
                    new_insts.push(VmirInst::Const16 {
                        dst: v_ptr,
                        val: sym.clone(),
                    });
                    *rhs = VOp8::Ind {
                        base: v_ptr,
                        disp: 0,
                    };
                } else if let Some(&sid) = slot_map.get(&rv) {
                    let v_ptr = func.new_unspillable_vreg(RegClass::Ptr16);
                    new_insts.push(VmirInst::FrameAddr {
                        dst: v_ptr,
                        slot: sid,
                        offset: 0,
                    });
                    *rhs = VOp8::Ind {
                        base: v_ptr,
                        disp: 0,
                    };
                }
            }

            let inst_uses_acc = matches!(
                inst,
                VmirInst::Alu8 { .. }
                    | VmirInst::Neg { .. }
                    | VmirInst::Cpl { .. }
                    | VmirInst::Rlca { .. }
                    | VmirInst::Rrca { .. }
                    | VmirInst::Rla { .. }
                    | VmirInst::Rra { .. }
                    | VmirInst::LoadFrame8 { .. }
                    | VmirInst::StoreFrame8 { .. }
                    | VmirInst::LoadMem8 { .. }
                    | VmirInst::StoreMem8 { .. }
                    | VmirInst::PortIn { .. }
                    | VmirInst::PortOut { .. }
            );
            let a_busy = acc_live_after[ii] || inst_uses_acc;

            // Reload every spilled/remat USE into a fresh tiny-live-range vreg.
            let mut use_repl: HashMap<VReg, VReg> = HashMap::new();
            let mut uses_list = Vec::new();
            inst.for_each_use(|u| uses_list.push(u));
            for u in uses_list {
                if !spill_set.contains(&u) || use_repl.contains_key(&u) {
                    continue;
                }
                let u_cls = func.vregs[u.0 as usize].class;
                let u_w = func.vregs[u.0 as usize].width;
                let tmp = func.new_unspillable_vreg(u_cls);
                if let Some(op) = remat_map.get(&u) {
                    emit_remat(func, &mut new_insts, tmp, op, a_busy);
                } else if let Some(&sid) = slot_map.get(&u) {
                    let via_ptr = a_busy && u_w == VRegWidth::W8 && u_cls != RegClass::Acc8;
                    emit_spill_load(func, &mut new_insts, tmp, sid, u_w, via_ptr);
                }
                use_repl.insert(u, tmp);
            }

            // Drop pure definitions whose only def is dead and spilled.
            if is_pure_flagless_inst(&inst) {
                let mut any_live_def = false;
                let mut any_def = false;
                inst.for_each_def(|d| {
                    any_def = true;
                    if !spill_set.contains(&d) || spilled_defs_live[ii].contains(&d) {
                        any_live_def = true;
                    }
                });
                if any_def && !any_live_def {
                    continue;
                }
            }

            // Prepare fresh tiny-live-range vregs for every spilled DEF.
            let mut def_repl: HashMap<VReg, (VReg, FrameSlotId, VRegWidth, bool)> = HashMap::new();
            let mut defs_list = Vec::new();
            inst.for_each_def(|d| defs_list.push(d));
            for d in defs_list {
                if let Some(&sid) = slot_map.get(&d)
                    && !def_repl.contains_key(&d)
                {
                    let d_cls = func.vregs[d.0 as usize].class;
                    let d_w = func.vregs[d.0 as usize].width;
                    let tmp = if let Some(&u_tmp) = use_repl.get(&d) {
                        u_tmp
                    } else {
                        func.new_unspillable_vreg(d_cls)
                    };
                    let is_live = spilled_defs_live[ii].contains(&d);
                    def_repl.insert(d, (tmp, sid, d_w, is_live));
                }
            }

            rewrite_inst_vregs(&mut inst, &use_repl, &def_repl);
            new_insts.push(inst);

            for (_, (tmp, sid, w, is_live)) in def_repl {
                if !is_live {
                    continue;
                }
                let t_cls = func.vregs[tmp.0 as usize].class;
                let via_ptr = acc_live_after[ii] && w == VRegWidth::W8 && t_cls != RegClass::Acc8;
                emit_spill_store(func, &mut new_insts, tmp, sid, w, via_ptr);
            }
        }

        // Rewrite spilled/remat uses in the block terminator.
        let mut term_uses = Vec::new();
        func.blocks[bi].term.for_each_use(|u| term_uses.push(u));
        let mut term_repl: HashMap<VReg, VReg> = HashMap::new();
        for u in term_uses {
            if !spill_set.contains(&u) || term_repl.contains_key(&u) {
                continue;
            }
            let u_cls = func.vregs[u.0 as usize].class;
            let u_w = func.vregs[u.0 as usize].width;
            let tmp = func.new_unspillable_vreg(u_cls);
            if let Some(op) = remat_map.get(&u) {
                emit_remat(func, &mut new_insts, tmp, op, false);
            } else if let Some(&sid) = slot_map.get(&u) {
                emit_spill_load(func, &mut new_insts, tmp, sid, u_w, false);
            }
            term_repl.insert(u, tmp);
        }
        if !term_repl.is_empty() {
            match &mut func.blocks[bi].term {
                VmirTerm::Djnz {
                    counter_in,
                    counter_out,
                    ..
                } => {
                    if let Some(&t) = term_repl.get(counter_in) {
                        *counter_in = t;
                    }
                    if let Some(&t) = term_repl.get(counter_out) {
                        *counter_out = t;
                    }
                }
                VmirTerm::Ret { vals, .. } => {
                    for (v, _) in vals.iter_mut() {
                        if let Some(&t) = term_repl.get(v) {
                            *v = t;
                        }
                    }
                }
                VmirTerm::JpInd(v) => {
                    if let Some(&t) = term_repl.get(v) {
                        *v = t;
                    }
                }
                _ => {}
            }
        }

        func.blocks[bi].insts = new_insts;
    }

    let _ = vcfg;
    Ok(())
}

fn emit_remat(
    func: &mut VmirFunction,
    out: &mut Vec<VmirInst>,
    dst: VReg,
    op: &RematOp,
    a_busy: bool,
) {
    match op {
        RematOp::Const8(val) => out.push(VmirInst::Const8 { dst, val: *val }),
        RematOp::Const16(val) => out.push(VmirInst::Const16 {
            dst,
            val: val.clone(),
        }),
        RematOp::FrameAddr(slot, offset) => out.push(VmirInst::FrameAddr {
            dst,
            slot: *slot,
            offset: *offset,
        }),
        RematOp::LoadMem8(addr) => {
            if is_acc_class(func.vregs[dst.0 as usize].class) {
                out.push(VmirInst::LoadMem8 {
                    dst,
                    addr: addr.clone(),
                });
            } else if a_busy {
                let ptr = func.new_unspillable_vreg(RegClass::Ptr16);
                out.push(VmirInst::Const16 {
                    dst: ptr,
                    val: addr.clone(),
                });
                out.push(VmirInst::LoadInd8 {
                    dst,
                    base: ptr,
                    disp: 0,
                });
            } else {
                let acc = func.new_unspillable_vreg(RegClass::Acc8);
                out.push(VmirInst::LoadMem8 {
                    dst: acc,
                    addr: addr.clone(),
                });
                out.push(VmirInst::Mov8 { dst, src: acc });
            }
        }
        RematOp::LoadMem16(addr) => out.push(VmirInst::LoadMem16 {
            dst,
            addr: addr.clone(),
        }),
    }
}

fn emit_spill_load(
    func: &mut VmirFunction,
    out: &mut Vec<VmirInst>,
    dst: VReg,
    slot: FrameSlotId,
    width: VRegWidth,
    via_ptr: bool,
) {
    match width {
        VRegWidth::W16 => out.push(VmirInst::LoadFrame16 {
            dst,
            slot,
            offset: 0,
        }),
        VRegWidth::W8 => {
            if func.vregs[dst.0 as usize].class == RegClass::Acc8 {
                out.push(VmirInst::LoadFrame8 {
                    dst,
                    slot,
                    offset: 0,
                });
            } else if via_ptr {
                let ptr = func.new_unspillable_vreg(RegClass::Ptr16);
                out.push(VmirInst::FrameAddr {
                    dst: ptr,
                    slot,
                    offset: 0,
                });
                out.push(VmirInst::LoadInd8 {
                    dst,
                    base: ptr,
                    disp: 0,
                });
            } else {
                let acc = func.new_unspillable_vreg(RegClass::Acc8);
                out.push(VmirInst::LoadFrame8 {
                    dst: acc,
                    slot,
                    offset: 0,
                });
                out.push(VmirInst::Mov8 { dst, src: acc });
            }
        }
    }
}

fn emit_spill_store(
    func: &mut VmirFunction,
    out: &mut Vec<VmirInst>,
    src: VReg,
    slot: FrameSlotId,
    width: VRegWidth,
    via_ptr: bool,
) {
    match width {
        VRegWidth::W16 => out.push(VmirInst::StoreFrame16 {
            slot,
            offset: 0,
            src,
        }),
        VRegWidth::W8 => {
            if func.vregs[src.0 as usize].class == RegClass::Acc8 {
                out.push(VmirInst::StoreFrame8 {
                    slot,
                    offset: 0,
                    src,
                });
            } else if via_ptr {
                let ptr = func.new_unspillable_vreg(RegClass::Ptr16);
                out.push(VmirInst::FrameAddr {
                    dst: ptr,
                    slot,
                    offset: 0,
                });
                out.push(VmirInst::StoreInd8 {
                    base: ptr,
                    disp: 0,
                    src: VOp8::VReg(src),
                });
            } else {
                let acc = func.new_unspillable_vreg(RegClass::Acc8);
                out.push(VmirInst::Mov8 { dst: acc, src });
                out.push(VmirInst::StoreFrame8 {
                    slot,
                    offset: 0,
                    src: acc,
                });
            }
        }
    }
}

fn rewrite_inst_vregs(
    inst: &mut VmirInst,
    use_repl: &HashMap<VReg, VReg>,
    def_repl: &HashMap<VReg, (VReg, FrameSlotId, VRegWidth, bool)>,
) {
    let ru = |v: &mut VReg| {
        if let Some(&t) = use_repl.get(v) {
            *v = t;
        }
    };
    let rd = |v: &mut VReg| {
        if let Some(&(t, _, _, _)) = def_repl.get(v) {
            *v = t;
        }
    };
    let rop = |op: &mut VOp8| match op {
        VOp8::VReg(v) => ru(v),
        VOp8::Ind { base, .. } => ru(base),
        VOp8::Imm(_) => {}
    };
    match inst {
        VmirInst::Mov8 { dst, src }
        | VmirInst::Mov16 { dst, src }
        | VmirInst::Inc8 { dst, src }
        | VmirInst::Dec8 { dst, src }
        | VmirInst::Inc16 { dst, src }
        | VmirInst::Dec16 { dst, src }
        | VmirInst::Shift8 { dst, src, .. }
        | VmirInst::Set { dst, src, .. }
        | VmirInst::Res { dst, src, .. }
        | VmirInst::Neg { dst, src }
        | VmirInst::Cpl { dst, src }
        | VmirInst::Rlca { dst, src }
        | VmirInst::Rrca { dst, src }
        | VmirInst::Rla { dst, src }
        | VmirInst::Rra { dst, src } => {
            ru(src);
            rd(dst);
        }
        VmirInst::Const8 { dst, .. }
        | VmirInst::Const16 { dst, .. }
        | VmirInst::FrameAddr { dst, .. }
        | VmirInst::LoadFrame8 { dst, .. }
        | VmirInst::LoadFrame16 { dst, .. }
        | VmirInst::LoadMem8 { dst, .. }
        | VmirInst::LoadMem16 { dst, .. }
        | VmirInst::Pop16(dst)
        | VmirInst::PortIn { dst, .. } => rd(dst),
        VmirInst::StoreFrame8 { src, .. }
        | VmirInst::StoreFrame16 { src, .. }
        | VmirInst::StoreMem8 { src, .. }
        | VmirInst::StoreMem16 { src, .. }
        | VmirInst::Push16(src)
        | VmirInst::PortOut { src, .. } => ru(src),
        VmirInst::LoadInd8 { dst, base, .. } | VmirInst::LoadInd16 { dst, base, .. } => {
            ru(base);
            rd(dst);
        }
        VmirInst::StoreInd8 { base, src, .. } => {
            ru(base);
            rop(src);
        }
        VmirInst::StoreInd16 { base, src, .. } => {
            ru(base);
            ru(src);
        }
        VmirInst::Alu8 { dst, lhs, rhs, .. } => {
            ru(lhs);
            rop(rhs);
            if let Some(d) = dst {
                rd(d);
            }
        }
        VmirInst::Add16 { dst, lhs, rhs }
        | VmirInst::AdcHl { dst, lhs, rhs }
        | VmirInst::SbcHl { dst, lhs, rhs } => {
            ru(lhs);
            ru(rhs);
            rd(dst);
        }
        VmirInst::Bit { target, .. } => rop(target),
        VmirInst::PairSplit { hi, lo, src } => {
            ru(src);
            rd(hi);
            rd(lo);
        }
        VmirInst::PairJoin { dst, hi, lo } => {
            ru(hi);
            ru(lo);
            rd(dst);
        }
        VmirInst::Call { args, rets, .. } => {
            for (v, _) in args.iter_mut() {
                ru(v);
            }
            for (v, _) in rets.iter_mut() {
                rd(v);
            }
        }
        VmirInst::CallInd {
            target, args, rets, ..
        } => {
            ru(target);
            for (v, _) in args.iter_mut() {
                ru(v);
            }
            for (v, _) in rets.iter_mut() {
                rd(v);
            }
        }
        VmirInst::InlineAsm { uses, defs, .. } => {
            for (v, _) in uses.iter_mut() {
                ru(v);
            }
            for (v, _) in defs.iter_mut() {
                rd(v);
            }
        }
        VmirInst::PushAf(_)
        | VmirInst::PopAf(_)
        | VmirInst::ClearCarry
        | VmirInst::ExAf
        | VmirInst::Exx
        | VmirInst::ExDeHl
        | VmirInst::Ldi
        | VmirInst::Ldir
        | VmirInst::Di
        | VmirInst::Ei
        | VmirInst::Nop => {}
    }
}

fn is_pure_flagless_inst(inst: &VmirInst) -> bool {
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
fn eliminate_dead_pure_defs(func: &mut VmirFunction) {
    for _ in 0..2 {
        let vcfg = VmirCfg::build(func);
        let liveness = VmirLiveness::compute(func, &vcfg);
        let mut changed = false;
        let nb = func.blocks.len();
        for bi in 0..nb {
            let n_insts = func.blocks[bi].insts.len();
            if n_insts == 0 {
                continue;
            }
            let mut keep = vec![true; n_insts];
            let mut live = liveness.live_out[bi].clone();
            func.blocks[bi].term.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            func.blocks[bi].term.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
            for ii in (0..n_insts).rev() {
                let inst = &func.blocks[bi].insts[ii];
                if is_pure_flagless_inst(inst) {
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
