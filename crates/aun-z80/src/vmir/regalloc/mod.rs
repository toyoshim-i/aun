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
mod loop_hoist;
mod near_fields;
mod normalize;
mod promote;
mod refine;
pub(super) mod reuse;
mod spill;
mod stack_split;

use super::flags::FlagLiveness;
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
    pub strategy: AllocStrategy,
}

/// Parked values for which a search tries a RAM home.
const MAX_TRACKED_PARKED: usize = 6;

/// Scope of Z80 shadow-register admission explored by [`RegAllocConfig::neighbor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ShadowScope {
    /// Admit shadow registers at all loop depths (subject to `BankPlan` cost vetoes).
    #[default]
    All,
    /// Admit shadow registers only for loop-active (`max_depth > 0`) or outer-loop-carried
    /// bundles, keeping cold depth-0 glue on the Main bank with zero `exx` overhead.
    LoopsOnly,
    /// Admit shadow registers only for outer-loop-carried bundles (`outer_carried_shadow`),
    /// parking outer state in Alt while inner loops run on the Main bank.
    OuterOnly,
}

/// Heuristics of [`allocate_vregs`]. No setting wins everywhere, so release builds allocate with
/// several and keep the cheapest measured result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AllocStrategy {
    /// Merge copy-related vregs before coloring instead of only preferring equal registers.
    pub coalesce: bool,
    /// Divide a vreg's priority by the number of neighbors and boost it by loop depth.
    pub favor_short_ranges: bool,
    /// Bracket single calls with `push`/`pop` of `BC` or `DE`.
    pub caller_save: bool,
    /// Park values on the stack from the argument setup to the end of the call.
    pub stack_split: bool,
    /// Leave such a value on the stack over several calls until its next use.
    pub park_until_use: bool,
    /// Park two bytes as one pair even if that takes as many pushes as parking each alone.
    pub pair_parked_bytes: bool,
    /// Values that get a RAM home instead of being parked.
    pub never_park: [Option<VReg>; MAX_TRACKED_PARKED],
    /// Turn a byte copy from or to a spilled value into the reload or store itself, without a
    /// temporary that may keep the byte in a register for a later reload.
    pub direct_spill_copies: bool,
    /// Keep a value out of the register that would save a neighbor's copy.
    pub yield_to_copies: bool,
    /// The same for the pair that a neighbor's halves form with other values.
    pub yield_to_pairs: bool,
    /// Merge copies whose neighbors mostly find a register anyway, and keep a value out of
    /// registers that the uncolored end of its copies cannot take.
    pub eager_copies: bool,
    /// Load constant arguments after the copies into other argument registers.
    pub constants_last: bool,
    /// Copies an argument for `A` after the others, which may reload through it.
    pub accumulator_last: bool,
    /// Leave an argument in the register it arrives in even if its copies would rather move.
    pub keep_arguments: bool,
    /// Spill a value rather than move it to the index register in which an argument arrives.
    pub keep_index_arguments: bool,
    /// Keep off the last register pair that fixed operands leave to an uncolored word.
    pub spare_last_pair: bool,
    /// Which loop-depth tier may allocate shadow registers.
    pub shadow_scope: ShadowScope,
    /// Whether call/LDIR-clobbered (non-outer-carried) bundles may use shadow registers instead
    /// of letting `stack_split` / `caller_save` park them on the Main bank.
    pub shadow_over_calls: bool,
    /// Whether Briggs copy-coalescing counts shadow registers in its degree budget (`true`), or
    /// stays within Main-bank colorability so `BankPlan`-vetoed bundles do not over-coalesce.
    pub shadow_coalesce: bool,
}

impl AllocStrategy {
    pub const DEFAULT: Self = Self {
        coalesce: true,
        favor_short_ranges: false,
        caller_save: true,
        stack_split: true,
        park_until_use: true,
        pair_parked_bytes: true,
        never_park: [None; MAX_TRACKED_PARKED],
        direct_spill_copies: false,
        yield_to_copies: true,
        eager_copies: false,
        yield_to_pairs: true,
        constants_last: true,
        accumulator_last: true,
        keep_arguments: true,
        keep_index_arguments: false,
        spare_last_pair: true,
        shadow_scope: ShadowScope::All,
        shadow_over_calls: true,
        shadow_coalesce: true,
    };
}

impl Default for AllocStrategy {
    fn default() -> Self {
        Self::DEFAULT
    }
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
            strategy: AllocStrategy::DEFAULT,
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
            strategy: AllocStrategy::DEFAULT,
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
            strategy: AllocStrategy::DEFAULT,
        }
    }
}

impl RegAllocConfig {
    /// The other combinations of the heuristics that weigh copies.
    pub(crate) fn copy_heuristics(&self) -> [Self; 3] {
        let cur = (self.strategy.coalesce, self.strategy.yield_to_copies);
        let mut out = [*self; 3];
        let mut idx = 0;
        for (coalesce, yield_to_copies) in
            [(true, true), (true, false), (false, true), (false, false)]
        {
            if (coalesce, yield_to_copies) != cur {
                out[idx] = Self {
                    strategy: AllocStrategy {
                        coalesce,
                        yield_to_copies,
                        ..self.strategy
                    },
                    ..*self
                };
                idx += 1;
            }
        }
        out
    }

    /// Configurations one heuristic away from `self`, for a search by measured cost. Leaves out
    /// those that the allocation described by `stats` shows to have nothing to change.
    pub(crate) fn neighbor(&self, k: usize, stats: &RegAllocStats) -> Option<Self> {
        let pressure = stats.spills + stats.stack_splits + stats.offloads > 0;
        let mut c = *self;
        let s = &mut c.strategy;
        let useful = match k {
            0 => {
                s.pair_parked_bytes = !s.pair_parked_bytes;
                stats.stack_splits > 0
            }
            1 => {
                s.constants_last = !s.constants_last;
                true
            }
            2 => {
                c.reserved_ix = true;
                c.save_ix_if_used = false;
                c.reserved_iy = true;
                c.save_iy_if_used = false;
                stats.uses_index_regs
            }
            3 => {
                s.stack_split = !s.stack_split;
                stats.stack_splits > 0
            }
            4 => {
                s.caller_save = !s.caller_save;
                // Saving pairs around calls already covers the bytes worth parking together.
                s.pair_parked_bytes = s.caller_save;
                stats.offloads > 0
            }
            5 => {
                s.direct_spill_copies = !s.direct_spill_copies;
                pressure
            }
            6 => {
                s.accumulator_last = !s.accumulator_last;
                pressure
            }
            7 => {
                s.favor_short_ranges = !s.favor_short_ranges;
                pressure
            }
            8 => {
                s.keep_arguments = !s.keep_arguments;
                true
            }
            9 => {
                s.park_until_use = !s.park_until_use;
                stats.stack_splits > 0
            }
            10 => {
                s.yield_to_pairs = !s.yield_to_pairs;
                pressure
            }
            11 => {
                s.keep_index_arguments = !s.keep_index_arguments;
                stats.uses_index_regs
            }
            12 => {
                s.eager_copies = !s.eager_copies;
                pressure
            }
            13 => {
                s.spare_last_pair = !s.spare_last_pair;
                pressure
            }
            // `IX` may hold an argument or another pointer that is worth its cost.
            14 => {
                c.reserved_iy = true;
                c.save_iy_if_used = false;
                stats.saves_iy && !self.reserved_ix
            }
            // Shadow-partitioning restrictions run after base neighbors so full-shadow mode
            // reaches its optimum before exploring narrower shadow scopes or bank subsets.
            15 => {
                s.shadow_scope = ShadowScope::LoopsOnly;
                stats.has_depth0_shadow && self.strategy.shadow_scope == ShadowScope::All
            }
            16 => {
                s.shadow_scope = ShadowScope::OuterOnly;
                stats.has_outer_carried_shadow
                    && stats.shadow_assigned > 0
                    && self.strategy.shadow_scope != ShadowScope::OuterOnly
            }
            17 => {
                s.shadow_over_calls = false;
                stats.has_call_shadow && self.strategy.shadow_over_calls
            }
            18 => {
                c.allowed_shadow_mask = RegMask(c.allowed_shadow_mask.0 & !RegMask::SHADOW_AF.0);
                stats.shadow_assigned > 0
                    && self.allowed_shadow_mask.intersects(RegMask::SHADOW_AF)
                    && c.allowed_shadow_mask != RegMask::NONE
            }
            19 => {
                c.allowed_shadow_mask = RegMask(c.allowed_shadow_mask.0 & !RegMask::SHADOW_GPR.0);
                stats.uses_shadow_gpr
                    && self.allowed_shadow_mask.intersects(RegMask::SHADOW_AF)
                    && c.allowed_shadow_mask != RegMask::NONE
            }
            _ => {
                s.shadow_coalesce = false;
                if stats.shadow_assigned == 0 && self.strategy.shadow_scope == ShadowScope::All {
                    s.shadow_scope = ShadowScope::LoopsOnly;
                }
                stats.shadow_influenced && self.strategy.shadow_coalesce
            }
        };
        useful.then_some(c)
    }

    pub(crate) const BASE_NEIGHBORS: usize = 15;
    pub(crate) const NEIGHBORS: usize = 21;

    /// Configurations that give `v` a RAM home instead of parking it. Parking values one after
    /// another may take more pairs than the registers are worth.
    pub(crate) fn unparked(&self, v: VReg) -> Vec<Self> {
        let mut next = *self;
        let never = &mut next.strategy.never_park;
        let Some(free) = never.iter_mut().find(|p| p.is_none()) else {
            return Vec::new();
        };
        *free = Some(v);
        let mut out = vec![next];
        if next.strategy.caller_save {
            next.strategy.caller_save = false;
            out.push(next);
        }
        out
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
    /// `true` when shadow availability influenced any coalescing, coloring, or promotion decision
    /// (even if `shadow_assigned == 0`), so a main-only comparison may produce a different result.
    pub shadow_influenced: bool,
    pub has_outer_carried_shadow: bool,
    pub has_depth0_shadow: bool,
    pub has_loop_shadow: bool,
    pub has_call_shadow: bool,
    pub uses_shadow_gpr: bool,
    /// Spills avoided by an index register or a push/pop of the pair around calls.
    pub offloads: u32,
    /// Rounds that parked values on the stack around calls.
    pub stack_splits: u32,
    pub uses_index_regs: bool,
    pub saves_iy: bool,
    /// The first values parked on the stack.
    pub parked: [Option<VReg>; MAX_TRACKED_PARKED],
}

impl RegAllocStats {
    fn note_parked(&mut self, values: &[VReg]) {
        for &v in values {
            if !self.parked.contains(&Some(v))
                && let Some(p) = self.parked.iter_mut().find(|p| p.is_none())
            {
                *p = Some(v);
            }
        }
    }
}

/// Counts a loop down with `dec r` instead of `djnz` if the counter would go to RAM because
/// something in the loop overwrites `B`, and that spares another register. Returns `true` on a
/// change, which happens once per loop at most.
fn count_outside_b(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    graph: &InterferenceGraph,
    spilled: &[VReg],
) -> bool {
    let spares_one = |clobbers: RegMask| {
        clobbers.intersects(RegMask::B)
            && !clobbers.contains(RegMask::A.union(RegMask::BC).union(RegMask::DE))
    };
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let VmirTerm::Djnz {
            counter_in,
            counter_out,
            target,
            fallthrough,
        } = func.blocks[bi].term
        else {
            continue;
        };
        if counter_in != counter_out
            || func.vregs[counter_in.0 as usize].class != RegClass::B8
            || !spilled.contains(&counter_in)
        {
            continue;
        }
        let in_body = func.blocks[bi]
            .insts
            .iter()
            .fold(RegMask::NONE, |m, i| m.union(i.extra_clobbers()));
        let mut redefined = false;
        for inst in &func.blocks[bi].insts {
            inst.for_each_def(|d| redefined |= d == counter_in);
        }
        let exit = vcfg.succs[bi].iter().find(|&&s| s != bi);
        let counter = if let [a, b] = vcfg.preds[bi][..]
            && let Some(&exit) = exit
            && a != b
            && (a == bi || b == bi)
            && let entry = if a == bi { b } else { a }
            && matches!(func.blocks[entry].term, VmirTerm::Jump(_))
            && !liveness.live_in[exit].contains(counter_in.0 as usize)
            && spares_one(in_body)
            && !redefined
        {
            // What happens in front of the loop need not decide its register.
            let own = func.new_vreg(RegClass::Any8);
            func.blocks[entry].insts.push(VmirInst::Mov8 {
                dst: own,
                src: counter_in,
            });
            super::opt::rename_vreg(&mut func.blocks[bi].insts, counter_in, own);
            own
        } else if spares_one(graph.clobber_mask[counter_in.0 as usize]) {
            func.vregs[counter_in.0 as usize].class = RegClass::Any8;
            counter_in
        } else {
            continue;
        };
        let bb = &mut func.blocks[bi];
        bb.insts.push(VmirInst::Dec8 {
            dst: counter,
            src: counter,
        });
        bb.term = VmirTerm::CondJump {
            cond: Cond::NZ,
            then_bb: target,
            else_bb: fallthrough,
        };
        changed = true;
    }
    changed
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
    normalize_abi_boundaries(func, &cfg.strategy);
    let vcfg = VmirCfg::build(func);
    eliminate_dead_pure_defs(func, &vcfg);

    // Hard memory & iteration guardrails: bound the `SparseAdj` interference graph so
    // pathological spill graphs fail fast in <1ms and bounded RAM instead of growing unboundedly.
    const MAX_ITERS: u32 = 32;
    const MAX_VREGS: usize = 32768;
    let vreg_budget = (func.vregs.len().saturating_mul(6) + 256).min(MAX_VREGS);
    let mut last_spilled: Vec<VReg> = Vec::new();
    let mut offload_budget: u32 = 4;
    let mut near_budget: u32 = 4;
    // Values parked on the stack around calls, and those that did not get a register even so.
    let mut split_budget: u32 = 8;
    let mut split: Vec<VReg> = Vec::new();
    let mut banned: Vec<VReg> = cfg.strategy.never_park.into_iter().flatten().collect();
    let mut delayed = false;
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

        let (coloring, spilled, coalesced, shadow_info) =
            color_graph(func, &vcfg, &liveness, &graph, cfg)?;
        stats.coalesced_bundles = coalesced;
        stats.shadow_influenced |= shadow_info.influenced;
        stats.has_outer_carried_shadow = shadow_info.has_outer_carried;
        stats.has_depth0_shadow = shadow_info.has_depth0_shadow;
        stats.has_loop_shadow = shadow_info.has_loop_shadow;
        stats.has_call_shadow = shadow_info.has_call_shadow;

        if spilled.is_empty() {
            trim_unused_call_caller_saves(func, &vcfg, &liveness, &coloring);
            func.allocated = coloring;
            stack_split::check_other_halves(func, &vcfg)?;
            stats.eliminated_moves = eliminate_redundant_moves(func);
            refine::read_copied_originals(func, &vcfg);
            refine::drop_dead_writes(func, &vcfg);
            reuse::reuse_held_values(func, &vcfg);
            if refine::refine_allocated(func, &vcfg) {
                refine::drop_dead_writes(func, &vcfg);
                reuse::reuse_held_values(func, &vcfg);
            }
            refine::drop_dead_writes(func, &vcfg);
            // Promote to idle Main registers first, then fold single-block spills onto the
            // hardware stack (`push/pop` = 2B/21T, 0 `exx`), and only then promote remaining
            // multi-block / loop spills into idle Shadow GPRs.
            promote::promote_private_spills(func, RegMask::NONE, false, true);
            if refine::refine_promoted(func, &vcfg) {
                reuse::reuse_held_values(func, &vcfg);
                refine::drop_dead_writes(func, &vcfg);
            }
            promote::stack_private_spills(func);
            if cfg.allowed_shadow_mask != RegMask::NONE
                && cfg.strategy.shadow_scope != ShadowScope::OuterOnly
            {
                let prom = promote::promote_private_spills(
                    func,
                    cfg.allowed_shadow_mask,
                    cfg.strategy.shadow_scope == ShadowScope::LoopsOnly,
                    cfg.strategy.shadow_over_calls,
                );
                stats.has_depth0_shadow |= prom.shadow_depth0;
                stats.has_loop_shadow |= prom.shadow_loop;
                stats.has_call_shadow |= prom.shadow_call;
                if prom.promoted_any && refine::refine_promoted(func, &vcfg) {
                    reuse::reuse_held_values(func, &vcfg);
                    refine::drop_dead_writes(func, &vcfg);
                }
            }
            loop_hoist::hoist_reloads(func, &vcfg);
            stats.shadow_assigned = func
                .allocated
                .values()
                .filter(|loc| loc.mask().intersects(RegMask::SHADOW_ALL))
                .count() as u32;
            stats.uses_shadow_gpr = func
                .allocated
                .values()
                .any(|loc| loc.mask().intersects(RegMask::SHADOW_GPR));
            stats.shadow_influenced |= stats.shadow_assigned > 0;
            func.clobber_mask = func.compute_allocated_clobbers();
            stats.uses_index_regs = func.assigns_reg(RegMask::IX) || func.assigns_reg(RegMask::IY);
            if !func.is_isr && cfg.save_ix_if_used && func.clobber_mask.contains(RegMask::IX) {
                func.save_ix = true;
                func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IX.0);
            } else {
                func.save_ix = false;
            }
            // Calls and inline asm that clobber IY report it through IPRA. Only a function that
            // assigns IY itself owns the save.
            if !func.is_isr && cfg.save_iy_if_used && func.assigns_reg(RegMask::IY) {
                func.save_iy = true;
                func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IY.0);
            } else {
                func.save_iy = false;
            }
            stats.saves_iy = func.save_iy;
            if let Err(errs) = verify::verify_vmir(func, true) {
                return Err(format!(
                    "post-regalloc VMIR verification failed for `{}`:\n{}",
                    func.name,
                    errs.join("\n")
                ));
            }
            return Ok(stats);
        }

        if near_budget > 0 && near_fields::walk_near_fields(func, &graph, &spilled) {
            near_budget -= 1;
            stats.offloads += 1;
            continue;
        }

        if offload_budget > 0 {
            let saved = if try_offload_ptr_to_index_for_spill(
                func,
                &vcfg,
                &liveness,
                &graph,
                &spilled,
                cfg,
                &mut stats.shadow_influenced,
            ) {
                Some(Vec::new())
            } else if cfg.strategy.caller_save {
                let never = &cfg.strategy.never_park;
                try_caller_save_pair_for_spill(func, &vcfg, &liveness, &graph, &spilled, never)
            } else {
                None
            };
            if let Some(saved) = saved {
                stats.note_parked(&saved);
                offload_budget -= 1;
                stats.offloads += 1;
                continue;
            }
        }

        if stack_split::undo_splits(func, &spilled, &mut split) {
            banned.extend(spilled.iter().copied());
            continue;
        }
        if split_budget > 0 && cfg.strategy.stack_split {
            split_budget -= 1;
            let ram = ram_home_costs(func, &vcfg);
            let parked = stack_split::split_around_calls(
                func,
                &vcfg,
                &liveness,
                &spilled,
                &banned,
                &ram,
                cfg.strategy,
            );
            if !parked.is_empty() {
                stats.note_parked(&parked);
                split.extend(parked);
                stats.stack_splits += 1;
                continue;
            }
        }

        if !delayed && cfg.strategy.park_until_use && !split.is_empty() {
            delayed = true;
            if stack_split::delay_restores(func, &liveness, &spilled) {
                continue;
            }
        }

        if count_outside_b(func, &vcfg, &liveness, &graph, &spilled) {
            continue;
        }

        last_spilled = spilled.clone();
        rewrite_spills(func, &vcfg, &liveness, &spilled, cfg.strategy, &mut stats)?;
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
            | VmirInst::ConstHi8 { .. }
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

/// `true` for instructions that only produce registers and flags.
fn is_pure_inst(inst: &VmirInst) -> bool {
    is_pure_flagless_inst(inst)
        || matches!(
            inst,
            VmirInst::Alu8 { .. }
                | VmirInst::Inc8 { .. }
                | VmirInst::Dec8 { .. }
                | VmirInst::Inc16 { .. }
                | VmirInst::Dec16 { .. }
                | VmirInst::Add16 { .. }
                | VmirInst::AdcHl { .. }
                | VmirInst::SbcHl { .. }
                | VmirInst::Shift8 { .. }
                | VmirInst::Bit { .. }
                | VmirInst::Neg { .. }
                | VmirInst::Cpl { .. }
                | VmirInst::Rlca { .. }
                | VmirInst::Rrca { .. }
                | VmirInst::Rla { .. }
                | VmirInst::Rra { .. }
                | VmirInst::ClearCarry
                | VmirInst::LoadInd8 { .. }
                | VmirInst::LoadInd16 { .. }
        )
}

/// Removes pure instructions whose results and flags are never read along any CFG path.
pub(super) fn eliminate_dead_pure_defs(func: &mut VmirFunction, vcfg: &VmirCfg) {
    for _ in 0..2 {
        let liveness = VmirLiveness::compute(func, vcfg);
        let flags = FlagLiveness::build(func, vcfg);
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
                if !in_volatile_at[ii] && is_pure_inst(inst) {
                    let mut any_live = false;
                    inst.for_each_def(|d| any_live |= live.contains(d.0 as usize));
                    if !any_live
                        && (is_pure_flagless_inst(inst) || flags.dead_after(func, vcfg, bi, ii))
                    {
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
    shadow_influenced: &mut bool,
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
                    let delta = if src.is_imm() { 9 } else { 12 };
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
                VmirInst::RmwInd { base, disp: 0, .. } => {
                    let bi_v = base.0 as usize;
                    is_deref_ptr[bi_v] = true;
                    deref_count[bi_v] = deref_count[bi_v].saturating_add(1);
                    own_overhead[bi_v] = own_overhead[bi_v].saturating_add(8 * w);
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
            Ok((_, new_spilled, _, shadow_info)) => {
                *shadow_influenced |= shadow_info.influenced;
                total_spill_weight(&new_spilled) < orig_spill_w
            }
            Err(_) => {
                *shadow_influenced |= cfg.allowed_shadow_mask != RegMask::NONE;
                false
            }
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

/// Computes the effective `(save_bytes, save_tstates)` for caller-saving `pair` around every
/// `(bi, ii)` in `selected_calls`, modeling `size_rules::coalesce_pop_push_pairs` merging
/// consecutive `pop rr; ...; push rr` pairs in the same basic block when nothing between them
/// references `pair`, any `chosen` vreg, or stack/control/bank barriers.
fn compute_caller_save_cost(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    pair: RegMask,
    chosen: &[usize],
    selected_calls: &std::collections::BTreeSet<(usize, usize)>,
) -> (u64, u64) {
    let touches_pair_or_barrier = |inst: &VmirInst| -> bool {
        if inst.extra_clobbers().intersects(pair) {
            return true;
        }
        if matches!(
            inst,
            VmirInst::Call { .. }
                | VmirInst::CallInd { .. }
                | VmirInst::InlineAsm { .. }
                | VmirInst::SaveAcc(_)
                | VmirInst::RestoreAcc(_)
                | VmirInst::Push16(_)
                | VmirInst::SaveWord(_)
                | VmirInst::RestoreWord(_)
                | VmirInst::PushByte8(_)
                | VmirInst::Pop16(_)
                | VmirInst::PushAf(_)
                | VmirInst::PopAf(_)
                | VmirInst::ExAf
                | VmirInst::Exx
                | VmirInst::VolatileBegin
                | VmirInst::VolatileEnd
        ) {
            return true;
        }
        let mut bad = false;
        let mut check_v = |v: VReg| {
            let vi = v.0 as usize;
            if chosen.contains(&vi) {
                bad = true;
                return;
            }
            match func.vregs[vi].class {
                RegClass::Fixed8(r) if r.mask().intersects(pair) => bad = true,
                RegClass::Fixed16(r) if r.mask().intersects(pair) => bad = true,
                RegClass::B8 if pair == RegMask::BC => bad = true,
                _ => {}
            }
        };
        inst.for_each_use(&mut check_v);
        inst.for_each_def(&mut check_v);
        bad
    };

    let mut save_bytes = 0u64;
    let mut save_tstates = 0u64;
    let mut prev: Option<(usize, usize)> = None;
    for &(bi, ii) in selected_calls {
        let coalesced = if let Some((pbi, pii)) = prev
            && pbi == bi
            // A register input to the next call needs the POP even if
            // there are no intervening moves (see coalesce_pop_push_pairs).
            && !matches!(&func.blocks[bi].insts[ii], VmirInst::Call { args, .. }
                if args.iter().any(|(_, loc)| loc.mask().intersects(pair)))
        {
            !func.blocks[bi].insts[(pii + 1)..ii]
                .iter()
                .any(&touches_pair_or_barrier)
        } else {
            false
        };
        if !coalesced {
            save_bytes = save_bytes.saturating_add(2);
            save_tstates = save_tstates.saturating_add(21u64.saturating_mul(vcfg.block_weight(bi)));
        }
        prev = Some((bi, ii));
    }
    (save_bytes, save_tstates)
}

/// Bytes and weighted T-states each vreg would spend on a RAM home. Only `A` loads and stores a
/// byte directly; another register needs one more byte to move through it.
fn ram_home_costs(func: &VmirFunction, vcfg: &VmirCfg) -> Vec<(u64, u64)> {
    let mut ram = vec![(0u64, 0u64); func.vregs.len()];
    let mut charge = |v: VReg, w: u64, direct: bool| {
        let vi = v.0 as usize;
        let (b, t) = match func.vregs[vi].width {
            VRegWidth::W8 if direct => (3, 13),
            VRegWidth::W8 => (4, 17),
            VRegWidth::W16 => (3, 16),
        };
        ram[vi].0 = ram[vi].0.saturating_add(b);
        ram[vi].1 = ram[vi].1.saturating_add(w.saturating_mul(t));
    };
    let in_a = |v: VReg| is_acc_class(func.vregs[v.0 as usize].class);
    for (bi, bb) in func.blocks.iter().enumerate() {
        let w = vcfg.block_weight(bi);
        for inst in &bb.insts {
            match inst {
                VmirInst::Mov8 { dst, src } => {
                    charge(*src, w, in_a(*dst));
                    charge(*dst, w, in_a(*src));
                }
                VmirInst::Call { args, .. } | VmirInst::CallInd { args, .. } => {
                    for &(v, loc) in args {
                        charge(v, w, loc == PhysLoc::Reg8(PhysReg8::A));
                    }
                    inst.for_each_def(|v| charge(v, w, false));
                }
                _ => {
                    inst.for_each_use(|v| charge(v, w, false));
                    inst.for_each_def(|v| charge(v, w, false));
                }
            }
        }
        bb.term.for_each_use(|v| charge(v, w, true));
        bb.term.for_each_def(|v| charge(v, w, true));
    }
    for (bi, bb) in func.blocks.iter().enumerate() {
        if let VmirTerm::Djnz {
            counter_in,
            counter_out,
            ..
        } = bb.term
        {
            // The term uses and defs already charge the reload and writeback. Replacing DJNZ
            // (2B, 13/8T) with DEC A + JR NZ (3B, 16/11T) adds only 1B and 3T beyond them.
            let extra_t = 3u64.saturating_mul(vcfg.block_weight(bi));
            let c = &mut ram[counter_in.0 as usize];
            *c = (c.0.saturating_add(1), c.1.saturating_add(extra_t));
            if counter_out != counter_in {
                let c = &mut ram[counter_out.0 as usize];
                *c = (c.0.saturating_add(1), c.1.saturating_add(extra_t));
            }
        }
    }
    ram
}

/// Cost-driven caller-save (`BC`/`DE` `push/pop`) around `VmirInst::Call` on spill:
/// when one or more non-rematerializable spilled vregs are blocked from `BC` or `DE` solely by
/// eligible `VmirInst::Call` clobbers (no stack arguments or result overlap), weighs the
/// saved RAM-spill bytes/T-states (including `DJNZ` preservation) against the effective coalesced
/// `push`/`pop` cost and marks the best profitable pair on the crossed calls.
fn try_caller_save_pair_for_spill(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    graph: &InterferenceGraph,
    spilled: &[VReg],
    never_park: &[Option<VReg>],
) -> Option<Vec<VReg>> {
    use super::liveness::BitSet;
    use std::cmp::Reverse;
    use std::collections::{BTreeSet, HashMap};

    if spilled.is_empty() || func.blocks.is_empty() {
        return None;
    }

    let nb = func.blocks.len();
    let nv = func.vregs.len();

    // 1. Precompute per-block `pending_stack_args` at every `Call` in O(I).
    let mut call_has_stack_args: Vec<Vec<bool>> = Vec::with_capacity(nb);
    for bb in &func.blocks {
        let mut flags = vec![false; bb.insts.len()];
        let mut pending: usize = 0;
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::Push16(_) | VmirInst::PushByte8(_) => {
                    pending += 1;
                }
                VmirInst::Pop16(_) => {
                    pending = pending.saturating_sub(1);
                }
                VmirInst::Call { .. } | VmirInst::CallInd { .. } => {
                    flags[ii] = pending > 0;
                    pending = 0;
                }
                _ => {}
            }
        }
        call_has_stack_args.push(flags);
    }

    // 2. Price a RAM home per vreg in O(I) and count DJNZ loops.
    let ram = ram_home_costs(func, vcfg);
    let mut djnz_cnt = vec![0u64; nv];
    for bb in &func.blocks {
        if let VmirTerm::Djnz { counter_in, .. } = bb.term {
            djnz_cnt[counter_in.0 as usize] += 1;
        }
    }

    let is_profitable = |saved_b: u64, saved_t: u64, save_b: u64, save_t: u64| -> bool {
        if func.size_mode {
            saved_b > save_b && saved_t.saturating_mul(2) >= save_t
        } else {
            saved_t > save_t
        }
    };
    let net_score = |saved_b: u64, saved_t: u64, save_b: u64, save_t: u64| -> (i128, i128) {
        let db = saved_b as i128 - save_b as i128;
        let dt = saved_t as i128 - save_t as i128;
        if func.size_mode { (db, dt) } else { (dt, db) }
    };

    type NetScore = (i128, i128);
    type CallSites = BTreeSet<(usize, usize)>;

    let pairs = [
        (RegMask::BC, PhysReg16::BC, PhysReg8::B, PhysReg8::C),
        (RegMask::DE, PhysReg16::DE, PhysReg8::D, PhysReg8::E),
    ];

    let mut best_choice: Option<(NetScore, RegMask, CallSites, Vec<usize>)> = None;

    for (pair, pair_reg16, hi_reg8, lo_reg8) in pairs {
        // Filter `spilled` to non-remat, spillable, pair-clobbered, pair-compatible vregs.
        let mut cand_vregs: Vec<usize> = Vec::new();
        let mut seen_cand = BitSet::new(nv);
        let mut cand_slots: HashMap<usize, (bool, bool)> = HashMap::new();
        for &v in spilled {
            let vi = v.0 as usize;
            if seen_cand.contains(vi) {
                continue;
            }
            let info = &func.vregs[vi];
            if info.unspillable
                || never_park.contains(&Some(v))
                || liveness.is_rematerializable(v).is_some()
            {
                continue;
            }
            if !graph.clobber_mask[vi].intersects(pair) {
                continue;
            }
            let mut fixed_blk = RegMask::NONE;
            for n in graph.adj.neighbors(vi) {
                match func.vregs[n].class {
                    RegClass::Fixed8(r) => fixed_blk = fixed_blk.union(r.mask()),
                    RegClass::Fixed16(r) => fixed_blk = fixed_blk.union(r.mask()),
                    _ => {}
                }
            }
            match info.width {
                VRegWidth::W16 => {
                    if !info.class.accepts_reg(PhysLoc::Reg16(pair_reg16))
                        || fixed_blk.intersects(pair)
                    {
                        continue;
                    }
                    cand_slots.insert(vi, (true, true));
                }
                VRegWidth::W8 => {
                    let can_hi = info.class.accepts_reg(PhysLoc::Reg8(hi_reg8))
                        && !fixed_blk.intersects(hi_reg8.mask());
                    let can_lo = info.class.accepts_reg(PhysLoc::Reg8(lo_reg8))
                        && !fixed_blk.intersects(lo_reg8.mask());
                    if !can_hi && !can_lo {
                        continue;
                    }
                    let rel_mask = RegMask(
                        (if can_hi { hi_reg8.mask().0 } else { 0 })
                            | (if can_lo { lo_reg8.mask().0 } else { 0 }),
                    );
                    if !graph.clobber_mask[vi].intersects(rel_mask) {
                        continue;
                    }
                    cand_slots.insert(vi, (can_hi, can_lo));
                }
            }
            seen_cand.insert(vi);
            cand_vregs.push(vi);
        }
        if cand_vregs.is_empty() {
            continue;
        }

        // Compute uneliminable Mov8/Mov16 copy cost to/from registers outside `pair`
        // (spilling folds those copies directly into LoadFrame/StoreFrame, whereas keeping
        // the vreg in `pair` still pays the register-to-register move).
        let accepts_pair8 = |c: RegClass| {
            c.accepts_reg(PhysLoc::Reg8(hi_reg8)) || c.accepts_reg(PhysLoc::Reg8(lo_reg8))
        };
        let mut copy_bytes = vec![0u64; nv];
        let mut copy_tstates = vec![0u64; nv];
        for (bi, bb) in func.blocks.iter().enumerate() {
            let w = vcfg.block_weight(bi);
            for inst in &bb.insts {
                match *inst {
                    VmirInst::Mov16 { dst, src } => {
                        let di = dst.0 as usize;
                        let si = src.0 as usize;
                        if seen_cand.contains(di)
                            && !func.vregs[si].class.accepts_reg(PhysLoc::Reg16(pair_reg16))
                        {
                            copy_bytes[di] = copy_bytes[di].saturating_add(2);
                            copy_tstates[di] =
                                copy_tstates[di].saturating_add(8u64.saturating_mul(w));
                        }
                        if seen_cand.contains(si)
                            && !func.vregs[di].class.accepts_reg(PhysLoc::Reg16(pair_reg16))
                        {
                            copy_bytes[si] = copy_bytes[si].saturating_add(2);
                            copy_tstates[si] =
                                copy_tstates[si].saturating_add(8u64.saturating_mul(w));
                        }
                    }
                    VmirInst::Mov8 { dst, src } => {
                        let di = dst.0 as usize;
                        let si = src.0 as usize;
                        if seen_cand.contains(di) && !accepts_pair8(func.vregs[si].class) {
                            copy_bytes[di] = copy_bytes[di].saturating_add(1);
                            copy_tstates[di] =
                                copy_tstates[di].saturating_add(4u64.saturating_mul(w));
                        }
                        if seen_cand.contains(si) && !accepts_pair8(func.vregs[di].class) {
                            copy_bytes[si] = copy_bytes[si].saturating_add(1);
                            copy_tstates[si] =
                                copy_tstates[si].saturating_add(4u64.saturating_mul(w));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Walk each reachable block backward from `live_out` in O(I) to find every instruction
        // clobbering `pair` while any candidate vreg is live across it.
        let mut disqualified: HashMap<usize, bool> =
            cand_vregs.iter().map(|&vi| (vi, false)).collect();
        let mut calls_for: HashMap<usize, Vec<(usize, usize)>> =
            cand_vregs.iter().map(|&vi| (vi, Vec::new())).collect();

        for &bi in &vcfg.rpo {
            let bb = &func.blocks[bi];
            let mut live = liveness.live_out[bi].clone();
            if let VmirTerm::Djnz {
                counter_in,
                counter_out,
                ..
            } = bb.term
            {
                live.remove(counter_out.0 as usize);
                live.insert(counter_in.0 as usize);
            } else {
                bb.term.for_each_use(|v| {
                    live.insert(v.0 as usize);
                });
            }

            for (ii, inst) in bb.insts.iter().enumerate().rev() {
                inst.for_each_def(|v| {
                    live.remove(v.0 as usize);
                });

                if inst.extra_clobbers().intersects(pair) {
                    let call_ok = match inst {
                        VmirInst::Call {
                            target,
                            rets,
                            caller_save,
                            ..
                        } => {
                            !call_has_stack_args[bi][ii]
                                && !crate::peephole::liveness::is_stack_arg_runtime_helper(target)
                                && !caller_save.intersects(pair)
                                // Fixed argument moves precede PUSH. Interference
                                // already protects live-through values during setup.
                                // POP must not overwrite a result, however.
                                && !rets.iter().any(|(_, loc)| loc.mask().intersects(pair))
                        }
                        _ => false,
                    };
                    for &vi in &cand_vregs {
                        if !live.contains(vi) || disqualified[&vi] {
                            continue;
                        }
                        if call_ok {
                            calls_for.get_mut(&vi).unwrap().push((bi, ii));
                        } else {
                            disqualified.insert(vi, true);
                        }
                    }
                }

                inst.for_each_use(|u| {
                    live.insert(u.0 as usize);
                });
            }
        }

        let mut surviving: Vec<usize> = cand_vregs
            .into_iter()
            .filter(|vi| !disqualified[vi] && !calls_for[vi].is_empty())
            .collect();
        if surviving.is_empty() {
            continue;
        }

        let spill_cost = |vi: usize| -> (u64, u64) {
            (
                ram[vi].0.saturating_sub(copy_bytes[vi]),
                ram[vi].1.saturating_sub(copy_tstates[vi]),
            )
        };

        surviving.sort_unstable_by(|&a, &b| {
            let (sba, sta) = spill_cost(a);
            let (sbb, stb) = spill_cost(b);
            let key_a = (djnz_cnt[a] != 0, sta.saturating_add(sba.saturating_mul(8)));
            let key_b = (djnz_cnt[b] != 0, stb.saturating_add(sbb.saturating_mul(8)));
            key_b.cmp(&key_a).then_with(|| Reverse(b).cmp(&Reverse(a)))
        });

        // Evaluate best single W16 candidate vs greedy W8 pack into `(hi_slot, lo_slot)`.
        let mut pair_best: Option<(NetScore, CallSites, Vec<usize>)> = None;

        for &vi in &surviving {
            if func.vregs[vi].width != VRegWidth::W16 {
                continue;
            }
            let calls: BTreeSet<(usize, usize)> = calls_for[&vi].iter().copied().collect();
            let (saved_b, saved_t) = spill_cost(vi);
            let (save_b, save_t) = compute_caller_save_cost(func, vcfg, pair, &[vi], &calls);
            if is_profitable(saved_b, saved_t, save_b, save_t) {
                let sc = net_score(saved_b, saved_t, save_b, save_t);
                if pair_best.as_ref().is_none_or(|(prev_sc, ..)| sc > *prev_sc) {
                    pair_best = Some((sc, calls, vec![vi]));
                }
            }
        }

        let mut hi_slot: Vec<usize> = Vec::new();
        let mut lo_slot: Vec<usize> = Vec::new();
        let mut w8_chosen: Vec<usize> = Vec::new();
        let mut w8_calls: BTreeSet<(usize, usize)> = BTreeSet::new();
        let mut w8_saved_b = 0u64;
        let mut w8_saved_t = 0u64;
        let mut w8_save_b = 0u64;
        let mut w8_save_t = 0u64;

        for &vi in &surviving {
            if func.vregs[vi].width != VRegWidth::W8 {
                continue;
            }
            let (can_hi, can_lo) = cand_slots[&vi];
            let fits_hi = can_hi && hi_slot.iter().all(|&o| !graph.adj.contains(vi, o));
            let fits_lo = can_lo && lo_slot.iter().all(|&o| !graph.adj.contains(vi, o));
            let target_hi = if can_hi && !can_lo {
                if fits_hi { Some(true) } else { None }
            } else if !can_hi && can_lo {
                if fits_lo { Some(false) } else { None }
            } else if fits_lo {
                // Prefer `lo_slot` (`C`/`E`) so `B` stays free for `B8` (`DJNZ`).
                Some(false)
            } else if fits_hi {
                Some(true)
            } else {
                None
            };
            let Some(go_hi) = target_hi else {
                continue;
            };

            let (sb, st) = spill_cost(vi);
            let mut trial_chosen = w8_chosen.clone();
            trial_chosen.push(vi);
            let mut trial_calls = w8_calls.clone();
            trial_calls.extend(calls_for[&vi].iter().copied());
            let new_saved_b = w8_saved_b.saturating_add(sb);
            let new_saved_t = w8_saved_t.saturating_add(st);
            let (new_save_b, new_save_t) =
                compute_caller_save_cost(func, vcfg, pair, &trial_chosen, &trial_calls);

            let accept = if w8_chosen.is_empty() {
                true
            } else {
                let old_prof = is_profitable(w8_saved_b, w8_saved_t, w8_save_b, w8_save_t);
                let new_prof = is_profitable(new_saved_b, new_saved_t, new_save_b, new_save_t);
                let old_sc = net_score(w8_saved_b, w8_saved_t, w8_save_b, w8_save_t);
                let new_sc = net_score(new_saved_b, new_saved_t, new_save_b, new_save_t);
                (!old_prof && new_prof) || (new_prof == old_prof && new_sc > old_sc)
            };

            if accept {
                if go_hi {
                    hi_slot.push(vi);
                } else {
                    lo_slot.push(vi);
                }
                w8_chosen = trial_chosen;
                w8_calls = trial_calls;
                w8_saved_b = new_saved_b;
                w8_saved_t = new_saved_t;
                w8_save_b = new_save_b;
                w8_save_t = new_save_t;
            }
        }

        if !w8_chosen.is_empty() && is_profitable(w8_saved_b, w8_saved_t, w8_save_b, w8_save_t) {
            let sc = net_score(w8_saved_b, w8_saved_t, w8_save_b, w8_save_t);
            if pair_best.as_ref().is_none_or(|(prev_sc, ..)| sc > *prev_sc) {
                pair_best = Some((sc, w8_calls, w8_chosen));
            }
        }

        if let Some((sc, calls, saved)) = pair_best
            && best_choice
                .as_ref()
                .is_none_or(|(prev_sc, ..)| sc > *prev_sc)
        {
            best_choice = Some((sc, pair, calls, saved));
        }
    }

    let (_, best_pair, selected_calls, saved) = best_choice?;

    for (bi, ii) in selected_calls {
        if let VmirInst::Call {
            clobbers,
            caller_save,
            ..
        } = &mut func.blocks[bi].insts[ii]
        {
            *caller_save = caller_save.union(best_pair);
            *clobbers = RegMask(clobbers.0 & !best_pair.0);
        }
    }
    Some(saved.into_iter().map(|v| VReg(v as u32)).collect())
}

/// Clears any `caller_save` `BC`/`DE` bits on `VmirInst::Call` where no vreg live across the
/// call was actually allocated to that physical pair, restoring those bits to `clobbers`.
fn trim_unused_call_caller_saves(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    coloring: &HashMap<VReg, PhysLoc>,
) {
    for &bi in &vcfg.rpo {
        let bb = &mut func.blocks[bi];
        let mut live = liveness.live_out[bi].clone();
        bb.term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        bb.term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for inst in bb.insts.iter_mut().rev() {
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            if let VmirInst::Call {
                clobbers,
                caller_save,
                ..
            } = inst
                && *caller_save != RegMask::NONE
            {
                let mut live_across_phys = RegMask::NONE;
                for vi in live.iter() {
                    if let Some(&loc) = coloring.get(&VReg(vi as u32)) {
                        live_across_phys = live_across_phys.union(loc.mask());
                    }
                }
                for pair in [RegMask::BC, RegMask::DE] {
                    if caller_save.contains(pair) && !live_across_phys.intersects(pair) {
                        *caller_save = RegMask(caller_save.0 & !pair.0);
                        *clobbers = clobbers.union(pair);
                    }
                }
            }
            inst.for_each_use(|u| {
                live.insert(u.0 as usize);
            });
        }
    }
}
