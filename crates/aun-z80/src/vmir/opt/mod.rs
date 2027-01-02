//! Pre-allocation, bank-agnostic local VMIR optimizations (Phase 5.1c).
//!
//! Runs on virtual-register [`VmirFunction`] *before* register allocation and lazy shadow-bank
//! mode switching (`Exx`/`ExAf` do not exist yet), so every transformation applies identically
//! to both Main-bank and Shadow-bank code with zero bank-switching complexity:
//!
//! 1. Single-use temporary `Mov8`/`Mov16` chain collapse (`a -> tmp -> dst` => `a -> dst`).
//! 2. Intra-block short-window redundant `LoadMem*`/`LoadFrame*` forwarding and dead local
//!    frame store elimination (strictly non-volatile, alias-safe).
//! 3. Consecutive static byte access `HL` pointer chaining (`ld hl, sym; ld r, (hl); inc hl; ...`,
//!    `ld (hl), imm`, `add a, (hl)`) gated on exact Z80 byte and T-state profitability so neither
//!    `OptGoal::Speed` nor `OptGoal::Size` ever regresses.

mod bit_route;
mod block_copy;
mod byte_average;
mod byte_chain;
mod cfg;
mod fields;
mod local;
mod near_values;
pub(super) mod pointer;
mod reload;
mod schedule;
mod shift_test;
mod sink;
mod stepping;
mod tested_bits;
mod unchanged_copies;
mod zero_test;

use super::flags::{self, FlagLiveness};
use super::shadow_bank::{inst_reads_flags, inst_writes_flags};
use super::*;
use std::collections::HashMap;

/// Choices in which a function returned by [`optimize_vmir_pre_alloc`] differs from the main one.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Version {
    /// Several short-lived pointers instead of one that [`stepping`] moves between them.
    pub fixed_pointers: bool,
    /// Computed addresses may wait in an index register while a call runs.
    pub copied_pointers: bool,
}

/// Runs pre-allocation local and loop-level optimizations on `func` in $O(N)$ / $O(N \log N)$ time.
///
/// Returns other versions of the function whose value depends on the registers that end up free,
/// which only an allocation can tell.
pub fn optimize_vmir_pre_alloc(
    func: &mut VmirFunction,
    size_mode: bool,
) -> Vec<(Version, VmirFunction)> {
    if func.blocks.is_empty() {
        return Vec::new();
    }
    cfg::merge_straight_lines(func);
    super::regalloc::eliminate_dead_pure_defs(func, &super::liveness::VmirCfg::build(func));
    fields::promote_private_frame_fields(func);
    local::step_in_place(func);
    fold_pair_join_split(func);
    local::compute_only_low_byte(func, false);
    local::share_pair_splits(func);
    zero_test::chain_zero_tests(func);
    reload::reuse_recent_loads(func);
    near_values::derive_from_near_values(func);
    local::compute_only_low_byte(func, true);
    propagate_single_def_copies(func);
    local::share_shift_steps(func);
    unchanged_copies::read_unchanged_originals(func);
    collapse_local_single_use_moves(func);
    local::drop_undemanded_masks(func);
    schedule::collapse_local_inplace_rmw_brackets(func);
    schedule::fold_ptr_store_ind8_copy(func);
    cfg::fold_cmp_sub_carry_branch(func);
    forward_local_mem_and_kill_dead_stores(func);
    collapse_local_single_use_moves(func);
    schedule::collapse_local_inplace_rmw_brackets(func);
    schedule::fold_ptr_store_ind8_copy(func);
    schedule::schedule_jump_preheader_defs(func);
    byte_average::halve_byte_sums(func);
    bit_route::route_bits_through_carry(func);
    shift_test::test_bits_by_shifting(func);
    tested_bits::update_tested_bits(func);
    fold_mem_ops(func);
    local::fold_static_rmw(func);
    local::hoist_common_arm_prefix(func);
    local::read_halves_from_split(func);
    local::split_again_in_later_blocks(func);
    cfg::hoist_const_arm(func);
    cfg::name_join_variable_early(func);
    local::reload_params_at_copies(func);
    local::add_onto_latest_sum(func);
    local::start_from_latest_byte(func);
    canonicalize_add16_const_rhs(func);
    hoist_loop_invariant_const16(func);
    pointer::fold_shared_disp_into_base(func);
    pointer::fold_shared_disp_into_global_bytes(func);
    pointer::walk_fields_with_cursor(func);
    block_copy::continue_from_copy_ends(func);
    free_plain_copies(func);
    let mut others = Vec::new();
    if let Some(fixed) = stepping::step_through_offsets(func) {
        let version = Version {
            fixed_pointers: true,
            ..Version::default()
        };
        others.push((version, fixed));
    }
    for f in std::iter::once(&mut *func).chain(others.iter_mut().map(|(_, f)| f)) {
        optimize_operand_order(f, size_mode);
    }
    let copied: Vec<_> = std::iter::once((Version::default(), &*func))
        .chain(others.iter().map(|(v, f)| (*v, f)))
        .filter_map(|(version, f)| {
            let version = Version {
                copied_pointers: true,
                ..version
            };
            Some((version, pointer::copy_joined_pointers_over_calls(f)?))
        })
        .collect();
    others.extend(copied);
    others
}

/// Lifts the demand for `HL` from words that instructions only copy, because the arithmetic that
/// needed it has been folded away.
fn free_plain_copies(func: &mut VmirFunction) {
    let mut demanded = vec![false; func.vregs.len()];
    for bb in &func.blocks {
        let mut demand = |v: VReg| demanded[v.0 as usize] = true;
        for inst in &bb.insts {
            if !matches!(inst, VmirInst::Mov16 { .. }) {
                inst.for_each_use(&mut demand);
                inst.for_each_def(&mut demand);
            }
        }
        bb.term.for_each_use(&mut demand);
        bb.term.for_each_def(&mut demand);
    }
    for (info, demanded) in func.vregs.iter_mut().zip(demanded) {
        if !demanded && info.class == RegClass::Hl16 {
            info.class = RegClass::Any16;
        }
    }
}

/// The passes that depend on where pointers ended up.
fn optimize_operand_order(func: &mut VmirFunction, size_mode: bool) {
    sink::sink_defs_to_first_use(func, true);
    pointer::share_static_pointer(func);
    byte_chain::chain_consecutive_static_byte_ops(func, size_mode);
    sink::sink_defs_into_arms(func);
    sink::sink_store_addresses(func);
    sink::sink_defs_to_first_use(func, false);
    local::raise_last_use_stores(func);
}

/// Folds intra-block `PairJoin { dst: p, hi, lo }` followed (within `<= 4` insts, optionally via
/// a single-use `Mov16`) by `PairSplit { hi: h2, lo: l2, src: p }` into direct `Mov8` copies.
fn fold_pair_join_split(func: &mut VmirFunction) {
    const MAX_DIST: usize = 4;
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| defs[v.0 as usize] == 1 && uses[v.0 as usize] == 1;
    for bb in &mut func.blocks {
        let n = bb.insts.len();
        if n < 2 {
            continue;
        }
        let mut origins: HashMap<VReg, (VReg, VReg, usize, Vec<usize>)> = HashMap::new();
        let mut dead = vec![false; n];
        let mut repl: HashMap<usize, Vec<VmirInst>> = HashMap::new();
        let mut in_volatile = 0usize;
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile += 1;
                    origins.clear();
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    origins.clear();
                    continue;
                }
                _ if in_volatile > 0 => continue,
                _ => {}
            }
            if let VmirInst::PairSplit {
                hi: h2,
                lo: l2,
                src,
            } = *inst
                && h2 != l2
                && let Some((hi, lo, start_ii, kills)) = origins.get(&src).cloned()
                && ii - start_ii <= MAX_DIST
                && (h2 != lo || l2 != hi)
            {
                let order = if h2 != lo {
                    [(h2, hi), (l2, lo)]
                } else {
                    [(l2, lo), (h2, hi)]
                };
                let seq = order
                    .into_iter()
                    .filter(|(d, s)| d != s)
                    .map(|(dst, src)| VmirInst::Mov8 { dst, src })
                    .collect();
                for ki in kills {
                    dead[ki] = true;
                }
                repl.insert(ii, seq);
            }
            inst.for_each_def(|d| {
                origins.retain(|&k, (h, l, _, _)| k != d && *h != d && *l != d);
            });
            match *inst {
                VmirInst::PairJoin { dst, hi, lo } => {
                    let kills = if single(dst) { vec![ii] } else { Vec::new() };
                    origins.insert(dst, (hi, lo, ii, kills));
                }
                VmirInst::Mov16 { dst, src } if dst != src => {
                    if let Some((hi, lo, start_ii, mut kills)) = origins.get(&src).cloned()
                        && ii - start_ii <= MAX_DIST
                    {
                        if single(dst) {
                            kills.push(ii);
                        } else {
                            kills.clear();
                        }
                        origins.insert(dst, (hi, lo, start_ii, kills));
                    }
                }
                _ => {}
            }
        }
        apply_inst_replacements(&mut bb.insts, &dead, &mut repl);
    }
}

fn apply_inst_replacements(
    insts: &mut Vec<VmirInst>,
    dead: &[bool],
    repl: &mut HashMap<usize, Vec<VmirInst>>,
) {
    if repl.is_empty() {
        return;
    }
    let old = std::mem::take(insts);
    let mut next = Vec::with_capacity(old.len() + repl.len() * 2);
    for (ii, inst) in old.into_iter().enumerate() {
        if dead[ii] {
            continue;
        }
        if let Some(seq) = repl.remove(&ii) {
            next.extend(seq);
        } else {
            next.push(inst);
        }
    }
    *insts = next;
}

fn is_pinned_reg_class(cls: RegClass) -> bool {
    matches!(
        cls,
        RegClass::Acc8 | RegClass::B8 | RegClass::Hl16 | RegClass::Fixed8(_) | RegClass::Fixed16(_)
    )
}

fn is_acc_class_opt(cls: RegClass) -> bool {
    matches!(
        cls,
        RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
    )
}

fn remove_inst_indices(insts: &mut Vec<VmirInst>, idxs: &mut Vec<usize>) {
    if idxs.is_empty() {
        return;
    }
    idxs.sort_unstable();
    idxs.dedup();
    let mut keep = vec![true; insts.len()];
    for &i in idxs.iter() {
        keep[i] = false;
    }
    let mut k = 0usize;
    insts.retain(|_| {
        let f = keep[k];
        k += 1;
        f
    });
}

fn dominates_bb(vcfg: &super::liveness::VmirCfg, dom: usize, mut node: usize) -> bool {
    if vcfg.idom[node].is_none() || vcfg.idom[dom].is_none() {
        return false;
    }
    loop {
        if node == dom {
            return true;
        }
        let parent = vcfg.idom[node].unwrap();
        if parent == node {
            return false;
        }
        node = parent;
    }
}

fn def_loc_dominates(
    vcfg: &super::liveness::VmirCfg,
    src_loc: (usize, usize),
    dst_loc: (usize, usize),
) -> bool {
    if src_loc.0 == dst_loc.0 {
        src_loc.1 < dst_loc.1
    } else {
        dominates_bb(vcfg, src_loc.0, dst_loc.0)
    }
}

fn infer_operand_eff_classes(func: &VmirFunction) -> (Vec<RegClass>, Vec<bool>) {
    let nv = func.vregs.len();
    let mut eff: Vec<RegClass> = func.vregs.iter().map(|v| v.class).collect();
    let mut conflict = vec![false; nv];
    let mut req = |v: VReg, cls: RegClass| {
        let vi = v.0 as usize;
        if let Some(inter) = eff[vi].intersect(cls) {
            eff[vi] = inter;
        } else {
            conflict[vi] = true;
        }
    };
    let ind_cls = |disp: i8| {
        if disp != 0 {
            RegClass::Index16
        } else {
            RegClass::Ptr16
        }
    };
    for bb in &func.blocks {
        for inst in &bb.insts {
            match *inst {
                VmirInst::Alu8 { dst, lhs, rhs, .. } => {
                    req(lhs, RegClass::Acc8);
                    if let Some(d) = dst {
                        req(d, RegClass::Acc8);
                    }
                    match rhs {
                        VOp8::VReg(rv)
                            if rv != lhs && !is_acc_class_opt(func.vregs[rv.0 as usize].class) =>
                        {
                            req(rv, RegClass::Gpr8);
                        }
                        VOp8::Ind { base, disp } => req(base, ind_cls(disp)),
                        _ => {}
                    }
                }
                VmirInst::Neg { dst, src }
                | VmirInst::Cpl { dst, src }
                | VmirInst::Rlca { dst, src }
                | VmirInst::Rrca { dst, src }
                | VmirInst::Rla { dst, src }
                | VmirInst::Rra { dst, src } => {
                    req(dst, RegClass::Acc8);
                    req(src, RegClass::Acc8);
                }
                VmirInst::LoadFrame8 { dst: v, .. }
                | VmirInst::LoadMem8 { dst: v, .. }
                | VmirInst::PortIn { dst: v, .. }
                | VmirInst::StoreFrame8 { src: v, .. }
                | VmirInst::StoreMem8 { src: v, .. }
                | VmirInst::PushByte8(v)
                | VmirInst::PortOut { src: v, .. } => req(v, RegClass::Acc8),
                VmirInst::PortInReg { port, dst: v } | VmirInst::PortOutReg { port, src: v } => {
                    req(port, RegClass::Fixed8(PhysReg8::C));
                    req(v, RegClass::Acc8);
                }
                VmirInst::LoadInd8 { dst, base, disp } => {
                    if disp != 0 {
                        req(base, RegClass::Index16);
                    } else if !is_acc_class_opt(func.vregs[dst.0 as usize].class)
                        && !matches!(
                            func.vregs[base.0 as usize].class,
                            RegClass::Fixed16(
                                PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt
                            )
                        )
                    {
                        req(base, RegClass::Ptr16);
                    }
                }
                VmirInst::StoreInd8 { base, disp, src } => {
                    if disp != 0 {
                        req(base, RegClass::Index16);
                    } else if !matches!(
                        src,
                        VOp8::VReg(v) if is_acc_class_opt(func.vregs[v.0 as usize].class)
                    ) {
                        req(base, RegClass::Ptr16);
                    }
                }
                VmirInst::LoadInd16 { dst: g, base, disp }
                | VmirInst::StoreInd16 { base, disp, src: g } => {
                    req(base, ind_cls(disp));
                    req(g, RegClass::Gpr16);
                }
                VmirInst::Add16 { dst, lhs, rhs } => {
                    req(dst, RegClass::Ptr16);
                    req(lhs, RegClass::Ptr16);
                    req(
                        rhs,
                        if rhs != lhs {
                            RegClass::BcDe16
                        } else {
                            RegClass::Ptr16
                        },
                    );
                }
                VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
                    req(dst, RegClass::Hl16);
                    req(lhs, RegClass::Hl16);
                    req(
                        rhs,
                        if rhs != lhs {
                            RegClass::BcDe16
                        } else {
                            RegClass::Hl16
                        },
                    );
                }
                VmirInst::Bit {
                    target: VOp8::Ind { base, disp },
                    ..
                }
                | VmirInst::RmwInd { base, disp, .. } => req(base, ind_cls(disp)),
                VmirInst::PairSplit { src: g, .. } | VmirInst::PairJoin { dst: g, .. } => {
                    req(g, RegClass::Gpr16);
                }
                _ => {}
            }
        }
        match bb.term {
            VmirTerm::Djnz {
                counter_in,
                counter_out,
                ..
            } => {
                req(counter_in, RegClass::B8);
                req(counter_out, RegClass::B8);
            }
            VmirTerm::JpInd(v) => req(v, RegClass::Ptr16),
            _ => {}
        }
    }
    (eff, conflict)
}

fn rewrite_vreg_uses_in_term(term: &mut VmirTerm, repl: &HashMap<VReg, VReg>) {
    let ru = |v: &mut VReg| {
        if let Some(&t) = repl.get(v) {
            *v = t;
        }
    };
    match term {
        VmirTerm::Djnz { counter_in, .. } => ru(counter_in),
        VmirTerm::Ret { vals, .. } => vals.iter_mut().for_each(|(v, _)| ru(v)),
        VmirTerm::JpInd(v) => ru(v),
        VmirTerm::Jump(_) | VmirTerm::CondJump { .. } | VmirTerm::Reti | VmirTerm::Unreachable => {}
    }
}

/// Global $O(N)$ single-def copy propagation across reachable blocks.
///
/// Eliminates redundant aliases (`Mov8`/`Mov16 { dst, src }`) where both `dst` and `src` have a
/// unique definition, `src` dominates `dst`, `dst` is not live across `def(src)` (safe under
/// loops), and merging does not violate register-class or `IX`/`IY` clobber constraints.
fn propagate_single_def_copies(func: &mut VmirFunction) {
    use super::liveness::{BitSet, VmirCfg, VmirLiveness};
    use std::collections::HashSet;

    let nv = func.vregs.len();
    if nv == 0 || func.blocks.is_empty() {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);

    let mut entry_param_loc: Vec<Option<PhysLoc>> = vec![None; nv];
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; nv];
    for &(v, loc) in &func.entry_params {
        let vi = v.0 as usize;
        if vi < nv {
            entry_param_loc[vi] = Some(loc);
            if liveness.def_count[vi] == 1 {
                def_loc[vi] = Some((0, 0));
            }
        }
    }

    let mut raw_mov_src: Vec<Option<VReg>> = vec![None; nv];
    let mut cands: Vec<(usize, usize, VReg, VReg)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut in_volatile = 0usize;
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => in_volatile = in_volatile.saturating_add(1),
                VmirInst::VolatileEnd => in_volatile = in_volatile.saturating_sub(1),
                _ => {}
            }
            inst.for_each_def(|v| {
                if (v.0 as usize) < nv && liveness.def_count[v.0 as usize] == 1 {
                    def_loc[v.0 as usize] = Some((bi, ii + 1));
                }
            });
            if in_volatile == 0
                && let Some((_, dst, src)) = mov_info(inst)
                && dst != src
            {
                let (di, si) = (dst.0 as usize, src.0 as usize);
                if di < nv
                    && si < nv
                    && liveness.def_count[di] == 1
                    && liveness.def_count[si] == 1
                    && entry_param_loc[di].is_none()
                    && !func.vregs[di].unspillable
                    && !func.vregs[si].unspillable
                    && !liveness.live_in[0].contains(di)
                    && vcfg.idom[bi].is_some()
                {
                    raw_mov_src[di] = Some(src);
                    cands.push((bi, ii, dst, src));
                }
            }
        }
        bb.term.for_each_def(|v| {
            if (v.0 as usize) < nv && liveness.def_count[v.0 as usize] == 1 {
                def_loc[v.0 as usize] = Some((bi, bb.insts.len() + 1));
            }
        });
    }
    if cands.is_empty() {
        return;
    }

    let mut rpo_pos = vec![usize::MAX; func.blocks.len()];
    for (pos, &bi) in vcfg.rpo.iter().enumerate() {
        rpo_pos[bi] = pos;
    }
    cands.sort_unstable_by_key(|&(bi, ii, _, _)| (rpo_pos[bi], ii));

    let mut check_at_def: HashMap<VReg, Vec<VReg>> = HashMap::new();
    let (mut check_ix_clobber, mut check_iy_clobber) = (false, false);
    for &(_, _, dst, src) in &cands {
        let Some(dloc) = def_loc[dst.0 as usize] else {
            continue;
        };
        let mut cur = src;
        for _ in 0..8 {
            let Some(sloc) = def_loc[cur.0 as usize] else {
                break;
            };
            if !def_loc_dominates(&vcfg, sloc, dloc) {
                break;
            }
            check_at_def.entry(cur).or_default().push(dst);
            match func.vregs[cur.0 as usize].class {
                RegClass::Fixed16(PhysReg16::IX) => check_ix_clobber = true,
                RegClass::Fixed16(PhysReg16::IY) => check_iy_clobber = true,
                _ => {}
            }
            let Some(next) = raw_mov_src[cur.0 as usize].filter(|&n| n != cur && n != dst) else {
                break;
            };
            cur = next;
        }
    }

    // Single $O(N)$ backward liveness pass for loop-carried interference & IX/IY clobber checks.
    let mut interferes_with_def: HashSet<(VReg, VReg)> = HashSet::new();
    let (mut crosses_ix, mut crosses_iy) = (BitSet::new(nv), BitSet::new(nv));
    let mut mark_def = |v: VReg, live: &BitSet| {
        if let Some(dsts) = check_at_def.get(&v) {
            for &d in dsts {
                if live.contains(d.0 as usize) {
                    interferes_with_def.insert((d, v));
                }
            }
        }
    };
    for (bi, bb) in func.blocks.iter().enumerate() {
        if vcfg.idom[bi].is_none() {
            continue;
        }
        let mut live = liveness.live_out[bi].clone();
        bb.term.for_each_def(|v| {
            mark_def(v, &live);
            live.remove(v.0 as usize);
        });
        bb.term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for inst in bb.insts.iter().rev() {
            inst.for_each_def(|v| mark_def(v, &live));
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            if check_ix_clobber || check_iy_clobber {
                let extra = inst.extra_clobbers();
                let mut clob_ix = check_ix_clobber && extra.contains(RegMask::IX);
                let mut clob_iy = check_iy_clobber && extra.contains(RegMask::IY);
                inst.for_each_def(|d| match func.vregs[d.0 as usize].class {
                    RegClass::Fixed16(PhysReg16::IX) if check_ix_clobber => clob_ix = true,
                    RegClass::Fixed16(PhysReg16::IY) if check_iy_clobber => clob_iy = true,
                    _ => {}
                });
                if let VmirInst::Call { rets, .. }
                | VmirInst::CallInd { rets, .. }
                | VmirInst::InlineAsm { defs: rets, .. } = inst
                {
                    clob_ix |= check_ix_clobber
                        && rets
                            .iter()
                            .any(|&(_, l)| l == PhysLoc::Reg16(PhysReg16::IX));
                    clob_iy |= check_iy_clobber
                        && rets
                            .iter()
                            .any(|&(_, l)| l == PhysLoc::Reg16(PhysReg16::IY));
                }
                if clob_ix {
                    crosses_ix.union_with(&live);
                }
                if clob_iy {
                    crosses_iy.union_with(&live);
                }
            }
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }
    }

    let (mut cur_eff, has_conflict) = infer_operand_eff_classes(func);
    let mut repl: HashMap<VReg, VReg> = HashMap::new();
    let mut deleted: HashMap<usize, Vec<usize>> = HashMap::new();

    for (bi, ii, dst, src) in cands {
        let mut root = src;
        for _ in 0..8 {
            let Some(&next) = repl.get(&root) else { break };
            root = next;
        }
        if root == dst || repl.contains_key(&root) {
            continue;
        }
        let (ri, di) = (root.0 as usize, dst.0 as usize);
        let (Some(rloc), Some(dloc)) = (def_loc[ri], def_loc[di]) else {
            continue;
        };
        if !def_loc_dominates(&vcfg, rloc, dloc)
            || interferes_with_def.contains(&(dst, root))
            || has_conflict[ri]
            || has_conflict[di]
        {
            continue;
        }
        let (root_cls, dst_cls) = (func.vregs[ri].class, func.vregs[di].class);
        let (root_eff, dst_eff) = (cur_eff[ri], cur_eff[di]);
        if is_pinned_reg_class(dst_cls) || is_pinned_reg_class(dst_eff) {
            continue;
        }
        let root_ok = match root_cls {
            RegClass::Fixed16(PhysReg16::IX) => {
                !crosses_ix.contains(di) && root_cls.intersect(dst_eff) == Some(root_cls)
            }
            RegClass::Fixed16(PhysReg16::IY) => {
                !crosses_iy.contains(di) && root_cls.intersect(dst_eff) == Some(root_cls)
            }
            _ => !is_pinned_reg_class(root_cls) && !is_pinned_reg_class(root_eff),
        };
        let (Some(merged_cls), Some(merged_eff)) =
            (root_cls.intersect(dst_cls), root_eff.intersect(dst_eff))
        else {
            continue;
        };
        let entry_ok = entry_param_loc[ri]
            .is_none_or(|loc| !root_eff.accepts_reg(loc) || merged_eff.accepts_reg(loc));
        if !root_ok
            || !entry_ok
            || (merged_eff == RegClass::BcDe16 && root_eff != RegClass::BcDe16)
            || (is_pinned_reg_class(merged_eff) && root_eff != merged_eff)
        {
            continue;
        }
        repl.insert(dst, root);
        deleted.entry(bi).or_default().push(ii);
        func.vregs[ri].class = merged_cls;
        cur_eff[ri] = merged_eff;
    }

    if repl.is_empty() {
        return;
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        for inst in &mut bb.insts {
            rewrite_vreg_uses_in_inst(inst, &repl);
        }
        rewrite_vreg_uses_in_term(&mut bb.term, &repl);
        if let Some(mut idxs) = deleted.remove(&bi) {
            remove_inst_indices(&mut bb.insts, &mut idxs);
        }
    }
}

pub(super) fn compute_vreg_use_def_counts(func: &VmirFunction) -> (Vec<u32>, Vec<u32>) {
    let nv = func.vregs.len();
    let (mut uses, mut defs) = (vec![0u32; nv], vec![0u32; nv]);
    let inc = |arr: &mut [u32], v: VReg| {
        if let Some(c) = arr.get_mut(v.0 as usize) {
            *c = c.saturating_add(1);
        }
    };
    for &(v, _) in &func.entry_params {
        inc(&mut defs, v);
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| inc(&mut uses, v));
            inst.for_each_def(|v| inc(&mut defs, v));
        }
        bb.term.for_each_use(|v| inc(&mut uses, v));
        bb.term.for_each_def(|v| inc(&mut defs, v));
    }
    (uses, defs)
}

fn frame_store_info(inst: &VmirInst) -> Option<(bool, FrameSlotId, i16, VReg)> {
    match *inst {
        VmirInst::StoreFrame8 { slot, offset, src } => Some((false, slot, offset, src)),
        VmirInst::StoreFrame16 { slot, offset, src } => Some((true, slot, offset, src)),
        _ => None,
    }
}

fn frame_load_info(inst: &VmirInst) -> Option<(bool, FrameSlotId, i16, VReg)> {
    match *inst {
        VmirInst::LoadFrame8 { dst, slot, offset } => Some((false, slot, offset, dst)),
        VmirInst::LoadFrame16 { dst, slot, offset } => Some((true, slot, offset, dst)),
        _ => None,
    }
}

fn mov_info(inst: &VmirInst) -> Option<(bool, VReg, VReg)> {
    match *inst {
        VmirInst::Mov8 { dst, src } => Some((false, dst, src)),
        VmirInst::Mov16 { dst, src } => Some((true, dst, src)),
        _ => None,
    }
}

fn make_frame_store(w16: bool, slot: FrameSlotId, offset: i16, src: VReg) -> VmirInst {
    if w16 {
        VmirInst::StoreFrame16 { slot, offset, src }
    } else {
        VmirInst::StoreFrame8 { slot, offset, src }
    }
}

fn make_mov(w16: bool, dst: VReg, src: VReg) -> VmirInst {
    if w16 {
        VmirInst::Mov16 { dst, src }
    } else {
        VmirInst::Mov8 { dst, src }
    }
}

/// Collapses adjacent single-use copy chains, redundant ping-pong copies (`Mov(r2,r1); Mov(r1,r2)`),
/// single-use `Mov; StoreFrame`, and single-load `StoreFrame(s1,x); LoadFrame(y,s1); StoreFrame(s2,y)`.
fn collapse_local_single_use_moves(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| uses[v.0 as usize] == 1 && defs[v.0 as usize] == 1;
    let mut slot_reads = vec![0u32; func.frame_slots.len()];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let VmirInst::LoadFrame8 { slot, .. }
            | VmirInst::LoadFrame16 { slot, .. }
            | VmirInst::FrameAddr { slot, .. } = *inst
                && let Some(c) = slot_reads.get_mut(slot.0 as usize)
            {
                *c = c.saturating_add(1);
            }
        }
    }
    let single_read_slot = |slot: FrameSlotId| {
        !func
            .frame_slots
            .get(slot.0 as usize)
            .is_none_or(|s| s.addr_taken)
            && slot_reads.get(slot.0 as usize).copied() == Some(1)
    };
    let is_acc = |v: VReg| is_acc_class_opt(func.vregs[v.0 as usize].class);

    for bb in &mut func.blocks {
        if bb.insts.is_empty() {
            continue;
        }
        let mut out = Vec::with_capacity(bb.insts.len());
        let (mut in_vol, mut i) = (0usize, 0usize);
        while i < bb.insts.len() {
            match bb.insts[i] {
                VmirInst::VolatileBegin => {
                    in_vol += 1;
                    out.push(bb.insts[i].clone());
                    i += 1;
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_vol = in_vol.saturating_sub(1);
                    out.push(bb.insts[i].clone());
                    i += 1;
                    continue;
                }
                _ if in_vol > 0 => {
                    out.push(bb.insts[i].clone());
                    i += 1;
                    continue;
                }
                _ if mov_info(&bb.insts[i]).is_some_and(|(_, d, s)| d == s) => {
                    i += 1;
                    continue;
                }
                _ => {}
            }
            if i + 2 < bb.insts.len()
                && let (Some((w1, s1, o1, x)), Some((w2, s1b, o1b, y)), Some((w3, s2, o2, y2))) = (
                    frame_store_info(&bb.insts[i]),
                    frame_load_info(&bb.insts[i + 1]),
                    frame_store_info(&bb.insts[i + 2]),
                )
                && w1 == w2
                && w2 == w3
                && s1 == s1b
                && o1 == o1b
                && y == y2
                && single(y)
                && single_read_slot(s1)
            {
                out.push(make_frame_store(w1, s2, o2, x));
                i += 3;
                continue;
            }
            if i + 1 < bb.insts.len() {
                if let (Some((w1, r2, r1)), Some((w2, r1b, r2b))) =
                    (mov_info(&bb.insts[i]), mov_info(&bb.insts[i + 1]))
                    && w1 == w2
                {
                    if r1 == r1b && r2 == r2b {
                        if !single(r2) {
                            out.push(bb.insts[i].clone());
                        }
                        i += 2;
                        continue;
                    }
                    let any_cls = if w1 { RegClass::Any16 } else { RegClass::Any8 };
                    if r2 == r2b
                        && r2 != r1
                        && r2 != r1b
                        && single(r2)
                        && (func.vregs[r2.0 as usize].class == any_cls || is_acc(r2))
                    {
                        out.push(make_mov(w1, r1b, r1));
                        i += 2;
                        continue;
                    }
                }
                if let (VmirInst::Const16 { dst: mid, val }, VmirInst::Mov16 { dst, src: mid2 }) =
                    (&bb.insts[i], &bb.insts[i + 1])
                    && mid == mid2
                    && mid != dst
                    && single(*mid)
                {
                    out.push(VmirInst::Const16 {
                        dst: *dst,
                        val: val.clone(),
                    });
                    i += 2;
                    continue;
                }
                if let (Some((wm, mid, src)), Some((ws, slot, offset, mid2))) =
                    (mov_info(&bb.insts[i]), frame_store_info(&bb.insts[i + 1]))
                    && wm == ws
                    && mid == mid2
                    && single(mid)
                    && (wm || is_acc(src))
                {
                    out.push(make_frame_store(ws, slot, offset, src));
                    i += 2;
                    continue;
                }
            }
            out.push(bb.insts[i].clone());
            i += 1;
        }
        bb.insts = out;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum MemKey {
    Sym8(SymExpr),
    Sym16(SymExpr),
    Frame8(FrameSlotId, i16),
    Frame16(FrameSlotId, i16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SymBase {
    Sym(String),
    Abs,
}

fn split_sym_expr(expr: &SymExpr) -> (SymBase, i32) {
    match expr {
        SymExpr::Sym(s) => (SymBase::Sym(s.clone()), 0),
        SymExpr::SymOffset(s, off) => (SymBase::Sym(s.clone()), i32::from(*off)),
        SymExpr::Addr(a) => (SymBase::Abs, i32::from(*a)),
    }
}

pub(super) fn sym_ranges_may_overlap(a: &SymExpr, aw: i32, b: &SymExpr, bw: i32) -> bool {
    let (ba, oa) = split_sym_expr(a);
    let (bb, ob) = split_sym_expr(b);
    match (&ba, &bb) {
        (SymBase::Sym(sa), SymBase::Sym(sb)) => {
            if sa != sb {
                // Distinct Aun global / callee-param symbols (`__aun_vmir_g*` / `__aun_vmir_p*`)
                // are disjoint; conservatively treat unknown external symbol names as possibly
                // aliasing only if one lacks the synthetic prefix.
                let a_synth = sa.starts_with("__aun_vmir_");
                let b_synth = sb.starts_with("__aun_vmir_");
                if a_synth && b_synth {
                    return false;
                }
                return true;
            }
            oa < ob + bw && ob < oa + aw
        }
        (SymBase::Abs, SymBase::Abs) => oa < ob + bw && ob < oa + aw,
        _ => true,
    }
}

/// Forwards short-window (`<= 4` insts) intra-block store-to-load / duplicate loads and removes
/// overwritten unread stores to non-escaped local frame slots.
fn forward_local_mem_and_kill_dead_stores(func: &mut VmirFunction) {
    const MAX_FWD_DIST: usize = 4;

    let slot_addr_taken: Vec<bool> = func.frame_slots.iter().map(|s| s.addr_taken).collect();
    let is_slot_escaped =
        |sid: FrameSlotId| -> bool { slot_addr_taken.get(sid.0 as usize).copied().unwrap_or(true) };

    for bb in &mut func.blocks {
        let mut known: HashMap<MemKey, (VReg, usize)> = HashMap::new();
        let mut last_frame_store: HashMap<(FrameSlotId, i16, u8), usize> = HashMap::new();
        let mut dead_indices: Vec<usize> = Vec::new();
        let mut rewrites: Vec<(usize, VmirInst)> = Vec::new();
        let mut in_volatile = 0usize;

        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    known.clear();
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    known.clear();
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                    continue;
                }
                _ => {}
            }
            if in_volatile > 0 {
                match inst {
                    VmirInst::LoadFrame8 { slot, .. }
                    | VmirInst::LoadFrame16 { slot, .. }
                    | VmirInst::StoreFrame8 { slot, .. }
                    | VmirInst::StoreFrame16 { slot, .. } => {
                        last_frame_store.retain(|&(s, _, _), _| s != *slot);
                    }
                    _ => {}
                }
                continue;
            }
            // 1. Check forwarding opportunities before invalidation/def updates.
            match inst {
                VmirInst::LoadMem8 { dst, addr } => {
                    if let Some(&(src, pos)) = known.get(&MemKey::Sym8(addr.clone()))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov8 { dst: *dst, src }));
                    }
                }
                VmirInst::LoadMem16 { dst, addr } => {
                    if let Some(&(src, pos)) = known.get(&MemKey::Sym16(addr.clone()))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov16 { dst: *dst, src }));
                    }
                }
                VmirInst::LoadFrame8 { dst, slot, offset } => {
                    last_frame_store.retain(|&(s, _, _), _| s != *slot);
                    if let Some(&(src, pos)) = known.get(&MemKey::Frame8(*slot, *offset))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov8 { dst: *dst, src }));
                    }
                }
                VmirInst::LoadFrame16 { dst, slot, offset } => {
                    last_frame_store.retain(|&(s, _, _), _| s != *slot);
                    if let Some(&(src, pos)) = known.get(&MemKey::Frame16(*slot, *offset))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov16 { dst: *dst, src }));
                    }
                }
                _ => {}
            }

            // 2. Any VReg defined by `inst` invalidates cached entries holding that VReg.
            inst.for_each_def(|d| {
                known.retain(|_, (v, _)| *v != d);
            });

            // 3. Update memory alias state and dead-store tracker.
            match inst {
                VmirInst::LoadMem8 { dst, addr } => {
                    known.insert(MemKey::Sym8(addr.clone()), (*dst, ii));
                }
                VmirInst::LoadMem16 { dst, addr } => {
                    known.insert(MemKey::Sym16(addr.clone()), (*dst, ii));
                }
                VmirInst::LoadFrame8 { dst, slot, offset } => {
                    known.insert(MemKey::Frame8(*slot, *offset), (*dst, ii));
                }
                VmirInst::LoadFrame16 { dst, slot, offset } => {
                    known.insert(MemKey::Frame16(*slot, *offset), (*dst, ii));
                }
                VmirInst::StoreMem8 { addr, src } => {
                    known.retain(|k, _| match k {
                        MemKey::Sym8(a) => !sym_ranges_may_overlap(addr, 1, a, 1),
                        MemKey::Sym16(a) => !sym_ranges_may_overlap(addr, 1, a, 2),
                        MemKey::Frame8(_, _) | MemKey::Frame16(_, _) => true,
                    });
                    known.insert(MemKey::Sym8(addr.clone()), (*src, ii));
                }
                VmirInst::StoreMem16 { addr, src } => {
                    known.retain(|k, _| match k {
                        MemKey::Sym8(a) => !sym_ranges_may_overlap(addr, 2, a, 1),
                        MemKey::Sym16(a) => !sym_ranges_may_overlap(addr, 2, a, 2),
                        MemKey::Frame8(_, _) | MemKey::Frame16(_, _) => true,
                    });
                    known.insert(MemKey::Sym16(addr.clone()), (*src, ii));
                }
                VmirInst::StoreFrame8 { slot, offset, src }
                | VmirInst::StoreFrame16 { slot, offset, src } => {
                    let w16 = matches!(inst, VmirInst::StoreFrame16 { .. });
                    let w = if w16 { 2i16 } else { 1i16 };
                    if !is_slot_escaped(*slot) {
                        if let Some(prev) = last_frame_store.insert((*slot, *offset, w as u8), ii) {
                            dead_indices.push(prev);
                        }
                        last_frame_store.retain(|&(s, o, ow), _| {
                            s != *slot
                                || (ow == w as u8 && o == *offset)
                                || (o + i16::from(ow) <= *offset)
                                || (*offset + w <= o)
                        });
                    }
                    known.retain(|k, _| match k {
                        MemKey::Frame8(s, o) => *s != *slot || (*o < *offset || *offset + w <= *o),
                        MemKey::Frame16(s, o) => {
                            *s != *slot || (*o + 2 <= *offset || *offset + w <= *o)
                        }
                        _ => true,
                    });
                    let key = if w16 {
                        MemKey::Frame16(*slot, *offset)
                    } else {
                        MemKey::Frame8(*slot, *offset)
                    };
                    known.insert(key, (*src, ii));
                }
                VmirInst::LoadInd8 { .. } | VmirInst::LoadInd16 { .. } => {
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                }
                VmirInst::StoreInd8 { .. }
                | VmirInst::StoreInd16 { .. }
                | VmirInst::RmwInd { .. }
                | VmirInst::Call { .. }
                | VmirInst::CallInd { .. }
                | VmirInst::InlineAsm { .. }
                | VmirInst::Ldi
                | VmirInst::Ldir
                | VmirInst::PortIn { .. }
                | VmirInst::PortOut { .. }
                | VmirInst::PortInReg { .. }
                | VmirInst::PortOutReg { .. }
                | VmirInst::Di
                | VmirInst::Ei => {
                    known.retain(|k, _| match k {
                        MemKey::Frame8(s, _) | MemKey::Frame16(s, _) => !is_slot_escaped(*s),
                        MemKey::Sym8(_) | MemKey::Sym16(_) => false,
                    });
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                }
                _ => {}
            }
        }

        for (idx, repl) in rewrites {
            bb.insts[idx] = repl;
        }
        remove_inst_indices(&mut bb.insts, &mut dead_indices);
    }
}

/// `true` when `base` may be a pointer register that takes `disp` in a memory operand.
fn can_address(
    vregs: &[VRegInfo],
    eff_classes: &[RegClass],
    has_conflict: &[bool],
    base: VReg,
    disp: i8,
) -> bool {
    let bi = base.0 as usize;
    let req = if disp != 0 {
        RegClass::Index16
    } else {
        RegClass::Ptr16
    };
    bi < vregs.len()
        && !has_conflict[bi]
        && eff_classes[bi].intersect(req).is_some()
        && vregs[bi].class.intersect(req).is_some()
}

/// `true` when memory may be different after `inst`, or has to be accessed in order with it.
fn is_mem_write_or_barrier(inst: &VmirInst) -> bool {
    matches!(
        inst,
        VmirInst::StoreFrame8 { .. }
            | VmirInst::StoreFrame16 { .. }
            | VmirInst::StoreMem8 { .. }
            | VmirInst::StoreMem16 { .. }
            | VmirInst::StoreInd8 { .. }
            | VmirInst::StoreInd16 { .. }
            | VmirInst::RmwInd { .. }
            | VmirInst::Call { .. }
            | VmirInst::CallInd { .. }
            | VmirInst::InlineAsm { .. }
            | VmirInst::Ldi
            | VmirInst::Ldir
            | VmirInst::PortIn { .. }
            | VmirInst::PortOut { .. }
            | VmirInst::PortInReg { .. }
            | VmirInst::PortOutReg { .. }
            | VmirInst::Di
            | VmirInst::Ei
    )
}

/// Folds intra-block indirect memory single-bit tests and RMW sequences (#608, #962):
/// - `LoadInd8(v, base, disp) [-> Mov8] -> Bit(k, v)` => `Bit(k, Ind { base, disp })`
/// - `LoadInd8(v, base, disp) [-> Mov8] -> Alu8(op, lhs, v)` => `Alu8(op, lhs, Ind { base, disp })`
/// - `LoadInd8(v, base, disp) [-> Mov8] -> Set/Res/Inc8/Dec8(v2, v) [-> Mov8] -> StoreInd8(base, disp, v2)`
///   => `RmwInd { op, base, disp }`, as long as no other flag user separates an `Inc8`/`Dec8`
///   from its store
///
/// Strictly respects `VolatileBegin`..`VolatileEnd` regions, intervening memory/call/effect
/// barriers, writes to `base`, single-use liveness, and pointer register class legality (never
/// folding `BC`/`DE`-only indirect bases).
fn fold_mem_ops(func: &mut VmirFunction) {
    /// Instructions between a load and the operation that takes it as an operand.
    const MAX_OPERAND_DIST: usize = 6;
    let nv = func.vregs.len();
    if nv == 0 || func.blocks.is_empty() {
        return;
    }
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let (eff_classes, has_conflict) = infer_operand_eff_classes(func);
    let mut entry_param_loc: Vec<Option<PhysLoc>> = vec![None; nv];
    for &(v, loc) in &func.entry_params {
        if (v.0 as usize) < nv {
            entry_param_loc[v.0 as usize] = Some(loc);
        }
    }
    let single = |v: VReg| {
        let vi = v.0 as usize;
        vi < nv && defs[vi] == 1 && uses[vi] == 1
    };
    let vregs = &func.vregs;
    let base_eligible =
        |base: VReg, disp: i8| can_address(vregs, &eff_classes, &has_conflict, base, disp);
    struct PendingLoad {
        base: VReg,
        disp: i8,
        kills: Vec<usize>,
    }
    struct PendingRmw {
        op: MemRmw,
        base: VReg,
        disp: i8,
        kills: Vec<usize>,
    }

    let mut tighten: Vec<(VReg, RegClass)> = Vec::new();
    for bb in &mut func.blocks {
        let n = bb.insts.len();
        if n < 2 {
            continue;
        }
        let mut pending_load: HashMap<VReg, PendingLoad> = HashMap::new();
        let mut pending_rmw: HashMap<VReg, PendingRmw> = HashMap::new();
        let mut dead = vec![false; n];
        let mut repl: HashMap<usize, Vec<VmirInst>> = HashMap::new();
        let mut in_volatile = 0usize;

        for (ii, inst) in bb.insts.iter().enumerate() {
            match *inst {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    pending_load.clear();
                    pending_rmw.clear();
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    pending_load.clear();
                    pending_rmw.clear();
                    continue;
                }
                _ if in_volatile > 0 => continue,
                _ => {}
            }

            if inst_reads_flags(inst) || inst_writes_flags(inst) {
                pending_rmw.retain(|_, pr| !pr.op.writes_flags());
            }
            let mut inserted_load: Option<VReg> = None;
            let mut inserted_rmw: Option<VReg> = None;
            match *inst {
                VmirInst::LoadInd8 { dst, base, disp } => {
                    if single(dst) && base_eligible(base, disp) {
                        pending_load.insert(
                            dst,
                            PendingLoad {
                                base,
                                disp,
                                kills: vec![ii],
                            },
                        );
                        inserted_load = Some(dst);
                    }
                }
                VmirInst::Mov8 { dst, src } if dst != src && single(dst) => {
                    if let Some(mut pl) = pending_load.remove(&src) {
                        pl.kills.push(ii);
                        pending_load.insert(dst, pl);
                        inserted_load = Some(dst);
                    } else if let Some(mut pr) = pending_rmw.remove(&src) {
                        pr.kills.push(ii);
                        pending_rmw.insert(dst, pr);
                        inserted_rmw = Some(dst);
                    }
                }
                VmirInst::Bit {
                    bit,
                    target: VOp8::VReg(t),
                } if bit < 8 => {
                    if let Some(pl) = pending_load.remove(&t) {
                        for ki in pl.kills {
                            dead[ki] = true;
                        }
                        repl.insert(
                            ii,
                            vec![VmirInst::Bit {
                                bit,
                                target: VOp8::Ind {
                                    base: pl.base,
                                    disp: pl.disp,
                                },
                            }],
                        );
                        tighten.push((pl.base, RegClass::Ptr16));
                    }
                }
                VmirInst::Alu8 {
                    op,
                    dst,
                    lhs,
                    rhs: VOp8::VReg(r),
                } if r != lhs => {
                    // Keeping the pointer a little longer is free, a distant operand is not.
                    if let Some(pl) = pending_load.remove(&r)
                        && ii - pl.kills[0] <= MAX_OPERAND_DIST
                    {
                        for ki in pl.kills {
                            dead[ki] = true;
                        }
                        let rhs = VOp8::Ind {
                            base: pl.base,
                            disp: pl.disp,
                        };
                        repl.insert(ii, vec![VmirInst::Alu8 { op, dst, lhs, rhs }]);
                        tighten.push((pl.base, RegClass::Ptr16));
                    }
                }
                VmirInst::StoreInd8 {
                    base,
                    disp,
                    src: VOp8::VReg(s),
                } => {
                    if let Some(pr) = pending_rmw.remove(&s)
                        && pr.base == base
                        && pr.disp == disp
                    {
                        for ki in pr.kills {
                            dead[ki] = true;
                        }
                        repl.insert(
                            ii,
                            vec![VmirInst::RmwInd {
                                op: pr.op,
                                base,
                                disp,
                            }],
                        );
                        tighten.push((base, RegClass::Ptr16));
                    }
                }
                _ => {}
            }

            if let Some((op, dst, src)) = MemRmw::of_inst(inst)
                && !matches!(op, MemRmw::Set(8..) | MemRmw::Res(8..))
                && single(dst)
                && let Some(mut pl) = pending_load.remove(&src)
            {
                pl.kills.push(ii);
                pending_rmw.insert(
                    dst,
                    PendingRmw {
                        op,
                        base: pl.base,
                        disp: pl.disp,
                        kills: pl.kills,
                    },
                );
                inserted_rmw = Some(dst);
            }

            if is_mem_write_or_barrier(inst) {
                pending_load.clear();
                pending_rmw.clear();
            } else {
                inst.for_each_def(|d| {
                    pending_load.retain(|&k, pl| {
                        (inserted_load == Some(k) && k == d) || (k != d && pl.base != d)
                    });
                    pending_rmw.retain(|&k, pr| {
                        (inserted_rmw == Some(k) && k == d) || (k != d && pr.base != d)
                    });
                });
            }
        }
        apply_inst_replacements(&mut bb.insts, &dead, &mut repl);
    }

    for (base, req) in tighten {
        if let Some(inter) = func.vregs[base.0 as usize].class.intersect(req) {
            func.vregs[base.0 as usize].class = inter;
        }
    }
}

#[derive(Debug, Clone)]
enum Const16Def {
    Const(SymExpr),
    Frame(FrameSlotId, i16),
}

fn inst_touches_vreg(inst: &VmirInst, target: VReg) -> bool {
    let mut hit = false;
    inst.for_each_use(|v| {
        if v == target {
            hit = true;
        }
    });
    inst.for_each_def(|v| {
        if v == target {
            hit = true;
        }
    });
    hit
}

fn inst_defines_vreg(inst: &VmirInst, target: VReg) -> bool {
    let mut hit = false;
    inst.for_each_def(|v| {
        if v == target {
            hit = true;
        }
    });
    hit
}

/// Canonicalizes commutative `Add16(const16, var)` -> `Add16(var, const16)` when `const16` is a
/// local single-use `Const16`/`FrameAddr` and `var` is dead after the add (or prefers `HL`/`IX`/`IY`
/// over `BC`/`DE`). Putting the immediate on `rhs` (`BcDe16`) keeps `var` in `HL` without a
/// `Mov16` or artificial `IX` spill (e.g. `0xC000 + row_init` and `TABLE + (idx << k)`).
fn canonicalize_add16_const_rhs(func: &mut VmirFunction) {
    use super::liveness::{VmirCfg, VmirLiveness};

    let (uses, defs) = compute_vreg_use_def_counts(func);
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);

    let nv = func.vregs.len();
    let mut prefers_bcde = vec![false; nv];
    for &(v, loc) in &func.entry_params {
        if matches!(
            loc,
            PhysLoc::Reg16(PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt)
        ) {
            prefers_bcde[v.0 as usize] = true;
        }
    }
    for (vi, info) in func.vregs.iter().enumerate() {
        if matches!(
            info.hint,
            Some(PhysLoc::Reg16(
                PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt
            ))
        ) {
            prefers_bcde[vi] = true;
        }
    }

    let nb = func.blocks.len();
    for bi in 0..nb {
        let n = func.blocks[bi].insts.len();
        if n < 2 {
            continue;
        }
        // Compute exact live-after sets for each instruction in block `bi`.
        let mut live_after = Vec::with_capacity(n);
        let mut live = liveness.live_out[bi].clone();
        func.blocks[bi].term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        func.blocks[bi].term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for inst in func.blocks[bi].insts.iter().rev() {
            live_after.push(live.clone());
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }
        live_after.reverse();

        let mut deleted = vec![false; n];
        let mut replacements: HashMap<usize, Vec<VmirInst>> = HashMap::new();
        let mut in_volatile = 0usize;

        let mut vol_epoch = vec![0u32; n];
        let mut last_hl_op_before: Vec<Option<usize>> = vec![None; n];
        let (mut epoch, mut cur_vol, mut last_hl) = (0u32, 0usize, None);
        for ii in 0..n {
            let inst = &func.blocks[bi].insts[ii];
            match inst {
                VmirInst::VolatileBegin => {
                    cur_vol = cur_vol.saturating_add(1);
                    epoch = epoch.saturating_add(1);
                    last_hl = None;
                }
                VmirInst::VolatileEnd => {
                    cur_vol = cur_vol.saturating_sub(1);
                    epoch = epoch.saturating_add(1);
                    last_hl = None;
                }
                _ => {}
            }
            vol_epoch[ii] = epoch;
            last_hl_op_before[ii] = last_hl;
            if cur_vol == 0 && is_hl_clobber_or_producer(func, inst) {
                last_hl = Some(ii);
            }
        }
        let mut last_def_in_bb: HashMap<VReg, usize> = HashMap::new();

        for (ii, live_after_ii) in live_after.iter().enumerate() {
            match func.blocks[bi].insts[ii] {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    continue;
                }
                _ if in_volatile > 0 => {
                    func.blocks[bi].insts[ii].for_each_def(|d| {
                        last_def_in_bb.insert(d, ii);
                    });
                    continue;
                }
                _ => {}
            }
            let VmirInst::Add16 { dst, lhs, rhs } = func.blocks[bi].insts[ii] else {
                func.blocks[bi].insts[ii].for_each_def(|d| {
                    last_def_in_bb.insert(d, ii);
                });
                continue;
            };
            if lhs == rhs {
                last_def_in_bb.insert(dst, ii);
                continue;
            }
            // Look back up to 6 instructions in the same block for the single-use const definition of `lhs`.
            let win_start = ii.saturating_sub(6);
            let mut lhs_def_idx: Option<usize> = None;
            let mut lhs_const: Option<Const16Def> = None;
            let mut lhs_extra_del: Option<usize> = None;
            let mut scan_ok = true;
            for j in (win_start..ii).rev() {
                if deleted[j] {
                    continue;
                }
                let inst_j = &func.blocks[bi].insts[j];
                if matches!(inst_j, VmirInst::VolatileBegin | VmirInst::VolatileEnd) {
                    scan_ok = false;
                    break;
                }
                if inst_touches_vreg(inst_j, lhs) {
                    match inst_j {
                        VmirInst::Const16 { dst: d, val } if *d == lhs => {
                            if dst == lhs
                                || (defs[lhs.0 as usize] == 1 && uses[lhs.0 as usize] == 1)
                            {
                                lhs_def_idx = Some(j);
                                lhs_const = Some(Const16Def::Const(val.clone()));
                            }
                        }
                        VmirInst::FrameAddr {
                            dst: d,
                            slot,
                            offset,
                        } if *d == lhs => {
                            if dst == lhs
                                || (defs[lhs.0 as usize] == 1 && uses[lhs.0 as usize] == 1)
                            {
                                lhs_def_idx = Some(j);
                                lhs_const = Some(Const16Def::Frame(*slot, *offset));
                            }
                        }
                        VmirInst::Mov16 { dst: d, src: c }
                            if *d == lhs
                                && *c != lhs
                                && (dst == lhs
                                    || (defs[lhs.0 as usize] == 1
                                        && uses[lhs.0 as usize] == 1))
                                && defs[c.0 as usize] == 1
                                && uses[c.0 as usize] == 1 =>
                        {
                            // Check if `c` was defined by `Const16`/`FrameAddr` right before `j`.
                            for k in (win_start..j).rev() {
                                if deleted[k] {
                                    continue;
                                }
                                let inst_k = &func.blocks[bi].insts[k];
                                if matches!(inst_k, VmirInst::VolatileBegin | VmirInst::VolatileEnd)
                                {
                                    break;
                                }
                                if inst_touches_vreg(inst_k, *c) {
                                    match inst_k {
                                        VmirInst::Const16 { dst: cd, val } if cd == c => {
                                            lhs_def_idx = Some(j);
                                            lhs_extra_del = Some(k);
                                            lhs_const = Some(Const16Def::Const(val.clone()));
                                        }
                                        VmirInst::FrameAddr {
                                            dst: cd,
                                            slot,
                                            offset,
                                        } if cd == c => {
                                            lhs_def_idx = Some(j);
                                            lhs_extra_del = Some(k);
                                            lhs_const = Some(Const16Def::Frame(*slot, *offset));
                                        }
                                        _ => {}
                                    }
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                    break;
                }
            }
            let find_mov16 = |target: VReg, skip_a: Option<usize>, skip_b: Option<usize>| {
                for j in (win_start..ii).rev() {
                    if deleted[j] || skip_a == Some(j) || skip_b == Some(j) {
                        continue;
                    }
                    let ij = &func.blocks[bi].insts[j];
                    if matches!(ij, VmirInst::VolatileBegin | VmirInst::VolatileEnd) {
                        break;
                    }
                    if inst_touches_vreg(ij, target) {
                        if let VmirInst::Mov16 { dst: d, src } = *ij
                            && d == target
                            && src != target
                            && !func.blocks[bi].insts[(j + 1)..ii]
                                .iter()
                                .any(|ins| inst_defines_vreg(ins, src))
                        {
                            return Some((j, src));
                        }
                        break;
                    }
                }
                None
            };
            let (Some(def_i), Some(cdef)) = (lhs_def_idx, lhs_const) else {
                let dst_ok = matches!(
                    func.vregs[dst.0 as usize].class,
                    RegClass::Hl16 | RegClass::Any16 | RegClass::Gpr16 | RegClass::Ptr16
                );
                let is_idx = |v: VReg| {
                    matches!(
                        func.vregs[v.0 as usize].class,
                        RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
                    )
                };
                if scan_ok && dst_ok && !is_idx(lhs) {
                    let lhs_unwrapped =
                        if dst == lhs || (defs[lhs.0 as usize] == 1 && uses[lhs.0 as usize] == 1) {
                            find_mov16(lhs, None, None)
                                .map(|(jl, orig)| (Some(jl), orig))
                                .or_else(|| (dst != lhs).then_some((None, lhs)))
                        } else {
                            (dst != lhs).then_some((None, lhs))
                        };
                    if let Some((lhs_mov, lhs_val)) = lhs_unwrapped {
                        let (rhs_mov, rhs_val) =
                            if defs[rhs.0 as usize] == 1 && uses[rhs.0 as usize] == 1 {
                                find_mov16(rhs, lhs_mov, None)
                                    .map_or((None, rhs), |(jr, orig)| (Some(jr), orig))
                            } else {
                                (None, rhs)
                            };
                        let distinct = lhs_val != rhs_val
                            && (lhs_mov.is_none()
                                || (lhs_val != lhs && rhs_val != lhs && lhs_mov != rhs_mov));
                        if distinct
                            && !is_idx(lhs_val)
                            && !live_after_ii.contains(rhs_val.0 as usize)
                            && !prefers_bcde[rhs_val.0 as usize]
                            && func.vregs[rhs_val.0 as usize]
                                .class
                                .intersect(RegClass::Hl16)
                                .is_some()
                            && func.vregs[lhs_val.0 as usize]
                                .class
                                .intersect(RegClass::BcDe16)
                                .is_some()
                        {
                            let ldef = last_def_in_bb.get(&lhs_val).copied();
                            let rdef = last_def_in_bb.get(&rhs_val).copied();
                            let rhs_hl = rdef.is_some_and(|rd| {
                                vol_epoch[rd] == vol_epoch[ii]
                                    && def_is_hl_origin(func, bi, &deleted, rd, rhs_val, 3)
                            });
                            let lhs_hl = ldef.is_some_and(|ld| {
                                vol_epoch[ld] == vol_epoch[ii]
                                    && def_is_hl_origin(func, bi, &deleted, ld, lhs_val, 3)
                            });
                            let inter_hl = rdef.is_some_and(|rd| {
                                vol_epoch[rd] == vol_epoch[ii]
                                    && ldef.is_none_or(|ld| ld < rd)
                                    && !matches!(
                                        liveness.is_rematerializable(rhs_val),
                                        Some(
                                            super::liveness::RematOp::Const16(_)
                                                | super::liveness::RematOp::FrameAddr(_, _)
                                        )
                                    )
                                    && last_hl_op_before[rd].is_some_and(|h| {
                                        vol_epoch[h] == vol_epoch[rd]
                                            && ldef.is_none_or(|ld| h > ld)
                                    })
                                    && last_hl_op_before[ii].is_none_or(|h| h <= rd)
                            });
                            if !lhs_hl && (rhs_hl || inter_hl) {
                                if let Some(jl) = lhs_mov {
                                    deleted[jl] = true;
                                }
                                if let Some(jr) = rhs_mov {
                                    deleted[jr] = true;
                                }
                                let seq = if lhs_mov.is_some() || rhs_mov.is_some() {
                                    let new_lhs = if lhs_mov.is_some() {
                                        lhs
                                    } else {
                                        let c = func.vregs[dst.0 as usize]
                                            .class
                                            .intersect(RegClass::Ptr16)
                                            .unwrap_or(RegClass::Hl16);
                                        func.new_vreg(c)
                                    };
                                    let new_rhs = func.new_vreg(RegClass::BcDe16);
                                    vec![
                                        VmirInst::Mov16 {
                                            dst: new_lhs,
                                            src: rhs_val,
                                        },
                                        VmirInst::Mov16 {
                                            dst: new_rhs,
                                            src: lhs_val,
                                        },
                                        VmirInst::Add16 {
                                            dst,
                                            lhs: new_lhs,
                                            rhs: new_rhs,
                                        },
                                    ]
                                } else {
                                    vec![VmirInst::Add16 {
                                        dst,
                                        lhs: rhs_val,
                                        rhs: lhs_val,
                                    }]
                                };
                                replacements.insert(ii, seq);
                            }
                        }
                    }
                }
                last_def_in_bb.insert(dst, ii);
                continue;
            };
            last_def_in_bb.insert(dst, ii);
            if !scan_ok {
                continue;
            }
            // If `rhs` was moved from `var` via a single-use `Mov16`, look through it.
            let (rhs_mov_idx, var) = if defs[rhs.0 as usize] == 1
                && uses[rhs.0 as usize] == 1
                && let Some((j, src)) = find_mov16(rhs, Some(def_i), lhs_extra_del)
            {
                (Some(j), src)
            } else {
                (None, rhs)
            };
            if var == lhs {
                continue;
            }
            // Do not commute if `var` is itself a constant/address, cannot live in `Ptr16`,
            // prefers `BC`/`DE`, or stays live after `Add16` (where `ld hl, const; add hl, de`
            // preserves `var` in `DE`/`BC` with zero copy).
            if liveness.is_rematerializable(var).is_some() {
                continue;
            }
            if func.vregs[var.0 as usize]
                .class
                .intersect(RegClass::Ptr16)
                .is_none()
                || func.vregs[lhs.0 as usize]
                    .class
                    .intersect(RegClass::Ptr16)
                    .is_none()
            {
                continue;
            }
            if prefers_bcde[var.0 as usize] {
                continue;
            }
            if live_after_ii.contains(var.0 as usize) {
                continue;
            }

            deleted[def_i] = true;
            if let Some(k) = lhs_extra_del {
                deleted[k] = true;
            }
            if let Some(rm) = rhs_mov_idx {
                deleted[rm] = true;
            }
            let new_rhs = func.new_vreg(RegClass::BcDe16);
            let mat_const = match cdef {
                Const16Def::Const(val) => VmirInst::Const16 { dst: new_rhs, val },
                Const16Def::Frame(slot, offset) => VmirInst::FrameAddr {
                    dst: new_rhs,
                    slot,
                    offset,
                },
            };
            replacements.insert(
                ii,
                vec![
                    VmirInst::Mov16 { dst: lhs, src: var },
                    mat_const,
                    VmirInst::Add16 {
                        dst,
                        lhs,
                        rhs: new_rhs,
                    },
                ],
            );
        }

        apply_inst_replacements(&mut func.blocks[bi].insts, &deleted, &mut replacements);
    }
}

fn is_hl_clobber_or_producer(func: &VmirFunction, inst: &VmirInst) -> bool {
    match inst {
        VmirInst::Add16 { dst, .. } => !matches!(
            func.vregs[dst.0 as usize].class,
            RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
        ),
        VmirInst::AdcHl { .. } | VmirInst::SbcHl { .. } => true,
        VmirInst::Call { rets, .. } | VmirInst::CallInd { rets, .. } => rets
            .iter()
            .any(|&(_, loc)| loc == PhysLoc::Reg16(PhysReg16::HL)),
        _ => false,
    }
}

fn find_recent_def_in_bb(
    insts: &[VmirInst],
    deleted: &[bool],
    upto: usize,
    v: VReg,
) -> Option<usize> {
    let start = upto.saturating_sub(32);
    for k in (start..upto).rev() {
        if deleted[k] {
            continue;
        }
        let ik = &insts[k];
        if matches!(ik, VmirInst::VolatileBegin | VmirInst::VolatileEnd) {
            break;
        }
        if inst_defines_vreg(ik, v) {
            return Some(k);
        }
    }
    None
}

fn byte_from_hl_split(
    func: &VmirFunction,
    bi: usize,
    deleted: &[bool],
    upto: usize,
    byte_v: VReg,
    depth: u8,
) -> bool {
    let insts = &func.blocks[bi].insts;
    let Some(bk) = find_recent_def_in_bb(insts, deleted, upto, byte_v) else {
        return false;
    };
    match insts[bk] {
        VmirInst::PairSplit { hi, lo, src } if hi == byte_v || lo == byte_v => {
            func.vregs[src.0 as usize].class == RegClass::Hl16
                || find_recent_def_in_bb(insts, deleted, bk, src)
                    .is_some_and(|sk| def_is_hl_origin(func, bi, deleted, sk, src, depth))
        }
        VmirInst::Mov8 { dst, src }
        | VmirInst::Inc8 { dst, src }
        | VmirInst::Dec8 { dst, src }
        | VmirInst::Shift8 { dst, src, .. }
        | VmirInst::Set { dst, src, .. }
        | VmirInst::Res { dst, src, .. }
            if dst == byte_v && depth > 0 =>
        {
            byte_from_hl_split(func, bi, deleted, bk, src, depth - 1)
        }
        VmirInst::Alu8 {
            dst: Some(d), lhs, ..
        } if d == byte_v && depth > 0 => byte_from_hl_split(func, bi, deleted, bk, lhs, depth - 1),
        _ => false,
    }
}

fn def_is_hl_origin(
    func: &VmirFunction,
    bi: usize,
    deleted: &[bool],
    def_idx: usize,
    v: VReg,
    depth: u8,
) -> bool {
    let insts = &func.blocks[bi].insts;
    match &insts[def_idx] {
        VmirInst::Add16 { dst, .. } if *dst == v => !matches!(
            func.vregs[dst.0 as usize].class,
            RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
        ),
        VmirInst::AdcHl { dst, .. } | VmirInst::SbcHl { dst, .. } if *dst == v => true,
        VmirInst::Call { rets, .. } | VmirInst::CallInd { rets, .. } => rets
            .iter()
            .any(|&(rv, loc)| rv == v && loc == PhysLoc::Reg16(PhysReg16::HL)),
        VmirInst::Mov16 { dst, src } if *dst == v && *src != v && depth > 0 => {
            func.vregs[src.0 as usize].class == RegClass::Hl16
                || find_recent_def_in_bb(insts, deleted, def_idx, *src)
                    .is_some_and(|sk| def_is_hl_origin(func, bi, deleted, sk, *src, depth - 1))
        }
        VmirInst::PairJoin { dst, hi, lo } if *dst == v && depth > 0 => {
            byte_from_hl_split(func, bi, deleted, def_idx, *hi, depth - 1)
                || byte_from_hl_split(func, bi, deleted, def_idx, *lo, depth - 1)
        }
        _ => false,
    }
}

/// Replaces every access to `from` by one to `to`.
pub(super) fn rename_vreg(insts: &mut [VmirInst], from: VReg, to: VReg) {
    let repl = HashMap::from([(from, to)]);
    for inst in insts {
        rewrite_vreg_uses_in_inst(inst, &repl);
        schedule::rewrite_vreg_def_in_inst(inst, from, to);
    }
}

fn rewrite_vreg_uses_in_inst(inst: &mut VmirInst, repl: &HashMap<VReg, VReg>) {
    let ru = |v: &mut VReg| {
        if let Some(&t) = repl.get(v) {
            *v = t;
        }
    };
    let rop = |op: &mut VOp8| match op {
        VOp8::VReg(v) => ru(v),
        VOp8::Ind { base, .. } => ru(base),
        VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
    };
    match inst {
        VmirInst::Mov8 { src, .. }
        | VmirInst::Mov16 { src, .. }
        | VmirInst::StoreFrame8 { src, .. }
        | VmirInst::StoreFrame16 { src, .. }
        | VmirInst::StoreMem8 { src, .. }
        | VmirInst::StoreMem16 { src, .. }
        | VmirInst::Inc8 { src, .. }
        | VmirInst::Dec8 { src, .. }
        | VmirInst::Inc16 { src, .. }
        | VmirInst::Dec16 { src, .. }
        | VmirInst::Shift8 { src, .. }
        | VmirInst::Set { src, .. }
        | VmirInst::Res { src, .. }
        | VmirInst::Neg { src, .. }
        | VmirInst::Cpl { src, .. }
        | VmirInst::Rlca { src, .. }
        | VmirInst::Rrca { src, .. }
        | VmirInst::Rla { src, .. }
        | VmirInst::Rra { src, .. }
        | VmirInst::PairSplit { src, .. }
        | VmirInst::Push16(src)
        | VmirInst::SaveWord(src)
        | VmirInst::SaveByte(src)
        | VmirInst::PushByte8(src)
        | VmirInst::PortOut { src, .. } => ru(src),
        VmirInst::PortInReg { port, .. } => ru(port),
        VmirInst::PortOutReg { port, src } => {
            ru(port);
            ru(src);
        }
        VmirInst::LoadInd8 { base, .. } | VmirInst::LoadInd16 { base, .. } => ru(base),
        VmirInst::StoreInd8 { base, src, .. } => {
            ru(base);
            rop(src);
        }
        VmirInst::StoreInd16 { base, src, .. } => {
            ru(base);
            ru(src);
        }
        VmirInst::Alu8 { lhs, rhs, .. } => {
            ru(lhs);
            rop(rhs);
        }
        VmirInst::Add16 { lhs, rhs, .. }
        | VmirInst::AdcHl { lhs, rhs, .. }
        | VmirInst::SbcHl { lhs, rhs, .. } => {
            ru(lhs);
            ru(rhs);
        }
        VmirInst::Bit { target, .. } => rop(target),
        VmirInst::RmwInd { base, .. } => ru(base),
        VmirInst::PairJoin { hi, lo, .. } => {
            ru(hi);
            ru(lo);
        }
        VmirInst::Call { args, .. } => {
            for (v, _) in args.iter_mut() {
                ru(v);
            }
        }
        VmirInst::CallInd { target, args, .. } => {
            ru(target);
            for (v, _) in args.iter_mut() {
                ru(v);
            }
        }
        VmirInst::InlineAsm { uses, .. } => {
            for (v, _) in uses.iter_mut() {
                ru(v);
            }
        }
        _ => {}
    }
}

/// Hoists loop-invariant single-def `Const16` values (especially `Add16`/`AdcHl`/`SbcHl` strides
/// and non-mutated indirect base addresses) out of call-free innermost natural loops into a
/// preheader whenever Z80 GPR/index register pressure permits, deduplicating identical constants.
fn hoist_loop_invariant_const16(func: &mut VmirFunction) {
    use super::liveness::{VmirCfg, VmirLiveness};

    let nb = func.blocks.len();
    if nb < 2 {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);
    let (uses, defs) = compute_vreg_use_def_counts(func);

    if vcfg.loops.is_empty() {
        return;
    }

    let nv = func.vregs.len();
    let mut next_vbid = func.blocks.iter().map(|b| b.id.0).max().unwrap_or(0) + 1;

    for lp in &vcfg.loops {
        // Restrict hoisting to innermost loops so outer-loop constants never starve inner loops.
        if lp.body.iter().any(|&b| vcfg.loop_depth[b] > lp.depth) {
            continue;
        }
        let Some(pre) = vcfg.outside_pred(lp) else {
            continue;
        };

        // Skip loops with calls/asm/block-ops/ExDeHl that clobber DE/BC/HL.
        let mut has_barrier = false;
        let mut has_djnz_or_bc_pin = false;
        let mut used_as_add16_rhs = vec![false; nv];
        let mut used_as_ind_base = vec![false; nv];
        let mut used_as_ptr_in_loop = vec![false; nv];
        let mut used_destructively = vec![false; nv];
        let mut uses_in_loop = vec![0u32; nv];

        for &bi in &lp.body {
            let bb = &func.blocks[bi];
            if matches!(bb.term, VmirTerm::Djnz { .. }) {
                has_djnz_or_bc_pin = true;
            }
            bb.term.for_each_use(|v| {
                uses_in_loop[v.0 as usize] += 1;
                used_destructively[v.0 as usize] = true;
            });
            for inst in &bb.insts {
                match inst {
                    VmirInst::Call { .. }
                    | VmirInst::CallInd { .. }
                    | VmirInst::InlineAsm { .. }
                    | VmirInst::Ldi
                    | VmirInst::Ldir
                    | VmirInst::ExDeHl => {
                        has_barrier = true;
                    }
                    VmirInst::Add16 { lhs, rhs, .. }
                    | VmirInst::AdcHl { lhs, rhs, .. }
                    | VmirInst::SbcHl { lhs, rhs, .. } => {
                        used_destructively[lhs.0 as usize] = true;
                        used_as_ptr_in_loop[lhs.0 as usize] = true;
                        if rhs != lhs {
                            used_as_add16_rhs[rhs.0 as usize] = true;
                        }
                    }
                    VmirInst::Inc16 { src, .. } | VmirInst::Dec16 { src, .. } => {
                        used_destructively[src.0 as usize] = true;
                        used_as_ptr_in_loop[src.0 as usize] = true;
                    }
                    VmirInst::PairSplit { src, .. } => {
                        used_destructively[src.0 as usize] = true;
                    }
                    VmirInst::LoadInd8 { base, .. }
                    | VmirInst::StoreInd8 { base, .. }
                    | VmirInst::LoadInd16 { base, .. }
                    | VmirInst::StoreInd16 { base, .. }
                    | VmirInst::RmwInd { base, .. } => {
                        used_as_ind_base[base.0 as usize] = true;
                        used_as_ptr_in_loop[base.0 as usize] = true;
                    }
                    VmirInst::Alu8 {
                        rhs: VOp8::Ind { base, .. },
                        ..
                    }
                    | VmirInst::Bit {
                        target: VOp8::Ind { base, .. },
                        ..
                    } => {
                        used_as_ind_base[base.0 as usize] = true;
                        used_as_ptr_in_loop[base.0 as usize] = true;
                    }
                    VmirInst::Mov16 { src, .. }
                    | VmirInst::Push16(src)
                    | VmirInst::StoreFrame16 { src, .. }
                    | VmirInst::StoreMem16 { src, .. } => {
                        used_destructively[src.0 as usize] = true;
                    }
                    _ => {}
                }
                inst.for_each_use(|v| {
                    uses_in_loop[v.0 as usize] += 1;
                    if matches!(
                        func.vregs[v.0 as usize].class,
                        RegClass::B8
                            | RegClass::Fixed8(
                                PhysReg8::B | PhysReg8::C | PhysReg8::BAlt | PhysReg8::CAlt
                            )
                            | RegClass::Fixed16(PhysReg16::BC | PhysReg16::BCAlt)
                    ) {
                        has_djnz_or_bc_pin = true;
                    }
                });
                inst.for_each_def(|v| {
                    if matches!(
                        func.vregs[v.0 as usize].class,
                        RegClass::B8
                            | RegClass::Fixed8(
                                PhysReg8::B | PhysReg8::C | PhysReg8::BAlt | PhysReg8::CAlt
                            )
                            | RegClass::Fixed16(PhysReg16::BC | PhysReg16::BCAlt)
                    ) {
                        has_djnz_or_bc_pin = true;
                    }
                });
            }
        }
        if has_barrier {
            continue;
        }
        // Propagate pointer role across intra-loop `Mov16` copies so persistent loop-header
        // pointer VRegs copied into `Add16`/`Inc16` temporaries are recognized as pointers.
        for _ in 0..2 {
            for &bi in &lp.body {
                for inst in &func.blocks[bi].insts {
                    if let VmirInst::Mov16 { dst, src } = *inst {
                        let di = dst.0 as usize;
                        let si = src.0 as usize;
                        if used_as_ptr_in_loop[di] || used_as_ptr_in_loop[si] {
                            used_as_ptr_in_loop[di] = true;
                            used_as_ptr_in_loop[si] = true;
                        }
                    }
                }
            }
        }

        // Discover hoistable single-def Const16 candidates inside `lp.body`.
        struct Cand {
            bi: usize,
            ii: usize,
            dst: VReg,
            val: SymExpr,
            is_add16_rhs: bool,
        }
        let mut cands: Vec<Cand> = Vec::new();
        for &bi in &lp.body {
            let mut in_volatile = 0usize;
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    VmirInst::VolatileBegin => {
                        in_volatile = in_volatile.saturating_add(1);
                        continue;
                    }
                    VmirInst::VolatileEnd => {
                        in_volatile = in_volatile.saturating_sub(1);
                        continue;
                    }
                    _ if in_volatile > 0 => continue,
                    _ => {}
                }
                if let VmirInst::Const16 { dst, val } = inst {
                    let di = dst.0 as usize;
                    if defs[di] != 1
                        || uses[di] == 0
                        || uses_in_loop[di] != uses[di]
                        || used_destructively[di]
                        || matches!(func.vregs[di].class, RegClass::Fixed16(_))
                    {
                        continue;
                    }
                    let is_rhs = used_as_add16_rhs[di];
                    let is_base = used_as_ind_base[di];
                    if !is_rhs && !is_base {
                        continue;
                    }
                    cands.push(Cand {
                        bi,
                        ii,
                        dst: *dst,
                        val: val.clone(),
                        is_add16_rhs: is_rhs,
                    });
                }
            }
        }
        if cands.is_empty() {
            continue;
        }

        // Estimate Z80 Main GPR8 + IX/IY occupancy from loop header live-ins.
        let mut live_8_gpr = 0usize;
        let mut live_16_ptr = 0usize;
        let mut live_16_other = 0usize;
        for vi in liveness.live_in[lp.header].iter() {
            let info = &func.vregs[vi];
            if liveness.is_rematerializable(VReg(vi as u32)).is_some() {
                continue;
            }
            match info.width {
                VRegWidth::W8 => {
                    if !matches!(
                        info.class,
                        RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
                    ) {
                        live_8_gpr += 1;
                    }
                }
                VRegWidth::W16 => {
                    if used_as_ptr_in_loop[vi]
                        || matches!(
                            info.class,
                            RegClass::Ptr16 | RegClass::Index16 | RegClass::Hl16
                        )
                    {
                        live_16_ptr += 1;
                    } else {
                        live_16_other += 1;
                    }
                }
            }
        }
        let gpr8_used = live_8_gpr + 2 * (live_16_ptr.saturating_sub(2) + live_16_other);
        let gpr8_free = 6usize.saturating_sub(gpr8_used);
        let avail_bcde = if has_djnz_or_bc_pin { 1 } else { 2 };
        let max_bcde_hoist = avail_bcde.min(gpr8_free / 2);
        let mut rem_bcde = max_bcde_hoist;
        let mut rem_ptr_slots = 2usize.saturating_sub(live_16_ptr);
        let mut rem_gpr8 = gpr8_free;

        // Group candidates by `(is_add16_rhs, val)` so duplicate loop constants share one register.
        let mut groups: Vec<(bool, SymExpr, Vec<usize>)> = Vec::new();
        for (ci, c) in cands.iter().enumerate() {
            if let Some((_, _, idxs)) = groups
                .iter_mut()
                .find(|(is_rhs, v, _)| *is_rhs == c.is_add16_rhs && *v == c.val)
            {
                idxs.push(ci);
            } else {
                groups.push((c.is_add16_rhs, c.val.clone(), vec![ci]));
            }
        }
        // Prioritize `Add16` strides first, then highest occurrence count.
        groups.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.2.len().cmp(&a.2.len()))
                .then_with(|| a.2[0].cmp(&b.2[0]))
        });

        let mut hoisted_insts: Vec<VmirInst> = Vec::new();
        let mut remove_set: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut repl_vreg: HashMap<VReg, VReg> = HashMap::new();

        for (is_rhs, val, member_idxs) in groups {
            if is_rhs {
                if rem_bcde == 0 || rem_gpr8 < 2 {
                    continue;
                }
                rem_bcde -= 1;
                rem_gpr8 -= 2;
            } else if rem_ptr_slots > 0 {
                rem_ptr_slots -= 1;
            } else if rem_gpr8 >= 2 {
                rem_gpr8 -= 2;
            } else {
                continue;
            }

            let primary = &cands[member_idxs[0]];
            let keep_v = primary.dst;
            if is_rhs
                && let Some(inter) = func.vregs[keep_v.0 as usize]
                    .class
                    .intersect(RegClass::BcDe16)
            {
                func.vregs[keep_v.0 as usize].class = inter;
            }
            hoisted_insts.push(VmirInst::Const16 { dst: keep_v, val });
            for &mi in &member_idxs {
                let c = &cands[mi];
                remove_set.entry(c.bi).or_default().push(c.ii);
                if c.dst != keep_v {
                    repl_vreg.insert(c.dst, keep_v);
                }
            }
        }

        if hoisted_insts.is_empty() {
            continue;
        }

        // Remove hoisted Const16s from loop body and rewrite deduplicated uses.
        for (bi, mut idxs) in remove_set {
            remove_inst_indices(&mut func.blocks[bi].insts, &mut idxs);
        }
        if !repl_vreg.is_empty() {
            for &bi in &lp.body {
                for inst in &mut func.blocks[bi].insts {
                    rewrite_vreg_uses_in_inst(inst, &repl_vreg);
                }
            }
        }

        // Place hoisted instructions at the end of `pre` (when single-successor `Jump(header)`)
        // or in a fresh dedicated preheader block splicing `pre -> header`.
        let h_id = func.blocks[lp.header].id;
        if matches!(func.blocks[pre].term, VmirTerm::Jump(t) if t == h_id) {
            func.blocks[pre].insts.extend(hoisted_insts);
        } else {
            let ph_id = VBlockId(next_vbid);
            next_vbid += 1;
            match &mut func.blocks[pre].term {
                VmirTerm::Jump(t) if *t == h_id => *t = ph_id,
                VmirTerm::CondJump {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == h_id {
                        *then_bb = ph_id;
                    }
                    if *else_bb == h_id {
                        *else_bb = ph_id;
                    }
                }
                VmirTerm::Djnz {
                    target,
                    fallthrough,
                    ..
                } => {
                    if *target == h_id {
                        *target = ph_id;
                    }
                    if *fallthrough == h_id {
                        *fallthrough = ph_id;
                    }
                }
                _ => {}
            }
            func.blocks.push(VmirBlock {
                id: ph_id,
                label: None,
                insts: hoisted_insts,
                term: VmirTerm::Jump(h_id),
            });
        }
    }
}

#[cfg(test)]
mod pointer_tests;
#[cfg(test)]
mod tests;
