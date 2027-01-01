//! Pre-lowering CFG/dataflow analyses for VMIR -> LIR emission:
//! - Loop-depth and forward-in-degree-aware block emit ordering (`compute_vmir_emit_order`)
//! - Shadow-bank entry propagation (`compute_block_entry_banks`)
//! - Exact physical `RegMask` liveness (`compute_phys_reg_liveness`, `compute_block_live_across_masks`)

use super::super::liveness::{VmirCfg, inst_phys_rw, term_phys_rw, vreg_phys_mask};
use super::super::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// Orders reachable blocks in loop-depth-aware greedy fallthrough order (entry block `0` always
/// first) so hot natural loop bodies stay contiguous with their headers/latches, single-arm `if`
/// bodies stay inline before their merge block, `jr`/`djnz` branches stay in 8-bit range, and
/// cold exits/traps sink out of line ($O((V + E) \log V)$).
pub(in crate::vmir) fn compute_vmir_emit_order(func: &VmirFunction, vcfg: &VmirCfg) -> Vec<usize> {
    let nb = func.blocks.len();
    if nb <= 1 {
        return (0..nb).collect();
    }
    let mut rpo_pos = vec![usize::MAX; nb];
    for (pos, &bi) in vcfg.rpo.iter().enumerate() {
        rpo_pos[bi] = pos;
    }
    let is_trap: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| matches!(bb.term, VmirTerm::Unreachable))
        .collect();
    let is_ret: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| matches!(bb.term, VmirTerm::Ret { .. } | VmirTerm::Reti))
        .collect();
    // Forward in-degree (excluding CFG back-edges where `rpo_pos[p] >= rpo_pos[s]`): preferring
    // `rem_in_deg == 0` over merge blocks (`rem_in_deg > 0`) on equal `loop_depth` keeps single-
    // arm `if` bodies inline with 0-byte fallthrough into their join block.
    let mut rem_in_deg = vec![0u32; nb];
    for bi in 0..nb {
        if rpo_pos[bi] == usize::MAX {
            continue;
        }
        for &si in &vcfg.succs[bi] {
            if rpo_pos[si] != usize::MAX && rpo_pos[bi] < rpo_pos[si] {
                rem_in_deg[si] = rem_in_deg[si].saturating_add(1);
            }
        }
    }

    // Coalesced copies emit nothing. EXX, EX AF and copies between banks are real work.
    let no_code = |insts: &[VmirInst]| {
        insts.iter().all(|inst| match inst {
            VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } => func
                .allocated
                .get(dst)
                .is_some_and(|loc| Some(loc) == func.allocated.get(src)),
            _ => false,
        })
    };
    // A branch to one of these becomes `ret cc`, and the other arm follows without a jump.
    let only_returns: Vec<bool> = func
        .blocks
        .iter()
        .map(|bb| {
            matches!(bb.term, VmirTerm::Ret { cond: None, .. })
                && !func.save_ix
                && !func.save_iy
                && no_code(&bb.insts)
        })
        .collect();
    // `jp cc, f` already is both the branch and the call.
    let only_calls = |i: usize| {
        matches!(func.blocks[i].term, VmirTerm::Ret { .. })
            && matches!(func.blocks[i].insts.split_first(),
                Some((VmirInst::Call { .. }, rest)) if no_code(rest))
    };
    // A split edge can become a zero-byte path only after coloring.
    // Do not let a coalesced copy hide the join from the size heuristic.
    let mut forwards = vec![None; nb];
    if func.size_mode {
        for (i, bb) in func.blocks.iter().enumerate() {
            if let VmirTerm::Jump(target) = bb.term
                && no_code(&bb.insts)
            {
                forwards[i] = vcfg.block_idx.get(&target).copied();
            }
        }
    }

    let mut placed = vec![false; nb];
    let mut order = Vec::with_capacity(vcfg.rpo.len());
    // Ready queue of unplaced reachable blocks with >= 1 placed predecessor:
    // priority = (!is_trap, loop_depth, !is_ret, topo_ready, Reverse(rpo_pos)).
    let mut ready: BinaryHeap<(bool, u32, bool, bool, Reverse<usize>, usize)> = BinaryHeap::new();
    let mut cur = Some(0usize);
    while let Some(bi) = cur {
        placed[bi] = true;
        order.push(bi);
        for &si in &vcfg.succs[bi] {
            if rpo_pos[si] != usize::MAX && !placed[si] {
                if rpo_pos[bi] < rpo_pos[si] {
                    rem_in_deg[si] = rem_in_deg[si].saturating_sub(1);
                }
                ready.push((
                    !is_trap[si],
                    vcfg.loop_depth[si],
                    !is_ret[si],
                    rem_in_deg[si] == 0,
                    Reverse(rpo_pos[si]),
                    si,
                ));
            }
        }
        let next_avail = |id: VBlockId| -> Option<usize> {
            vcfg.block_idx
                .get(&id)
                .copied()
                .filter(|&ni| rpo_pos[ni] != usize::MAX && !placed[ni])
        };
        let pick_pair = |first: usize, second: usize, through_copies: bool| -> usize {
            let key = |i: usize| {
                (
                    vcfg.loop_depth[i],
                    !is_trap[i],
                    !is_ret[i],
                    !only_returns[i] || only_calls(first) || only_calls(second),
                    rem_in_deg[i] == 0,
                    !through_copies
                        || !forwards[i].is_some_and(|join| !placed[join] && rem_in_deg[join] > 1),
                )
            };
            if key(second) > key(first) {
                second
            } else {
                first
            }
        };
        let local_next = match func.blocks[bi].term {
            VmirTerm::Jump(t) => next_avail(t).map(|join| {
                // The other arm of an `if` falls into the join, unless it is known to be cold.
                // Out of line it would take a jump back and push the branch out of `jr` range.
                let branch = vcfg.idom[join].filter(|&b| {
                    func.arm_layout != ArmLayout::OutOfLine && rem_in_deg[join] > 0 && b != join
                });
                let other_arm = branch.and_then(|b| {
                    vcfg.succs[b].iter().copied().find(|&arm| {
                        arm != join
                            && !placed[arm]
                            && !is_trap[arm]
                            && vcfg.preds[arm].len() == 1
                            && vcfg.loop_depth[arm] == vcfg.loop_depth[join]
                            && func
                                .hot_successors
                                .get(&func.blocks[b].id)
                                .is_none_or(|&hot| hot == func.blocks[arm].id)
                            && vcfg.preds[join]
                                .iter()
                                .any(|&p| !placed[p] && dominated_by(vcfg, p, arm))
                            && (func.arm_layout == ArmLayout::Inline
                                || matches!(func.blocks[arm].term, VmirTerm::Jump(j)
                                    if vcfg.block_idx.get(&j) == Some(&join)))
                    })
                });
                other_arm.unwrap_or(join)
            }),
            VmirTerm::CondJump {
                then_bb, else_bb, ..
            } => match (next_avail(else_bb), next_avail(then_bb)) {
                (Some(e), Some(t)) => {
                    // For size, preserve conditional returns and fallthrough into joins.
                    let hot = func.hot_successors.get(&func.blocks[bi].id);
                    if !func.size_mode
                        && vcfg.loop_depth[e] == vcfg.loop_depth[t]
                        && !is_trap[e]
                        && !is_trap[t]
                        && hot.is_some_and(|&id| id == then_bb || id == else_bb)
                    {
                        Some(if hot == Some(&then_bb) { t } else { e })
                    } else {
                        Some(pick_pair(e, t, hot.is_none()))
                    }
                }
                (a, b) => a.or(b),
            },
            VmirTerm::Djnz {
                fallthrough,
                target,
                ..
            } => match (next_avail(fallthrough), next_avail(target)) {
                (Some(f), Some(t)) => Some(pick_pair(f, t, false)),
                (a, b) => a.or(b),
            },
            VmirTerm::Ret { .. } | VmirTerm::Reti | VmirTerm::JpInd(_) | VmirTerm::Unreachable => {
                None
            }
        };
        cur = local_next.or_else(|| {
            while let Some((_, _, _, _, _, cand)) = ready.pop() {
                if !placed[cand] {
                    return Some(cand);
                }
            }
            None
        });
    }
    order
}

/// `true` when every path to `node` passes `dom`.
fn dominated_by(vcfg: &VmirCfg, mut node: usize, dom: usize) -> bool {
    while node != dom {
        match vcfg.idom[node] {
            Some(up) if up != node => node = up,
            _ => return false,
        }
    }
    true
}

pub(super) fn compute_block_entry_banks(
    func: &VmirFunction,
    vcfg: &VmirCfg,
) -> Vec<(RegBank, RegBank)> {
    let nb = func.blocks.len();
    let mut entry = vec![(RegBank::Main, RegBank::Main); nb];
    if !func.bank_switched || nb == 0 {
        return entry;
    }
    let mut seen = vec![false; nb];
    let mut wl = VecDeque::new();
    seen[0] = true;
    wl.push_back(0usize);
    while let Some(bi) = wl.pop_front() {
        let (mut af, mut gpr) = entry[bi];
        for inst in &func.blocks[bi].insts {
            match inst {
                VmirInst::ExAf => {
                    af = if af == RegBank::Main {
                        RegBank::Alt
                    } else {
                        RegBank::Main
                    };
                }
                VmirInst::Exx => {
                    gpr = if gpr == RegBank::Main {
                        RegBank::Alt
                    } else {
                        RegBank::Main
                    };
                }
                _ => {}
            }
        }
        for &si in &vcfg.succs[bi] {
            if !seen[si] {
                seen[si] = true;
                entry[si] = (af, gpr);
                wl.push_back(si);
            }
        }
    }
    entry
}

/// Computes exact per-instruction live-across physical `RegMask` for `LoadInd16`/`StoreInd16`
/// instructions in `func.blocks[bi]`.
pub(super) fn compute_block_live_across_masks(
    func: &VmirFunction,
    bi: usize,
    live_out: RegMask,
) -> Vec<RegMask> {
    let bb = &func.blocks[bi];
    let mut masks = vec![RegMask::NONE; bb.insts.len()];
    let (tr, tw) = term_phys_rw(func, &bb.term);
    let mut live = RegMask(live_out.0 & !tw.0).union(tr);
    for (ii, inst) in bb.insts.iter().enumerate().rev() {
        if let VmirInst::LoadInd16 { dst, .. } = *inst {
            masks[ii] = RegMask(live.0 & !vreg_phys_mask(func, dst).0);
        } else if matches!(inst, VmirInst::StoreInd16 { .. }) {
            masks[ii] = live;
        }
        let (r, w) = inst_phys_rw(func, inst);
        live = RegMask(live.0 & !w.0).union(r);
    }
    masks
}

/// Collects the deduplicated 8-bit LIR GPR inputs read by a [`VmirInst::Call`] for `@uses=`
/// annotation on lowered `LirInst::Call` (enabling `size_rules::coalesce_pop_push_pairs`).
pub(super) fn vmir_call_uses_annot(args: &[(VReg, PhysLoc)]) -> Vec<Reg8> {
    let mut uses = Vec::new();
    let mut push_uniq = |r: Reg8| {
        if !uses.contains(&r) {
            uses.push(r);
        }
    };
    for &(_, loc) in args {
        match loc {
            PhysLoc::Reg8(r) => push_uniq(r.base_lir()),
            PhysLoc::Reg16(r) => {
                if let Some((hi, lo)) = r.halves() {
                    push_uniq(hi.base_lir());
                    push_uniq(lo.base_lir());
                }
            }
            PhysLoc::Frame(_) => {}
        }
    }
    uses
}
