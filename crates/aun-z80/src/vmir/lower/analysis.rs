//! Pre-lowering CFG/dataflow analyses for VMIR -> LIR emission:
//! - Loop-depth and forward-in-degree-aware block emit ordering (`compute_vmir_emit_order`)
//! - Bounded partial-flag deadness analysis (`flags_dead_after`)
//! - Shadow-bank entry propagation (`compute_block_entry_banks`)
//! - Exact physical `RegMask` liveness (`compute_phys_reg_liveness`, `compute_block_live_across_masks`)

use super::super::liveness::VmirCfg;
use super::super::*;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// Orders reachable blocks in loop-depth-aware greedy fallthrough order (entry block `0` always
/// first) so hot natural loop bodies stay contiguous with their headers/latches, single-arm `if`
/// bodies stay inline before their merge block, `jr`/`djnz` branches stay in 8-bit range, and
/// cold exits/traps sink out of line ($O((V + E) \log V)$).
pub(super) fn compute_vmir_emit_order(func: &VmirFunction, vcfg: &VmirCfg) -> Vec<usize> {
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

    // A split edge can become a zero-byte path only after coloring.
    // Do not let a coalesced copy hide the join from the size heuristic.
    // EXX, EX AF and copies between banks must still count as real work.
    let mut forwards = vec![None; nb];
    if func.size_mode {
        for (i, bb) in func.blocks.iter().enumerate() {
            if let VmirTerm::Jump(target) = bb.term
                && bb.insts.iter().all(|inst| match inst {
                    VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } => func
                        .allocated
                        .get(dst)
                        .is_some_and(|loc| Some(loc) == func.allocated.get(src)),
                    _ => false,
                })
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
            VmirTerm::Jump(t) => next_avail(t),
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

const FLAG_MAX_SCAN: usize = 32;
const FLAG_C: u8 = 1;
const FLAG_SZP: u8 = 2;

fn scan_flags_dead(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    bi: usize,
    start_ii: usize,
    mut need: u8,
    follow_depth: u8,
    budget: &mut usize,
) -> bool {
    let bb = &func.blocks[bi];
    for inst in &bb.insts[start_ii..] {
        if *budget == 0 {
            return false;
        }
        *budget -= 1;
        match inst {
            // Full-flag killers (S, Z, H, P/V, N, C) that read no flags.
            VmirInst::Alu8 {
                op: AluOp8::Add | AluOp8::Sub | AluOp8::And | AluOp8::Or | AluOp8::Xor | AluOp8::Cp,
                ..
            }
            | VmirInst::Neg { .. }
            | VmirInst::Shift8 {
                op: ShiftOp::Sla | ShiftOp::Sra | ShiftOp::Srl | ShiftOp::Rlc | ShiftOp::Rrc,
                ..
            }
            | VmirInst::ClearCarry
            | VmirInst::PopAf(_)
            | VmirInst::Call { .. }
            | VmirInst::CallInd { .. } => return true,
            // Carry-only writers (read no flags): `add hl/ix/iy, rr`, `rlca`, `rrca`.
            VmirInst::Add16 { .. } | VmirInst::Rlca { .. } | VmirInst::Rrca { .. } => {
                need &= !FLAG_C;
                if need == 0 {
                    return true;
                }
            }
            // S/Z/P writers (preserve Carry, read no flags): `inc r`, `dec r`, `bit b, r`.
            VmirInst::Inc8 { .. }
            | VmirInst::Dec8 { .. }
            | VmirInst::Bit { .. }
            | VmirInst::RmwInd {
                op: MemRmw::Inc | MemRmw::Dec,
                ..
            } => {
                need &= !FLAG_SZP;
                if need == 0 {
                    return true;
                }
            }
            // Carry readers that overwrite Carry only: `rla`, `rra`.
            VmirInst::Rla { .. } | VmirInst::Rra { .. } => {
                if (need & FLAG_C) != 0 {
                    return false;
                }
            }
            // Carry readers that overwrite all flags: `adc`/`sbc`, `rl`/`rr`, `adc/sbc hl, rr`.
            VmirInst::Alu8 {
                op: AluOp8::Adc | AluOp8::Sbc,
                ..
            }
            | VmirInst::Shift8 {
                op: ShiftOp::Rl | ShiftOp::Rr,
                ..
            }
            | VmirInst::AdcHl { .. }
            | VmirInst::SbcHl { .. } => {
                if (need & FLAG_C) != 0 {
                    return false;
                }
                return true;
            }
            // Flag-transparent instructions (neither read nor write observable S/Z/P/C flags).
            VmirInst::Mov8 { .. }
            | VmirInst::Mov16 { .. }
            | VmirInst::Const8 { .. }
            | VmirInst::ConstHi8 { .. }
            | VmirInst::Const16 { .. }
            | VmirInst::FrameAddr { .. }
            | VmirInst::LoadFrame8 { .. }
            | VmirInst::StoreFrame8 { .. }
            | VmirInst::LoadFrame16 { .. }
            | VmirInst::StoreFrame16 { .. }
            | VmirInst::LoadMem8 { .. }
            | VmirInst::StoreMem8 { .. }
            | VmirInst::LoadMem16 { .. }
            | VmirInst::StoreMem16 { .. }
            | VmirInst::LoadInd8 { .. }
            | VmirInst::StoreInd8 { .. }
            | VmirInst::LoadInd16 { .. }
            | VmirInst::StoreInd16 { .. }
            | VmirInst::Inc16 { .. }
            | VmirInst::Dec16 { .. }
            | VmirInst::Cpl { .. }
            | VmirInst::Set { .. }
            | VmirInst::Res { .. }
            | VmirInst::RmwInd { .. }
            | VmirInst::PairSplit { .. }
            | VmirInst::PairJoin { .. }
            | VmirInst::SaveAcc(_)
            | VmirInst::RestoreAcc(_)
            | VmirInst::Push16(_)
            | VmirInst::SaveWord(_)
            | VmirInst::RestoreWord(_)
            | VmirInst::SaveByte(_)
            | VmirInst::RestoreByte(_)
            | VmirInst::PushByte8(_)
            | VmirInst::Pop16(_)
            | VmirInst::Exx
            | VmirInst::ExDeHl
            | VmirInst::Di
            | VmirInst::Ei
            | VmirInst::Nop
            | VmirInst::VolatileBegin
            | VmirInst::VolatileEnd
            | VmirInst::PortIn { .. }
            | VmirInst::PortOut { .. }
            | VmirInst::PortOutReg { .. } => continue,
            // Inline asm receives only its declared operands, never the caller's flags.
            VmirInst::InlineAsm { .. } => continue,
            // AF-bank switches or barriers: stay conservative.
            _ => return false,
        }
    }
    match bb.term {
        VmirTerm::Ret { cond: None, .. }
        | VmirTerm::Reti
        | VmirTerm::JpInd(_)
        | VmirTerm::Unreachable => true,
        VmirTerm::Jump(target) if follow_depth > 0 => {
            vcfg.block_idx.get(&target).copied().is_some_and(|ti| {
                scan_flags_dead(func, vcfg, ti, 0, need, follow_depth - 1, budget)
            })
        }
        VmirTerm::CondJump {
            cond: Cond::C | Cond::NC,
            then_bb,
            else_bb,
        } if (need & FLAG_C) == 0 && follow_depth > 0 => {
            let mut ok = |t| {
                vcfg.block_idx.get(&t).copied().is_some_and(|ti| {
                    scan_flags_dead(func, vcfg, ti, 0, need, follow_depth - 1, budget)
                })
            };
            ok(then_bb) && ok(else_bb)
        }
        VmirTerm::Djnz {
            target,
            fallthrough,
            ..
        } if follow_depth > 0 => {
            // A self-loop re-reads the same instructions, so only its first entry matters.
            let mut ok = |t| {
                vcfg.block_idx.get(&t).copied().is_some_and(|ti| {
                    ti == bi && start_ii == 0
                        || scan_flags_dead(func, vcfg, ti, 0, need, follow_depth - 1, budget)
                })
            };
            ok(target) && ok(fallthrough)
        }
        _ => false,
    }
}

/// Returns `true` when CPU flags are provably dead immediately after `bb.insts[ii]` (bounded
/// $O(1)$ local scan tracking Carry vs S/Z/P independently, allowing `Const8(A, 0)` to lower to
/// 1-byte/4T `xor a` across partial-flag sequences like `Add16; Rla; Sla`).
pub(in crate::vmir) fn flags_dead_after(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    bi: usize,
    ii: usize,
) -> bool {
    let mut budget = FLAG_MAX_SCAN;
    scan_flags_dead(func, vcfg, bi, ii + 1, FLAG_C | FLAG_SZP, 3, &mut budget)
}

/// Returns `true` when no instruction from `bb.insts[ii]` on reads the carry flag set before it.
pub(in crate::vmir) fn carry_dead_before(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    bi: usize,
    ii: usize,
) -> bool {
    let mut budget = 8 * FLAG_MAX_SCAN;
    scan_flags_dead(func, vcfg, bi, ii, FLAG_C, 1, &mut budget)
}

/// Returns `true` when S/Z/P flags are provably dead immediately after `bb.insts[ii]` (even if
/// Carry is still consumed by a `jr c`/`jr nc` branch), allowing `Shift8(Rrc|Rlc, A, A)` to lower
/// to 1-byte/4T `rrca`/`rlca`.
pub(super) fn szp_flags_dead_after(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    bi: usize,
    ii: usize,
) -> bool {
    let mut budget = FLAG_MAX_SCAN;
    scan_flags_dead(func, vcfg, bi, ii + 1, FLAG_SZP, 3, &mut budget)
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

#[inline]
fn vreg_phys_mask(func: &VmirFunction, v: VReg) -> RegMask {
    func.allocated.get(&v).map_or(RegMask::NONE, |l| l.mask())
}

fn inst_phys_rw(func: &VmirFunction, inst: &VmirInst) -> (RegMask, RegMask) {
    let (mut r, mut w) = (RegMask::NONE, RegMask::NONE);
    inst.for_each_use(|v| r = r.union(vreg_phys_mask(func, v)));
    inst.for_each_def(|v| w = w.union(vreg_phys_mask(func, v)));
    match inst {
        VmirInst::Call {
            args,
            rets,
            clobbers,
            ..
        }
        | VmirInst::CallInd {
            args,
            rets,
            clobbers,
            ..
        } => {
            for &(_, loc) in args {
                r = r.union(loc.mask());
            }
            for &(_, loc) in rets {
                w = w.union(loc.mask());
            }
            w = w.union(*clobbers);
        }
        VmirInst::InlineAsm {
            uses,
            defs,
            clobbers,
            ..
        } => {
            for &(_, loc) in uses {
                r = r.union(loc.mask());
            }
            for &(_, loc) in defs {
                w = w.union(loc.mask());
            }
            w = w.union(*clobbers);
        }
        VmirInst::Ldi | VmirInst::Ldir => {
            let m = RegMask::HL.union(RegMask::DE).union(RegMask::BC);
            r = r.union(m);
            w = w.union(m);
        }
        VmirInst::ExDeHl => {
            let m = RegMask::DE.union(RegMask::HL);
            r = r.union(m);
            w = w.union(m);
        }
        _ => {}
    }
    (r, w)
}

fn term_phys_rw(func: &VmirFunction, term: &VmirTerm) -> (RegMask, RegMask) {
    let (mut r, mut w) = (RegMask::NONE, RegMask::NONE);
    term.for_each_use(|v| r = r.union(vreg_phys_mask(func, v)));
    term.for_each_def(|v| w = w.union(vreg_phys_mask(func, v)));
    if let VmirTerm::Ret { vals, .. } = term {
        for &(_, loc) in vals {
            r = r.union(loc.mask());
        }
    }
    (r, w)
}

/// Computes exact per-block physical `RegMask` `live_out` directly from `func.allocated`
/// (immune to `eliminate_redundant_moves` removing same-register `Mov` definitions, in $O(B + I)$
/// 16-bit bitops).
pub(super) fn compute_phys_reg_liveness(func: &VmirFunction, vcfg: &VmirCfg) -> Vec<RegMask> {
    let nb = func.blocks.len();
    let mut bb_use = vec![RegMask::NONE; nb];
    let mut bb_def = vec![RegMask::NONE; nb];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            let (r, w) = inst_phys_rw(func, inst);
            bb_use[bi] = bb_use[bi].union(RegMask(r.0 & !bb_def[bi].0));
            bb_def[bi] = bb_def[bi].union(w);
        }
        let (tr, tw) = term_phys_rw(func, &bb.term);
        bb_use[bi] = bb_use[bi].union(RegMask(tr.0 & !bb_def[bi].0));
        bb_def[bi] = bb_def[bi].union(tw);
    }
    let mut live_in = vec![RegMask::NONE; nb];
    let mut live_out = vec![RegMask::NONE; nb];
    let max_iters = (vcfg.rpo.len() * 4).max(64);
    for _ in 0..max_iters {
        let mut changed = false;
        for &bi in vcfg.rpo.iter().rev() {
            let mut out = live_out[bi];
            for &si in &vcfg.succs[bi] {
                out = out.union(live_in[si]);
            }
            let next_in = bb_use[bi].union(RegMask(out.0 & !bb_def[bi].0));
            if out != live_out[bi] || next_in != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = next_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    live_out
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
