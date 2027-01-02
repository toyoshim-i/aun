//! Cheaper encodings that only show once every value has its register.
//!
//! Each rewrite looks at a few neighboring instructions and at which registers hold a value that
//! is still read. The instructions it makes superfluous are dropped by [`drop_dead_writes`].

use super::reuse::held_vreg;
use super::*;
use crate::vmir::flags::FlagLiveness;
use crate::vmir::liveness::{compute_phys_reg_liveness, inst_phys_rw, term_phys_rw};
use crate::vmir::offset_sym;

/// Instructions allowed between a loaded byte and the operation that uses it.
const MAX_OPERAND_SPAN: usize = 3;
/// Instructions between a direct load and the pointer that could have served it.
const MAX_POINTER_DIST: usize = 8;

const A: PhysLoc = PhysLoc::Reg8(PhysReg8::A);
const HL: PhysLoc = PhysLoc::Reg16(PhysReg16::HL);

/// Definitions moved out of the end of one block.
const MAX_ARM_SINKS: usize = 4;

/// Applies all rewrites and returns `true` when something changed.
pub(super) fn refine_allocated(func: &mut VmirFunction, vcfg: &VmirCfg) -> bool {
    let flags = FlagLiveness::build(func, vcfg);
    let mut changed = sink_into_arms(func, vcfg, &flags);
    let live_out = compute_phys_reg_liveness(func, vcfg);
    for bi in 0..func.blocks.len() {
        for ii in 0..func.blocks[bi].insts.len() {
            if let VmirInst::Alu8 {
                op: AluOp8::Xor,
                dst: Some(dst),
                lhs,
                rhs: VOp8::Imm(0xFF),
            } = func.blocks[bi].insts[ii]
                && flags.dead_after(func, vcfg, bi, ii)
            {
                func.blocks[bi].insts[ii] = VmirInst::Cpl { dst, src: lhs };
                changed = true;
            }
        }
    }
    for (bi, out) in live_out.into_iter().enumerate() {
        let flags_end_here = flags.dead_into_successors(vcfg, bi);
        changed |= save_copied_word(func, bi, out);
        changed |= word_operands_from_memory(func, bi, out);
        changed |= load_through_pointer(func, bi, out);
        changed |= step_to_absolute(func, bi, out);
        changed |= operand_from_memory(func, bi, out, flags_end_here, false);
        changed |= memory_first(func, bi, out, flags_end_here);
        if flags_end_here {
            changed |= test_through_carry(func, bi, out);
        }
    }
    changed
}

/// Looks for memory operands again where a spilled left side now comes back from a register.
/// Doing this earlier would take `HL` away from such values.
pub(super) fn refine_promoted(func: &mut VmirFunction, vcfg: &VmirCfg) -> bool {
    let flags = FlagLiveness::build(func, vcfg);
    let live_out = compute_phys_reg_liveness(func, vcfg);
    let mut changed = false;
    for (bi, out) in live_out.into_iter().enumerate() {
        let flags_end_here = flags.dead_into_successors(vcfg, bi);
        changed |= operand_from_memory(func, bi, out, flags_end_here, true);
        changed |= memory_first(func, bi, out, flags_end_here);
    }
    if changed {
        drop_dead_writes(func, vcfg);
    }
    changed
}

/// Registers read after each instruction of `bi`, and whether the instruction is volatile.
pub(super) fn live_after(
    func: &VmirFunction,
    bi: usize,
    live_out: RegMask,
) -> Vec<(RegMask, bool)> {
    let bb = &func.blocks[bi];
    let (tr, tw) = term_phys_rw(func, &bb.term);
    let mut live = RegMask(live_out.0 & !tw.0).union(tr);
    let mut out = vec![(RegMask::NONE, false); bb.insts.len()];
    for (ii, inst) in bb.insts.iter().enumerate().rev() {
        out[ii].0 = live;
        let (r, w) = inst_phys_rw(func, inst);
        live = RegMask(live.0 & !w.0).union(r);
    }
    let mut depth = 0u32;
    for (ii, inst) in bb.insts.iter().enumerate() {
        match inst {
            VmirInst::VolatileBegin => depth += 1,
            VmirInst::VolatileEnd => depth = depth.saturating_sub(1),
            _ => {}
        }
        out[ii].1 = depth > 0;
    }
    out
}

/// Reads a value where it was copied from while it is still there, so that the copy may go.
pub(super) fn read_copied_originals(func: &mut VmirFunction, vcfg: &VmirCfg) {
    let live_out = compute_phys_reg_liveness(func, vcfg);
    for (bi, &out) in live_out.iter().enumerate() {
        let live = live_after(func, bi, out);
        // Copy and the register it was made from.
        let mut copies: Vec<(PhysReg8, PhysReg8)> = Vec::new();
        for (ii, &live_here) in live.iter().enumerate() {
            let inst = &func.blocks[bi].insts[ii];
            let reg = |v: VReg| match func.allocated.get(&v) {
                Some(&PhysLoc::Reg8(r)) => Some(r),
                _ => None,
            };
            let original_of = |v: VReg| {
                let r = reg(v)?;
                copies.iter().find(|c| c.0 == r).map(|c| c.1)
            };
            let original = match *inst {
                VmirInst::Mov8 { src, .. } => original_of(src),
                // `or a` and `sbc a,a` are recognized as such.
                VmirInst::Alu8 {
                    rhs: VOp8::VReg(v), ..
                } if reg(v) != Some(PhysReg8::A) => original_of(v),
                VmirInst::Bit {
                    target: VOp8::VReg(v),
                    ..
                } => original_of(v).filter(|&r| {
                    // A load into the copy itself needs no detour through `A`.
                    r != PhysReg8::A || reg(v).is_some_and(|c| !live_here.0.intersects(c.mask()))
                }),
                // Only `HL` and the index registers store something other than `A`.
                VmirInst::StoreInd8 {
                    base,
                    disp,
                    src: VOp8::VReg(v),
                } => original_of(v).filter(|r| match func.allocated.get(&base) {
                    Some(PhysLoc::Reg16(PhysReg16::HL)) => {
                        disp == 0 || !matches!(r, PhysReg8::H | PhysReg8::L)
                    }
                    Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)) => true,
                    _ => false,
                }),
                _ => None,
            };
            if let Some(original) = original {
                let v = held_vreg(func, PhysLoc::Reg8(original));
                match &mut func.blocks[bi].insts[ii] {
                    VmirInst::Mov8 { src, .. } => *src = v,
                    VmirInst::Alu8 { rhs: read, .. }
                    | VmirInst::Bit { target: read, .. }
                    | VmirInst::StoreInd8 { src: read, .. } => {
                        *read = VOp8::VReg(v);
                    }
                    _ => {}
                }
            }
            let word = |v: VReg| match func.allocated.get(&v) {
                Some(&PhysLoc::Reg16(r)) => r.halves(),
                _ => None,
            };
            if let VmirInst::Mov16 { src, .. } = func.blocks[bi].insts[ii]
                && let Some((h, l)) = word(src)
                && let (Some(&(_, oh)), Some(&(_, ol))) = (
                    copies.iter().find(|c| c.0 == h),
                    copies.iter().find(|c| c.0 == l),
                )
                && let Some(pair) = PhysReg16::ALL_MAIN_GPR
                    .into_iter()
                    .find(|p| p.halves() == Some((oh, ol)))
            {
                let v = held_vreg(func, PhysLoc::Reg16(pair));
                if let VmirInst::Mov16 { src, .. } = &mut func.blocks[bi].insts[ii] {
                    *src = v;
                }
            }
            let inst = &func.blocks[bi].insts[ii];
            let (_, written) = inst_phys_rw(func, inst);
            let written = written.union(inst.extra_clobbers());
            copies.retain(|&(c, o)| !written.intersects(c.mask()) && !written.intersects(o.mask()));
            let loc = |v: VReg| func.allocated.get(&v).copied();
            let made = match *inst {
                VmirInst::Mov8 { dst, src } => [Some((loc(dst), loc(src))), None],
                VmirInst::PairSplit { hi, lo, src } => match loc(src) {
                    Some(PhysLoc::Reg16(pair)) => match pair.halves() {
                        Some((h, l)) => [
                            Some((loc(hi), Some(PhysLoc::Reg8(h)))),
                            Some((loc(lo), Some(PhysLoc::Reg8(l)))),
                        ],
                        None => [None, None],
                    },
                    _ => [None, None],
                },
                VmirInst::Mov16 { dst, src } => match (loc(dst), loc(src)) {
                    (Some(PhysLoc::Reg16(d)), Some(PhysLoc::Reg16(s))) => {
                        match (d.halves(), s.halves()) {
                            (Some((dh, dl)), Some((sh, sl))) => [
                                Some((Some(PhysLoc::Reg8(dh)), Some(PhysLoc::Reg8(sh)))),
                                Some((Some(PhysLoc::Reg8(dl)), Some(PhysLoc::Reg8(sl)))),
                            ],
                            _ => [None, None],
                        }
                    }
                    _ => [None, None],
                },
                _ => [None, None],
            };
            for m in made.into_iter().flatten() {
                if let (Some(PhysLoc::Reg8(c)), Some(PhysLoc::Reg8(o))) = m
                    && !written.intersects(o.mask())
                    && !c.mask().union(o.mask()).intersects(RegMask::SHADOW_ALL)
                {
                    copies.push((c, o));
                }
            }
        }
    }
}

/// The part of a word operation that is still read.
enum HalfRead {
    Copy(VReg, PhysReg8),
    Load(PhysReg8, VReg, i8),
}

/// Drops copies, constants, loads and pointer steps whose destination nothing reads.
pub(super) fn drop_dead_writes(func: &mut VmirFunction, vcfg: &VmirCfg) {
    let mut unread: Vec<bool> = func
        .frame_slots
        .iter()
        .map(|s| !s.addr_taken && matches!(s.kind, FrameSlotKind::Spill))
        .collect();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some(slot) = inst.referenced_frame_slot()
            && !matches!(
                inst,
                VmirInst::StoreFrame8 { .. } | VmirInst::StoreFrame16 { .. }
            )
        {
            unread[slot.0 as usize] = false;
        }
    }
    for bb in &mut func.blocks {
        bb.insts.retain(|i| match i {
            VmirInst::StoreFrame8 { slot, .. } | VmirInst::StoreFrame16 { slot, .. } => {
                !unread[slot.0 as usize]
            }
            _ => true,
        });
    }
    let live_out = compute_phys_reg_liveness(func, vcfg);
    for (bi, &out) in live_out.iter().enumerate() {
        let (tr, tw) = term_phys_rw(func, &func.blocks[bi].term);
        let mut live = RegMask(out.0 & !tw.0).union(tr);
        let mut volatile = 0u32;
        let mut keep = vec![true; func.blocks[bi].insts.len()];
        let mut half_read: Vec<(usize, HalfRead)> = Vec::new();
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate().rev() {
            match inst {
                VmirInst::VolatileEnd => volatile += 1,
                VmirInst::VolatileBegin => volatile = volatile.saturating_sub(1),
                _ => {}
            }
            let pure = is_pure_flagless_inst(inst)
                || matches!(inst, VmirInst::Inc16 { .. } | VmirInst::Dec16 { .. });
            let (r, w) = inst_phys_rw(func, inst);
            if volatile == 0 && pure && w != RegMask::NONE && !w.intersects(live) {
                keep[ii] = false;
                continue;
            }
            let loc = |v: VReg| func.allocated.get(&v).copied();
            let halves = |v: VReg| match loc(v) {
                Some(PhysLoc::Reg16(pair)) => pair.halves(),
                _ => None,
            };
            match *inst {
                VmirInst::PairSplit { hi, lo, src } => {
                    let read = |v: VReg| loc(v).is_none_or(|l| live.intersects(l.mask()));
                    if let Some((h, l)) = halves(src)
                        && read(hi) != read(lo)
                    {
                        let (dst, half) = if read(hi) { (hi, h) } else { (lo, l) };
                        half_read.push((ii, HalfRead::Copy(dst, half)));
                    }
                }
                VmirInst::LoadInd16 { dst, base, disp }
                    if volatile == 0
                        && matches!(
                            loc(base),
                            Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
                        ) =>
                {
                    if let (Some((h, l)), Some(high)) = (halves(dst), disp.checked_add(1)) {
                        match (live.intersects(h.mask()), live.intersects(l.mask())) {
                            (true, false) => half_read.push((ii, HalfRead::Load(h, base, high))),
                            (false, true) => half_read.push((ii, HalfRead::Load(l, base, disp))),
                            _ => {}
                        }
                    }
                }
                _ => {}
            }
            live = RegMask(live.0 & !w.0).union(r);
        }
        for (ii, half) in half_read {
            func.blocks[bi].insts[ii] = match half {
                HalfRead::Copy(dst, r) => VmirInst::Mov8 {
                    dst,
                    src: held_vreg(func, PhysLoc::Reg8(r)),
                },
                HalfRead::Load(r, base, disp) => VmirInst::LoadInd8 {
                    dst: held_vreg(func, PhysLoc::Reg8(r)),
                    base,
                    disp,
                },
            };
        }
        let mut keep = keep.into_iter();
        func.blocks[bi].insts.retain(|_| keep.next() != Some(false));
    }
}

/// Moves definitions from the end of a block into the only successor that reads them.
fn sink_into_arms(func: &mut VmirFunction, vcfg: &VmirCfg, flags: &FlagLiveness) -> bool {
    let live_out = compute_phys_reg_liveness(func, vcfg);
    let live_in: Vec<RegMask> = (0..func.blocks.len())
        .map(|bi| {
            let (tr, tw) = term_phys_rw(func, &func.blocks[bi].term);
            let end = RegMask(live_out[bi].0 & !tw.0).union(tr);
            func.blocks[bi].insts.iter().rev().fold(end, |live, inst| {
                let (r, w) = inst_phys_rw(func, inst);
                RegMask(live.0 & !w.0).union(r)
            })
        })
        .collect();
    let mut changed = false;
    for bi in 0..func.blocks.len() {
        let &[s0, s1] = vcfg.succs[bi].as_slice() else {
            continue;
        };
        if s0 == s1 {
            continue;
        }
        let (read, written) = term_phys_rw(func, &func.blocks[bi].term);
        let own = |s: usize| s != bi && vcfg.preds[s].len() == 1;
        // `xor a` instead of `ld a,0` needs the flags of the branch to be out of the way.
        let zero_in_both = own(s0) && own(s1) && flags.dead_into_successors(vcfg, bi);
        for _ in 0..MAX_ARM_SINKS {
            let Some(inst) = func.blocks[bi].insts.last() else {
                break;
            };
            let (r, w) = inst_phys_rw(func, inst);
            if !is_pure_flagless_inst(inst)
                || w == RegMask::NONE
                || w.intersects(read.union(written))
                || r.intersects(written)
            {
                break;
            }
            let into = match (w.intersects(live_in[s0]), w.intersects(live_in[s1])) {
                (true, false) if own(s0) => vec![s0],
                (false, true) if own(s1) => vec![s1],
                (true, true)
                    if zero_in_both
                        && w == A.mask()
                        && matches!(inst, VmirInst::Const8 { val: 0, .. }) =>
                {
                    vec![s0, s1]
                }
                _ => break,
            };
            let inst = inst.clone();
            func.blocks[bi].insts.pop();
            for s in into {
                func.blocks[s].insts.insert(0, inst.clone());
            }
            changed = true;
        }
    }
    changed
}

/// Saves the original of a word that was copied only to be saved.
fn save_copied_word(func: &mut VmirFunction, bi: usize, live_out: RegMask) -> bool {
    let live = live_after(func, bi, live_out);
    let mut changed = false;
    for ii in 1..func.blocks[bi].insts.len() {
        let insts = &mut func.blocks[bi].insts;
        if let (&VmirInst::Mov16 { dst, src }, &VmirInst::SaveWord(v)) =
            (&insts[ii - 1], &insts[ii])
            && func.allocated.get(&v) == func.allocated.get(&dst)
            && func
                .allocated
                .get(&v)
                .is_some_and(|l| !live[ii].0.intersects(l.mask()))
        {
            insts[ii] = VmirInst::SaveWord(src);
            changed = true;
        }
    }
    changed
}

/// Uses a known address instead of a pointer stepped to it from another constant.
fn step_to_absolute(func: &mut VmirFunction, bi: usize, live_out: RegMask) -> bool {
    let live = live_after(func, bi, live_out);
    // Address in each pair, and the number of steps right in front that made it.
    let mut known: Vec<(PhysReg16, SymExpr, usize)> = Vec::new();
    let mut edits: Vec<(usize, Vec<VmirInst>)> = Vec::new();
    for (ii, &(after, volatile)) in live.iter().enumerate() {
        let inst = func.blocks[bi].insts[ii].clone();
        let pair = |v: VReg| match func.allocated.get(&v) {
            Some(&PhysLoc::Reg16(r)) => Some(r),
            _ => None,
        };
        let held = |v: VReg| {
            let r = pair(v)?;
            known.iter().find(|k| k.0 == r).cloned()
        };
        let (_, written) = inst_phys_rw(func, &inst);
        let written = written.union(inst.extra_clobbers());
        let mut now = None;
        match &inst {
            VmirInst::Const16 { dst, val } => {
                now = pair(*dst).map(|r| (r, val.clone(), 0));
                if let Some((_, old, _)) = held(*dst).filter(|_| !volatile) {
                    let (dst, src) = (*dst, *dst);
                    if offset_sym(&old, 1) == *val {
                        edits.push((ii, vec![VmirInst::Inc16 { dst, src }]));
                    } else if offset_sym(&old, -1) == *val {
                        edits.push((ii, vec![VmirInst::Dec16 { dst, src }]));
                    }
                }
            }
            VmirInst::LoadMem8 { addr, .. } | VmirInst::StoreMem8 { addr, .. } if !volatile => {
                let hl = known.iter().find(|k| k.0 == PhysReg16::HL).map(|k| &k.1);
                let step = hl.and_then(|held| {
                    [0, 1, -1]
                        .into_iter()
                        .find(|&d| offset_sym(held, d) == *addr)
                });
                // A stepped pointer must be free afterwards and not hold the stored byte.
                let in_pointer = matches!(&inst, VmirInst::StoreMem8 { src, .. }
                    if func.allocated.get(src).is_some_and(|l| l.mask().intersects(HL.mask())));
                let step = step.filter(|&d| d == 0 || !in_pointer && !after.intersects(HL.mask()));
                if let Some(step) = step {
                    let base = held_vreg(func, HL);
                    let (dst, src) = (base, base);
                    let mut new = match step {
                        0 => vec![],
                        1 => vec![VmirInst::Inc16 { dst, src }],
                        _ => vec![VmirInst::Dec16 { dst, src }],
                    };
                    new.push(match inst {
                        VmirInst::LoadMem8 { dst, .. } => VmirInst::LoadInd8 { dst, base, disp: 0 },
                        VmirInst::StoreMem8 { src, .. } => VmirInst::StoreInd8 {
                            base,
                            disp: 0,
                            src: VOp8::VReg(src),
                        },
                        _ => unreachable!(),
                    });
                    edits.push((ii, new));
                    if step != 0 {
                        known.retain(|k| k.0 != PhysReg16::HL);
                        if !written.intersects(HL.mask()) {
                            now = Some((PhysReg16::HL, addr.clone(), 0));
                        }
                    }
                }
            }
            VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src } => {
                let d = if matches!(inst, VmirInst::Inc16 { .. }) {
                    1
                } else {
                    -1
                };
                if let (Some((from, val, steps)), Some(to)) = (held(*src), pair(*dst)) {
                    let val = offset_sym(&val, d);
                    now = Some((to, val.clone(), if from == to { steps + 1 } else { 0 }));
                    // `ld d,h; ld e,l; inc de` is as long as `ld de,nn` and slower.
                    if from != to && from.halves().is_some() && !volatile {
                        edits.push((ii, vec![VmirInst::Const16 { dst: *dst, val }]));
                    }
                }
            }
            VmirInst::StoreInd8 { base, disp: 0, src } if !volatile => {
                let target =
                    held(*base).filter(|t| t.0 == PhysReg16::HL && !after.intersects(HL.mask()));
                match (*src, target) {
                    (VOp8::VReg(src), Some((_, addr, 2..)))
                        if func.allocated.get(&src) == Some(&A) =>
                    {
                        edits.push((ii, vec![VmirInst::StoreMem8 { addr, src }]));
                    }
                    (VOp8::Imm(val), Some((_, addr, steps)))
                        if steps >= 2 + usize::from(val != 0) && !after.intersects(A.mask()) =>
                    {
                        let src = held_vreg(func, A);
                        edits.push((
                            ii,
                            vec![
                                VmirInst::Const8 { dst: src, val },
                                VmirInst::StoreMem8 { addr, src },
                            ],
                        ));
                    }
                    _ => {}
                }
            }
            _ => {}
        }
        known.retain(|k| !written.intersects(k.0.mask()));
        known.extend(now);
        // Only steps directly in front of the access are worth removing.
        if !matches!(inst, VmirInst::Inc16 { .. } | VmirInst::Dec16 { .. }) {
            known.iter_mut().for_each(|k| k.2 = 0);
        }
    }
    let changed = !edits.is_empty();
    for (ii, new) in edits.into_iter().rev() {
        func.blocks[bi].insts.splice(ii..=ii, new);
    }
    changed
}

/// Reads both bytes of a word from memory where two accumulator operations consume them.
fn word_operands_from_memory(func: &mut VmirFunction, bi: usize, live_out: RegMask) -> bool {
    let live = live_after(func, bi, live_out);
    let mut changed = false;
    for ii in 0..live.len().saturating_sub(2) {
        let insts = &func.blocks[bi].insts;
        let VmirInst::LoadInd16 { dst, base, disp } = insts[ii] else {
            continue;
        };
        let loc = |v: VReg| func.allocated.get(&v).copied();
        let Some(PhysLoc::Reg16(pair)) = loc(dst) else {
            continue;
        };
        let (Some((h, l)), Some(high)) = (pair.halves(), disp.checked_add(1)) else {
            continue;
        };
        if live[ii].1
            || !matches!(
                loc(base),
                Some(PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY))
            )
            || live[ii + 2].0.intersects(pair.mask())
        {
            continue;
        }
        let part = |inst: &VmirInst| match *inst {
            VmirInst::Alu8 {
                rhs: VOp8::VReg(r), ..
            } if loc(r) == Some(PhysLoc::Reg8(l)) => Some(disp),
            VmirInst::Alu8 {
                rhs: VOp8::VReg(r), ..
            } if loc(r) == Some(PhysLoc::Reg8(h)) => Some(high),
            _ => None,
        };
        let (Some(a), Some(b)) = (part(&insts[ii + 1]), part(&insts[ii + 2])) else {
            continue;
        };
        if a == b {
            continue;
        }
        let insts = &mut func.blocks[bi].insts;
        insts[ii] = VmirInst::Nop;
        for (k, disp) in [(1, a), (2, b)] {
            if let VmirInst::Alu8 { rhs, .. } = &mut insts[ii + k] {
                *rhs = VOp8::Ind { base, disp };
            }
        }
        changed = true;
    }
    if changed {
        func.blocks[bi]
            .insts
            .retain(|i| !matches!(i, VmirInst::Nop));
    }
    changed
}

/// Creates a pointer before an access to the same address, which then goes through it.
fn load_through_pointer(func: &mut VmirFunction, bi: usize, live_out: RegMask) -> bool {
    let live = live_after(func, bi, live_out);
    let mut changed = false;
    for ii in 0..live.len() {
        let insts = &func.blocks[bi].insts;
        let VmirInst::LoadMem8 { addr, .. } = &insts[ii] else {
            continue;
        };
        if live[ii].1 || live[ii].0.intersects(HL.mask()) {
            continue;
        }
        let mut found = None;
        for (jj, inst) in insts.iter().enumerate().skip(ii + 1).take(MAX_POINTER_DIST) {
            if let VmirInst::Const16 { dst, val } = inst
                && val == addr
                && func.allocated.get(dst) == Some(&HL)
            {
                found = Some(jj);
                break;
            }
            let (r, w) = inst_phys_rw(func, inst);
            if r.union(w)
                .union(inst.extra_clobbers())
                .intersects(HL.mask())
            {
                break;
            }
        }
        let Some(jj) = found else { continue };
        let insts = &mut func.blocks[bi].insts;
        let pointer = insts.remove(jj);
        let &VmirInst::Const16 { dst: base, .. } = &pointer else {
            continue;
        };
        if let VmirInst::LoadMem8 { dst, .. } = insts[ii] {
            insts[ii] = VmirInst::LoadInd8 { dst, base, disp: 0 };
        }
        insts.insert(ii, pointer);
        // Positions after `jj` stay the same; `live` between them only differs in `HL`.
        changed = true;
    }
    changed
}

/// Lets the accumulator operation read its operand from memory when the operand was loaded
/// through `A` only to be moved out of the way.
fn operand_from_memory(
    func: &mut VmirFunction,
    bi: usize,
    live_out: RegMask,
    flags_end_here: bool,
    spills_settled: bool,
) -> bool {
    let live = live_after(func, bi, live_out);
    let only_equality_follows = flags_end_here && only_tests_equality(&func.blocks[bi].term);
    let mut changed = false;
    let mut ii = 0;
    // Replaced instructions become `Nop`, so positions stay valid until the end.
    while ii + 1 < func.blocks[bi].insts.len() {
        let at = ii;
        ii += 1;
        let insts = &func.blocks[bi].insts;
        let loc = |v: VReg| func.allocated.get(&v).copied();
        let VmirInst::Mov8 { dst: byte, src } = insts[at + 1] else {
            continue;
        };
        let address = match &insts[at] {
            VmirInst::LoadMem8 { dst, addr } if *dst == src || loc(*dst) == loc(src) => {
                Ok(addr.clone())
            }
            VmirInst::LoadFrame8 { dst, slot, offset } if loc(*dst) == loc(src) => {
                Err((*slot, *offset))
            }
            _ => continue,
        };
        let (Some(A), Some(r)) = (loc(src), loc(byte)) else {
            continue;
        };
        if r == A || live[at].1 {
            continue;
        }
        // The byte is still in `A` from a store, and the load goes away later.
        if let (Some(VmirInst::StoreMem8 { addr, .. }), Ok(a)) =
            (at.checked_sub(1).map(|k| &insts[k]), &address)
            && addr == a
        {
            continue;
        }
        let pointer = |dst: VReg| match &address {
            Ok(addr) => VmirInst::Const16 {
                dst,
                val: addr.clone(),
            },
            Err((slot, offset)) => VmirInst::FrameAddr {
                dst,
                slot: *slot,
                offset: *offset,
            },
        };
        // `ld s,a; ld a,(nn); ld r,a; ld a,s`
        if at > 0
            && let VmirInst::Mov8 { dst: s, src: a } = insts[at - 1]
            && let Some(&VmirInst::Mov8 { dst: back, src: s2 }) = insts.get(at + 2)
            && loc(a) == Some(A)
            && loc(back) == Some(A)
            && loc(s) == loc(s2)
            && loc(s) != Some(r)
            && hl_free(live[at + 2].0, r)
            && loc(s).is_some_and(|s| !s.mask().intersects(HL.mask()))
            && !alu_operand_follows(func, bi, at + 2, r, &live)
        {
            let base = held_vreg(func, HL);
            let insts = &mut func.blocks[bi].insts;
            insts[at] = pointer(base);
            insts[at + 1] = VmirInst::LoadInd8 {
                dst: byte,
                base,
                disp: 0,
            };
            insts[at + 2] = VmirInst::Nop;
            changed = true;
            continue;
        }
        // Find the operation that reads the byte.
        let mut acc_set = false;
        let mut user = None;
        for (jj, inst) in insts.iter().enumerate().skip(at + 2).take(MAX_OPERAND_SPAN) {
            if let VmirInst::Alu8 {
                lhs,
                rhs: VOp8::VReg(rhs),
                ..
            } = *inst
                && loc(rhs) == Some(r)
            {
                user = (acc_set && loc(lhs) == Some(A)).then_some(jj);
                break;
            }
            let local = match inst {
                VmirInst::Mov8 { .. } | VmirInst::Const8 { .. } | VmirInst::Cpl { .. } => true,
                // The left side is read after the byte. A pointer to a frame slot would keep the
                // slot from becoming a register, so only global bytes skip over such loads.
                VmirInst::LoadMem8 { .. } => address.is_ok() && !live[jj].1,
                VmirInst::LoadFrame8 { .. } => address.is_ok() && spills_settled,
                VmirInst::Alu8 { rhs, .. } => matches!(rhs, VOp8::VReg(_) | VOp8::Imm(_)),
                _ => false,
            };
            let (reads, writes) = inst_phys_rw(func, inst);
            let touched = reads.union(writes);
            if !local
                || touched.intersects(r.mask())
                || touched.intersects(HL.mask())
                || (!acc_set && reads.intersects(A.mask()))
            {
                break;
            }
            acc_set |= writes.intersects(A.mask());
        }
        let Some(jj) = user else { continue };
        if live[jj].0.intersects(r.mask()) {
            continue;
        }
        let VmirInst::Alu8 { op, lhs, .. } = insts[jj] else {
            continue;
        };
        let commutes = match op {
            AluOp8::Add | AluOp8::Adc | AluOp8::And | AluOp8::Or | AluOp8::Xor => true,
            AluOp8::Cp => only_equality_follows && jj + 1 == insts.len(),
            _ => false,
        };
        // `ld a,(nn); ld r,a; ld a,x; add a,r` is `ld a,(nn); add a,x`.
        if jj == at + 3
            && commutes
            && let VmirInst::Mov8 { src: x, .. } = insts[at + 2]
            && !(op == AluOp8::Cp && live[jj].0.intersects(A.mask()))
        {
            if let VmirInst::Alu8 { rhs, .. } = &mut func.blocks[bi].insts[jj] {
                *rhs = VOp8::VReg(x);
            }
            func.blocks[bi].insts[at + 1] = VmirInst::Nop;
            func.blocks[bi].insts[at + 2] = VmirInst::Nop;
            changed = true;
            continue;
        }
        if !hl_free(live[jj].0, r) || loc(lhs) != Some(A) {
            continue;
        }
        let base = held_vreg(func, HL);
        let insts = &mut func.blocks[bi].insts;
        insts[at] = pointer(base);
        insts[at + 1] = VmirInst::Nop;
        if let VmirInst::Alu8 { rhs, .. } = &mut insts[jj] {
            *rhs = VOp8::Ind { base, disp: 0 };
        }
        changed = true;
    }
    if changed {
        func.blocks[bi]
            .insts
            .retain(|i| !matches!(i, VmirInst::Nop));
    }
    changed
}

fn only_tests_equality(term: &VmirTerm) -> bool {
    matches!(
        term,
        VmirTerm::CondJump {
            cond: Cond::Z | Cond::NZ,
            ..
        } | VmirTerm::Ret {
            cond: Some(Cond::Z | Cond::NZ),
            ..
        }
    )
}

/// `ld a,r; ld hl,nn; xor (hl)` is `ld a,(nn); xor r`, which needs no pointer.
fn memory_first(
    func: &mut VmirFunction,
    bi: usize,
    live_out: RegMask,
    flags_end_here: bool,
) -> bool {
    let only_equality_follows = flags_end_here && only_tests_equality(&func.blocks[bi].term);
    let live = live_after(func, bi, live_out);
    let mut changed = false;
    for (jj, &(after, volatile)) in live.iter().enumerate().skip(2) {
        let insts = &func.blocks[bi].insts;
        let VmirInst::Alu8 {
            op,
            lhs,
            rhs: VOp8::Ind { base, disp: 0 },
            ..
        } = insts[jj]
        else {
            continue;
        };
        let commutes = match op {
            AluOp8::Add | AluOp8::Adc | AluOp8::And | AluOp8::Or | AluOp8::Xor => true,
            AluOp8::Cp => {
                only_equality_follows && jj + 1 == insts.len() && !after.intersects(A.mask())
            }
            _ => false,
        };
        let (copy, pointer) = match (&insts[jj - 2], &insts[jj - 1]) {
            (c @ VmirInst::Mov8 { .. }, p) | (p, c @ VmirInst::Mov8 { .. }) => (c, p),
            _ => continue,
        };
        let VmirInst::Mov8 { dst, src } = *copy else {
            continue;
        };
        let loc = |v: VReg| func.allocated.get(&v).copied();
        let plain = PhysReg8::ALL_MAIN_GPR
            .iter()
            .any(|&r| loc(src) == Some(PhysLoc::Reg8(r)));
        let (address, load) = match pointer {
            VmirInst::Const16 { dst, val } => (
                *dst,
                VmirInst::LoadMem8 {
                    dst: lhs,
                    addr: val.clone(),
                },
            ),
            &VmirInst::FrameAddr { dst, slot, offset } => (
                dst,
                VmirInst::LoadFrame8 {
                    dst: lhs,
                    slot,
                    offset,
                },
            ),
            _ => continue,
        };
        let Some(pair) = loc(address).map(PhysLoc::mask) else {
            continue;
        };
        // The register must not be a half of the pointer that was loaded before the copy.
        let overwritten = matches!(insts[jj - 1], VmirInst::Mov8 { .. })
            && loc(src).is_some_and(|r| pair.intersects(r.mask()));
        if volatile
            || !commutes
            || !plain
            || overwritten
            || loc(dst) != Some(A)
            || loc(lhs) != Some(A)
            || loc(address) != loc(base)
            || after.intersects(pair)
        {
            continue;
        }
        let insts = &mut func.blocks[bi].insts;
        insts[jj - 2] = VmirInst::Nop;
        insts[jj - 1] = load;
        if let VmirInst::Alu8 { rhs, .. } = &mut insts[jj] {
            *rhs = VOp8::VReg(src);
        }
        changed = true;
    }
    if changed {
        func.blocks[bi]
            .insts
            .retain(|i| !matches!(i, VmirInst::Nop));
    }
    changed
}

/// `HL` holds nothing but possibly `r`, given the registers read later.
fn hl_free(live: RegMask, r: PhysLoc) -> bool {
    !RegMask(live.0 & !r.mask().0).intersects(HL.mask())
}

/// `true` when the instruction after `ii` is the last use of `r`, as an accumulator operand.
fn alu_operand_follows(
    func: &VmirFunction,
    bi: usize,
    ii: usize,
    r: PhysLoc,
    live: &[(RegMask, bool)],
) -> bool {
    matches!(func.blocks[bi].insts.get(ii + 1),
        Some(VmirInst::Alu8 { rhs: VOp8::VReg(v), .. })
            if func.allocated.get(v) == Some(&r) && !live[ii + 1].0.intersects(r.mask()))
}

/// Tests the top or bottom bit of a dying `A` by rotating it into carry.
fn test_through_carry(func: &mut VmirFunction, bi: usize, live_out: RegMask) -> bool {
    let bb = &func.blocks[bi];
    let (VmirTerm::CondJump { cond, .. }
    | VmirTerm::Ret {
        cond: Some(cond), ..
    }) = bb.term
    else {
        return false;
    };
    let cond = match cond {
        Cond::Z => Cond::NC,
        Cond::NZ => Cond::C,
        _ => return false,
    };
    let (read, _) = term_phys_rw(func, &bb.term);
    if live_out.union(read).intersects(A.mask()) {
        return false;
    }
    let (bit, v) = match bb.insts.last() {
        Some(&VmirInst::Bit {
            bit,
            target: VOp8::VReg(v),
        }) => (bit, v),
        Some(&VmirInst::Alu8 {
            op: AluOp8::And,
            lhs,
            rhs: VOp8::Imm(m),
            ..
        }) if m.is_power_of_two() => (m.trailing_zeros() as u8, lhs),
        _ => return false,
    };
    if func.allocated.get(&v) != Some(&A) {
        return false;
    }
    // A live copy of `A` is there for the code that follows, which can read `A` itself as long as
    // the test leaves it alone.
    let after = live_out.union(read);
    for inst in bb.insts.iter().rev().skip(1) {
        let (_, w) = inst_phys_rw(func, inst);
        if let VmirInst::Mov8 { src, .. } = inst
            && func.allocated.get(src) == Some(&A)
            && w.intersects(after)
        {
            return false;
        }
        if w.intersects(A.mask()) {
            break;
        }
    }
    let inst = match bit {
        0 => VmirInst::Rrca { dst: v, src: v },
        7 => VmirInst::Rlca { dst: v, src: v },
        _ => VmirInst::Alu8 {
            op: AluOp8::And,
            dst: None,
            lhs: v,
            rhs: VOp8::Imm(1 << bit),
        },
    };
    let bb = &mut func.blocks[bi];
    let last = bb.insts.len() - 1;
    if matches!(bit, 0 | 7) {
        match &mut bb.term {
            VmirTerm::CondJump { cond: c, .. } | VmirTerm::Ret { cond: Some(c), .. } => *c = cond,
            _ => {}
        }
    }
    let changed = bb.insts[last] != inst;
    bb.insts[last] = inst;
    changed
}

#[cfg(test)]
#[path = "refine_tests.rs"]
mod tests;
