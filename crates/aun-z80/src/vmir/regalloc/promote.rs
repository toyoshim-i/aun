//! Recover registers left idle after constrained operands have been split.
use super::*;
use crate::vmir::flags::FlagLiveness;
use crate::vmir::liveness::{BitSet, compute_phys_reg_liveness, inst_phys_rw, term_phys_rw};

const MAX_STACK_SPILLS: usize = 64;

/// Summary of slots promoted by [`promote_private_spills`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct PromoteOutcome {
    pub promoted_any: bool,
    pub shadow_depth0: bool,
    pub shadow_loop: bool,
    pub shadow_call: bool,
}

/// A register that nothing touches while a private spill is live can hold it. Only
/// replace whole-slot accesses whose endpoints support ordinary main-bank moves.
pub(super) fn promote_private_spills(
    f: &mut VmirFunction,
    allowed: RegMask,
    loops_only: bool,
    shadow_over_calls: bool,
) -> PromoteOutcome {
    let mut outcome = PromoteOutcome::default();
    if f.frame_slots.is_empty() {
        return outcome;
    }
    let mut eligible: Vec<_> = f
        .frame_slots
        .iter()
        .map(|s| !s.addr_taken && matches!(s.kind, FrameSlotKind::Spill | FrameSlotKind::Local(_)))
        .collect();
    for &loc in f.allocated.values() {
        if let PhysLoc::Frame(s) = loc {
            eligible[s.0 as usize] = false;
        }
    }
    let vcfg = VmirCfg::build(f);
    let mut counts = vec![0usize; eligible.len()];
    let mut max_depth = vec![0u32; eligible.len()];
    for (bi, bb) in f.blocks.iter().enumerate() {
        let depth = vcfg.loop_depth[bi];
        for i in &bb.insts {
            let Some(slot) = i.referenced_frame_slot() else {
                continue;
            };
            let k = slot.0 as usize;
            let ok = match *i {
                VmirInst::StoreFrame16 {
                    src: v, offset: 0, ..
                }
                | VmirInst::LoadFrame16 {
                    dst: v, offset: 0, ..
                } if f.frame_slots[k].size == 2 => {
                    matches!(f.allocated.get(&v),Some(PhysLoc::Reg16(r)) if PhysReg16::ALL_MAIN_GPR.contains(r))
                }
                VmirInst::StoreFrame8 {
                    src: v, offset: 0, ..
                }
                | VmirInst::LoadFrame8 {
                    dst: v, offset: 0, ..
                } if f.frame_slots[k].size == 1 => {
                    matches!(f.allocated.get(&v), Some(PhysLoc::Reg8(PhysReg8::A)))
                }
                _ => false,
            };
            eligible[k] &= ok;
            counts[k] += 1;
            max_depth[k] = max_depth[k].max(depth);
        }
    }
    let mut slots: Vec<_> = (0..eligible.len())
        .filter(|&k| eligible[k] && counts[k] > 0)
        .collect();
    slots.sort_by_key(|&k| std::cmp::Reverse(counts[k]));
    if slots.is_empty() {
        return outcome;
    }
    let already_uses_shadow_gpr = f
        .allocated
        .values()
        .any(|l| l.mask().intersects(RegMask::SHADOW_GPR));
    let (busy, crosses_call) = busy_while_live(f, &eligible);
    let mut taken = RegMask::NONE;
    let mut replacements = vec![None; eligible.len()];
    for k in slots {
        let used = busy[k].union(taken);
        let loc = if f.frame_slots[k].size == 2 {
            PhysReg16::ALL_MAIN_GPR
                .into_iter()
                .map(PhysLoc::Reg16)
                .find(|r| !used.intersects(r.mask()))
        } else {
            let main_pick = PhysReg8::ALL_MAIN
                .into_iter()
                .skip(1)
                .map(PhysLoc::Reg8)
                .find(|r| !used.intersects(r.mask()));
            main_pick.or_else(|| {
                if allowed == RegMask::NONE
                    || (loops_only && max_depth[k] == 0)
                    || (!shadow_over_calls && crosses_call[k])
                    || (f.size_mode
                        && max_depth[k] == 0
                        && counts[k] <= 2
                        && !already_uses_shadow_gpr)
                {
                    return None;
                }
                [
                    PhysReg8::EAlt,
                    PhysReg8::DAlt,
                    PhysReg8::LAlt,
                    PhysReg8::HAlt,
                    PhysReg8::CAlt,
                    PhysReg8::BAlt,
                ]
                .into_iter()
                .filter(|r| allowed.contains(PhysLoc::Reg8(*r).mask()))
                .map(PhysLoc::Reg8)
                .find(|r| !used.intersects(r.mask()))
            })
        };
        let Some(loc) = loc else { continue };
        taken = taken.union(loc.mask());
        let v = f.new_unspillable_vreg(fixed_class_for(loc).unwrap());
        f.allocated.insert(v, loc);
        replacements[k] = Some(v);
        outcome.promoted_any = true;
        if loc.mask().intersects(RegMask::SHADOW_ALL) {
            if max_depth[k] == 0 {
                outcome.shadow_depth0 = true;
            } else {
                outcome.shadow_loop = true;
            }
            if crosses_call[k] {
                outcome.shadow_call = true;
            }
        }
    }
    if !outcome.promoted_any {
        return outcome;
    }
    for i in f.blocks.iter_mut().flat_map(|b| &mut b.insts) {
        let Some(v) = i
            .referenced_frame_slot()
            .and_then(|s| replacements[s.0 as usize])
        else {
            continue;
        };
        *i = match *i {
            VmirInst::StoreFrame16 { src, .. } => VmirInst::Mov16 { dst: v, src },
            VmirInst::LoadFrame16 { dst, .. } => VmirInst::Mov16 { dst, src: v },
            VmirInst::StoreFrame8 { src, .. } => VmirInst::Mov8 { dst: v, src },
            VmirInst::LoadFrame8 { dst, .. } => VmirInst::Mov8 { dst, src: v },
            _ => unreachable!(),
        };
    }
    outcome
}

/// Keeps a private spill that is written once and read back once in the same block on the
/// hardware stack, where a word costs 21T/2B instead of 32-40T/6-8B through its frame slot.
pub(super) fn stack_private_spills(f: &mut VmirFunction) {
    if f.frame_slots.is_empty() {
        return;
    }
    let mut eligible: Vec<_> = f
        .frame_slots
        .iter()
        .map(|s| !s.addr_taken && matches!(s.kind, FrameSlotKind::Spill))
        .collect();
    for &loc in f.allocated.values() {
        if let PhysLoc::Frame(s) = loc {
            eligible[s.0 as usize] = false;
        }
    }
    // (stores, loads, block, store index, load index)
    let mut sites = vec![(0u32, 0u32, 0usize, 0usize, 0usize); eligible.len()];
    for (bi, bb) in f.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            let Some(slot) = inst.referenced_frame_slot() else {
                continue;
            };
            let k = slot.0 as usize;
            let site = &mut sites[k];
            match *inst {
                VmirInst::StoreFrame16 { offset: 0, .. } if f.frame_slots[k].size == 2 => {
                    (site.0, site.2, site.3) = (site.0 + 1, bi, ii);
                }
                VmirInst::StoreFrame8 { offset: 0, .. } if f.frame_slots[k].size == 1 => {
                    (site.0, site.2, site.3) = (site.0 + 1, bi, ii);
                }
                VmirInst::LoadFrame16 { offset: 0, .. }
                | VmirInst::LoadFrame8 { offset: 0, .. } => {
                    eligible[k] &= site.2 == bi;
                    (site.1, site.4) = (site.1 + 1, ii);
                }
                _ => eligible[k] = false,
            }
        }
    }
    let mut spans: Vec<_> = sites
        .iter()
        .enumerate()
        .filter(|&(k, s)| eligible[k] && s.0 == 1 && s.1 == 1 && s.3 < s.4)
        .map(|(_, &(_, _, bi, st, ld))| (ld - st, bi, st, ld))
        .collect();
    spans.sort_unstable();
    spans.truncate(MAX_STACK_SPILLS);
    if spans.is_empty() {
        return;
    }
    let vcfg = VmirCfg::build(f);
    let flags = FlagLiveness::build(f, &vcfg);
    let mut taken: Vec<(usize, usize, usize)> = Vec::new();
    for (_, bi, st, ld) in spans {
        let bb = &f.blocks[bi];
        let crosses = taken.iter().any(|&(b, s, l)| {
            b == bi && st < l && s < ld && !(st < s && l < ld) && !(s < st && ld < l)
        });
        let stack_busy = bb.insts.iter().any(|i| {
            matches!(
                i,
                VmirInst::Push16(_) | VmirInst::PushByte8(_) | VmirInst::Pop16(_)
            )
        }) || bb.insts[st..ld].iter().any(|i| match i {
            VmirInst::Exx | VmirInst::ExAf => true,
            VmirInst::InlineAsm { template, .. } => template.to_ascii_lowercase().contains("sp"),
            _ => false,
        });
        // A nested save must lie entirely inside or outside the span.
        let mut depth = 0i32;
        let mut balanced = true;
        for i in &bb.insts[st + 1..ld] {
            match i {
                VmirInst::PushAf(_) | VmirInst::SaveByte(_) | VmirInst::SaveWord(_) => depth += 1,
                VmirInst::PopAf(_) | VmirInst::RestoreByte(_) | VmirInst::RestoreWord(_) => {
                    depth -= 1;
                }
                _ => {}
            }
            balanced &= depth >= 0;
        }
        if crosses || stack_busy || !balanced || depth != 0 {
            continue;
        }
        let main = |v: VReg| {
            f.allocated
                .get(&v)
                .is_some_and(|l| !l.mask().intersects(RegMask::SHADOW_ALL))
        };
        let in_a = |v: VReg| f.allocated.get(&v) == Some(&PhysLoc::Reg8(PhysReg8::A));
        let (save, restore) = match (&bb.insts[st], &bb.insts[ld]) {
            (&VmirInst::StoreFrame16 { src, .. }, &VmirInst::LoadFrame16 { dst, .. })
                if main(src) && main(dst) =>
            {
                (VmirInst::SaveWord(src), VmirInst::RestoreWord(dst))
            }
            (&VmirInst::StoreFrame8 { src, .. }, &VmirInst::LoadFrame8 { dst, .. })
                if in_a(src) && in_a(dst) && flags.dead_after(f, &vcfg, bi, ld) =>
            {
                (VmirInst::SaveAcc(src), VmirInst::RestoreAcc(dst))
            }
            _ => continue,
        };
        taken.push((bi, st, ld));
        f.blocks[bi].insts[st] = save;
        f.blocks[bi].insts[ld] = restore;
    }
}

/// The registers that hold a value or are written while each eligible slot is live, plus whether
/// the slot stays live across a call or inline asm.
fn busy_while_live(f: &VmirFunction, eligible: &[bool]) -> (Vec<RegMask>, Vec<bool>) {
    let cfg = VmirCfg::build(f);
    let phys_live_out = compute_phys_reg_liveness(f, &cfg);
    let slots = eligible.len();
    let access = |i: &VmirInst| -> Option<(usize, bool)> {
        let k = i.referenced_frame_slot()?.0 as usize;
        let store = matches!(
            i,
            VmirInst::StoreFrame8 { .. } | VmirInst::StoreFrame16 { .. }
        );
        eligible[k].then_some((k, store))
    };
    let mut live_in = vec![BitSet::new(slots); f.blocks.len()];
    let live_out = |live_in: &[BitSet], b: usize| {
        let mut out = BitSet::new(slots);
        for &s in &cfg.succs[b] {
            out.union_with(&live_in[s]);
        }
        out
    };
    let mut work: Vec<usize> = cfg.rpo.clone();
    let mut queued = vec![true; f.blocks.len()];
    while let Some(b) = work.pop() {
        queued[b] = false;
        let mut live = live_out(&live_in, b);
        for i in f.blocks[b].insts.iter().rev() {
            match access(i) {
                Some((k, true)) => live.remove(k),
                Some((k, false)) => live.insert(k),
                None => false,
            };
        }
        // Sets only grow, so each block changes at most once per slot.
        if live_in[b].union_with(&live) {
            for &p in &cfg.preds[b] {
                if !std::mem::replace(&mut queued[p], true) {
                    work.push(p);
                }
            }
        }
    }

    let mut busy = vec![f.extra_clobbers; slots];
    let mut crosses_call = vec![false; slots];
    // A read of a slot nothing has written yet; leave it alone.
    for k in live_in.first().into_iter().flat_map(BitSet::iter) {
        busy[k] = RegMask(!0);
    }
    for &b in &cfg.rpo {
        let bb = &f.blocks[b];
        let mut live = live_out(&live_in, b);
        let (tr, tw) = term_phys_rw(f, &bb.term);
        let mut phys_live = phys_live_out[b];
        if live.count() > 0 {
            let used = phys_live.union(tw).union(tr);
            live.iter().for_each(|k| busy[k] = busy[k].union(used));
        }
        phys_live = RegMask(phys_live.0 & !tw.0).union(tr);
        for i in bb.insts.iter().rev() {
            let accessed = access(i);
            if let Some((k, true)) = accessed {
                live.insert(k);
            }
            let (r, w) = inst_phys_rw(f, i);
            if live.count() > 0 {
                let mut used = phys_live.union(w).union(i.extra_clobbers());
                // `RestoreByte(v)` pops the enclosing 16-bit pair, overwriting its other half.
                if let VmirInst::RestoreByte(v) = i
                    && let Some(PhysLoc::Reg8(reg)) = f.allocated.get(v)
                    && let Some(pair) = reg.parent_pair()
                {
                    used = used.union(pair.mask());
                }
                if matches!(i, VmirInst::ExAf) {
                    used = used.union(RegMask::A_ALT);
                }
                let is_call_like = matches!(
                    i,
                    VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
                );
                live.iter().for_each(|k| {
                    busy[k] = busy[k].union(used);
                    if is_call_like {
                        crosses_call[k] = true;
                    }
                });
            }
            phys_live = RegMask(phys_live.0 & !w.0).union(r);
            match accessed {
                Some((k, true)) => live.remove(k),
                Some((k, false)) => live.insert(k),
                None => false,
            };
        }
    }
    (busy, crosses_call)
}

#[test]
fn private_word_uses_idle_pair_but_respects_half_register_clobbers() {
    let busy = RegMask::DE.union(RegMask::HL);
    for (extra, promoted) in [(busy, true), (busy.union(RegMask::B), false)] {
        let mut f = VmirFunction::new(0, "save", "save");
        f.extra_clobbers = extra;
        let v = f.new_vreg(RegClass::Hl16);
        f.allocated.insert(v, PhysLoc::Reg16(PhysReg16::HL));
        let slot = f.new_frame_slot(2, FrameSlotKind::Spill, "tmp", false);
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::StoreFrame16 {
                    slot,
                    offset: 0,
                    src: v,
                },
                VmirInst::LoadFrame16 {
                    slot,
                    offset: 0,
                    dst: v,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![],
            },
        });
        promote_private_spills(&mut f, RegMask::NONE, false, true);
        assert_eq!(f.live_frame_slots().is_empty(), promoted);
        if promoted {
            assert!(f.compute_allocated_clobbers().contains(RegMask::BC));
        }
    }
}

#[test]
fn a_register_clobbered_only_outside_the_live_range_can_hold_a_spill() {
    let clobber = |mask| VmirInst::Call {
        target: "f".into(),
        args: vec![],
        rets: vec![],
        clobbers: mask,
        caller_save: RegMask::NONE,
    };
    let gprs = RegMask::BC.union(RegMask::DE).union(RegMask::HL);
    for (during, promoted) in [(RegMask::BC.union(RegMask::HL), true), (gprs, false)] {
        let mut f = VmirFunction::new(0, "save", "save");
        let v = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
        f.allocated.insert(v, PhysLoc::Reg8(PhysReg8::A));
        let slot = f.new_frame_slot(1, FrameSlotKind::Spill, "tmp", false);
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                clobber(gprs),
                VmirInst::StoreFrame8 {
                    slot,
                    offset: 0,
                    src: v,
                },
                clobber(during),
                VmirInst::LoadFrame8 {
                    slot,
                    offset: 0,
                    dst: v,
                },
                clobber(gprs),
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![],
            },
        });
        promote_private_spills(&mut f, RegMask::NONE, false, true);
        assert_eq!(f.live_frame_slots().is_empty(), promoted);
    }
}

#[test]
fn one_store_one_load_spills_use_the_stack_unless_they_cross_or_asm_moves_sp() {
    let asm = |template: &str| VmirInst::InlineAsm {
        template: template.into(),
        uses: vec![],
        defs: vec![],
        clobbers: RegMask::HL,
    };
    let build = |template: &str, crossing: bool| {
        let mut f = VmirFunction::new(0, "save", "save");
        let v = f.new_vreg(RegClass::Hl16);
        f.allocated.insert(v, PhysLoc::Reg16(PhysReg16::HL));
        let [s, t] = [0, 1].map(|_| f.new_frame_slot(2, FrameSlotKind::Spill, "tmp", false));
        let st = |slot| VmirInst::StoreFrame16 {
            slot,
            offset: 0,
            src: v,
        };
        let ld = |slot| VmirInst::LoadFrame16 {
            slot,
            offset: 0,
            dst: v,
        };
        let (first, second) = if crossing { (s, t) } else { (t, s) };
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![st(s), st(t), asm(template), ld(first), ld(second)],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![],
            },
        });
        stack_private_spills(&mut f);
        f.live_frame_slots().len()
    };
    assert_eq!(build("ld hl, 0", false), 0);
    assert_eq!(build("ld hl, 0", true), 1);
    assert_eq!(build("ld (0x8000), sp", false), 2);
}

#[test]
fn busy_while_live_respects_restore_byte_parent_pair_clobber() {
    // A private 8-bit spill live across `RestoreByte(l_reg)` (`pop hl`) must NOT be promoted into
    // `H`, because `pop hl` overwrites both `H` and `L`.
    let mut f = VmirFunction::new(0, "restore_pair", "restore_pair");
    f.extra_clobbers = RegMask::BC.union(RegMask::DE);
    let a = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
    let l = f.new_vreg(RegClass::Fixed8(PhysReg8::L));
    f.allocated.insert(a, PhysLoc::Reg8(PhysReg8::A));
    f.allocated.insert(l, PhysLoc::Reg8(PhysReg8::L));
    let slot = f.new_frame_slot(1, FrameSlotKind::Spill, "tmp", false);
    f.blocks.push(VmirBlock {
        id: VBlockId(0),
        label: None,
        insts: vec![
            VmirInst::SaveByte(l),
            VmirInst::StoreFrame8 {
                slot,
                offset: 0,
                src: a,
            },
            VmirInst::RestoreByte(l),
            VmirInst::LoadFrame8 {
                slot,
                offset: 0,
                dst: a,
            },
        ],
        term: VmirTerm::Ret {
            cond: None,
            vals: vec![(a, PhysLoc::Reg8(PhysReg8::A))],
        },
    });
    assert!(
        !promote_private_spills(&mut f, RegMask::NONE, false, true).promoted_any,
        "RestoreByte(L) pops HL, so H must be treated as busy and the spill must stay unpromoted"
    );
    assert_eq!(f.live_frame_slots().len(), 1);
}
