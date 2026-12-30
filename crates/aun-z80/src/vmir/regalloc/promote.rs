//! Recover registers left idle after constrained operands have been split.
use super::*;
use crate::vmir::liveness::BitSet;

/// A register that nothing touches while a private spill is live can hold it. Only
/// replace whole-slot accesses whose endpoints support ordinary main-bank moves.
pub(super) fn promote_private_spills(f: &mut VmirFunction, allowed: RegMask) {
    if f.frame_slots.is_empty() {
        return;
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
    let mut counts = vec![0usize; eligible.len()];
    for i in f.blocks.iter().flat_map(|b| &b.insts) {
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
    }
    let mut slots: Vec<_> = (0..eligible.len())
        .filter(|&k| eligible[k] && counts[k] > 0)
        .collect();
    slots.sort_by_key(|&k| std::cmp::Reverse(counts[k]));
    if slots.is_empty() {
        return;
    }
    let busy = busy_while_live(f, &eligible);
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
            PhysReg8::ALL_MAIN
                .into_iter()
                .skip(1)
                .chain(
                    [
                        PhysReg8::EAlt,
                        PhysReg8::DAlt,
                        PhysReg8::LAlt,
                        PhysReg8::HAlt,
                        PhysReg8::CAlt,
                        PhysReg8::BAlt,
                    ]
                    .into_iter()
                    .filter(|r| allowed.contains(PhysLoc::Reg8(*r).mask())),
                )
                .map(PhysLoc::Reg8)
                .find(|r| !used.intersects(r.mask()))
        };
        let Some(loc) = loc else { continue };
        taken = taken.union(loc.mask());
        let v = f.new_unspillable_vreg(fixed_class_for(loc).unwrap());
        f.allocated.insert(v, loc);
        replacements[k] = Some(v);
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
}

/// The registers that hold a value or are written while each eligible slot is live.
fn busy_while_live(f: &VmirFunction, eligible: &[bool]) -> Vec<RegMask> {
    let cfg = VmirCfg::build(f);
    let liveness = VmirLiveness::compute(f, &cfg);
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

    let mask = |v: VReg| f.allocated.get(&v).map_or(RegMask::NONE, |l| l.mask());
    let mut busy = vec![f.extra_clobbers; slots];
    // A read of a slot nothing has written yet; leave it alone.
    for k in live_in.first().into_iter().flat_map(BitSet::iter) {
        busy[k] = RegMask(!0);
    }
    for &b in &cfg.rpo {
        let bb = &f.blocks[b];
        let mut live = live_out(&live_in, b);
        let mut vregs = liveness.live_out[b].clone();
        let mut written = RegMask::NONE;
        bb.term.for_each_def(|v| written = written.union(mask(v)));
        let held = |vregs: &BitSet| {
            vregs
                .iter()
                .fold(RegMask::NONE, |m, v| m.union(mask(VReg(v as u32))))
        };
        if live.count() > 0 {
            let used = held(&vregs).union(written);
            live.iter().for_each(|k| busy[k] = busy[k].union(used));
        }
        bb.term.for_each_def(|v| {
            vregs.remove(v.0 as usize);
        });
        bb.term.for_each_use(|v| {
            vregs.insert(v.0 as usize);
        });
        for i in bb.insts.iter().rev() {
            let accessed = access(i);
            if let Some((k, true)) = accessed {
                live.insert(k);
            }
            if live.count() > 0 {
                let mut used = held(&vregs).union(i.extra_clobbers());
                i.for_each_def(|v| used = used.union(mask(v)));
                if matches!(i, VmirInst::ExAf) {
                    used = used.union(RegMask::A_ALT);
                }
                live.iter().for_each(|k| busy[k] = busy[k].union(used));
            }
            i.for_each_def(|v| {
                vregs.remove(v.0 as usize);
            });
            i.for_each_use(|v| {
                vregs.insert(v.0 as usize);
            });
            match accessed {
                Some((k, true)) => live.remove(k),
                Some((k, false)) => live.insert(k),
                None => false,
            };
        }
    }
    busy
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
        promote_private_spills(&mut f, RegMask::NONE);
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
        promote_private_spills(&mut f, RegMask::NONE);
        assert_eq!(f.live_frame_slots().is_empty(), promoted);
    }
}
