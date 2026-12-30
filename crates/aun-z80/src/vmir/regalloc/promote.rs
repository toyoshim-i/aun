//! Recover registers left idle after constrained operands have been split.
use super::*;

/// A register unused throughout the function can hold a private spill across
/// every path without rebuilding interference. Only replace whole-slot accesses
/// whose endpoints support ordinary main-bank moves.
pub(super) fn promote_private_spills(f: &mut VmirFunction) {
    if f.frame_slots.is_empty() {
        return;
    }
    let mut used = f.compute_allocated_clobbers();
    let mut eligible: Vec<_> = f
        .frame_slots
        .iter()
        .map(|s| !s.addr_taken && matches!(s.kind, FrameSlotKind::Spill | FrameSlotKind::Local(_)))
        .collect();
    for &loc in f.allocated.values() {
        if let PhysLoc::Frame(s) = loc {
            eligible[s.0 as usize] = false;
        }
        used = used.union(loc.mask());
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
    let mut replacements = vec![None; eligible.len()];
    for k in slots {
        let loc = if f.frame_slots[k].size == 2 {
            PhysReg16::ALL_MAIN_GPR
                .into_iter()
                .map(PhysLoc::Reg16)
                .find(|r| !used.intersects(r.mask()))
        } else {
            PhysReg8::ALL_MAIN
                .into_iter()
                .skip(1)
                .map(PhysLoc::Reg8)
                .find(|r| !used.intersects(r.mask()))
        };
        let Some(loc) = loc else { continue };
        used = used.union(loc.mask());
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

#[test]
fn private_word_uses_idle_pair_but_respects_half_register_clobbers() {
    for (extra, promoted) in [(RegMask::DE, true), (RegMask::DE.union(RegMask::B), false)] {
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
        promote_private_spills(&mut f);
        assert_eq!(f.live_frame_slots().is_empty(), promoted);
        if promoted {
            assert!(f.compute_allocated_clobbers().contains(RegMask::BC));
        }
    }
}
