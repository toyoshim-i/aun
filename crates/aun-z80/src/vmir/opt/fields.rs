//! Promotes private frame bytes (struct fields, by-value aggregates) to virtual registers.
//!
//! MIR keeps every aggregate in memory. When all accesses to a field use the same offset and
//! width, the field is an ordinary variable: dead stores disappear and the allocator decides
//! whether it deserves a register.

use super::*;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};
use std::collections::BTreeMap;

fn frame_access(inst: &VmirInst) -> Option<(FrameSlotId, i16, VRegWidth)> {
    match *inst {
        VmirInst::LoadFrame8 { slot, offset, .. } | VmirInst::StoreFrame8 { slot, offset, .. } => {
            Some((slot, offset, VRegWidth::W8))
        }
        VmirInst::LoadFrame16 { slot, offset, .. }
        | VmirInst::StoreFrame16 { slot, offset, .. } => Some((slot, offset, VRegWidth::W16)),
        _ => None,
    }
}

const fn bytes(w: VRegWidth) -> i16 {
    match w {
        VRegWidth::W8 => 1,
        VRegWidth::W16 => 2,
    }
}

/// Upper bound on promoted fields per function.
const MAX_FIELDS: usize = 64;

pub(super) fn promote_private_frame_fields(func: &mut VmirFunction) {
    // 1. Collect fields of slots whose address never escapes, outside volatile regions.
    //    `addr_taken` only says that the slot has a fixed home, so look for the address itself.
    let mut pinned = vec![false; func.frame_slots.len()];
    let mut fields: BTreeMap<(u32, i16), Option<VRegWidth>> = BTreeMap::new();
    for bb in &func.blocks {
        let mut in_volatile = 0usize;
        for inst in &bb.insts {
            match inst {
                VmirInst::VolatileBegin => in_volatile += 1,
                VmirInst::VolatileEnd => in_volatile = in_volatile.saturating_sub(1),
                _ => {}
            }
            let Some((slot, off, w)) = frame_access(inst) else {
                if let Some(s) = inst.referenced_frame_slot() {
                    pinned[s.0 as usize] = true;
                }
                continue;
            };
            if in_volatile > 0 {
                pinned[slot.0 as usize] = true;
            }
            fields
                .entry((slot.0, off))
                .and_modify(|cur| {
                    if *cur != Some(w) {
                        *cur = None;
                    }
                })
                .or_insert(Some(w));
        }
    }
    let keys: Vec<(u32, i16, Option<VRegWidth>)> =
        fields.iter().map(|(&(s, o), &w)| (s, o, w)).collect();
    let mut regs: HashMap<(FrameSlotId, i16), VReg> = HashMap::new();
    let mut prev_end: Option<(u32, i16)> = None;
    for (i, &(s, o, w)) in keys.iter().enumerate() {
        let end = o + w.map_or(2, bytes);
        let overlaps_prev = prev_end.is_some_and(|(ps, pe)| ps == s && pe > o);
        let overlaps_next = keys.get(i + 1).is_some_and(|k| k.0 == s && k.1 < end);
        prev_end = Some((
            s,
            prev_end.map_or(end, |(ps, pe)| if ps == s { pe.max(end) } else { end }),
        ));
        if let Some(w) = w
            && !overlaps_prev
            && !overlaps_next
            && !pinned[s as usize]
            && regs.len() < MAX_FIELDS
        {
            let v = func.new_vreg(match w {
                VRegWidth::W8 => RegClass::Any8,
                VRegWidth::W16 => RegClass::Any16,
            });
            regs.insert((FrameSlotId(s), o), v);
        }
    }
    if regs.is_empty() {
        return;
    }

    // 2. Rewrite a copy, then drop fields that could be read before they are written: those hold
    //    incoming memory parameters.
    let rewrite = |blocks: &mut [VmirBlock], regs: &HashMap<(FrameSlotId, i16), VReg>| {
        for inst in blocks.iter_mut().flat_map(|bb| &mut bb.insts) {
            let Some((slot, off, _)) = frame_access(inst) else {
                continue;
            };
            let Some(&v) = regs.get(&(slot, off)) else {
                continue;
            };
            *inst = match *inst {
                VmirInst::LoadFrame8 { dst, .. } => VmirInst::Mov8 { dst, src: v },
                VmirInst::StoreFrame8 { src, .. } => VmirInst::Mov8 { dst: v, src },
                VmirInst::LoadFrame16 { dst, .. } => VmirInst::Mov16 { dst, src: v },
                VmirInst::StoreFrame16 { src, .. } => VmirInst::Mov16 { dst: v, src },
                _ => unreachable!("frame_access matched"),
            };
        }
    };
    let original = func.blocks.clone();
    rewrite(&mut func.blocks, &regs);
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let before = regs.len();
    regs.retain(|_, v| !live.live_in[0].contains(v.0 as usize));
    if regs.len() != before {
        func.blocks = original;
        rewrite(&mut func.blocks, &regs);
    }
}
