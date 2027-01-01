//! Spill/rematerialization rewriting for uncolorable virtual registers.

use super::super::liveness::{RematOp, VmirCfg, VmirLiveness};
use super::super::*;
use super::{AllocStrategy, RegAllocStats, fixed_class_for, is_acc_class, is_pure_flagless_inst};
use std::collections::{HashMap, HashSet};

/// Rewrites every spilled virtual register via rematerialization or explicit abstract
/// `FrameSlotId` loads/stores (choosing `Alu8` `(hl)` folding or `FrameAddr`+`LoadInd8` whenever
/// `A` is occupied so zero hidden clobbers are introduced).
pub(super) fn rewrite_spills(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    spilled: &[VReg],
    strategy: AllocStrategy,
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
        }
    }

    // Identify single-def spilled `Mov8`/`Mov16 { dst, src }` copies that can safely share `src`'s
    // `FrameSlotId` (turning the copy into an elided self-slot no-op and saving 1-2B of RAM).
    let shared_slot_root =
        find_shared_spilled_mov_roots(func, vcfg, liveness, &spill_set, &use_counts, &remat_map);

    let assign_slot = |func: &mut VmirFunction,
                       slot_map: &mut HashMap<VReg, FrameSlotId>,
                       stats: &mut RegAllocStats,
                       v: VReg|
     -> FrameSlotId {
        if let Some(&sid) = slot_map.get(&v) {
            return sid;
        }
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
        sid
    };

    for &v in spilled {
        if use_counts.get(&v).copied().unwrap_or(0) == 0 || remat_map.contains_key(&v) {
            continue;
        }
        if let Some(&root) = shared_slot_root.get(&v) {
            let sid = assign_slot(func, &mut slot_map, stats, root);
            slot_map.insert(v, sid);
        } else {
            assign_slot(func, &mut slot_map, stats, v);
        }
    }

    // If an entry parameter is spilled, replace it with an unspillable temp (and store it into its
    // frame slot at entry block 0 when used) so spilled entry params can never re-spill.
    let mut entry_spills: Vec<(u8, u32, VReg, FrameSlotId, VRegWidth)> = Vec::new();
    let mut entry_params = std::mem::take(&mut func.entry_params);
    for (v, loc) in &mut entry_params {
        if spill_set.contains(v) {
            let orig = *v;
            let fcls = fixed_class_for(*loc).unwrap_or(func.vregs[orig.0 as usize].class);
            let tmp = func.new_unspillable_vreg(fcls);
            if let Some(&sid) = slot_map.get(&orig) {
                let w = func.vregs[orig.0 as usize].width;
                let bucket = store_bucket(fcls, w);
                entry_spills.push((bucket, orig.0, tmp, sid, w));
            }
            *v = tmp;
        }
    }
    entry_spills.sort_unstable_by_key(|&(bucket, orig_id, _, _, _)| (bucket, orig_id));
    func.entry_params = entry_params;

    let nb = func.blocks.len();
    for bi in 0..nb {
        if strategy.direct_spill_copies {
            sink_accumulator_reloads(func, bi, &spill_set);
        }
        // Compute exact `acc_live_before[ii]`, `acc_live_after[ii]`, `hl_pinned_before[ii]`,
        // `hl_pinned_after[ii]`, `term_*`, and `entry_*` in O(I) via incremental counts of live
        // unspilled `Acc8` and `HL`-pinned vregs, plus which spilled defs are live after their def.
        let n_insts = func.blocks[bi].insts.len();
        let mut acc_live_before = vec![false; n_insts];
        let mut acc_live_after = vec![false; n_insts];
        let mut hl_pinned_before = vec![false; n_insts];
        let mut hl_pinned_after = vec![false; n_insts];
        let mut spilled_defs_live = vec![Vec::<VReg>::new(); n_insts];
        let is_unspilled_acc = |vi: usize| -> bool {
            !spill_set.contains(&VReg(vi as u32)) && is_acc_class(func.vregs[vi].class)
        };
        let is_unspilled_hl_pinned = |vi: usize| -> bool {
            if spill_set.contains(&VReg(vi as u32)) {
                return false;
            }
            let info = &func.vregs[vi];
            class_occupies_hl(info.class)
                || info.class == RegClass::Ptr16
                || (info.unspillable && matches!(info.class, RegClass::Gpr16 | RegClass::Any16))
        };
        let mut live = liveness.live_out[bi].clone();
        func.blocks[bi].term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        func.blocks[bi].term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        let mut live_acc_count = live.iter().filter(|&vi| is_unspilled_acc(vi)).count();
        let mut live_hl_count = live.iter().filter(|&vi| is_unspilled_hl_pinned(vi)).count();
        let term_a_busy = live_acc_count > 0;
        let term_hl_busy = live_hl_count > 0;
        for ii in (0..n_insts).rev() {
            let inst = &func.blocks[bi].insts[ii];
            acc_live_after[ii] = live_acc_count > 0;
            hl_pinned_after[ii] = live_hl_count > 0;
            inst.for_each_def(|v| {
                if slot_map.contains_key(&v) && live.contains(v.0 as usize) {
                    spilled_defs_live[ii].push(v);
                }
            });
            inst.for_each_def(|v| {
                let vi = v.0 as usize;
                if live.remove(vi) {
                    if is_unspilled_acc(vi) {
                        live_acc_count -= 1;
                    }
                    if is_unspilled_hl_pinned(vi) {
                        live_hl_count -= 1;
                    }
                }
            });
            inst.for_each_use(|v| {
                let vi = v.0 as usize;
                if live.insert(vi) {
                    if is_unspilled_acc(vi) {
                        live_acc_count += 1;
                    }
                    if is_unspilled_hl_pinned(vi) {
                        live_hl_count += 1;
                    }
                }
            });
            acc_live_before[ii] = live_acc_count > 0;
            hl_pinned_before[ii] = live_hl_count > 0;
        }
        let entry_a_busy = live_acc_count > 0;
        let entry_hl_busy = live_hl_count > 0;

        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);

        if bi == 0 {
            for (ei, &(_, _, tmp, sid, w)) in entry_spills.iter().enumerate() {
                let t_cls = func.vregs[tmp.0 as usize].class;
                let via_ptr = entry_a_busy && w == VRegWidth::W8 && !is_acc_class(t_cls);
                let hl_busy = entry_hl_busy
                    || class_occupies_hl(t_cls)
                    || entry_spills[ei + 1..].iter().any(|&(_, _, t2, _, _)| {
                        class_occupies_hl(func.vregs[t2.0 as usize].class)
                    });
                emit_spill_store(func, &mut new_insts, tmp, sid, w, via_ptr, hl_busy);
            }
        }

        // Track unspilled vregs holding a fresh copy of `FrameSlot(sid, 0)` with no intervening
        // writes so `LoadFrame(sid) -> Mov -> StoreFrame(sid)` no-op stores are skipped.
        let mut loaded_from_slot: HashMap<VReg, (FrameSlotId, VRegWidth)> = HashMap::new();
        let mut in_volatile = 0usize;
        let mut old_insts = old_insts;
        let mut next_ii = 0usize;
        while next_ii < old_insts.len() {
            let ii = next_ii;
            next_ii += 1;
            let mut inst = std::mem::replace(&mut old_insts[ii], VmirInst::Nop);
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    loaded_from_slot.clear();
                    new_insts.push(inst);
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    loaded_from_slot.clear();
                    new_insts.push(inst);
                    continue;
                }
                _ => {}
            }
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

            // Skip literal self-slot `Mov` (`slot[sid] = slot[sid]`) no-ops.
            if in_volatile == 0
                && let VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } = inst
                && let Some(&dsid) = slot_map.get(&dst)
                && slot_map.get(&src) == Some(&dsid)
            {
                continue;
            }

            // Direct `Mov16` spill load/store folding: Z80 natively supports `ld rr, (nn)` and
            // `ld (nn), rr` for every 16-bit register pair (`BC`/`DE`/`HL`/`IX`/`IY` & shadows).
            if in_volatile == 0
                && let VmirInst::Mov16 { dst, src } = inst
                && dst != src
            {
                if let Some(&sid) = slot_map.get(&src)
                    && !spill_set.contains(&dst)
                {
                    new_insts.push(VmirInst::LoadFrame16 {
                        dst,
                        slot: sid,
                        offset: 0,
                    });
                    loaded_from_slot.insert(dst, (sid, VRegWidth::W16));
                    continue;
                }
                if let Some(&sid) = slot_map.get(&dst)
                    && !spill_set.contains(&src)
                {
                    if !spilled_defs_live[ii].contains(&dst) {
                        continue;
                    }
                    if loaded_from_slot.get(&src) == Some(&(sid, VRegWidth::W16)) {
                        continue;
                    }
                    new_insts.push(VmirInst::StoreFrame16 {
                        slot: sid,
                        offset: 0,
                        src,
                    });
                    loaded_from_slot.retain(|_, &mut (s, _)| s != sid);
                    loaded_from_slot.insert(src, (sid, VRegWidth::W16));
                    continue;
                }
            }

            // A byte copy to or from a spilled home is the reload or the store itself: a temporary
            // of the spilled value's own class would only occupy a second register beside the
            // (often fixed) register the copy already names.
            if strategy.direct_spill_copies
                && in_volatile == 0
                && let VmirInst::Mov8 { dst, src } = inst
            {
                if spill_set.contains(&src) && !spill_set.contains(&dst) {
                    let to_acc = is_acc_class(func.vregs[dst.0 as usize].class);
                    let (a_busy, hl_busy) = (acc_live_before[ii], hl_pinned_before[ii]);
                    if let Some(op) = remat_map.get(&src) {
                        emit_remat(func, &mut new_insts, dst, op, a_busy, hl_busy);
                        loaded_from_slot.remove(&dst);
                        continue;
                    }
                    let via_ptr = a_busy && !to_acc;
                    if !(via_ptr && hl_busy)
                        && let Some(&sid) = slot_map.get(&src)
                    {
                        let w = VRegWidth::W8;
                        emit_spill_load_at(func, &mut new_insts, dst, sid, 0, w, via_ptr, hl_busy);
                        loaded_from_slot.insert(dst, (sid, w));
                        continue;
                    }
                }
                if let Some(&sid) = slot_map.get(&dst)
                    && !spill_set.contains(&src)
                {
                    if !spilled_defs_live[ii].contains(&dst)
                        || loaded_from_slot.get(&src) == Some(&(sid, VRegWidth::W8))
                    {
                        continue;
                    }
                    let cls = func.vregs[src.0 as usize].class;
                    let via_ptr = acc_live_after[ii] && !is_acc_class(cls);
                    let hl_busy = hl_pinned_after[ii] || class_occupies_hl(cls);
                    if !(via_ptr && hl_busy) {
                        emit_spill_store(
                            func,
                            &mut new_insts,
                            src,
                            sid,
                            VRegWidth::W8,
                            via_ptr,
                            hl_busy,
                        );
                        loaded_from_slot.retain(|_, &mut (s, _)| s != sid);
                        loaded_from_slot.insert(src, (sid, VRegWidth::W8));
                        continue;
                    }
                }
            }

            // Coalesce `k >= 2` adjacent in-place `Inc16`/`Dec16 { dst: v, src: v }` on the same
            // spilled vreg into one `LoadFrame16`, `k` `Inc16`/`Dec16`, and one `StoreFrame16`.
            if in_volatile == 0
                && let Some((is_inc, v)) = match inst {
                    VmirInst::Inc16 { dst, src } if dst == src => Some((true, dst)),
                    VmirInst::Dec16 { dst, src } if dst == src => Some((false, dst)),
                    _ => None,
                }
                && let Some(&sid) = slot_map.get(&v)
            {
                let mut end = next_ii;
                while end < old_insts.len() {
                    let same = match old_insts[end] {
                        VmirInst::Inc16 { dst, src } if is_inc && dst == v && src == v => true,
                        VmirInst::Dec16 { dst, src } if !is_inc && dst == v && src == v => true,
                        _ => false,
                    };
                    if same {
                        end += 1;
                    } else {
                        break;
                    }
                }
                let k = end - ii;
                if k >= 2 {
                    let v_cls = func.vregs[v.0 as usize].class;
                    let tmp = func.new_unspillable_vreg(v_cls);
                    new_insts.push(VmirInst::LoadFrame16 {
                        dst: tmp,
                        slot: sid,
                        offset: 0,
                    });
                    for _ in 0..k {
                        new_insts.push(if is_inc {
                            VmirInst::Inc16 { dst: tmp, src: tmp }
                        } else {
                            VmirInst::Dec16 { dst: tmp, src: tmp }
                        });
                    }
                    if spilled_defs_live[end - 1].contains(&v) {
                        new_insts.push(VmirInst::StoreFrame16 {
                            slot: sid,
                            offset: 0,
                            src: tmp,
                        });
                        loaded_from_slot.retain(|_, &mut (s, _)| s != sid);
                    }
                    next_ii = end;
                    continue;
                }
            }

            // Dead-half `PairSplit { hi, lo, src }` on a spilled W16 slot: emit a single 1-byte
            // `LoadFrame8 { offset: 0 | 1 }` directly instead of reloading all 16 bits.
            if in_volatile == 0
                && let VmirInst::PairSplit { hi, lo, src } = inst
                && let Some(&sid) = slot_map.get(&src)
            {
                let hi_dead = use_counts.get(&hi).copied().unwrap_or(0) == 0;
                let lo_dead = use_counts.get(&lo).copied().unwrap_or(0) == 0;
                if hi_dead && lo_dead {
                    loaded_from_slot.remove(&hi);
                    loaded_from_slot.remove(&lo);
                    continue;
                }
                if hi_dead || (lo_dead && func.frame_slots[sid.0 as usize].size >= 2) {
                    let (live_dst, byte_off) = if hi_dead { (lo, 0i16) } else { (hi, 1i16) };
                    loaded_from_slot.remove(&hi);
                    loaded_from_slot.remove(&lo);
                    let live_cls = func.vregs[live_dst.0 as usize].class;
                    let dst_spilled = spill_set.contains(&live_dst);
                    let target_dst = if dst_spilled {
                        func.new_unspillable_vreg(live_cls)
                    } else {
                        live_dst
                    };
                    let via_ptr = acc_live_before[ii] && !is_acc_class(live_cls);
                    let hl_busy = hl_pinned_before[ii] || class_occupies_hl(live_cls);
                    emit_spill_load_at(
                        func,
                        &mut new_insts,
                        target_dst,
                        sid,
                        byte_off,
                        VRegWidth::W8,
                        via_ptr,
                        hl_busy,
                    );
                    if dst_spilled
                        && spilled_defs_live[ii].contains(&live_dst)
                        && let Some(&dst_sid) = slot_map.get(&live_dst)
                        && !(dst_sid == sid && byte_off == 0)
                    {
                        let store_via_ptr = acc_live_after[ii] && !is_acc_class(live_cls);
                        let store_hl_busy = hl_pinned_after[ii] || class_occupies_hl(live_cls);
                        emit_spill_store(
                            func,
                            &mut new_insts,
                            target_dst,
                            dst_sid,
                            VRegWidth::W8,
                            store_via_ptr,
                            store_hl_busy,
                        );
                        loaded_from_slot.retain(|_, &mut (s, _)| s != dst_sid);
                    }
                    continue;
                }
            }

            let orig_load_frame_slot: Option<(FrameSlotId, VRegWidth)> = match inst {
                VmirInst::LoadFrame8 {
                    slot, offset: 0, ..
                } => Some((slot, VRegWidth::W8)),
                VmirInst::LoadFrame16 {
                    slot, offset: 0, ..
                } => Some((slot, VRegWidth::W16)),
                VmirInst::Mov8 { src, .. } => loaded_from_slot
                    .get(&src)
                    .copied()
                    .filter(|&(_, w)| w == VRegWidth::W8),
                VmirInst::Mov16 { src, .. } => loaded_from_slot
                    .get(&src)
                    .copied()
                    .filter(|&(_, w)| w == VRegWidth::W16),
                _ => None,
            };
            let orig_unspilled_load_dst: Option<(VReg, FrameSlotId, VRegWidth)> = match inst {
                VmirInst::LoadFrame8 {
                    dst,
                    slot,
                    offset: 0,
                } if !spill_set.contains(&dst) => Some((dst, slot, VRegWidth::W8)),
                VmirInst::LoadFrame16 {
                    dst,
                    slot,
                    offset: 0,
                } if !spill_set.contains(&dst) => Some((dst, slot, VRegWidth::W16)),
                VmirInst::Mov8 { dst, .. } if !spill_set.contains(&dst) => {
                    orig_load_frame_slot.map(|(s, w)| (dst, s, w))
                }
                VmirInst::Mov16 { dst, .. } if !spill_set.contains(&dst) => {
                    orig_load_frame_slot.map(|(s, w)| (dst, s, w))
                }
                _ => None,
            };
            let inst_clobbers_all_slots = matches!(
                inst,
                VmirInst::StoreMem8 { .. }
                    | VmirInst::StoreMem16 { .. }
                    | VmirInst::StoreInd8 { .. }
                    | VmirInst::StoreInd16 { .. }
                    | VmirInst::RmwInd { .. }
                    | VmirInst::Call { .. }
                    | VmirInst::CallInd { .. }
                    | VmirInst::InlineAsm { .. }
                    | VmirInst::Ldi
                    | VmirInst::Ldir
            );
            let inst_stored_frame_slot = match inst {
                VmirInst::StoreFrame8 { slot, .. } | VmirInst::StoreFrame16 { slot, .. } => {
                    Some(slot)
                }
                _ => None,
            };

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
                let ptr_cls = if hl_pinned_before[ii] {
                    RegClass::Ptr16
                } else {
                    RegClass::Hl16
                };
                if let Some(RematOp::Const8(k)) = remat_map.get(&rv) {
                    *rhs = VOp8::Imm(*k);
                } else if let Some(RematOp::LoadMem8(sym)) = remat_map.get(&rv) {
                    let v_ptr = func.new_unspillable_vreg(ptr_cls);
                    new_insts.push(VmirInst::Const16 {
                        dst: v_ptr,
                        val: sym.clone(),
                    });
                    *rhs = VOp8::Ind {
                        base: v_ptr,
                        disp: 0,
                    };
                } else if let Some(&sid) = slot_map.get(&rv) {
                    let v_ptr = func.new_unspillable_vreg(ptr_cls);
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

            let a_busy = acc_live_before[ii];

            // Reload every spilled/remat USE into a fresh tiny-live-range vreg in deterministic
            // order: (1) non-acc W8 -> (2) W16 -> (3) is_acc_class (`Acc8`/`Fixed8(A)`).
            let mut spilled_uses: Vec<VReg> = Vec::new();
            inst.for_each_use(|u| {
                if spill_set.contains(&u) {
                    spilled_uses.push(u);
                }
            });
            spilled_uses.sort_unstable_by_key(|&u| {
                let info = &func.vregs[u.0 as usize];
                (reload_bucket(info.class, info.width), u.0)
            });
            spilled_uses.dedup();
            let mut use_repl: HashMap<VReg, VReg> = HashMap::new();
            for u in spilled_uses {
                let u_cls = func.vregs[u.0 as usize].class;
                let u_w = func.vregs[u.0 as usize].width;
                let hl_busy = hl_pinned_before[ii]
                    || inst_other_operand_occupies_hl(func, &inst, Some(u))
                    || use_repl.values().any(|&t| {
                        let c = func.vregs[t.0 as usize].class;
                        class_occupies_hl(c) || c == RegClass::Ptr16
                    });
                let tmp = func.new_unspillable_vreg(u_cls);
                if let Some(op) = remat_map.get(&u) {
                    emit_remat(func, &mut new_insts, tmp, op, a_busy, hl_busy);
                } else if let Some(&sid) = slot_map.get(&u) {
                    let via_ptr = a_busy && u_w == VRegWidth::W8 && !is_acc_class(u_cls);
                    emit_spill_load_at(func, &mut new_insts, tmp, sid, 0, u_w, via_ptr, hl_busy);
                }
                use_repl.insert(u, tmp);
            }

            // Drop pure definitions whose only def is dead and spilled (never inside volatile).
            if in_volatile == 0 && is_pure_flagless_inst(&inst) {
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

            // Fold a spilled `Const8 { dst, val }` directly into its frame slot without
            // allocating a temporary in `dst`'s original class (e.g. `B8` would needlessly
            // occupy `B` across the store):
            // - When `A` is free after `ii`: `Const8(Acc8, val); StoreFrame8(sid, acc)`.
            // - When `A` is live after `ii`: `FrameAddr(ptr, sid); StoreInd8(ptr, 0, Imm(val))`.
            if let VmirInst::Const8 { dst, val } = inst
                && spill_set.contains(&dst)
                && let Some(&sid) = slot_map.get(&dst)
                && spilled_defs_live[ii].contains(&dst)
            {
                loaded_from_slot.remove(&dst);
                if !acc_live_after[ii] {
                    let acc = func.new_unspillable_vreg(RegClass::Acc8);
                    new_insts.push(VmirInst::Const8 { dst: acc, val });
                    new_insts.push(VmirInst::StoreFrame8 {
                        slot: sid,
                        offset: 0,
                        src: acc,
                    });
                } else {
                    let ptr_cls = if hl_pinned_after[ii] {
                        RegClass::Ptr16
                    } else {
                        RegClass::Hl16
                    };
                    let ptr = func.new_unspillable_vreg(ptr_cls);
                    new_insts.push(VmirInst::FrameAddr {
                        dst: ptr,
                        slot: sid,
                        offset: 0,
                    });
                    new_insts.push(VmirInst::StoreInd8 {
                        base: ptr,
                        disp: 0,
                        src: VOp8::Imm(val),
                    });
                }
                loaded_from_slot.retain(|_, &mut (s, _)| s != sid);
                continue;
            }

            // Prepare fresh tiny-live-range vregs for every spilled DEF and collect live stores
            // in deterministic order: (1) is_acc_class -> (2) W16 -> (3) non-acc W8.
            let mut def_repl: HashMap<VReg, VReg> = HashMap::new();
            let mut def_stores: Vec<(u8, u32, VReg, FrameSlotId, VRegWidth)> = Vec::new();
            let mut defs_list = Vec::new();
            inst.for_each_def(|d| defs_list.push(d));
            for &d in &defs_list {
                loaded_from_slot.remove(&d);
            }
            for d in defs_list {
                if spill_set.contains(&d) && !def_repl.contains_key(&d) {
                    let sid = slot_map.get(&d).copied();
                    let d_cls = func.vregs[d.0 as usize].class;
                    let d_w = func.vregs[d.0 as usize].width;
                    let tmp = if let Some(&u_tmp) = use_repl.get(&d) {
                        u_tmp
                    } else {
                        func.new_unspillable_vreg(d_cls)
                    };
                    def_repl.insert(d, tmp);
                    if let Some(sid) = sid
                        && spilled_defs_live[ii].contains(&d)
                        && !(in_volatile == 0 && orig_load_frame_slot == Some((sid, d_w)))
                    {
                        def_stores.push((store_bucket(d_cls, d_w), d.0, tmp, sid, d_w));
                    }
                }
            }

            rewrite_inst_vregs(&mut inst, &use_repl, &def_repl);
            new_insts.push(inst);

            def_stores.sort_unstable_by_key(|&(bucket, d_id, _, _, _)| (bucket, d_id));
            for (si, &(_, _, tmp, sid, w)) in def_stores.iter().enumerate() {
                let t_cls = func.vregs[tmp.0 as usize].class;
                let via_ptr = acc_live_after[ii] && w == VRegWidth::W8 && !is_acc_class(t_cls);
                let hl_busy = hl_pinned_after[ii]
                    || class_occupies_hl(t_cls)
                    || def_stores[si + 1..].iter().any(|&(_, _, t2, _, _)| {
                        class_occupies_hl(func.vregs[t2.0 as usize].class)
                    });
                emit_spill_store(func, &mut new_insts, tmp, sid, w, via_ptr, hl_busy);
            }

            if inst_clobbers_all_slots {
                loaded_from_slot.clear();
            } else {
                if let Some(ss) = inst_stored_frame_slot {
                    loaded_from_slot.retain(|_, &mut (s, _)| s != ss);
                }
                for &(_, _, _, sid, _) in &def_stores {
                    loaded_from_slot.retain(|_, &mut (s, _)| s != sid);
                }
                if in_volatile == 0
                    && let Some((dst, sid, w)) = orig_unspilled_load_dst
                {
                    loaded_from_slot.insert(dst, (sid, w));
                }
            }
        }

        // Rewrite spilled/remat uses in the block terminator.
        // Special case: a spilled `Djnz` counter MUST write its decremented value back to its
        // frame slot before branching; lowering to `LoadFrame8; Dec8; StoreFrame8; CondJump(NZ)`
        // preserves the Z flag (`ld (nn), a` leaves Z80 flags untouched) and guarantees termination.
        if let VmirTerm::Djnz {
            counter_in,
            counter_out,
            target,
            fallthrough,
        } = func.blocks[bi].term
            && (slot_map.contains_key(&counter_in) || slot_map.contains_key(&counter_out))
        {
            let acc = func.new_unspillable_vreg(RegClass::Acc8);
            if let Some(&sid_in) = slot_map.get(&counter_in) {
                new_insts.push(VmirInst::LoadFrame8 {
                    dst: acc,
                    slot: sid_in,
                    offset: 0,
                });
            } else {
                new_insts.push(VmirInst::Mov8 {
                    dst: acc,
                    src: counter_in,
                });
            }
            new_insts.push(VmirInst::Dec8 { dst: acc, src: acc });
            if let Some(&sid_out) = slot_map.get(&counter_out) {
                new_insts.push(VmirInst::StoreFrame8 {
                    slot: sid_out,
                    offset: 0,
                    src: acc,
                });
            } else {
                new_insts.push(VmirInst::Mov8 {
                    dst: counter_out,
                    src: acc,
                });
            }
            func.blocks[bi].term = VmirTerm::CondJump {
                cond: Cond::NZ,
                then_bb: target,
                else_bb: fallthrough,
            };
            func.blocks[bi].insts = new_insts;
            continue;
        }
        let mut spilled_term_uses: Vec<VReg> = Vec::new();
        func.blocks[bi].term.for_each_use(|u| {
            if spill_set.contains(&u) {
                spilled_term_uses.push(u);
            }
        });
        spilled_term_uses.sort_unstable_by_key(|&u| {
            let info = &func.vregs[u.0 as usize];
            (reload_bucket(info.class, info.width), u.0)
        });
        spilled_term_uses.dedup();
        let mut term_repl: HashMap<VReg, VReg> = HashMap::new();
        for u in spilled_term_uses {
            let u_cls = func.vregs[u.0 as usize].class;
            let u_w = func.vregs[u.0 as usize].width;
            let mut term_other_hl = false;
            func.blocks[bi].term.for_each_use(|v| {
                if v != u {
                    let c = func.vregs[v.0 as usize].class;
                    if class_occupies_hl(c) || c == RegClass::Ptr16 {
                        term_other_hl = true;
                    }
                }
            });
            let hl_busy = term_hl_busy
                || term_other_hl
                || term_repl.values().any(|&t| {
                    let c = func.vregs[t.0 as usize].class;
                    class_occupies_hl(c) || c == RegClass::Ptr16
                });
            let tmp = func.new_unspillable_vreg(u_cls);
            if let Some(op) = remat_map.get(&u) {
                emit_remat(func, &mut new_insts, tmp, op, term_a_busy, hl_busy);
            } else if let Some(&sid) = slot_map.get(&u) {
                let via_ptr = term_a_busy && u_w == VRegWidth::W8 && !is_acc_class(u_cls);
                emit_spill_load_at(func, &mut new_insts, tmp, sid, 0, u_w, via_ptr, hl_busy);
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

/// Longest group of adjacent copies [`sink_accumulator_reloads`] reorders.
const MAX_COPY_GROUP: usize = 16;

/// Moves each spilled copy into `A` behind the independent copies that directly follow it, so the
/// other spilled bytes of the group (typically call arguments) still reload through a free `A`.
fn sink_accumulator_reloads(func: &mut VmirFunction, bi: usize, spill_set: &HashSet<VReg>) {
    let mut insts = std::mem::take(&mut func.blocks[bi].insts);
    let copy = |inst: &VmirInst| match *inst {
        VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } => Some((dst, src)),
        _ => None,
    };
    let is_acc = |v: VReg| is_acc_class(func.vregs[v.0 as usize].class);
    for ii in (0..insts.len().saturating_sub(1)).rev() {
        let Some((dst, src)) = copy(&insts[ii]) else {
            continue;
        };
        if !is_acc(dst) || spill_set.contains(&dst) || !spill_set.contains(&src) {
            continue;
        }
        let run = insts[ii + 1..]
            .iter()
            .take(MAX_COPY_GROUP)
            .take_while(|next| {
                copy(next).is_some_and(|(d, s)| d != src && d != dst && s != dst && !is_acc(d))
            })
            .count();
        let helps = insts[ii + 1..][..run].iter().any(|next| {
            matches!(*next, VmirInst::Mov8 { dst, src }
                if spill_set.contains(&src) != spill_set.contains(&dst))
        });
        if helps {
            insts[ii..=ii + run].rotate_left(1);
        }
    }
    func.blocks[bi].insts = insts;
}

fn spill_def_dominates(vcfg: &VmirCfg, src_loc: (usize, usize), dst_loc: (usize, usize)) -> bool {
    if src_loc.0 == dst_loc.0 {
        return src_loc.1 < dst_loc.1;
    }
    let dom = src_loc.0;
    let mut node = dst_loc.0;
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

/// Finds single-def spilled `Mov8`/`Mov16 { dst, src }` copies that can share `src`'s frame slot.
///
/// Soundness requires: both `dst` and `src` have `def_count == 1` (never redefined or mutated in
/// place), `def(src)` dominates `def(dst)`, `dst` is not live across `def(src)` (safe in loops),
/// and neither slot is externally overwritten or directly read as an independent home slot.
fn find_shared_spilled_mov_roots(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    spill_set: &HashSet<VReg>,
    use_counts: &HashMap<VReg, usize>,
    remat_map: &HashMap<VReg, RematOp>,
) -> HashMap<VReg, VReg> {
    let nv = func.vregs.len();
    let eligible = |v: VReg| -> bool {
        let vi = v.0 as usize;
        vi < nv
            && spill_set.contains(&v)
            && !remat_map.contains_key(&v)
            && use_counts.get(&v).copied().unwrap_or(0) > 0
            && liveness.def_count.get(vi).copied() == Some(1)
    };

    let mut slot_written_or_addr: HashSet<FrameSlotId> = HashSet::new();
    let mut slot_read_or_addr: HashSet<FrameSlotId> = HashSet::new();
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; nv];
    let mut entry_set: HashSet<VReg> = HashSet::new();
    for &(v, _) in &func.entry_params {
        entry_set.insert(v);
        if eligible(v) {
            def_loc[v.0 as usize] = Some((0, 0));
        }
    }

    let mut raw_mov_src: HashMap<VReg, VReg> = HashMap::new();
    let mut cands: Vec<(usize, usize, VReg, VReg)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut in_volatile = 0usize;
        for (ii, inst) in bb.insts.iter().enumerate() {
            match *inst {
                VmirInst::VolatileBegin => in_volatile = in_volatile.saturating_add(1),
                VmirInst::VolatileEnd => in_volatile = in_volatile.saturating_sub(1),
                VmirInst::StoreFrame8 { slot, .. } | VmirInst::StoreFrame16 { slot, .. } => {
                    slot_written_or_addr.insert(slot);
                }
                VmirInst::LoadFrame8 { slot, .. } | VmirInst::LoadFrame16 { slot, .. } => {
                    slot_read_or_addr.insert(slot);
                }
                VmirInst::FrameAddr { slot, .. } => {
                    slot_written_or_addr.insert(slot);
                    slot_read_or_addr.insert(slot);
                }
                _ => {}
            }
            inst.for_each_def(|v| {
                if eligible(v) {
                    def_loc[v.0 as usize] = Some((bi, ii + 1));
                }
            });
            if in_volatile == 0
                && let VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } = *inst
                && dst != src
                && eligible(dst)
                && eligible(src)
                && !entry_set.contains(&dst)
                && func.vregs[dst.0 as usize].width == func.vregs[src.0 as usize].width
                && !liveness.live_in[0].contains(dst.0 as usize)
                && vcfg.idom[bi].is_some()
            {
                raw_mov_src.insert(dst, src);
                cands.push((bi, ii, dst, src));
            }
        }
        bb.term.for_each_def(|v| {
            if eligible(v) {
                def_loc[v.0 as usize] = Some((bi, bb.insts.len() + 1));
            }
        });
    }
    if cands.is_empty() {
        return HashMap::new();
    }

    let mut rpo_pos = vec![usize::MAX; func.blocks.len()];
    for (pos, &bi) in vcfg.rpo.iter().enumerate() {
        rpo_pos[bi] = pos;
    }
    cands.sort_unstable_by_key(|&(bi, ii, _, _)| (rpo_pos[bi], ii));

    let mut check_at_def: HashMap<VReg, Vec<VReg>> = HashMap::new();
    for &(_, _, dst, src) in &cands {
        let Some(dloc) = def_loc[dst.0 as usize] else {
            continue;
        };
        let mut cur = src;
        for _ in 0..8 {
            let Some(sloc) = def_loc[cur.0 as usize] else {
                break;
            };
            if !spill_def_dominates(vcfg, sloc, dloc) {
                break;
            }
            check_at_def.entry(cur).or_default().push(dst);
            let Some(&next) = raw_mov_src.get(&cur) else {
                break;
            };
            if next == cur || next == dst {
                break;
            }
            cur = next;
        }
    }

    let mut interferes_with_def: HashSet<(VReg, VReg)> = HashSet::new();
    if !check_at_def.is_empty() {
        for (bi, bb) in func.blocks.iter().enumerate() {
            if vcfg.idom[bi].is_none() {
                continue;
            }
            let mut live = liveness.live_out[bi].clone();
            bb.term.for_each_def(|v| {
                if let Some(dsts) = check_at_def.get(&v) {
                    for &d in dsts {
                        if live.contains(d.0 as usize) {
                            interferes_with_def.insert((d, v));
                        }
                    }
                }
                live.remove(v.0 as usize);
            });
            bb.term.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
            for inst in bb.insts.iter().rev() {
                inst.for_each_def(|v| {
                    if let Some(dsts) = check_at_def.get(&v) {
                        for &d in dsts {
                            if live.contains(d.0 as usize) {
                                interferes_with_def.insert((d, v));
                            }
                        }
                    }
                });
                inst.for_each_def(|v| {
                    live.remove(v.0 as usize);
                });
                inst.for_each_use(|v| {
                    live.insert(v.0 as usize);
                });
            }
        }
    }

    let mut shared: HashMap<VReg, VReg> = HashMap::new();
    for (_, _, dst, src) in cands {
        if let Some(ds) = func.vregs[dst.0 as usize].home_slot
            && (slot_read_or_addr.contains(&ds) || func.frame_slots[ds.0 as usize].addr_taken)
        {
            continue;
        }
        let mut root = src;
        let mut hops = 0usize;
        while let Some(&next) = shared.get(&root) {
            root = next;
            hops += 1;
            if hops >= 8 {
                break;
            }
        }
        if root == dst || shared.contains_key(&root) {
            continue;
        }
        if let Some(rs) = func.vregs[root.0 as usize].home_slot
            && slot_written_or_addr.contains(&rs)
        {
            continue;
        }
        let (Some(rloc), Some(dloc)) = (def_loc[root.0 as usize], def_loc[dst.0 as usize]) else {
            continue;
        };
        if !spill_def_dominates(vcfg, rloc, dloc) || interferes_with_def.contains(&(dst, root)) {
            continue;
        }
        shared.insert(dst, root);
    }
    shared
}

/// Deterministic reload ordering bucket: (0) non-acc W8 -> (1) W16 -> (2) `Acc8`/`Fixed8(A)`.
fn reload_bucket(class: RegClass, width: VRegWidth) -> u8 {
    if is_acc_class(class) {
        2
    } else if width == VRegWidth::W16 {
        1
    } else {
        0
    }
}

/// Deterministic store ordering bucket: (0) `Acc8`/`Fixed8(A)` -> (1) W16 -> (2) non-acc W8.
fn store_bucket(class: RegClass, width: VRegWidth) -> u8 {
    if is_acc_class(class) {
        0
    } else if width == VRegWidth::W16 {
        1
    } else {
        2
    }
}

fn class_occupies_hl(class: RegClass) -> bool {
    matches!(
        class,
        RegClass::Hl16
            | RegClass::Fixed16(PhysReg16::HL | PhysReg16::HLAlt)
            | RegClass::Fixed8(PhysReg8::H | PhysReg8::L | PhysReg8::HAlt | PhysReg8::LAlt)
    )
}

fn inst_other_operand_occupies_hl(
    func: &VmirFunction,
    inst: &VmirInst,
    skip_v: Option<VReg>,
) -> bool {
    let mut occupied = false;
    let check = |v: VReg, occupied: &mut bool| {
        if Some(v) == skip_v {
            return;
        }
        let c = func.vregs[v.0 as usize].class;
        if class_occupies_hl(c) || c == RegClass::Ptr16 {
            *occupied = true;
        }
    };
    inst.for_each_use(|v| check(v, &mut occupied));
    inst.for_each_def(|v| check(v, &mut occupied));
    occupied
}

fn emit_remat(
    func: &mut VmirFunction,
    out: &mut Vec<VmirInst>,
    dst: VReg,
    op: &RematOp,
    a_busy: bool,
    hl_busy: bool,
) {
    match op {
        RematOp::Const8(val) => out.push(VmirInst::Const8 { dst, val: *val }),
        RematOp::ConstHi8(addr) => out.push(VmirInst::ConstHi8 {
            dst,
            addr: addr.clone(),
        }),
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
                let ptr_cls = if hl_busy {
                    RegClass::Ptr16
                } else {
                    RegClass::Hl16
                };
                let ptr = func.new_unspillable_vreg(ptr_cls);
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

#[allow(clippy::too_many_arguments)]
fn emit_spill_load_at(
    func: &mut VmirFunction,
    out: &mut Vec<VmirInst>,
    dst: VReg,
    slot: FrameSlotId,
    offset: i16,
    width: VRegWidth,
    via_ptr: bool,
    hl_busy: bool,
) {
    match width {
        VRegWidth::W16 => out.push(VmirInst::LoadFrame16 { dst, slot, offset }),
        VRegWidth::W8 => {
            if is_acc_class(func.vregs[dst.0 as usize].class) {
                out.push(VmirInst::LoadFrame8 { dst, slot, offset });
            } else if via_ptr {
                let ptr_cls = if hl_busy {
                    RegClass::Ptr16
                } else {
                    RegClass::Hl16
                };
                let ptr = func.new_unspillable_vreg(ptr_cls);
                out.push(VmirInst::FrameAddr {
                    dst: ptr,
                    slot,
                    offset,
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
                    offset,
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
    hl_busy: bool,
) {
    match width {
        VRegWidth::W16 => out.push(VmirInst::StoreFrame16 {
            slot,
            offset: 0,
            src,
        }),
        VRegWidth::W8 => {
            if is_acc_class(func.vregs[src.0 as usize].class) {
                out.push(VmirInst::StoreFrame8 {
                    slot,
                    offset: 0,
                    src,
                });
            } else if via_ptr {
                let ptr_cls = if hl_busy {
                    RegClass::Ptr16
                } else {
                    RegClass::Hl16
                };
                let ptr = func.new_unspillable_vreg(ptr_cls);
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
    def_repl: &HashMap<VReg, VReg>,
) {
    let ru = |v: &mut VReg| {
        if let Some(&t) = use_repl.get(v) {
            *v = t;
        }
    };
    let rd = |v: &mut VReg| {
        if let Some(&t) = def_repl.get(v) {
            *v = t;
        }
    };
    let rop = |op: &mut VOp8| match op {
        VOp8::VReg(v) => ru(v),
        VOp8::Ind { base, .. } => ru(base),
        VOp8::Imm(_) | VOp8::GlobalLo { .. } | VOp8::GlobalHi { .. } => {}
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
        | VmirInst::ConstHi8 { dst, .. }
        | VmirInst::Const16 { dst, .. }
        | VmirInst::FrameAddr { dst, .. }
        | VmirInst::LoadFrame8 { dst, .. }
        | VmirInst::LoadFrame16 { dst, .. }
        | VmirInst::LoadMem8 { dst, .. }
        | VmirInst::LoadMem16 { dst, .. }
        | VmirInst::RestoreAcc(dst)
        | VmirInst::Pop16(dst)
        | VmirInst::RestoreWord(dst)
        | VmirInst::RestoreByte(dst)
        | VmirInst::PortIn { dst, .. } => rd(dst),
        VmirInst::StoreFrame8 { src, .. }
        | VmirInst::StoreFrame16 { src, .. }
        | VmirInst::StoreMem8 { src, .. }
        | VmirInst::StoreMem16 { src, .. }
        | VmirInst::SaveAcc(src)
        | VmirInst::Push16(src)
        | VmirInst::SaveWord(src)
        | VmirInst::SaveByte(src)
        | VmirInst::PushByte8(src)
        | VmirInst::PortOut { src, .. } => ru(src),
        VmirInst::PortInReg { port, dst } => {
            ru(port);
            rd(dst);
        }
        VmirInst::PortOutReg { port, src } => {
            ru(port);
            ru(src);
        }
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
        VmirInst::RmwInd { base, .. } => ru(base),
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
        | VmirInst::Nop
        | VmirInst::VolatileBegin
        | VmirInst::VolatileEnd => {}
    }
}

#[cfg(test)]
mod tests {
    use super::super::RegAllocStats;
    use super::*;

    #[test]
    fn dead_half_pairsplit_emits_single_load_frame8_and_skips_noop_self_store() {
        let mut f = VmirFunction::new(200, "spill_opts", "spill_opts");
        let w_slot = f.new_frame_slot(2, FrameSlotKind::Local(0), "w", false);
        let b_slot = f.new_frame_slot(1, FrameSlotKind::Local(1), "b", false);

        let v_w = f.new_vreg(RegClass::Any16);
        f.vregs[v_w.0 as usize].home_slot = Some(w_slot);
        let v_hi = f.new_vreg(RegClass::Acc8);
        let v_lo_dead = f.new_vreg(RegClass::Any8);

        let v_b = f.new_vreg(RegClass::Acc8);
        f.vregs[v_b.0 as usize].home_slot = Some(b_slot);
        let v_sum = f.new_vreg(RegClass::Acc8);

        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                // Self-slot load of spilled `v_b` must NOT emit a redundant `StoreFrame8(b_slot)`.
                VmirInst::LoadFrame8 {
                    dst: v_b,
                    slot: b_slot,
                    offset: 0,
                },
                VmirInst::LoadFrame16 {
                    dst: v_w,
                    slot: w_slot,
                    offset: 0,
                },
                // `v_lo_dead` is never used -> must reload ONLY high byte via `LoadFrame8(offset: 1)`.
                VmirInst::PairSplit {
                    hi: v_hi,
                    lo: v_lo_dead,
                    src: v_w,
                },
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(v_sum),
                    lhs: v_hi,
                    rhs: VOp8::VReg(v_b),
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(v_sum, PhysLoc::Reg8(PhysReg8::A))],
            },
        }];

        let vcfg = VmirCfg::build(&f);
        let liveness = VmirLiveness::compute(&f, &vcfg);
        let mut stats = RegAllocStats::default();
        rewrite_spills(
            &mut f,
            &vcfg,
            &liveness,
            &[v_w, v_b],
            AllocStrategy::DEFAULT,
            &mut stats,
        )
        .expect("rewrite_spills");

        let insts = &f.blocks[0].insts;
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i, VmirInst::StoreFrame8 { slot, .. } if *slot == b_slot)),
            "must skip redundant StoreFrame8 after LoadFrame8 of same slot: {insts:?}"
        );
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i, VmirInst::PairSplit { .. })),
            "dead-half PairSplit on spilled W16 must lower directly to 1-byte load: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(
                i,
                VmirInst::LoadFrame8 {
                    slot,
                    offset: 1,
                    ..
                } if *slot == w_slot
            )),
            "expected single-byte LoadFrame8(w_slot, offset: 1) for live high half: {insts:?}"
        );
        // Folded `Alu8` rhs `FrameAddr` temporary must be `Hl16` (not `Ptr16` / `IX`!).
        let frame_addr_dst = insts.iter().find_map(|i| match *i {
            VmirInst::FrameAddr { dst, slot, .. } if slot == b_slot => Some(dst),
            _ => None,
        });
        let dst = frame_addr_dst.expect("expected folded FrameAddr for Alu8 spilled rhs");
        assert_eq!(
            f.vregs[dst.0 as usize].class,
            RegClass::Hl16,
            "folded Alu8 FrameAddr temp must use Hl16 when HL is free"
        );
    }

    #[test]
    fn direct_mov16_spill_load_and_store_folding_and_noop_self_store() {
        let mut f = VmirFunction::new(201, "mov16_fold", "mov16_fold");
        let s0 = f.new_frame_slot(2, FrameSlotKind::Local(0), "s0", false);
        let v_sp = f.new_vreg(RegClass::Any16);
        f.vregs[v_sp.0 as usize].home_slot = Some(s0);
        let v_in = f.new_vreg(RegClass::Any16);
        let v_out = f.new_vreg(RegClass::Index16);
        f.entry_params.push((v_in, PhysLoc::Reg16(PhysReg16::DE)));
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                // Spilled dst <- unspilled src => direct StoreFrame16(s0, v_in).
                VmirInst::Mov16 {
                    dst: v_sp,
                    src: v_in,
                },
                // Unspilled dst <- spilled src => direct LoadFrame16(v_out, s0).
                VmirInst::Mov16 {
                    dst: v_out,
                    src: v_sp,
                },
                // Immediate write-back of freshly loaded v_out to same slot s0 => skipped no-op.
                VmirInst::Mov16 {
                    dst: v_sp,
                    src: v_out,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![
                    (v_out, PhysLoc::Reg16(PhysReg16::IX)),
                    (v_sp, PhysLoc::Reg16(PhysReg16::HL)),
                ],
            },
        }];

        let vcfg = VmirCfg::build(&f);
        let liveness = VmirLiveness::compute(&f, &vcfg);
        let mut stats = RegAllocStats::default();
        rewrite_spills(
            &mut f,
            &vcfg,
            &liveness,
            &[v_sp],
            AllocStrategy::DEFAULT,
            &mut stats,
        )
        .expect("rewrite_spills");

        let insts = &f.blocks[0].insts;
        assert!(
            !insts.iter().any(|i| matches!(i, VmirInst::Mov16 { .. })),
            "Mov16 spill copies must fold directly to LoadFrame16/StoreFrame16: {insts:?}"
        );
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::StoreFrame16 { slot, src, .. } if *slot == s0 && *src == v_in))
                .count(),
            1,
            "expected exactly one direct StoreFrame16(s0, v_in) and elided self-store: {insts:?}"
        );
        assert!(
            insts.iter().any(|i| matches!(i, VmirInst::LoadFrame16 { dst, slot, offset: 0 } if *dst == v_out && *slot == s0)),
            "expected direct LoadFrame16(v_out, s0): {insts:?}"
        );
    }

    #[test]
    fn coalesces_consecutive_inplace_inc16_and_dec16_on_spilled_vreg() {
        let mut f = VmirFunction::new(202, "inc16_coalesce", "inc16_coalesce");
        let s_live = f.new_frame_slot(2, FrameSlotKind::Local(0), "p_live", false);
        let s_dead = f.new_frame_slot(2, FrameSlotKind::Local(1), "p_dead", false);
        let v_live = f.new_vreg(RegClass::Any16);
        let v_dead = f.new_vreg(RegClass::Any16);
        f.vregs[v_live.0 as usize].home_slot = Some(s_live);
        f.vregs[v_dead.0 as usize].home_slot = Some(s_dead);
        f.entry_params.extend([
            (v_live, PhysLoc::Reg16(PhysReg16::HL)),
            (v_dead, PhysLoc::Reg16(PhysReg16::DE)),
        ]);
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Inc16 {
                    dst: v_live,
                    src: v_live,
                },
                VmirInst::Inc16 {
                    dst: v_live,
                    src: v_live,
                },
                VmirInst::Inc16 {
                    dst: v_live,
                    src: v_live,
                },
                VmirInst::Dec16 {
                    dst: v_dead,
                    src: v_dead,
                },
                VmirInst::Dec16 {
                    dst: v_dead,
                    src: v_dead,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(v_live, PhysLoc::Reg16(PhysReg16::HL))],
            },
        }];

        let vcfg = VmirCfg::build(&f);
        let liveness = VmirLiveness::compute(&f, &vcfg);
        let mut stats = RegAllocStats::default();
        rewrite_spills(
            &mut f,
            &vcfg,
            &liveness,
            &[v_live, v_dead],
            AllocStrategy::DEFAULT,
            &mut stats,
        )
        .expect("rewrite_spills");

        let insts = &f.blocks[0].insts;
        // 1 load for the 3x Inc16 run + 1 load for Ret(v_live) = 2 loads of s_live (not 4).
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::LoadFrame16 { slot, .. } if *slot == s_live))
                .count(),
            2,
            "3x Inc16 on spilled v_live must coalesce to one LoadFrame16: {insts:?}"
        );
        // 1 entry store + 1 post-run store = 2 stores of s_live (not 4).
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::StoreFrame16 { slot, .. } if *slot == s_live))
                .count(),
            2,
            "3x Inc16 on spilled v_live must coalesce to one StoreFrame16: {insts:?}"
        );
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::Inc16 { .. }))
                .count(),
            3
        );
        // `v_dead` is dead after the 2x Dec16 run: only the entry-param store should write s_dead.
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::StoreFrame16 { slot, .. } if *slot == s_dead))
                .count(),
            1,
            "dead-after-last 2x Dec16 run must omit post-run StoreFrame16: {insts:?}"
        );
    }

    #[test]
    fn shares_frame_slot_across_single_def_spilled_mov_but_not_loop_carried() {
        // 1. Dominated non-interfering single-def Mov16 shares one FrameSlotId and elides Mov16.
        let mut f = VmirFunction::new(203, "share_slot", "share_slot");
        let v1 = f.new_vreg(RegClass::Any16);
        let v2 = f.new_vreg(RegClass::Any16);
        f.entry_params.push((v1, PhysLoc::Reg16(PhysReg16::HL)));
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![VmirInst::Mov16 { dst: v2, src: v1 }],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![
                    (v1, PhysLoc::Reg16(PhysReg16::DE)),
                    (v2, PhysLoc::Reg16(PhysReg16::HL)),
                ],
            },
        }];
        let vcfg = VmirCfg::build(&f);
        let liveness = VmirLiveness::compute(&f, &vcfg);
        let mut stats = RegAllocStats::default();
        rewrite_spills(
            &mut f,
            &vcfg,
            &liveness,
            &[v1, v2],
            AllocStrategy::DEFAULT,
            &mut stats,
        )
        .expect("rewrite_spills");
        assert_eq!(
            f.frame_slots.len(),
            1,
            "single-def spilled Mov16 must share one FrameSlotId: {:?}",
            f.frame_slots
        );
        assert!(
            !f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, VmirInst::Mov16 { .. })),
            "shared-slot Mov16 must be elided: {:?}",
            f.blocks[0].insts
        );

        // 2. Loop-carried Mov16 where `v_prev` is live across `def(v_cur)` MUST NOT share slots.
        let mut f2 = VmirFunction::new(204, "no_share_loop", "no_share_loop");
        let v_cur = f2.new_vreg(RegClass::Any16);
        let v_prev = f2.new_vreg(RegClass::Any16);
        let cnt = f2.new_vreg(RegClass::B8);
        f2.entry_params.push((cnt, PhysLoc::Reg8(PhysReg8::B)));
        f2.blocks = vec![
            VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: Vec::new(),
                term: VmirTerm::Jump(VBlockId(1)),
            },
            VmirBlock {
                id: VBlockId(1),
                label: None,
                insts: vec![
                    VmirInst::Call {
                        target: "next_val".into(),
                        args: Vec::new(),
                        rets: vec![(v_cur, PhysLoc::Reg16(PhysReg16::HL))],
                        clobbers: RegMask::MAIN_CALLER_SAVED,
                        caller_save: RegMask::NONE,
                    },
                    VmirInst::Call {
                        target: "use_prev".into(),
                        args: vec![(v_prev, PhysLoc::Reg16(PhysReg16::DE))],
                        rets: Vec::new(),
                        clobbers: RegMask::MAIN_CALLER_SAVED,
                        caller_save: RegMask::NONE,
                    },
                    VmirInst::Mov16 {
                        dst: v_prev,
                        src: v_cur,
                    },
                ],
                term: VmirTerm::Djnz {
                    counter_in: cnt,
                    counter_out: cnt,
                    target: VBlockId(1),
                    fallthrough: VBlockId(2),
                },
            },
            VmirBlock {
                id: VBlockId(2),
                label: None,
                insts: Vec::new(),
                term: VmirTerm::Ret {
                    cond: None,
                    vals: Vec::new(),
                },
            },
        ];
        let vcfg2 = VmirCfg::build(&f2);
        let liv2 = VmirLiveness::compute(&f2, &vcfg2);
        let mut stats2 = RegAllocStats::default();
        rewrite_spills(
            &mut f2,
            &vcfg2,
            &liv2,
            &[v_cur, v_prev],
            AllocStrategy::DEFAULT,
            &mut stats2,
        )
        .expect("rewrite_spills");
        assert_eq!(
            f2.frame_slots.len(),
            2,
            "loop-carried spilled Mov16 must keep two distinct FrameSlotIds: {:?}",
            f2.frame_slots
        );
    }

    #[test]
    fn spilled_const8_folds_to_acc8_or_direct_store_ind8_imm_without_b8_temp() {
        // 1. `!acc_live_after`: spilled `Const8(B8, 5)` folds to `Const8(Acc8, 5) + StoreFrame8`
        //    with zero `B8` temporary and zero `Mov8`.
        let mut f1 = VmirFunction::new(205, "const8_acc_fold", "const8_acc_fold");
        let cnt1 = f1.new_vreg(RegClass::B8);
        f1.blocks = vec![
            VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![VmirInst::Const8 { dst: cnt1, val: 5 }],
                term: VmirTerm::Jump(VBlockId(1)),
            },
            VmirBlock {
                id: VBlockId(1),
                label: None,
                insts: vec![],
                term: VmirTerm::Djnz {
                    counter_in: cnt1,
                    counter_out: cnt1,
                    target: VBlockId(1),
                    fallthrough: VBlockId(2),
                },
            },
            VmirBlock {
                id: VBlockId(2),
                label: None,
                insts: vec![],
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![],
                },
            },
        ];
        let vcfg1 = VmirCfg::build(&f1);
        let liv1 = VmirLiveness::compute(&f1, &vcfg1);
        let mut stats1 = RegAllocStats::default();
        rewrite_spills(
            &mut f1,
            &vcfg1,
            &liv1,
            &[cnt1],
            AllocStrategy::DEFAULT,
            &mut stats1,
        )
        .expect("rewrite_spills f1");
        verify::verify_vmir(&f1, false).expect("verify f1");

        let b0 = &f1.blocks[0].insts;
        assert_eq!(
            b0.len(),
            2,
            "expected Const8(Acc8) + StoreFrame8, got {b0:?}"
        );
        match (&b0[0], &b0[1]) {
            (VmirInst::Const8 { dst, val: 5 }, VmirInst::StoreFrame8 { src, offset: 0, .. }) => {
                assert_eq!(*dst, *src);
                assert_eq!(f1.vregs[dst.0 as usize].class, RegClass::Acc8);
                assert!(f1.vregs[dst.0 as usize].unspillable);
            }
            other => panic!("expected Const8(Acc8, 5) + StoreFrame8, got {other:?}"),
        }

        // 2. `acc_live_after` with HL free vs HL pinned: spilled `Const8(B8, 9)` folds directly
        //    to `FrameAddr(Hl16|Ptr16) + StoreInd8(Imm(9))` with no `B8` or `Acc8` temp.
        for hl_busy in [false, true] {
            let mut f2 = VmirFunction::new(206, "const8_ind_fold", "const8_ind_fold");
            let cnt2 = f2.new_vreg(RegClass::B8);
            let live_a = f2.new_vreg(RegClass::Acc8);
            let live_hl = f2.new_vreg(RegClass::Hl16);
            let mut init_insts = vec![VmirInst::Const8 {
                dst: live_a,
                val: 1,
            }];
            if hl_busy {
                init_insts.push(VmirInst::Const16 {
                    dst: live_hl,
                    val: SymExpr::Addr(0xC000),
                });
            }
            init_insts.push(VmirInst::Const8 { dst: cnt2, val: 9 });
            let mut ret_vals = vec![(live_a, PhysLoc::Reg8(PhysReg8::A))];
            if hl_busy {
                ret_vals.push((live_hl, PhysLoc::Reg16(PhysReg16::HL)));
            }
            f2.blocks = vec![
                VmirBlock {
                    id: VBlockId(0),
                    label: None,
                    insts: init_insts,
                    term: VmirTerm::Jump(VBlockId(1)),
                },
                VmirBlock {
                    id: VBlockId(1),
                    label: None,
                    insts: vec![],
                    term: VmirTerm::Djnz {
                        counter_in: cnt2,
                        counter_out: cnt2,
                        target: VBlockId(1),
                        fallthrough: VBlockId(2),
                    },
                },
                VmirBlock {
                    id: VBlockId(2),
                    label: None,
                    insts: vec![],
                    term: VmirTerm::Ret {
                        cond: None,
                        vals: ret_vals,
                    },
                },
            ];
            let vcfg2 = VmirCfg::build(&f2);
            let liv2 = VmirLiveness::compute(&f2, &vcfg2);
            let mut stats2 = RegAllocStats::default();
            rewrite_spills(
                &mut f2,
                &vcfg2,
                &liv2,
                &[cnt2],
                AllocStrategy::DEFAULT,
                &mut stats2,
            )
            .expect("rewrite_spills f2");
            verify::verify_vmir(&f2, false).expect("verify f2");

            let b0 = &f2.blocks[0].insts;
            assert!(
                !b0.iter()
                    .any(|i| matches!(i, VmirInst::Const8 { val: 9, .. })),
                "spilled Const8(9) with live A must fold directly to StoreInd8(Imm(9)): {b0:?}"
            );
            let n = b0.len();
            match (&b0[n - 2], &b0[n - 1]) {
                (
                    VmirInst::FrameAddr { dst, offset: 0, .. },
                    VmirInst::StoreInd8 {
                        base,
                        disp: 0,
                        src: VOp8::Imm(9),
                    },
                ) => {
                    assert_eq!(*dst, *base);
                    let expected_cls = if hl_busy {
                        RegClass::Ptr16
                    } else {
                        RegClass::Hl16
                    };
                    assert_eq!(f2.vregs[dst.0 as usize].class, expected_cls);
                    assert!(f2.vregs[dst.0 as usize].unspillable);
                }
                other => panic!(
                    "expected FrameAddr + StoreInd8(Imm(9)) (hl_busy={hl_busy}), got {other:?}"
                ),
            }
        }
    }
}
