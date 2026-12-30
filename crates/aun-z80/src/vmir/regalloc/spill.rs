//! Spill/rematerialization rewriting for uncolorable virtual registers.

use super::super::liveness::{RematOp, VmirCfg, VmirLiveness};
use super::super::*;
use super::{RegAllocStats, fixed_class_for, is_acc_class, is_pure_flagless_inst};
use std::collections::{HashMap, HashSet};

/// Rewrites every spilled virtual register via rematerialization or explicit abstract
/// `FrameSlotId` loads/stores (choosing `Alu8` `(hl)` folding or `FrameAddr`+`LoadInd8` whenever
/// `A` is occupied so zero hidden clobbers are introduced).
pub(super) fn rewrite_spills(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    spilled: &[VReg],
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
        } else {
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
                || (info.unspillable
                    && matches!(
                        info.class,
                        RegClass::Ptr16 | RegClass::Gpr16 | RegClass::Any16
                    ))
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
        for (ii, mut inst) in old_insts.into_iter().enumerate() {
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
        VOp8::Imm(_) => {}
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
        | VmirInst::Const16 { dst, .. }
        | VmirInst::FrameAddr { dst, .. }
        | VmirInst::LoadFrame8 { dst, .. }
        | VmirInst::LoadFrame16 { dst, .. }
        | VmirInst::LoadMem8 { dst, .. }
        | VmirInst::LoadMem16 { dst, .. }
        | VmirInst::Pop16(dst)
        | VmirInst::PortIn { dst, .. } => rd(dst),
        VmirInst::StoreFrame8 { src, .. }
        | VmirInst::StoreFrame16 { src, .. }
        | VmirInst::StoreMem8 { src, .. }
        | VmirInst::StoreMem16 { src, .. }
        | VmirInst::Push16(src)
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
        rewrite_spills(&mut f, &vcfg, &liveness, &[v_w, v_b], &mut stats).expect("rewrite_spills");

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
}
