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
        // Compute exact `acc_live_before[ii]`, `acc_live_after[ii]`, `term_a_busy`, and
        // `entry_a_busy` in O(I) via an incremental count of live unspilled `is_acc_class` vregs,
        // plus which spilled defs are actually live after their defining instruction.
        let n_insts = func.blocks[bi].insts.len();
        let mut acc_live_before = vec![false; n_insts];
        let mut acc_live_after = vec![false; n_insts];
        let mut spilled_defs_live = vec![Vec::<VReg>::new(); n_insts];
        let is_unspilled_acc = |vi: usize| -> bool {
            !spill_set.contains(&VReg(vi as u32)) && is_acc_class(func.vregs[vi].class)
        };
        let mut live = liveness.live_out[bi].clone();
        func.blocks[bi].term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        func.blocks[bi].term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        let mut live_acc_count = live.iter().filter(|&vi| is_unspilled_acc(vi)).count();
        let term_a_busy = live_acc_count > 0;
        for ii in (0..n_insts).rev() {
            let inst = &func.blocks[bi].insts[ii];
            acc_live_after[ii] = live_acc_count > 0;
            inst.for_each_def(|v| {
                if slot_map.contains_key(&v) && live.contains(v.0 as usize) {
                    spilled_defs_live[ii].push(v);
                }
            });
            inst.for_each_def(|v| {
                let vi = v.0 as usize;
                if live.remove(vi) && is_unspilled_acc(vi) {
                    live_acc_count -= 1;
                }
            });
            inst.for_each_use(|v| {
                let vi = v.0 as usize;
                if live.insert(vi) && is_unspilled_acc(vi) {
                    live_acc_count += 1;
                }
            });
            acc_live_before[ii] = live_acc_count > 0;
        }
        let entry_a_busy = live_acc_count > 0;

        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);

        if bi == 0 {
            for &(_, _, tmp, sid, w) in &entry_spills {
                let t_cls = func.vregs[tmp.0 as usize].class;
                let via_ptr = entry_a_busy && w == VRegWidth::W8 && !is_acc_class(t_cls);
                emit_spill_store(func, &mut new_insts, tmp, sid, w, via_ptr);
            }
        }

        let mut in_volatile = 0usize;
        for (ii, mut inst) in old_insts.into_iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    new_insts.push(inst);
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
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
                if let Some(RematOp::Const8(k)) = remat_map.get(&rv) {
                    *rhs = VOp8::Imm(*k);
                } else if let Some(RematOp::LoadMem8(sym)) = remat_map.get(&rv) {
                    let v_ptr = func.new_unspillable_vreg(RegClass::Ptr16);
                    new_insts.push(VmirInst::Const16 {
                        dst: v_ptr,
                        val: sym.clone(),
                    });
                    *rhs = VOp8::Ind {
                        base: v_ptr,
                        disp: 0,
                    };
                } else if let Some(&sid) = slot_map.get(&rv) {
                    let v_ptr = func.new_unspillable_vreg(RegClass::Ptr16);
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
                let tmp = func.new_unspillable_vreg(u_cls);
                if let Some(op) = remat_map.get(&u) {
                    emit_remat(func, &mut new_insts, tmp, op, a_busy);
                } else if let Some(&sid) = slot_map.get(&u) {
                    let via_ptr = a_busy && u_w == VRegWidth::W8 && !is_acc_class(u_cls);
                    emit_spill_load(func, &mut new_insts, tmp, sid, u_w, via_ptr);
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
                    {
                        def_stores.push((store_bucket(d_cls, d_w), d.0, tmp, sid, d_w));
                    }
                }
            }

            rewrite_inst_vregs(&mut inst, &use_repl, &def_repl);
            new_insts.push(inst);

            def_stores.sort_unstable_by_key(|&(bucket, d_id, _, _, _)| (bucket, d_id));
            for (_, _, tmp, sid, w) in def_stores {
                let t_cls = func.vregs[tmp.0 as usize].class;
                let via_ptr = acc_live_after[ii] && w == VRegWidth::W8 && !is_acc_class(t_cls);
                emit_spill_store(func, &mut new_insts, tmp, sid, w, via_ptr);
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
            let tmp = func.new_unspillable_vreg(u_cls);
            if let Some(op) = remat_map.get(&u) {
                emit_remat(func, &mut new_insts, tmp, op, term_a_busy);
            } else if let Some(&sid) = slot_map.get(&u) {
                let via_ptr = term_a_busy && u_w == VRegWidth::W8 && !is_acc_class(u_cls);
                emit_spill_load(func, &mut new_insts, tmp, sid, u_w, via_ptr);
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

fn emit_remat(
    func: &mut VmirFunction,
    out: &mut Vec<VmirInst>,
    dst: VReg,
    op: &RematOp,
    a_busy: bool,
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
                let ptr = func.new_unspillable_vreg(RegClass::Ptr16);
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

fn emit_spill_load(
    func: &mut VmirFunction,
    out: &mut Vec<VmirInst>,
    dst: VReg,
    slot: FrameSlotId,
    width: VRegWidth,
    via_ptr: bool,
) {
    match width {
        VRegWidth::W16 => out.push(VmirInst::LoadFrame16 {
            dst,
            slot,
            offset: 0,
        }),
        VRegWidth::W8 => {
            if is_acc_class(func.vregs[dst.0 as usize].class) {
                out.push(VmirInst::LoadFrame8 {
                    dst,
                    slot,
                    offset: 0,
                });
            } else if via_ptr {
                let ptr = func.new_unspillable_vreg(RegClass::Ptr16);
                out.push(VmirInst::FrameAddr {
                    dst: ptr,
                    slot,
                    offset: 0,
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
                    offset: 0,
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
                let ptr = func.new_unspillable_vreg(RegClass::Ptr16);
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
