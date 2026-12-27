//! Size-mode contiguous constant static-global initialization outlining (#415).
//!
//! Under `OptGoal::Size`, when a basic block writes compile-time constants to a contiguous
//! byte range `[start..start+N)` (`N >= 16`) of a single non-volatile static global `g`
//! (e.g. resetting 25+ bytes of `G_HUD` fields via individual stores + `MemSet`), and a
//! ROM template + `MemCopy` (`12 + N` bytes on Z80 `ldir`) is strictly smaller than the
//! inline stores, this pass outlines the constant byte image into an immutable ROM global
//! and replaces the stores with a single `IrInst::MemCopy`.

use crate::{BlockId, IntType, IrGlobal, IrInst, IrProgram, IrType, OptGoal, SlotId, ValueId};
use std::collections::{BTreeMap, HashMap, HashSet};

pub(super) fn outline_const_static_init_tables(program: &mut IrProgram) -> bool {
    let mut new_globals: Vec<IrGlobal> = Vec::new();
    let base_gid = program.globals.len() as u32;
    let mut any_changed = false;

    let global_eligible: Vec<bool> = program
        .globals
        .iter()
        .map(|g| g.mutable && !g.volatile && !g.in_rom && g.owned_by_irq.is_none())
        .collect();
    let fn_goals: Vec<OptGoal> = program
        .functions
        .iter()
        .map(|f| program.fn_opt_goal(f.id))
        .collect();

    for (fi, func) in program.functions.iter_mut().enumerate() {
        if fn_goals[fi] != OptGoal::Size || func.blocks.is_empty() {
            continue;
        }
        // Collect function-wide constants so LICM-hoisted constants remain visible.
        let mut fn_consts: HashMap<ValueId, i64> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        fn_consts.insert(*dst, *val);
                    }
                    IrInst::ConstBool { dst, val } => {
                        fn_consts.insert(*dst, i64::from(*val));
                    }
                    _ => {}
                }
            }
        }

        let mut fn_changed = false;
        let mut next_val = func.next_val;
        for bb in &mut func.blocks {
            if bb.insts.len() < 6 {
                continue;
            }
            let mut ptr_global: HashMap<ValueId, (u32, u16)> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { dst, global } => {
                        ptr_global.insert(*dst, (*global, 0));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(g, off)) = ptr_global.get(base)
                            && let Some(no) = off.checked_add(*byte_offset)
                        {
                            ptr_global.insert(*dst, (g, no));
                        }
                    }
                    IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        ..
                    } => {
                        if let Some(&(g, off)) = ptr_global.get(base)
                            && let Some(&k) = fn_consts.get(index)
                            && k >= 0
                            && let Some(delta) = (k as u32).checked_mul(u32::from(*elem_size))
                            && let Ok(d16) = u16::try_from(delta)
                            && let Some(no) = off.checked_add(d16)
                        {
                            ptr_global.insert(*dst, (g, no));
                        }
                    }
                    _ => {}
                }
            }

            // Segment `bb.insts` into runs of constant stores to the same eligible global `g`,
            // separated by any memory-reading / side-effecting barrier.
            struct WriteItem {
                inst_idx: usize,
                off: u16,
                bytes: Vec<u8>,
                est_bytes: usize,
            }

            let mut flush_runs: Vec<(u32, Vec<WriteItem>)> = Vec::new();
            let mut cur_g: Option<u32> = None;
            let mut cur_items: Vec<WriteItem> = Vec::new();

            let finish_cur =
                |cur_g: &mut Option<u32>,
                 cur_items: &mut Vec<WriteItem>,
                 flush_runs: &mut Vec<(u32, Vec<WriteItem>)>| {
                    if let Some(g) = cur_g.take()
                        && !cur_items.is_empty()
                    {
                        flush_runs.push((g, std::mem::take(cur_items)));
                    }
                    cur_items.clear();
                };

            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::IndexAddr { .. } => {
                        // Pure address/const computation: safe inside a run.
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } => {
                        let sz = match ty {
                            IrType::Bool | IrType::Enum { .. } | IrType::Handle(_) => 1usize,
                            IrType::Int(it) => it.byte_size() as usize,
                            IrType::Fixed { base, .. } => base.byte_size() as usize,
                            _ => 0,
                        };
                        if let Some(&(g, off)) = ptr_global.get(addr)
                            && global_eligible.get(g as usize).copied().unwrap_or(false)
                            && matches!(sz, 1 | 2 | 4)
                            && let Some(&cv) = fn_consts.get(val)
                        {
                            if cur_g != Some(g) {
                                finish_cur(&mut cur_g, &mut cur_items, &mut flush_runs);
                                cur_g = Some(g);
                            }
                            let raw = (cv as u32).to_le_bytes();
                            let est = if sz == 4 { 10 } else { 4 };
                            cur_items.push(WriteItem {
                                inst_idx: ii,
                                off,
                                bytes: raw[..sz].to_vec(),
                                est_bytes: est,
                            });
                        } else {
                            finish_cur(&mut cur_g, &mut cur_items, &mut flush_runs);
                        }
                    }
                    IrInst::MemSet { dst_addr, val, len } => {
                        if let Some(&(g, off)) = ptr_global.get(dst_addr)
                            && global_eligible.get(g as usize).copied().unwrap_or(false)
                            && *len > 0
                            && *len <= 256
                            && let Some(&cv) = fn_consts.get(val)
                        {
                            if cur_g != Some(g) {
                                finish_cur(&mut cur_g, &mut cur_items, &mut flush_runs);
                                cur_g = Some(g);
                            }
                            cur_items.push(WriteItem {
                                inst_idx: ii,
                                off,
                                bytes: vec![(cv & 0xFF) as u8; *len as usize],
                                est_bytes: if *len <= 4 { (*len as usize) * 3 } else { 11 },
                            });
                        } else {
                            finish_cur(&mut cur_g, &mut cur_items, &mut flush_runs);
                        }
                    }
                    _ => {
                        finish_cur(&mut cur_g, &mut cur_items, &mut flush_runs);
                    }
                }
            }
            finish_cur(&mut cur_g, &mut cur_items, &mut flush_runs);

            // For each run, find maximal contiguous byte intervals `[start..end)` of length >= 16
            // where `12 + len < inline_est` and replace their instructions with `MemCopy(rom_g)`.
            let mut drop_insts: HashSet<usize> = HashSet::new();
            let mut insert_at: HashMap<usize, Vec<IrInst>> = HashMap::new();

            for (g, items) in flush_runs {
                // Build last-writer byte map: byte_off -> (byte_val, writer_inst_idx)
                let mut byte_map: BTreeMap<u16, (u8, usize)> = BTreeMap::new();
                for it in &items {
                    for (k, &b) in it.bytes.iter().enumerate() {
                        if let Some(bo) = it.off.checked_add(k as u16) {
                            byte_map.insert(bo, (b, it.inst_idx));
                        }
                    }
                }
                // Split `byte_map` into contiguous runs.
                let mut contig: Vec<(u16, Vec<u8>)> = Vec::new();
                let mut cur_start: Option<u16> = None;
                let mut cur_bytes: Vec<u8> = Vec::new();
                for (&bo, &(b, _)) in &byte_map {
                    if let Some(st) = cur_start
                        && st.checked_add(cur_bytes.len() as u16) == Some(bo)
                    {
                        cur_bytes.push(b);
                    } else {
                        if let Some(st) = cur_start {
                            contig.push((st, std::mem::take(&mut cur_bytes)));
                        }
                        cur_start = Some(bo);
                        cur_bytes.push(b);
                    }
                }
                if let Some(st) = cur_start {
                    contig.push((st, cur_bytes));
                }

                for (start_off, bytes) in contig {
                    let len = bytes.len();
                    if !(16..=512).contains(&len) {
                        continue;
                    }
                    let end_off = start_off as usize + len;
                    // Collect all WriteItems completely contained in `[start_off..end_off)`.
                    let covered: Vec<&WriteItem> = items
                        .iter()
                        .filter(|it| {
                            let s = it.off as usize;
                            let e = s + it.bytes.len();
                            s >= start_off as usize && e <= end_off
                        })
                        .collect();
                    // Check no WriteItem partially straddles the boundary.
                    let straddles = items.iter().any(|it| {
                        let s = it.off as usize;
                        let e = s + it.bytes.len();
                        let overlaps = s < end_off && e > start_off as usize;
                        let inside = s >= start_off as usize && e <= end_off;
                        overlaps && !inside
                    });
                    if straddles || covered.len() < 4 {
                        continue;
                    }
                    let est_inline: usize = covered.iter().map(|it| it.est_bytes).sum();
                    // Require strict total ROM+code savings: `12 (ldir) + len (table) < est_inline`.
                    if 12 + len >= est_inline {
                        continue;
                    }

                    let rom_gid = base_gid + new_globals.len() as u32;
                    new_globals.push(IrGlobal {
                        name: format!("__aun_cinit_{rom_gid}"),
                        ty: IrType::Array {
                            elem: Box::new(IrType::Int(IntType::U8)),
                            len: len as u32,
                        },
                        is_pub: false,
                        mutable: false,
                        in_rom: true,
                        volatile: false,
                        fixed_addr: None,
                        is_extern: false,
                        align: 1,
                        soa: false,
                        space: None,
                        owner_state: None,
                        owned_by_irq: None,
                        export_name: None,
                        zero_on_enter: false,
                        export_asm_layout: None,
                        init: bytes,
                    });

                    let first_ii = covered.iter().map(|it| it.inst_idx).min().unwrap();
                    for it in &covered {
                        drop_insts.insert(it.inst_idx);
                    }
                    let src_v = next_val;
                    let dst0_v = next_val + 1;
                    next_val += 2;
                    let mut seq = vec![
                        IrInst::AddrGlobal {
                            dst: src_v,
                            global: rom_gid,
                        },
                        IrInst::AddrGlobal {
                            dst: dst0_v,
                            global: g,
                        },
                    ];
                    let dst_v = if start_off != 0 {
                        let dv = next_val;
                        next_val += 1;
                        seq.push(IrInst::FieldAddr {
                            dst: dv,
                            base: dst0_v,
                            byte_offset: start_off,
                        });
                        dv
                    } else {
                        dst0_v
                    };
                    seq.push(IrInst::MemCopy {
                        dst_addr: dst_v,
                        src_addr: src_v,
                        len: len as u16,
                    });
                    insert_at.entry(first_ii).or_default().extend(seq);
                    fn_changed = true;
                }
            }

            if !drop_insts.is_empty() {
                let old = std::mem::take(&mut bb.insts);
                let mut rebuilt = Vec::with_capacity(old.len());
                for (ii, inst) in old.into_iter().enumerate() {
                    if let Some(seq) = insert_at.remove(&ii) {
                        rebuilt.extend(seq);
                    }
                    if !drop_insts.contains(&ii) {
                        rebuilt.push(inst);
                    }
                }
                bb.insts = rebuilt;
            }
        }
        if fn_changed {
            func.next_val = next_val;
            super::dce(func);
            any_changed = true;
        }
    }

    program.globals.extend(new_globals);
    any_changed
}

/// Hoists `StorePtr(FieldAddr(AddrLocal(dst_slot), off), LoadLocal(param_slot))` in the entry
/// block to before the first intervening call when `dst_slot` is completely unobservable before
/// the store and `param_slot` is an immutable, non-escaped parameter whose only uses are those
/// stores (#414.1). Eliminates cross-call parameter spill slots and spill-to-struct copies.
pub(super) fn hoist_param_stores_to_local_structs(program: &mut IrProgram) -> bool {
    let mut any_changed = false;
    for func in &mut program.functions {
        if func.blocks.is_empty() || func.param_count == 0 {
            continue;
        }
        let n_slots = func.locals.len();
        let mut slot_written = vec![false; n_slots];
        let mut slot_addr_taken = vec![false; n_slots];
        let mut param_uses_outside_entry = vec![false; func.param_count];
        for (bi, bb) in func.blocks.iter().enumerate() {
            for inst in &bb.insts {
                match inst {
                    IrInst::StoreLocal { slot, .. } => {
                        if (*slot as usize) < n_slots {
                            slot_written[*slot as usize] = true;
                        }
                    }
                    IrInst::AddrLocal { slot, .. } => {
                        if (*slot as usize) < n_slots {
                            slot_addr_taken[*slot as usize] = true;
                        }
                    }
                    IrInst::LoadLocal { slot, .. }
                        if bi > 0 && (*slot as usize) < func.param_count =>
                    {
                        param_uses_outside_entry[*slot as usize] = true;
                    }
                    _ => {}
                }
            }
        }

        let bb0 = &mut func.blocks[0];
        let first_call_idx = bb0.insts.iter().position(|inst| {
            matches!(
                inst,
                IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
            )
        });
        let Some(call_idx) = first_call_idx else {
            continue;
        };

        // Track local-derived pointers and param loads in `bb0`.
        let mut ptr_local: HashMap<ValueId, (crate::SlotId, u16)> = HashMap::new();
        let mut param_load: HashMap<ValueId, (crate::SlotId, IrType)> = HashMap::new();
        let mut param_entry_uses: Vec<usize> = vec![0; func.param_count];
        let mut local_observed_before_call: HashSet<crate::SlotId> = HashSet::new();

        for (ii, inst) in bb0.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, slot } => {
                    ptr_local.insert(*dst, (*slot, 0));
                    if ii < call_idx {
                        local_observed_before_call.insert(*slot);
                    }
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(s, off)) = ptr_local.get(base)
                        && let Some(no) = off.checked_add(*byte_offset)
                    {
                        ptr_local.insert(*dst, (s, no));
                    }
                }
                IrInst::LoadLocal { dst, slot, ty } => {
                    if (*slot as usize) < func.param_count {
                        param_load.insert(*dst, (*slot, ty.clone()));
                        param_entry_uses[*slot as usize] += 1;
                    } else if ii < call_idx {
                        local_observed_before_call.insert(*slot);
                    }
                }
                IrInst::StoreLocal { slot, .. } if ii < call_idx => {
                    local_observed_before_call.insert(*slot);
                }
                _ => {}
            }
        }

        // Scan after `call_idx` up to the first point where a local struct is read or passed to a call.
        let mut local_observed_after: HashSet<crate::SlotId> = HashSet::new();
        let mut candidates: Vec<(usize, crate::SlotId, u16, crate::SlotId, IrType)> = Vec::new();
        let mut param_cand_uses: Vec<usize> = vec![0; func.param_count];

        for (ii, inst) in bb0.insts.iter().enumerate().skip(call_idx + 1) {
            match inst {
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => {
                    if let Some(&(dst_slot, off)) = ptr_local.get(addr)
                        && (dst_slot as usize) >= func.param_count
                        && !local_observed_before_call.contains(&dst_slot)
                        && !local_observed_after.contains(&dst_slot)
                        && let Some((p_slot, p_ty)) = param_load.get(val)
                        && !slot_written[*p_slot as usize]
                        && !slot_addr_taken[*p_slot as usize]
                        && !param_uses_outside_entry[*p_slot as usize]
                        && p_ty == ty
                        && ty.is_scalar()
                    {
                        candidates.push((ii, dst_slot, off, *p_slot, ty.clone()));
                        param_cand_uses[*p_slot as usize] += 1;
                    } else {
                        // Any other write to `dst_slot` marks it observed so we never reorder across writes.
                        if let Some(&(dst_slot, _)) = ptr_local.get(addr) {
                            local_observed_after.insert(dst_slot);
                        }
                        if let Some(&(val_slot, _)) = ptr_local.get(val) {
                            local_observed_after.insert(val_slot);
                        }
                    }
                }
                IrInst::AddrLocal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::LoadLocal { .. }
                | IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. } => {}
                other => {
                    other.for_each_use(|v| {
                        if let Some(&(s, _)) = ptr_local.get(&v) {
                            local_observed_after.insert(s);
                        }
                    });
                }
            }
        }

        // Only hoist stores for params whose EVERY use in the function is one of these stores
        // (eliminating the parameter's cross-call spill completely).
        let to_hoist: Vec<(usize, crate::SlotId, u16, crate::SlotId, IrType)> = candidates
            .into_iter()
            .filter(|&(_, _, _, p_slot, _)| {
                param_cand_uses[p_slot as usize] == param_entry_uses[p_slot as usize]
            })
            .collect();

        if to_hoist.is_empty() {
            continue;
        }

        let drop_set: HashSet<usize> = to_hoist.iter().map(|&(ii, _, _, _, _)| ii).collect();
        let mut next_val = func.next_val;
        let mut hoisted = Vec::with_capacity(to_hoist.len() * 4);
        for &(_, dst_slot, off, p_slot, ref ty) in &to_hoist {
            let a0 = next_val;
            next_val += 1;
            hoisted.push(IrInst::AddrLocal {
                dst: a0,
                slot: dst_slot,
            });
            let addr_v = if off != 0 {
                let a1 = next_val;
                next_val += 1;
                hoisted.push(IrInst::FieldAddr {
                    dst: a1,
                    base: a0,
                    byte_offset: off,
                });
                a1
            } else {
                a0
            };
            let pv = next_val;
            next_val += 1;
            hoisted.push(IrInst::LoadLocal {
                dst: pv,
                slot: p_slot,
                ty: ty.clone(),
            });
            hoisted.push(IrInst::StorePtr {
                addr: addr_v,
                val: pv,
                ty: ty.clone(),
                volatile: false,
            });
        }

        let old = std::mem::take(&mut bb0.insts);
        let mut rebuilt = Vec::with_capacity(old.len() + hoisted.len());
        rebuilt.extend(hoisted);
        for (ii, inst) in old.into_iter().enumerate() {
            if !drop_set.contains(&ii) {
                rebuilt.push(inst);
            }
        }
        bb0.insts = rebuilt;
        func.next_val = next_val;
        super::dce(func);
        any_changed = true;
    }
    any_changed
}

/// IR-First diamond temp-slot copy hoisting (#409.1):
/// When `ssa_out` / `demote_cross_block_ssa` lowers an update before an `if/else`
/// (`cnt = cnt +% 1u8; if cond { flags |= 1; }`) into:
/// - `pred`: `StoreLocal(tmp, val); Branch(cond, then_bb, else_bb)`
/// - `then_bb`: `...; t1 = LoadLocal(tmp); StoreLocal(dst, t1); ...`
/// - `else_bb`: `...; t2 = LoadLocal(tmp); StoreLocal(dst, t2); ...`
///
/// Where `tmp` is a single-store non-escaped slot whose only two loads feed those two
/// `StoreLocal(dst, ...)` instructions, `then_bb`/`else_bb` have unique predecessor `pred`,
/// and `dst` is non-escaped and untouched between `StoreLocal(tmp, val)` and each arm's store,
/// hoist `StoreLocal(dst, val)` directly into `pred` (replacing `StoreLocal(tmp, val)`) and
/// delete both arm copies. This lets `cnt += 1` lower to `inc (hl)` and unblocks `set 0, (hl)`
/// in the `then` arm.
pub fn hoist_diamond_temp_slot_copies(program: &mut IrProgram) -> bool {
    let mut any_changed = false;
    for func in &mut program.functions {
        if func.blocks.len() < 3 {
            continue;
        }
        let cfg = crate::cfg::Cfg::build(func);
        let escaped = func.escaped_locals();
        let bb_idx: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();

        // Count all stores and loads per local slot, plus SSA value use counts.
        let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut slot_loads: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
        for bb in &func.blocks {
            for (ii, inst) in bb.insts.iter().enumerate() {
                inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
                match inst {
                    IrInst::StoreLocal { slot, val, .. } => {
                        slot_stores
                            .entry(*slot)
                            .or_default()
                            .push((bb.id, ii, *val));
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        slot_loads.entry(*slot).or_default().push((bb.id, ii, *dst));
                    }
                    _ => {}
                }
            }
            match bb.term {
                crate::Terminator::Return(Some(v)) | crate::Terminator::Branch { cond: v, .. } => {
                    *val_uses.entry(v).or_insert(0) += 1;
                }
                _ => {}
            }
        }

        // Collect hoisted rewrites: (pred_bi, store_ii, dst_slot, Vec<(copy_bi, ld_ii, st_ii)>).
        type HoistRewrite = (usize, usize, SlotId, Vec<(usize, usize, usize)>);
        let mut rewrites: Vec<HoistRewrite> = Vec::new();
        let mut claimed_dsts: HashSet<SlotId> = HashSet::new();
        for (&tmp_slot, sts) in &slot_stores {
            if sts.len() != 1 || escaped.get(tmp_slot as usize).copied().unwrap_or(false) {
                continue;
            }
            let Some(lds) = slot_loads.get(&tmp_slot) else {
                continue;
            };
            if lds.len() < 2 {
                continue;
            }
            let (pred_bid, store_ii, _) = sts[0];
            let Some(&pred_bi) = bb_idx.get(&pred_bid) else {
                continue;
            };
            // Every load of `tmp_slot` must be in a distinct block `copy_bid != pred_bid`,
            // have a single use that stores directly into the same non-escaped `dst_slot`.
            let mut copy_map: HashMap<BlockId, (usize, usize, usize)> = HashMap::new();
            let mut dst_slot_opt: Option<SlotId> = None;
            let mut valid = true;
            for &(ld_bid, ld_ii, ld_val) in lds {
                if ld_bid == pred_bid
                    || copy_map.contains_key(&ld_bid)
                    || val_uses.get(&ld_val).copied().unwrap_or(0) != 1
                {
                    valid = false;
                    break;
                }
                let Some(&cbi) = bb_idx.get(&ld_bid) else {
                    valid = false;
                    break;
                };
                let copy_st = func.blocks[cbi]
                    .insts
                    .iter()
                    .enumerate()
                    .find_map(|(ii, inst)| match inst {
                        IrInst::StoreLocal { slot, val, .. } if *val == ld_val => Some((ii, *slot)),
                        _ => None,
                    });
                let Some((st_ii, dslot)) = copy_st else {
                    valid = false;
                    break;
                };
                if dslot == tmp_slot
                    || claimed_dsts.contains(&dslot)
                    || escaped.get(dslot as usize).copied().unwrap_or(false)
                {
                    valid = false;
                    break;
                }
                if let Some(prev) = dst_slot_opt {
                    if prev != dslot {
                        valid = false;
                        break;
                    }
                } else {
                    dst_slot_opt = Some(dslot);
                }
                copy_map.insert(ld_bid, (cbi, ld_ii, st_ii));
            }
            let Some(dst_slot) = dst_slot_opt.filter(|_| valid) else {
                continue;
            };
            let touches_dst = |inst: &IrInst| {
                matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } if *slot == dst_slot
                )
            };
            // `dst_slot` must be untouched after `store_ii` in `pred_bi`.
            if func.blocks[pred_bi].insts[store_ii + 1..]
                .iter()
                .any(touches_dst)
            {
                continue;
            }
            // BFS from `cfg.succs(pred_bid)` stopping at `copy_map` blocks (#409.1, #427.1):
            // every path must reach a `copy_map` block without exiting, looping to `pred_bid`,
            // or touching `dst_slot` in any intervening block (e.g. an intervening `if` diamond).
            let succs0 = cfg.succs(pred_bid);
            if succs0.is_empty() {
                continue;
            }
            let mut work: Vec<BlockId> = succs0.to_vec();
            let mut intervening: HashSet<BlockId> = HashSet::new();
            let mut reached_copies: HashSet<BlockId> = HashSet::new();
            let mut ok = true;
            while let Some(bid) = work.pop() {
                if bid == pred_bid {
                    ok = false;
                    break;
                }
                if let Some(&(cbi, _, st_ii)) = copy_map.get(&bid) {
                    if reached_copies.insert(bid)
                        && func.blocks[cbi].insts[..st_ii].iter().any(touches_dst)
                    {
                        ok = false;
                        break;
                    }
                    continue;
                }
                if !intervening.insert(bid) {
                    continue;
                }
                let Some(&bi) = bb_idx.get(&bid) else {
                    ok = false;
                    break;
                };
                if func.blocks[bi].insts.iter().any(touches_dst) {
                    ok = false;
                    break;
                }
                let succs = cfg.succs(bid);
                if succs.is_empty() {
                    ok = false;
                    break;
                }
                work.extend(succs.iter().copied());
            }
            if !ok || reached_copies.len() != copy_map.len() {
                continue;
            }
            // Every predecessor of every intervening or copy block must lie inside
            // `{pred_bid} ∪ intervening` (strict dominance by `pred_bid`, no side entries).
            let in_region = |p: BlockId| p == pred_bid || intervening.contains(&p);
            let region_closed = intervening
                .iter()
                .chain(copy_map.keys())
                .all(|&b| cfg.preds(b).iter().all(|&p| in_region(p)));
            if !region_closed {
                continue;
            }
            claimed_dsts.insert(dst_slot);
            rewrites.push((
                pred_bi,
                store_ii,
                dst_slot,
                copy_map.into_values().collect(),
            ));
        }
        if rewrites.is_empty() {
            continue;
        }
        let mut remove_per_bb: HashMap<usize, HashSet<usize>> = HashMap::new();
        for (pred_bi, store_ii, dst_slot, copies) in rewrites {
            if let IrInst::StoreLocal { slot, .. } = &mut func.blocks[pred_bi].insts[store_ii] {
                *slot = dst_slot;
            }
            for (cbi, ld_ii, st_ii) in copies {
                remove_per_bb.entry(cbi).or_default().extend([ld_ii, st_ii]);
            }
        }
        for (bi, drops) in remove_per_bb {
            let old = std::mem::take(&mut func.blocks[bi].insts);
            func.blocks[bi].insts = old
                .into_iter()
                .enumerate()
                .filter_map(|(i, inst)| (!drops.contains(&i)).then_some(inst))
                .collect();
        }
        super::dce(func);
        any_changed = true;
    }
    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArithMode, BasicBlock, IrBinOp, LocalSlot, Terminator};

    #[test]
    fn issue415_outlines_contiguous_const_static_init_to_rom_memcopy() {
        let mut prog = IrProgram {
            opt_goal: OptGoal::Size,
            ..Default::default()
        };
        prog.globals.push(IrGlobal {
            name: "G_HUD".into(),
            ty: IrType::Array {
                elem: Box::new(IrType::Int(IntType::U8)),
                len: 40,
            },
            is_pub: false,
            mutable: true,
            in_rom: false,
            volatile: false,
            fixed_addr: Some(0xF130),
            is_extern: false,
            align: 1,
            soa: false,
            space: None,
            owner_state: None,
            owned_by_irq: None,
            export_name: None,
            zero_on_enter: false,
            export_asm_layout: None,
            init: Vec::new(),
        });

        let mut insts = vec![IrInst::AddrGlobal { dst: 0, global: 0 }];
        let mut nv = 1u32;
        // 24 contiguous 1-byte constant stores (est 96 B inline vs 12 + 24 = 36 B table+ldir).
        for off in 0u16..24u16 {
            let fa = nv;
            let cv = nv + 1;
            nv += 2;
            insts.push(IrInst::FieldAddr {
                dst: fa,
                base: 0,
                byte_offset: off,
            });
            insts.push(IrInst::ConstInt {
                dst: cv,
                val: i64::from(off + 1),
                ty: IrType::Int(IntType::U8),
            });
            insts.push(IrInst::StorePtr {
                addr: fa,
                val: cv,
                ty: IrType::Int(IntType::U8),
                volatile: false,
            });
        }
        prog.functions.push(crate::IrFunction {
            id: 0,
            name: "reset_hud".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: Vec::new(),
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts,
                term: Terminator::Return(None),
            }],
            next_val: nv,
        });

        assert!(outline_const_static_init_tables(&mut prog));
        assert_eq!(prog.globals.len(), 2);
        assert!(prog.globals[1].in_rom);
        assert_eq!(prog.globals[1].init.len(), 24);
        assert!(
            prog.functions[0].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::MemCopy { len: 24, .. }))
        );
    }

    #[test]
    fn issue414_1_hoists_param_stores_to_unaliased_local_struct_before_call() {
        let mut prog = IrProgram::default();
        prog.functions.push(crate::IrFunction {
            id: 0,
            name: "helper".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: Vec::new(),
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: Vec::new(),
                term: Terminator::Return(None),
            }],
            next_val: 0,
        });
        prog.functions.push(crate::IrFunction {
            id: 1,
            name: "draw_kanji".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "col".into(),
                    ty: IrType::Int(IntType::U8),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "kop".into(),
                    ty: IrType::Array {
                        elem: Box::new(IrType::Int(IntType::U8)),
                        len: 4,
                    },
                    mutable: true,
                },
            ],
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::Call {
                        dst: None,
                        func: 0,
                        args: Vec::new(),
                        site_id: None,
                    },
                    IrInst::AddrLocal { dst: 0, slot: 1 },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: IrType::Int(IntType::U8),
                    },
                    IrInst::StorePtr {
                        addr: 0,
                        val: 1,
                        ty: IrType::Int(IntType::U8),
                        volatile: false,
                    },
                ],
                term: Terminator::Return(None),
            }],
            next_val: 2,
        });

        assert!(hoist_param_stores_to_local_structs(&mut prog));
        let insts = &prog.functions[1].blocks[0].insts;
        let store_pos = insts
            .iter()
            .position(|i| matches!(i, IrInst::StorePtr { .. }))
            .unwrap();
        let call_pos = insts
            .iter()
            .position(|i| matches!(i, IrInst::Call { .. }))
            .unwrap();
        assert!(
            store_pos < call_pos,
            "expected param StorePtr hoisted before Call"
        );
    }

    #[test]
    fn issue409_1_hoists_diamond_temp_slot_copy_to_pred() {
        let mut prog = IrProgram {
            opt_goal: OptGoal::Size,
            ..Default::default()
        };
        let u8t = IrType::Int(IntType::U8);
        prog.functions.push(crate::IrFunction {
            id: 0,
            name: "hud_update_hand".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "cond".into(),
                    ty: IrType::Bool,
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "cnt".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 2,
                    name: "tmp".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 3,
                    name: "flags".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
            ],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            val: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 3,
                            slot: 0,
                            ty: IrType::Bool,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 4,
                            slot: 3,
                            ty: u8t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::BitOr,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 4,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 6,
                            ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 3,
                            val: 5,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 7,
                            slot: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 7,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::LoadLocal {
                        dst: 8,
                        slot: 1,
                        ty: u8t.clone(),
                    }],
                    term: Terminator::Return(Some(8)),
                },
            ],
            next_val: 9,
        });
        assert!(hoist_diamond_temp_slot_copies(&mut prog));
        let f = &prog.functions[0];
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(
                i,
                IrInst::StoreLocal {
                    slot: 1,
                    val: 2,
                    ..
                }
            )),
            "cnt = cnt + 1 should be stored directly in bb0"
        );
        assert!(
            !f.blocks[1]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. })),
            "then_bb should no longer copy tmp -> cnt"
        );
        assert!(
            f.blocks[2].insts.is_empty(),
            "else_bb should be empty after hoisting tmp -> cnt"
        );
    }

    #[test]
    fn issue427_1_hoists_temp_slot_across_intervening_if_diamond() {
        let mut prog = IrProgram {
            opt_goal: OptGoal::Size,
            ..Default::default()
        };
        let u8t = IrType::Int(IntType::U8);
        let boolt = IrType::Bool;
        // bb0: tmp = cnt + 1; branch cond_tier -> bb1 / bb2
        // bb1: flags |= 2; jump bb2 (intervening diamond!)
        // bb2: branch cond_mask -> bb3 / bb4
        // bb3: flags |= 1; cnt = tmp; jump bb5
        // bb4: cnt = tmp; jump bb5
        // bb5: return cnt
        prog.functions.push(crate::IrFunction {
            id: 0,
            name: "hud_update_hand_chain".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 2,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "cond_tier".into(),
                    ty: boolt.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "cond_mask".into(),
                    ty: boolt.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 2,
                    name: "cnt".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 3,
                    name: "flags".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 4,
                    name: "tmp".into(),
                    ty: u8t.clone(),
                    mutable: true,
                },
            ],
            ret_ty: u8t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: Vec::new(),
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            val: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 4,
                            val: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 3,
                            slot: 0,
                            ty: boolt.clone(),
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 3,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 4,
                            val: 2,
                            ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 3,
                            val: 4,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::LoadLocal {
                        dst: 5,
                        slot: 1,
                        ty: boolt.clone(),
                    }],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 3,
                        else_bb: 4,
                    },
                },
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 6,
                            val: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 3,
                            val: 6,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 7,
                            slot: 4,
                            ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 7,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 4,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 8,
                            slot: 4,
                            ty: u8t.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 8,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(5),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![IrInst::LoadLocal {
                        dst: 9,
                        slot: 2,
                        ty: u8t.clone(),
                    }],
                    term: Terminator::Return(Some(9)),
                },
            ],
            next_val: 10,
        });
        assert!(hoist_diamond_temp_slot_copies(&mut prog));
        let f = &prog.functions[0];
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(
                i,
                IrInst::StoreLocal {
                    slot: 2,
                    val: 2,
                    ..
                }
            )),
            "issue #427.1: cnt = cnt + 1 should be hoisted across intervening diamond to bb0"
        );
        assert!(
            !f.blocks[3]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 2, .. }))
                && f.blocks[4].insts.is_empty(),
            "issue #427.1: tmp -> cnt copies in bb3 and bb4 should be eliminated"
        );
    }
}
