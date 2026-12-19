//! Post-layout co-strided adjacent static-array pointer OSR (`aun-ir::cluster_osr`, #362).
//!
//! When a loop indexes two or more adjacent static RAM arrays with the same induction variable
//! and element stride (e.g. `BUS_L[i]`, `BUS_R[i]`, `BUS_M[i]` at `+0`, `+128`, `+256`),
//! this pass replaces all of their `IndexAddr`s with a **single** running pointer
//! (`ptr = &BUS_L[0]`, stepped by `step * elem_size` in the latch) plus constant
//! `FieldAddr` displacements (`+0`, `+128`, `+256`) within the target's immediate
//! base+offset addressing range (`0..=max_disp`).
//!
//! Parameterized by `global_ram_addr`, `max_disp`, and `ptr_ty` so any backend with
//! base+displacement addressing (ARM Thumb-2 `4095`, AArch64 `4095`, M68k `32767`,
//! i8086 `32767`, pi32v2, etc.) can invoke it after static RAM layout.

use crate::cfg::Cfg;
use crate::{
    ArithMode, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrProgram, IrType, LocalSlot, SlotId,
    Terminator, ValueId,
};
use std::collections::{BTreeSet, HashMap, HashSet};

/// Rewrites co-strided adjacent static-array `IndexAddr` groups into a single running pointer
/// plus `FieldAddr` displacements within `0..=max_disp` bytes (clamped to `u16::MAX` because
/// [`IrInst::FieldAddr::byte_offset`] is `u16`).
///
/// - `global_ram_addr`: post-layout byte addresses of static RAM globals (`global_id -> addr`).
/// - `max_disp`: maximum byte displacement supported by the target's base+offset addressing mode.
/// - `ptr_ty`: target pointer integer type (e.g. `IntType::U32` or `IntType::U16`).
///
/// Returns `true` if any function was modified.
pub fn osr_adjacent_static_clusters(
    program: &mut IrProgram,
    global_ram_addr: &HashMap<u32, u32>,
    max_disp: u32,
    ptr_ty: IntType,
) -> bool {
    if global_ram_addr.len() < 2 {
        return false;
    }
    let effective_max_disp = max_disp.min(u32::from(u16::MAX));

    let mut any_changed = false;
    for func in &mut program.functions {
        if func.blocks.len() < 2 {
            continue;
        }
        if rewrite_fn(func, global_ram_addr, effective_max_disp, ptr_ty) {
            any_changed = true;
        }
        if coalesce_adjacent_ptr_ivs(func, global_ram_addr, effective_max_disp, ptr_ty) {
            any_changed = true;
        }
    }
    any_changed
}

fn rewrite_fn(
    func: &mut IrFunction,
    global_ram_addr: &HashMap<u32, u32>,
    max_disp: u32,
    ptr_ty: IntType,
) -> bool {
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };

        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let e = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            e.0.push(lp.latch);
            e.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id && latches.len() == 1 && !processed_headers.contains(&h))
                    .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, body)| (body.len(), *h));

        let Some((header, latch, body)) = loops.into_iter().next() else {
            break;
        };
        processed_headers.insert(header);

        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let preheader_id = outside_preds[0];
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
        let Some(&pre_idx) = bb_idx_map.get(&preheader_id) else {
            continue;
        };
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        // Maps pointer SSA values -> `(global_id, byte_offset)` through `AddrGlobal` and
        // `FieldAddr` chains so adjacent struct-field arrays (e.g. `REVERB.delay_len[i]`,
        // `REVERB.delay_pos[i]`, #368) also collapse into a single running pointer.
        let mut global_off_of: HashMap<ValueId, (u32, u16)> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        consts.insert(*dst, *val);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        global_off_of.insert(*dst, (*global, 0));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(gid, off)) = global_off_of.get(base)
                            && let Some(noff) = off.checked_add(*byte_offset)
                        {
                            global_off_of.insert(*dst, (gid, noff));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Collect single-store latch IVs (`slot = slot + step`, `step > 0`).
        let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    match inst {
                        IrInst::StoreLocal { slot, val, .. } => {
                            slot_stores.entry(*slot).or_default().push((bid, ii, *val));
                        }
                        IrInst::LoadLocal { dst, slot, .. } => {
                            local_loads.insert(*dst, *slot);
                        }
                        _ => {}
                    }
                }
            }
        }

        let Some(&latch_idx) = bb_idx_map.get(&latch) else {
            continue;
        };
        let mut add_defs: HashMap<ValueId, (ValueId, ValueId)> = HashMap::new();
        for inst in &func.blocks[latch_idx].insts {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty: IrType::Int(IntType::U8 | IntType::U16 | IntType::U32 | IntType::I32),
                lhs,
                rhs,
                ..
            } = inst
            {
                add_defs.insert(*dst, (*lhs, *rhs));
            }
        }

        let mut iv_candidates: HashMap<SlotId, (usize, i64)> = HashMap::new();
        for (&slot, stores) in &slot_stores {
            if stores.len() != 1 || (slot as usize) < escaped.len() && escaped[slot as usize] {
                continue;
            }
            let (s_bid, s_ii, next_v) = stores[0];
            if s_bid != latch {
                continue;
            }
            let Some(&(lhs, rhs)) = add_defs.get(&next_v) else {
                continue;
            };
            let step = if local_loads.get(&lhs) == Some(&slot) {
                consts.get(&rhs).copied()
            } else if local_loads.get(&rhs) == Some(&slot) {
                consts.get(&lhs).copied()
            } else {
                None
            };
            if let Some(st) = step
                && st > 0
            {
                // Verify IV starts at constant 0 in preheader (or immediate pred).
                let init0 =
                    crate::loop_opt::find_loop_iv_init(func, &cfg, preheader_id, slot, &consts);
                if init0 == Some(0) {
                    iv_candidates.insert(slot, (s_ii, st));
                }
            }
        }
        if iv_candidates.is_empty() {
            continue;
        }

        // Map index SSA values in `body` -> `(iv_slot, const_elem_off)`.
        let mut val_iv: HashMap<ValueId, (SlotId, u16)> = HashMap::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    match inst {
                        IrInst::LoadLocal { dst, slot, .. } if iv_candidates.contains_key(slot) => {
                            let (s_ii, _) = iv_candidates[slot];
                            if bid != latch || ii < s_ii {
                                val_iv.insert(*dst, (*slot, 0));
                            }
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty: IrType::Int(IntType::U8 | IntType::U16),
                            to_ty: IrType::Int(IntType::U16 | IntType::U32),
                        } => {
                            if let Some(&so) = val_iv.get(val) {
                                val_iv.insert(*dst, so);
                            }
                        }
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::Add,
                            lhs,
                            rhs,
                            ..
                        } => {
                            let pair = if let Some(&(slot, 0)) = val_iv.get(lhs) {
                                consts.get(rhs).copied().map(|k| (slot, k))
                            } else if let Some(&(slot, 0)) = val_iv.get(rhs) {
                                consts.get(lhs).copied().map(|k| (slot, k))
                            } else {
                                None
                            };
                            if let Some((slot, k)) = pair
                                && (1..=16).contains(&k)
                            {
                                let (s_ii, _) = iv_candidates[&slot];
                                if bid != latch || ii < s_ii {
                                    val_iv.insert(*dst, (slot, k as u16));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
        }

        // Collect static RAM `IndexAddr` sites grouped by `(iv_slot, elem_size)`.
        struct Site {
            bid: BlockId,
            ii: usize,
            dst: ValueId,
            gid: u32,
            field_off: u16,
            addr: u32,
            idx_byte_disp: u32,
        }
        let mut by_key: HashMap<(SlotId, u16), Vec<Site>> = HashMap::new();
        for &bid in &body {
            if let Some(&bi) = bb_idx_map.get(&bid) {
                for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                    if let IrInst::IndexAddr {
                        dst,
                        base,
                        index,
                        elem_size,
                        ..
                    } = inst
                        && matches!(*elem_size, 1 | 2 | 4)
                        && let Some(&(gid, field_off)) = global_off_of.get(base)
                        && let Some(&base_addr) = global_ram_addr.get(&gid)
                        && let Some(addr) = base_addr.checked_add(u32::from(field_off))
                        && let Some(&(iv_slot, idx_off)) = val_iv.get(index)
                    {
                        let (s_ii, _) = iv_candidates[&iv_slot];
                        if bid == latch && ii >= s_ii {
                            continue;
                        }
                        by_key.entry((iv_slot, *elem_size)).or_default().push(Site {
                            bid,
                            ii,
                            dst: *dst,
                            gid,
                            field_off,
                            addr,
                            idx_byte_disp: u32::from(idx_off) * u32::from(*elem_size),
                        });
                    }
                }
            }
        }

        // Form clusters of `>= 2` distinct static arrays (globals or struct fields) within
        // `0..=max_disp` bytes of the cluster anchor.
        struct Cluster {
            iv_slot: SlotId,
            elem_size: u16,
            step: i64,
            anchor_gid: u32,
            anchor_off: u16,
            sites: Vec<(BlockId, usize, ValueId, u16)>,
        }
        let mut clusters: Vec<Cluster> = Vec::new();
        let mut keys: Vec<(SlotId, u16)> = by_key.keys().copied().collect();
        keys.sort();
        for (iv_slot, elem_size) in keys {
            let mut sites = by_key.remove(&(iv_slot, elem_size)).unwrap();
            sites.sort_by_key(|s| (s.addr, s.bid, s.ii));
            let (_, step) = iv_candidates[&iv_slot];

            let mut cur_anchor: Option<(u32, u16, u32)> = None; // (gid, field_off, addr)
            let mut cur_arrs: HashSet<(u32, u16)> = HashSet::new();
            let mut cur_sites: Vec<(BlockId, usize, ValueId, u16)> = Vec::new();

            let flush = |anchor: Option<(u32, u16, u32)>,
                         arrs: &HashSet<(u32, u16)>,
                         s_list: &mut Vec<(BlockId, usize, ValueId, u16)>,
                         out: &mut Vec<Cluster>| {
                if let Some((agid, aoff, _)) = anchor
                    && arrs.len() >= 2
                {
                    out.push(Cluster {
                        iv_slot,
                        elem_size,
                        step,
                        anchor_gid: agid,
                        anchor_off: aoff,
                        sites: std::mem::take(s_list),
                    });
                } else {
                    s_list.clear();
                }
            };

            for s in sites {
                if let Some((_, _, a_addr)) = cur_anchor
                    && let Some(delta) = s.addr.checked_sub(a_addr)
                    && let Some(total_disp) = delta.checked_add(s.idx_byte_disp)
                    && total_disp <= max_disp
                {
                    cur_arrs.insert((s.gid, s.field_off));
                    cur_sites.push((s.bid, s.ii, s.dst, total_disp as u16));
                } else {
                    flush(cur_anchor, &cur_arrs, &mut cur_sites, &mut clusters);
                    cur_anchor = Some((s.gid, s.field_off, s.addr));
                    cur_arrs.clear();
                    cur_arrs.insert((s.gid, s.field_off));
                    if s.idx_byte_disp <= max_disp {
                        cur_sites.push((s.bid, s.ii, s.dst, s.idx_byte_disp as u16));
                    }
                }
            }
            flush(cur_anchor, &cur_arrs, &mut cur_sites, &mut clusters);
        }

        // Cap at 1 co-strided cluster per loop (the largest one) to avoid register pressure bloat.
        if clusters.is_empty() {
            continue;
        }
        clusters.sort_by_key(|c| std::cmp::Reverse(c.sites.len()));
        clusters.truncate(1);

        let ptr_ir_ty = IrType::Int(ptr_ty);
        let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
        let mut next_val = func.next_val;
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };

        let mut latch_appends: HashMap<SlotId, Vec<IrInst>> = HashMap::new();
        let mut site_rewrites: HashMap<BlockId, Vec<(usize, SlotId, ValueId, u16)>> =
            HashMap::new();

        for c in clusters {
            let ptr_slot = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id: ptr_slot,
                name: format!("__cptr_{ptr_slot}"),
                ty: ptr_ir_ty.clone(),
                mutable: true,
            });
            let g_v = alloc_val();
            func.blocks[pre_idx].insts.push(IrInst::AddrGlobal {
                dst: g_v,
                global: c.anchor_gid,
            });
            let base_v = if c.anchor_off > 0 {
                let f_v = alloc_val();
                func.blocks[pre_idx].insts.push(IrInst::FieldAddr {
                    dst: f_v,
                    base: g_v,
                    byte_offset: c.anchor_off,
                });
                f_v
            } else {
                g_v
            };
            func.blocks[pre_idx].insts.push(IrInst::StoreLocal {
                slot: ptr_slot,
                val: base_v,
                ty: ptr_ir_ty.clone(),
            });

            for (bid, ii, dst, disp) in c.sites {
                site_rewrites
                    .entry(bid)
                    .or_default()
                    .push((ii, ptr_slot, dst, disp));
            }

            let cur_p = alloc_val();
            let step_c = alloc_val();
            let next_p = alloc_val();
            let inc = latch_appends.entry(c.iv_slot).or_default();
            inc.push(IrInst::LoadLocal {
                dst: cur_p,
                slot: ptr_slot,
                ty: ptr_ir_ty.clone(),
            });
            inc.push(IrInst::ConstInt {
                dst: step_c,
                ty: ptr_ir_ty.clone(),
                val: c.step.wrapping_mul(i64::from(c.elem_size)),
            });
            inc.push(IrInst::BinOp {
                dst: next_p,
                op: IrBinOp::Add,
                mode: ArithMode::Wrapping,
                ty: ptr_ir_ty.clone(),
                lhs: cur_p,
                rhs: step_c,
                site_id: 0,
            });
            inc.push(IrInst::StoreLocal {
                slot: ptr_slot,
                val: next_p,
                ty: ptr_ir_ty.clone(),
            });
        }

        // Insert latch increments right after the IV store.
        let mut insertions: Vec<(usize, Vec<IrInst>)> = latch_appends
            .into_iter()
            .map(|(iv_s, insts)| (iv_candidates[&iv_s].0, insts))
            .collect();
        insertions.sort_by_key(|(idx, _)| std::cmp::Reverse(*idx));
        for (store_idx, insts) in insertions {
            let pos = store_idx + 1;
            func.blocks[latch_idx].insts.splice(pos..pos, insts);
        }

        // Rewrite IndexAddr sites to `LoadLocal(ptr_slot)` (+ `FieldAddr` if `disp > 0`).
        for (bid, mut rewrites) in site_rewrites {
            let bi = bb_idx_map[&bid];
            rewrites.sort_by_key(|(ii, _, _, _)| std::cmp::Reverse(*ii));
            for (ii, ptr_slot, dst, disp) in rewrites {
                if disp == 0 {
                    func.blocks[bi].insts[ii] = IrInst::LoadLocal {
                        dst,
                        slot: ptr_slot,
                        ty: ptr_ir_ty.clone(),
                    };
                } else {
                    let p_v = alloc_val();
                    func.blocks[bi].insts[ii] = IrInst::FieldAddr {
                        dst,
                        base: p_v,
                        byte_offset: disp,
                    };
                    func.blocks[bi].insts.insert(
                        ii,
                        IrInst::LoadLocal {
                            dst: p_v,
                            slot: ptr_slot,
                            ty: ptr_ir_ty.clone(),
                        },
                    );
                }
            }
        }

        func.next_val = next_val;
        any_changed = true;
    }

    any_changed
}

/// Coalesces already-OSR'd co-strided adjacent static-array pointer IVs in high-pressure loops
/// into a single running pointer plus `FieldAddr` displacements (#521).
fn coalesce_adjacent_ptr_ivs(
    func: &mut IrFunction,
    global_ram_addr: &HashMap<u32, u32>,
    max_disp: u32,
    ptr_ty: IntType,
) -> bool {
    let cfg = Cfg::build(func);
    let Some(entry_id) = cfg.entry_block() else {
        return false;
    };
    let bb_idx_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let escaped = func.escaped_locals();
    let ptr_ir_ty = IrType::Int(ptr_ty);

    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut global_off_of: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_bb.insert(d, bb.id);
            }
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    consts.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    global_off_of.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(gid, off)) = global_off_of.get(base)
                        && let Some(noff) = off.checked_add(*byte_offset)
                    {
                        global_off_of.insert(*dst, (gid, noff));
                    }
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    ..
                } => {
                    if let Some(&(gid, off)) = global_off_of.get(base)
                        && let Some(&idx_val) = consts.get(index)
                        && idx_val >= 0
                        && let Some(disp) = (idx_val as u32).checked_mul(u32::from(*elem_size))
                        && let Ok(disp16) = u16::try_from(disp)
                        && let Some(noff) = off.checked_add(disp16)
                    {
                        global_off_of.insert(*dst, (gid, noff));
                    }
                }
                _ => {}
            }
        }
    }

    let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
    for lp in cfg.natural_loops() {
        let e = by_header
            .entry(lp.header)
            .or_insert_with(|| (Vec::new(), BTreeSet::new()));
        e.0.push(lp.latch);
        e.1.extend(&lp.body);
    }
    let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
        .into_iter()
        .filter_map(|(h, (latches, body))| {
            (h != entry_id && latches.len() == 1).then_some((h, latches[0], body))
        })
        .collect();
    loops.sort_by_key(|(h, _, body)| (body.len(), *h));

    let mut any_changed = false;
    let mut next_val = func.next_val;
    for (header, latch, body) in loops {
        let outside_preds: Vec<BlockId> = cfg
            .preds(header)
            .iter()
            .copied()
            .filter(|p| !body.contains(p))
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let preheader_id = outside_preds[0];
        let Some(&latch_idx) = bb_idx_map.get(&latch) else {
            continue;
        };

        // Measure loop register pressure: distinct non-escaped slots + cross-block non-const values.
        let mut live_slots: HashSet<SlotId> = HashSet::new();
        let mut live_vals: HashSet<ValueId> = HashSet::new();
        let mut slot_stores: HashMap<SlotId, Vec<(BlockId, usize, ValueId)>> = HashMap::new();
        let mut local_loads: HashMap<ValueId, SlotId> = HashMap::new();
        for &bid in &body {
            let bi = bb_idx_map[&bid];
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, val, .. } => {
                        slot_stores.entry(*slot).or_default().push((bid, ii, *val));
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            live_slots.insert(*slot);
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        local_loads.insert(*dst, *slot);
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            live_slots.insert(*slot);
                        }
                    }
                    _ => {}
                }
                inst.for_each_use(|v| {
                    if !consts.contains_key(&v)
                        && !global_off_of.contains_key(&v)
                        && def_bb.get(&v).is_some_and(|b| !body.contains(b))
                    {
                        live_vals.insert(v);
                    }
                });
            }
        }
        // Only coalesce already-OSR'd pointers when cross-block pressure exceeds 10 regs
        // or the loop body is large enough to have high intra-block register pressure
        // (e.g. 8-point Hadamard butterfly in `rv_mix`, #768).
        let body_inst_count: usize = body
            .iter()
            .map(|b| func.blocks[bb_idx_map[b]].insts.len())
            .sum();
        if live_slots.len() + live_vals.len() <= 10 && body_inst_count < 32 {
            continue;
        }

        let mut add_defs: HashMap<ValueId, (usize, ValueId, ValueId)> = HashMap::new();
        for (ii, inst) in func.blocks[latch_idx].insts.iter().enumerate() {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } = inst
                && *ty == ptr_ir_ty
            {
                add_defs.insert(*dst, (ii, *lhs, *rhs));
            }
        }

        // Find pointer IVs initialized from a static RAM global and stepped by a constant in `latch`.
        struct PtrIv {
            slot: SlotId,
            step: i64,
            ram_addr: u32,
            max_field_off: u32,
            init_bb: BlockId,
            init_ii: usize,
            latch_store_ii: usize,
            latch_add_ii: usize,
            latch_load_val: ValueId,
        }
        let mut slot_max_field_off: HashMap<SlotId, u32> = HashMap::new();
        for &bid in &body {
            let bi = bb_idx_map[&bid];
            for inst in &func.blocks[bi].insts {
                if let IrInst::FieldAddr {
                    base, byte_offset, ..
                } = inst
                    && let Some(&slot) = local_loads.get(base)
                {
                    let e = slot_max_field_off.entry(slot).or_insert(0);
                    *e = (*e).max(u32::from(*byte_offset));
                }
            }
        }
        let mut ptr_ivs: Vec<PtrIv> = Vec::new();
        for (&slot, stores) in &slot_stores {
            if stores.len() != 1
                || ((slot as usize) < escaped.len() && escaped[slot as usize])
                || func
                    .locals
                    .get(slot as usize)
                    .is_none_or(|l| l.ty != ptr_ir_ty)
            {
                continue;
            }
            let (s_bid, s_ii, next_v) = stores[0];
            if s_bid != latch {
                continue;
            }
            let Some(&(add_ii, lhs, rhs)) = add_defs.get(&next_v) else {
                continue;
            };
            let (step, load_v) = if local_loads.get(&lhs) == Some(&slot) {
                match consts.get(&rhs).copied() {
                    Some(c) if c > 0 => (c, lhs),
                    _ => continue,
                }
            } else if local_loads.get(&rhs) == Some(&slot) {
                match consts.get(&lhs).copied() {
                    Some(c) if c > 0 => (c, rhs),
                    _ => continue,
                }
            } else {
                continue;
            };
            // Ensure `slot` is never read outside `body` or in `latch` after its increment store.
            let read_outside = func.blocks.iter().any(|bb| {
                !body.contains(&bb.id)
                    && bb
                        .insts
                        .iter()
                        .any(|i| matches!(i, IrInst::LoadLocal { slot: s2, .. } if *s2 == slot))
            });
            let read_after_store = func.blocks[latch_idx].insts[s_ii + 1..]
                .iter()
                .any(|i| matches!(i, IrInst::LoadLocal { slot: s2, .. } if *s2 == slot));
            if read_outside || read_after_store {
                continue;
            }
            // Locate unique preheader initialization `slot = &GLOBAL [+ off]` within 3 single-pred hops.
            let mut cur = preheader_id;
            let mut found_init: Option<(BlockId, usize, u32)> = None;
            for _ in 0..4 {
                let bi = bb_idx_map[&cur];
                if let Some((ii, val)) =
                    func.blocks[bi]
                        .insts
                        .iter()
                        .enumerate()
                        .rev()
                        .find_map(|(ii, i)| match i {
                            IrInst::StoreLocal { slot: s2, val, .. } if *s2 == slot => {
                                Some((ii, *val))
                            }
                            _ => None,
                        })
                {
                    if let Some(&(gid, off)) = global_off_of.get(&val)
                        && let Some(&base_addr) = global_ram_addr.get(&gid)
                        && let Some(ram_addr) = base_addr.checked_add(u32::from(off))
                    {
                        found_init = Some((cur, ii, ram_addr));
                    }
                    break;
                }
                let preds = cfg.preds(cur);
                if preds.len() == 1 && !body.contains(&preds[0]) {
                    cur = preds[0];
                } else {
                    break;
                }
            }
            if let Some((init_bb, init_ii, ram_addr)) = found_init {
                ptr_ivs.push(PtrIv {
                    slot,
                    step,
                    ram_addr,
                    max_field_off: slot_max_field_off.get(&slot).copied().unwrap_or(0),
                    init_bb,
                    init_ii,
                    latch_store_ii: s_ii,
                    latch_add_ii: add_ii,
                    latch_load_val: load_v,
                });
            }
        }

        // Group by `step`, sort by `ram_addr`, and coalesce clusters within `max_disp`.
        let mut by_step: HashMap<i64, Vec<PtrIv>> = HashMap::new();
        for piv in ptr_ivs {
            by_step.entry(piv.step).or_default().push(piv);
        }
        let mut replacements: HashMap<SlotId, (SlotId, u16)> = HashMap::new();
        let mut drop_insts: HashMap<BlockId, HashSet<usize>> = HashMap::new();
        let mut dead_latch_loads: HashSet<ValueId> = HashSet::new();
        let mut steps: Vec<i64> = by_step.keys().copied().collect();
        steps.sort_unstable();
        for step in steps {
            let mut ivs = by_step.remove(&step).unwrap();
            ivs.sort_by_key(|p| (p.ram_addr, p.slot));
            let mut i = 0usize;
            while i < ivs.len() {
                let anchor = &ivs[i];
                let mut j = i + 1;
                while j < ivs.len()
                    && (ivs[j].ram_addr - anchor.ram_addr).saturating_add(ivs[j].max_field_off)
                        <= max_disp
                {
                    j += 1;
                }
                if j - i >= 2 {
                    for piv in &ivs[i + 1..j] {
                        let disp = (piv.ram_addr - anchor.ram_addr) as u16;
                        replacements.insert(piv.slot, (anchor.slot, disp));
                        drop_insts
                            .entry(piv.init_bb)
                            .or_default()
                            .insert(piv.init_ii);
                        let lset = drop_insts.entry(latch).or_default();
                        lset.insert(piv.latch_store_ii);
                        lset.insert(piv.latch_add_ii);
                        dead_latch_loads.insert(piv.latch_load_val);
                    }
                }
                i = j;
            }
        }
        if replacements.is_empty() {
            continue;
        }

        // Drop dead init stores, latch stores/adds, and single-use latch increment loads.
        for (ii, inst) in func.blocks[latch_idx].insts.iter().enumerate() {
            if let IrInst::LoadLocal { dst, .. } = inst
                && dead_latch_loads.contains(dst)
            {
                let used_elsewhere = func.blocks.iter().any(|bb| {
                    let drops = drop_insts.get(&bb.id);
                    bb.insts.iter().enumerate().any(|(k, ins)| {
                        !drops.is_some_and(|d| d.contains(&k)) && ins.uses_val(*dst)
                    }) || matches!(bb.term, Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) if cond == *dst)
                });
                if !used_elsewhere {
                    drop_insts.entry(latch).or_default().insert(ii);
                }
            }
        }
        for (bid, drops) in drop_insts {
            let bi = bb_idx_map[&bid];
            let mut idx = 0usize;
            func.blocks[bi].insts.retain(|_| {
                let keep = !drops.contains(&idx);
                idx += 1;
                keep
            });
        }

        // Rewrite remaining loads of coalesced pointer slots in `body`, folding any chained
        // `FieldAddr(FieldAddr(anchor, disp), off)` into a single `FieldAddr(anchor, disp + off)`.
        let mut rewritten_field: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        for &bid in &body {
            let bi = bb_idx_map[&bid];
            let old = std::mem::take(&mut func.blocks[bi].insts);
            let mut new_insts = Vec::with_capacity(old.len() + 8);
            for inst in old {
                if let IrInst::LoadLocal { dst, slot, ty } = &inst
                    && let Some(&(anchor_slot, disp)) = replacements.get(slot)
                {
                    if disp == 0 {
                        new_insts.push(IrInst::LoadLocal {
                            dst: *dst,
                            slot: anchor_slot,
                            ty: ty.clone(),
                        });
                    } else {
                        let tmp = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::LoadLocal {
                            dst: tmp,
                            slot: anchor_slot,
                            ty: ty.clone(),
                        });
                        new_insts.push(IrInst::FieldAddr {
                            dst: *dst,
                            base: tmp,
                            byte_offset: disp,
                        });
                        rewritten_field.insert(*dst, (tmp, disp));
                    }
                } else if let IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } = &inst
                    && let Some(&(root_base, disp)) = rewritten_field.get(base)
                    && let Some(sum) = disp.checked_add(*byte_offset)
                    && u32::from(sum) <= max_disp
                {
                    new_insts.push(IrInst::FieldAddr {
                        dst: *dst,
                        base: root_base,
                        byte_offset: sum,
                    });
                    rewritten_field.insert(*dst, (root_base, sum));
                } else {
                    new_insts.push(inst);
                }
            }
            func.blocks[bi].insts = new_insts;
        }
        any_changed = true;
    }
    func.next_val = next_val;
    any_changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BasicBlock;

    fn make_cluster_program() -> IrProgram {
        let u32t = IrType::Int(IntType::U32);
        let func = IrFunction {
            id: 0,
            name: "f".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals: vec![LocalSlot {
                id: 0,
                name: "i".into(),
                ty: u32t.clone(),
                mutable: true,
            }],
            ret_ty: IrType::Unit,
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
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
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 0,
                            ty: u32t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::AddrGlobal { dst: 2, global: 0 },
                        IrInst::IndexAddr {
                            dst: 3,
                            base: 2,
                            index: 1,
                            elem_size: 4,
                            len: 32,
                            site_id: 0,
                        },
                        IrInst::AddrGlobal { dst: 4, global: 1 },
                        IrInst::IndexAddr {
                            dst: 5,
                            base: 4,
                            index: 1,
                            elem_size: 4,
                            len: 32,
                            site_id: 0,
                        },
                        IrInst::ConstInt {
                            dst: 6,
                            ty: u32t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 1,
                            rhs: 6,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 7,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 8,
                            ty: u32t.clone(),
                            val: 32,
                        },
                        IrInst::BinOp {
                            dst: 9,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u32t,
                            lhs: 7,
                            rhs: 8,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 9,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(None),
                },
            ],
            next_val: 10,
        };
        IrProgram {
            functions: vec![func],
            ..Default::default()
        }
    }

    #[test]
    fn clusters_within_max_disp_and_respects_limit() {
        let addrs = HashMap::from([(0, 0x2000_0000), (1, 0x2000_0080)]);

        // When max_disp < 0x80 (128), the two arrays cannot share a single pointer.
        let mut p_small = make_cluster_program();
        assert!(!osr_adjacent_static_clusters(
            &mut p_small,
            &addrs,
            64,
            IntType::U32
        ));

        // When max_disp >= 128, both IndexAddrs collapse to a single running pointer + FieldAddr(128).
        let mut p_ok = make_cluster_program();
        assert!(osr_adjacent_static_clusters(
            &mut p_ok,
            &addrs,
            4095,
            IntType::U32
        ));
        let body = &p_ok.functions[0].blocks[1].insts;
        assert!(!body.iter().any(|i| matches!(i, IrInst::IndexAddr { .. })));
        assert!(body.iter().any(|i| matches!(
            i,
            IrInst::FieldAddr {
                byte_offset: 128,
                ..
            }
        )));
    }
}
