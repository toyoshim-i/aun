//! Shared target-independent MIR analyses for intra-block register allocation across
//! 32/64-bit backends (`aun-arm`, `aun-pi32v2`, `aun-aarch64`, etc.).
//!
//! Centralizes the analyses that were previously duplicated across backend register allocators:
//! - [`collect_fn_use_summary`]: function-wide use counts, `Phi` value set, `must_be_in_ram`
//!   operands, and cross-block SSA value set (handling `Terminator::Switch` uniformly).
//! - [`collect_bb_local_uses`]: per-BB use counts, sorted use positions (for Belady eviction),
//!   and block-local scalar remaining-use counts.
//! - [`compute_cross_reg_liveness`] and [`compute_bb_cb_live_events`]: per-BB cross-block
//!   register liveness bitmasks and mid-block activation/deactivation events so dead cross-block
//!   registers can be recycled for intra-block temporaries with zero extra prologue cost.
//! - [`compute_fn_val_ext`]: function-wide scalar zero/sign-extension width (`ValExt`) dataflow
//!   across constants, loads, masks, shifts, bounded narrow induction variables, casts, and `Phi`s.
//! - [`collect_trunc_store_only_casts`]: narrow `Cast` values consumed solely by sub-word stores.
//! - [`compute_aliased_spilled_loads`]: CFG-liveness- and physical-overlap-verified zero-copy
//!   aliasing of cross-block spilled `LoadLocal`s directly to their `LocalSlot` frame location.

use crate::codegen_util::{PhiCopyMap, ValExt, is_signed_ty};
use crate::{
    BasicBlock, BlockId, IrBinOp, IrFunction, IrInst, IrProgram, IrType, SlotId, Terminator,
    ValueId,
};
use std::collections::{BTreeMap, HashMap, HashSet};

/// Function-wide SSA use summary used by intra-block and cross-block register allocators.
#[derive(Debug, Clone, Default)]
pub struct FnUseSummary {
    /// Total uses of each `ValueId` across all instructions, `Phi` incoming edges, and terminators.
    pub total_uses: HashMap<ValueId, usize>,
    /// Values that appear as a `Phi` destination or `Phi` incoming operand.
    pub phi_vals: HashSet<ValueId>,
    /// Values that must keep a RAM home (`StateTransition`, `StateDispatch`, and inline `asm!`).
    pub must_be_in_ram: HashSet<ValueId>,
    /// Values used outside their defining basic block (or participating in any `Phi`).
    pub cross_block_vals: HashSet<ValueId>,
}

/// Collects function-wide SSA use counts, `Phi` values, `must_be_in_ram` operands, and
/// `cross_block_vals` in a single pass over `func`.
///
/// Set `inline_asm_inputs_in_ram = false` on backends (like `aun-arm`) whose inline `asm!`
/// lowering reads inputs directly from promoted cross-block registers (keeping only `outputs`
/// in RAM); set `true` on backends (like `aun-aarch64`) that require both `inputs` and `outputs`
/// in RAM.
pub fn collect_fn_use_summary(func: &IrFunction, inline_asm_inputs_in_ram: bool) -> FnUseSummary {
    let mut def_block: HashMap<ValueId, usize> = HashMap::new();
    for (bi, blk) in func.blocks.iter().enumerate() {
        for inst in &blk.insts {
            if let Some(d) = inst.dst() {
                def_block.insert(d, bi);
            }
        }
    }

    let mut summary = FnUseSummary::default();
    for (bi, blk) in func.blocks.iter().enumerate() {
        for inst in &blk.insts {
            if let IrInst::Phi { dst, incoming, .. } = inst {
                summary.phi_vals.insert(*dst);
                summary.cross_block_vals.insert(*dst);
                for &(_, val) in incoming {
                    summary.phi_vals.insert(val);
                    summary.cross_block_vals.insert(val);
                    *summary.total_uses.entry(val).or_default() += 1;
                }
                continue;
            }
            match inst {
                IrInst::StateTransition {
                    machine_addr,
                    field_vals,
                    ..
                } => {
                    summary.must_be_in_ram.insert(*machine_addr);
                    for &(_, fv, _) in field_vals {
                        summary.must_be_in_ram.insert(fv);
                    }
                }
                IrInst::StateDispatch {
                    dst,
                    machine_addr,
                    args,
                    ..
                } => {
                    if let Some(d) = dst {
                        summary.must_be_in_ram.insert(*d);
                    }
                    summary.must_be_in_ram.insert(*machine_addr);
                    for &arg in args {
                        summary.must_be_in_ram.insert(arg);
                    }
                }
                IrInst::InlineAsm(asm) => {
                    if inline_asm_inputs_in_ram {
                        for &(_, v, _) in &asm.inputs {
                            summary.must_be_in_ram.insert(v);
                        }
                    }
                    for &(_, v, _) in &asm.outputs {
                        summary.must_be_in_ram.insert(v);
                    }
                }
                _ => {}
            }
            inst.for_each_use(|v| {
                *summary.total_uses.entry(v).or_default() += 1;
                if def_block.get(&v).copied() != Some(bi) {
                    summary.cross_block_vals.insert(v);
                }
            });
        }
        blk.term.for_each_use(|v| {
            *summary.total_uses.entry(v).or_default() += 1;
            if def_block.get(&v).copied() != Some(bi) {
                summary.cross_block_vals.insert(v);
            }
        });
    }
    summary
}

/// Per-BB use counts, instruction use positions, and block-local scalar remaining uses.
#[derive(Debug, Clone, Default)]
pub struct BbLocalUseInfo {
    /// Total uses of each value within the basic block (including terminator & optional goto-phi copies).
    pub bb_uses: HashMap<ValueId, usize>,
    /// Sorted instruction indices (`0..=blk.insts.len()`) where each value is used in this block.
    pub val_use_pos: HashMap<ValueId, Vec<usize>>,
    /// Remaining uses for block-local scalar SSA values (`bb_uses == total_uses`, not `Phi`, not RAM-pinned).
    pub local_rem: HashMap<ValueId, usize>,
}

/// Collects per-BB use counts, sorted use positions, and block-local scalar `local_rem` counts.
#[allow(clippy::too_many_arguments)]
pub fn collect_bb_local_uses(
    blk: &BasicBlock,
    goto_phi_copies: Option<&PhiCopyMap>,
    total_uses: &HashMap<ValueId, usize>,
    phi_vals: &HashSet<ValueId>,
    must_be_in_ram: &HashSet<ValueId>,
    max_scalar_bytes: u16,
    mut val_size: impl FnMut(ValueId) -> u16,
) -> BbLocalUseInfo {
    let mut info = BbLocalUseInfo::default();
    for (inst_i, inst) in blk.insts.iter().enumerate() {
        if matches!(inst, IrInst::Phi { .. }) {
            continue;
        }
        inst.for_each_use(|v| {
            *info.bb_uses.entry(v).or_default() += 1;
            info.val_use_pos.entry(v).or_default().push(inst_i);
        });
    }
    let term_pos = blk.insts.len();
    blk.term.for_each_use(|v| {
        *info.bb_uses.entry(v).or_default() += 1;
        info.val_use_pos.entry(v).or_default().push(term_pos);
    });
    if let Some(phi_copies) = goto_phi_copies
        && let Terminator::Goto(target) = blk.term
        && let Some(copies) = phi_copies.get(&(blk.id, target))
    {
        for &(_, src_v, _) in copies {
            *info.bb_uses.entry(src_v).or_default() += 1;
            info.val_use_pos.entry(src_v).or_default().push(term_pos);
        }
    }
    for inst in &blk.insts {
        if matches!(inst, IrInst::Phi { .. }) {
            continue;
        }
        if let Some(dst) = inst.dst() {
            let sz = val_size(dst);
            let bb_u = info.bb_uses.get(&dst).copied().unwrap_or(0);
            let tot_u = total_uses.get(&dst).copied().unwrap_or(0);
            if sz <= max_scalar_bytes
                && matches!(sz, 1 | 2 | 4 | 8)
                && bb_u > 0
                && bb_u == tot_u
                && !phi_vals.contains(&dst)
                && !must_be_in_ram.contains(&dst)
            {
                info.local_rem.insert(dst, bb_u);
            }
        }
    }
    info
}

/// Per-block register bitmask liveness over cross-block assigned registers (`0..16`).
#[derive(Debug, Clone)]
pub struct CrossRegLiveness {
    pub live_in: Vec<u16>,
    pub live_out: Vec<u16>,
    pub touched: Vec<u16>,
}

/// Computes per-block bitmasks `(live_in, live_out, touched)` of cross-block assigned registers
/// (`cross_slot_regs` and `cross_val_regs`, register numbers in `0..16`).
pub fn compute_cross_reg_liveness(
    f: &IrFunction,
    cross_slot_regs: &HashMap<SlotId, u8>,
    cross_val_regs: &HashMap<ValueId, u8>,
) -> CrossRegLiveness {
    let nb = f.blocks.len();
    let id_to_idx: HashMap<BlockId, usize> = f
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    let mut use_m = vec![0u16; nb];
    let mut def_m = vec![0u16; nb];
    let mut touch_m = vec![0u16; nb];
    let mut phi_edge_use = vec![0u16; nb];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];

    for (bi, bb) in f.blocks.iter().enumerate() {
        let mark_use = |r: u8, um: &mut u16, dm: u16, tm: &mut u16| {
            let bit = 1u16 << r;
            *tm |= bit;
            if (dm & bit) == 0 {
                *um |= bit;
            }
        };
        let mark_def = |r: u8, dm: &mut u16, tm: &mut u16| {
            let bit = 1u16 << r;
            *tm |= bit;
            *dm |= bit;
        };

        for inst in &bb.insts {
            if let IrInst::Phi { dst, incoming, .. } = inst {
                if let Some(&dr) = cross_val_regs.get(dst) {
                    mark_def(dr, &mut def_m[bi], &mut touch_m[bi]);
                }
                for &(pred_id, v) in incoming {
                    if let Some(&pi) = id_to_idx.get(&pred_id) {
                        if let Some(&vr) = cross_val_regs.get(&v) {
                            phi_edge_use[pi] |= 1u16 << vr;
                            touch_m[pi] |= 1u16 << vr;
                        }
                        if let Some(&dr) = cross_val_regs.get(dst) {
                            touch_m[pi] |= 1u16 << dr;
                        }
                    }
                }
                continue;
            }
            if let IrInst::LoadLocal { slot, .. } = inst
                && let Some(&sr) = cross_slot_regs.get(slot)
            {
                mark_use(sr, &mut use_m[bi], def_m[bi], &mut touch_m[bi]);
            }
            inst.for_each_use(|v| {
                if let Some(&vr) = cross_val_regs.get(&v) {
                    mark_use(vr, &mut use_m[bi], def_m[bi], &mut touch_m[bi]);
                }
            });
            if let IrInst::StoreLocal { slot, .. } = inst
                && let Some(&sr) = cross_slot_regs.get(slot)
            {
                mark_def(sr, &mut def_m[bi], &mut touch_m[bi]);
            }
            if let Some(d) = inst.dst()
                && let Some(&dr) = cross_val_regs.get(&d)
            {
                mark_def(dr, &mut def_m[bi], &mut touch_m[bi]);
            }
        }
        bb.term.for_each_use(|v| {
            if let Some(&vr) = cross_val_regs.get(&v) {
                mark_use(vr, &mut use_m[bi], def_m[bi], &mut touch_m[bi]);
            }
        });
        bb.term.for_each_succ(|t| {
            if let Some(&ti) = id_to_idx.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
            }
        });
    }

    let mut live_in = vec![0u16; nb];
    let mut live_out = vec![0u16; nb];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..nb).rev() {
            let mut out = phi_edge_use[bi];
            for &si in &succs[bi] {
                out |= live_in[si];
            }
            let lin = use_m[bi] | (out & !def_m[bi]);
            if out != live_out[bi] || lin != live_in[bi] {
                live_out[bi] = out;
                live_in[bi] = lin;
                changed = true;
            }
        }
    }

    CrossRegLiveness {
        live_in,
        live_out,
        touched: touch_m,
    }
}

/// Per-BB cross-block pool liveness masks and mid-block activation/deactivation events (#349, #772).
#[derive(Debug, Clone)]
pub struct BbCbLiveEvents {
    /// Bitmask of pool indices live on entry to each basic block.
    pub entry_masks: Vec<u16>,
    /// Sorted `(inst_idx, pool_mask)` pairs activating previously dead pool regs mid-block.
    pub activate_at: Vec<Vec<(usize, u16)>>,
    /// Sorted `(inst_idx, pool_mask)` pairs releasing callee-saved regs across long dead gaps.
    pub deactivate_at: Vec<Vec<(usize, u16)>>,
}

/// Computes per-BB cross-block pool liveness masks and mid-block activation/deactivation events
/// so intra-block register allocation can reuse dead cross-block registers (before late writes
/// or across long unrolled-loop dead gaps, `#349`, `#772`) with zero extra prologue cost.
///
/// `slot_pool` / `val_pool` map each promoted slot/value to its pool index in `0..16`, and
/// `callee_saved_count` is the prefix `0..callee_saved_count` eligible for long-gap deactivation.
pub fn compute_bb_cb_live_events(
    func: &IrFunction,
    phi_copies: &PhiCopyMap,
    slot_pool: &HashMap<SlotId, u8>,
    val_pool: &HashMap<ValueId, u8>,
    callee_saved_count: usize,
) -> BbCbLiveEvents {
    let n = func.blocks.len();
    if n == 0 || (slot_pool.is_empty() && val_pool.is_empty()) {
        return BbCbLiveEvents {
            entry_masks: vec![0; n],
            activate_at: vec![Vec::new(); n],
            deactivate_at: vec![Vec::new(); n],
        };
    }

    let mut slot_to_id: HashMap<SlotId, usize> = HashMap::new();
    let mut val_to_id: HashMap<ValueId, usize> = HashMap::new();
    let mut id_to_pool: Vec<usize> = Vec::new();

    let mut sorted_slots: Vec<(SlotId, u8)> = slot_pool.iter().map(|(&s, &p)| (s, p)).collect();
    sorted_slots.sort_unstable_by_key(|&(s, _)| s);
    for (sid, p) in sorted_slots {
        let id = id_to_pool.len();
        slot_to_id.insert(sid, id);
        id_to_pool.push(p as usize);
    }
    let mut sorted_vals: Vec<(ValueId, u8)> = val_pool.iter().map(|(&v, &p)| (v, p)).collect();
    sorted_vals.sort_unstable_by_key(|&(v, _)| v);
    for (vid, p) in sorted_vals {
        let id = id_to_pool.len();
        val_to_id.insert(vid, id);
        id_to_pool.push(p as usize);
    }
    if id_to_pool.is_empty() {
        return BbCbLiveEvents {
            entry_masks: vec![0; n],
            activate_at: vec![Vec::new(); n],
            deactivate_at: vec![Vec::new(); n],
        };
    }

    let bb_id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (bi, blk) in func.blocks.iter().enumerate() {
        blk.term.for_each_succ(|t| {
            if let Some(&ti) = bb_id_to_idx.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
            }
        });
    }

    let mut uses: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    let mut defs: Vec<HashSet<usize>> = vec![HashSet::new(); n];

    for (bi, blk) in func.blocks.iter().enumerate() {
        if bi == 0 {
            for p in 0..func.param_count {
                if let Some(&id) = slot_to_id.get(&(p as SlotId)) {
                    defs[0].insert(id);
                }
            }
        }
        for inst in &blk.insts {
            if let IrInst::Phi { dst, .. } = inst {
                if let Some(&id) = val_to_id.get(dst) {
                    defs[bi].insert(id);
                }
                continue;
            }
            inst.for_each_use(|v| {
                if let Some(&id) = val_to_id.get(&v)
                    && !defs[bi].contains(&id)
                {
                    uses[bi].insert(id);
                }
            });
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(&id) = slot_to_id.get(slot)
                        && !defs[bi].contains(&id)
                    {
                        uses[bi].insert(id);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(&id) = slot_to_id.get(slot) {
                        defs[bi].insert(id);
                    }
                }
                _ => {}
            }
            if let Some(d) = inst.dst()
                && let Some(&id) = val_to_id.get(&d)
            {
                defs[bi].insert(id);
            }
        }
        blk.term.for_each_use(|v| {
            if let Some(&id) = val_to_id.get(&v)
                && !defs[bi].contains(&id)
            {
                uses[bi].insert(id);
            }
        });
        for &si in &succs[bi] {
            let target_id = func.blocks[si].id;
            if let Some(copies) = phi_copies.get(&(blk.id, target_id)) {
                for &(_, src_v, _) in copies {
                    if let Some(&id) = val_to_id.get(&src_v)
                        && !defs[bi].contains(&id)
                    {
                        uses[bi].insert(id);
                    }
                }
            }
        }
    }

    let mut live_in: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    let mut live_out: Vec<HashSet<usize>> = vec![HashSet::new(); n];
    loop {
        let mut changed = false;
        for bi in (0..n).rev() {
            let mut new_out = HashSet::new();
            for &si in &succs[bi] {
                new_out.extend(live_in[si].iter().copied());
            }
            let mut new_in = uses[bi].clone();
            for &id in &new_out {
                if !defs[bi].contains(&id) {
                    new_in.insert(id);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    let cs_mask: u16 = if callee_saved_count >= 16 {
        u16::MAX
    } else {
        (1u16 << callee_saved_count) - 1
    };

    let mut entry_masks = vec![0u16; n];
    let mut activate_at: Vec<Vec<(usize, u16)>> = vec![Vec::new(); n];
    let mut deactivate_at: Vec<Vec<(usize, u16)>> = vec![Vec::new(); n];
    for (bi, blk) in func.blocks.iter().enumerate() {
        let mut m = 0u16;
        for &id in &live_in[bi] {
            m |= 1u16 << id_to_pool[id];
        }
        if bi == 0 {
            for p in 0..func.param_count {
                if let Some(&id) = slot_to_id.get(&(p as SlotId)) {
                    m |= 1u16 << id_to_pool[id];
                }
            }
        }
        for inst in &blk.insts {
            if let IrInst::Phi { dst, .. } = inst
                && let Some(&id) = val_to_id.get(dst)
            {
                m |= 1u16 << id_to_pool[id];
            }
        }
        entry_masks[bi] = m;

        // Record first mid-block write of any pool reg not live at entry (#349).
        let mut first_def: [Option<usize>; 16] = [None; 16];
        for (ii, inst) in blk.insts.iter().enumerate() {
            if matches!(inst, IrInst::Phi { .. }) {
                continue;
            }
            if let IrInst::StoreLocal { slot, .. } = inst
                && let Some(&id) = slot_to_id.get(slot)
            {
                let p = id_to_pool[id];
                if (m & (1u16 << p)) == 0 && first_def[p].is_none() {
                    first_def[p] = Some(ii);
                }
            }
            if let Some(d) = inst.dst()
                && let Some(&id) = val_to_id.get(&d)
            {
                let p = id_to_pool[id];
                if (m & (1u16 << p)) == 0 && first_def[p].is_none() {
                    first_def[p] = Some(ii);
                }
            }
        }
        let term_idx = blk.insts.len();
        for &si in &succs[bi] {
            let target_id = func.blocks[si].id;
            if let Some(copies) = phi_copies.get(&(blk.id, target_id)) {
                for &(dst_phi, _, _) in copies {
                    if let Some(&id) = val_to_id.get(&dst_phi) {
                        let p = id_to_pool[id];
                        if (m & (1u16 << p)) == 0 && first_def[p].is_none() {
                            first_def[p] = Some(term_idx);
                        }
                    }
                }
            }
        }
        let mut by_idx: BTreeMap<usize, u16> = BTreeMap::new();
        for (p, pos) in first_def.into_iter().enumerate() {
            if let Some(ii) = pos {
                *by_idx.entry(ii).or_insert(0) |= 1u16 << p;
            }
        }
        activate_at[bi] = by_idx.into_iter().collect();

        // #772: In large unrolled loop bodies (`blk.insts.len() >= 96`), release callee-saved
        // loop-carried slots across long dead gaps `(last_read + 1)..first_write`.
        if (m & cs_mask) != 0 && blk.insts.len() >= 96 {
            let mut val_def_idx: HashMap<ValueId, usize> = HashMap::new();
            for (ii, inst) in blk.insts.iter().enumerate() {
                if !matches!(inst, IrInst::Phi { .. })
                    && let Some(d) = inst.dst()
                {
                    val_def_idx.insert(d, ii);
                }
            }
            let mut last_read: Vec<Option<usize>> = vec![None; callee_saved_count];
            let mut first_write: Vec<Option<usize>> = vec![None; callee_saved_count];
            let mut has_non_slot_write: Vec<bool> = vec![false; callee_saved_count];
            let mut alias_pool: HashMap<ValueId, usize> = HashMap::new();
            for (ii, inst) in blk.insts.iter().enumerate() {
                if matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&id) = slot_to_id.get(slot) {
                            let p = id_to_pool[id];
                            if p < callee_saved_count {
                                if first_write[p].is_none() {
                                    last_read[p] = Some(ii);
                                }
                                alias_pool.insert(*dst, p);
                            }
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        if let Some(&id) = slot_to_id.get(slot) {
                            let p = id_to_pool[id];
                            if p < callee_saved_count {
                                let w_pos = val_def_idx.get(val).copied().unwrap_or(ii).min(ii);
                                first_write[p] =
                                    Some(first_write[p].map_or(w_pos, |prev| prev.min(w_pos)));
                            }
                        }
                    }
                    IrInst::FieldAddr { dst, base, .. } | IrInst::IndexAddr { dst, base, .. } => {
                        let base_p = val_to_id
                            .get(base)
                            .map(|&id| id_to_pool[id])
                            .or_else(|| alias_pool.get(base).copied());
                        if let Some(p) = base_p
                            && p < callee_saved_count
                        {
                            alias_pool.insert(*dst, p);
                        }
                    }
                    _ => {}
                }
                inst.for_each_use(|v| {
                    if let Some(&id) = val_to_id.get(&v) {
                        let p = id_to_pool[id];
                        if p < callee_saved_count && first_write[p].is_none() {
                            last_read[p] = Some(ii);
                        }
                    } else if let Some(&p) = alias_pool.get(&v)
                        && first_write[p].is_none()
                    {
                        last_read[p] = Some(ii);
                    }
                });
                if let Some(d) = inst.dst()
                    && let Some(&id) = val_to_id.get(&d)
                {
                    let p = id_to_pool[id];
                    if p < callee_saved_count {
                        has_non_slot_write[p] = true;
                    }
                }
            }
            let mut deact_by_idx: BTreeMap<usize, u16> = BTreeMap::new();
            let mut react_by_idx: BTreeMap<usize, u16> = activate_at[bi].iter().copied().collect();
            for p in 0..callee_saved_count {
                if (m & (1u16 << p)) != 0
                    && !has_non_slot_write[p]
                    && let (Some(r_ii), Some(w_ii)) = (last_read[p], first_write[p])
                    && r_ii + 24 < w_ii
                {
                    *deact_by_idx.entry(r_ii + 1).or_insert(0) |= 1u16 << p;
                    *react_by_idx.entry(w_ii).or_insert(0) |= 1u16 << p;
                }
            }
            deactivate_at[bi] = deact_by_idx.into_iter().collect();
            activate_at[bi] = react_by_idx.into_iter().collect();
        }
    }

    BbCbLiveEvents {
        entry_masks,
        activate_at,
        deactivate_at,
    }
}

/// Propagates function-wide scalar zero/sign-extension facts (`ValExt`) across constants, loads,
/// masks, shifts, bounded narrow unsigned induction variables, casts, and `Phi`s (#316, #319,
/// #334, #653).
pub fn compute_fn_val_ext(
    program: &IrProgram,
    func: &IrFunction,
    get_const_u32: impl Fn(ValueId) -> Option<u32>,
    is_slot_in_reg: impl Fn(SlotId) -> bool,
) -> HashMap<ValueId, ValExt> {
    let bits_u64 = |v: u64| -> u8 { (64 - v.leading_zeros()) as u8 };
    let mut inc_of: HashMap<ValueId, (ValueId, u32)> = HashMap::new();
    let mut upper_bound: HashMap<ValueId, u32> = HashMap::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Add,
                ty,
                lhs,
                rhs,
                ..
            } = inst
                && !is_signed_ty(ty)
            {
                if let Some(c) = get_const_u32(*rhs) {
                    inc_of.insert(*dst, (*lhs, c));
                } else if let Some(c) = get_const_u32(*lhs) {
                    inc_of.insert(*dst, (*rhs, c));
                }
            }
            if let IrInst::BinOp {
                op: op @ (IrBinOp::Lt | IrBinOp::Le),
                ty,
                lhs,
                rhs,
                ..
            } = inst
                && !is_signed_ty(ty)
                && let Some(b) = get_const_u32(*rhs)
            {
                let max_in_body = if *op == IrBinOp::Lt {
                    b.saturating_sub(1)
                } else {
                    b
                };
                upper_bound
                    .entry(*lhs)
                    .and_modify(|cur| *cur = (*cur).min(max_in_body))
                    .or_insert(max_in_body);
            }
        }
    }

    let mut load_slot_of: HashMap<ValueId, SlotId> = HashMap::new();
    let mut slot_stores: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    let mut slot_upper_bound: HashMap<SlotId, u32> = HashMap::new();
    for blk in &func.blocks {
        for inst in &blk.insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    load_slot_of.insert(*dst, *slot);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    slot_stores.entry(*slot).or_default().push(*val);
                }
                _ => {}
            }
        }
    }
    for (&v, &ub) in &upper_bound {
        if let Some(&slot) = load_slot_of.get(&v) {
            slot_upper_bound
                .entry(slot)
                .and_modify(|cur| *cur = (*cur).min(ub))
                .or_insert(ub);
        }
    }

    let mut slot_max_bits: HashMap<SlotId, u8> = HashMap::new();
    let mut slot_signed_ext: HashMap<SlotId, ValExt> = HashMap::new();
    for slot in 0..(func.param_count as SlotId) {
        if !is_slot_in_reg(slot) || slot_stores.contains_key(&slot) {
            continue;
        }
        let ty = &func.locals[slot as usize].ty;
        if !matches!(ty, IrType::Int(_) | IrType::Bool) {
            continue;
        }
        let sz = program.type_size(ty);
        let signed = is_signed_ty(ty);
        if !signed && matches!(sz, 1 | 2) {
            slot_max_bits.insert(slot, (sz * 8) as u8);
        } else if signed && matches!(sz, 1 | 2) {
            slot_signed_ext.insert(slot, ValExt::from_load(sz, true));
        }
    }

    let mut max_bits: HashMap<ValueId, u8> = HashMap::new();
    let mut out: HashMap<ValueId, ValExt> = HashMap::new();
    for _ in 0..4 {
        let mut changed = false;
        for (&slot, vals) in &slot_stores {
            if (slot as usize) < func.param_count || !is_slot_in_reg(slot) || vals.is_empty() {
                continue;
            }
            let ty = &func.locals[slot as usize].ty;
            let sz = program.type_size(ty);
            let unsigned_narrow = !is_signed_ty(ty) && matches!(sz, 1 | 2);
            let ty_max = if sz == 1 { 255u32 } else { 65535u32 };
            let mut max_in = 0u8;
            let mut all_known = true;
            for &v in vals {
                if let Some(&b) = max_bits.get(&v) {
                    max_in = max_in.max(b);
                } else if unsigned_narrow
                    && let Some(&(base, step)) = inc_of.get(&v)
                    && load_slot_of.get(&base) == Some(&slot)
                    && let Some(&ub) = slot_upper_bound.get(&slot)
                    && let Some(max_after) = ub.checked_add(step)
                    && max_after <= ty_max
                {
                    max_in = max_in.max(bits_u64(u64::from(max_after)));
                } else {
                    all_known = false;
                    break;
                }
            }
            if all_known && slot_max_bits.get(&slot).copied() != Some(max_in) {
                slot_max_bits.insert(slot, max_in);
                changed = true;
            }
        }
        for blk in &func.blocks {
            for inst in &blk.insts {
                let mut mb: Option<(ValueId, u8)> = None;
                let mut next: Option<(ValueId, ValExt)> = None;
                match inst {
                    IrInst::ConstInt { dst, val, ty } => {
                        let sz = program.type_size(ty);
                        let mask = match sz {
                            1 => 0xFFu32,
                            2 => 0xFFFFu32,
                            _ => u32::MAX,
                        };
                        let v = (*val as u32) & mask;
                        mb = Some((*dst, bits_u64(u64::from(v))));
                        next = Some((*dst, ValExt::from_const_u32(v, sz)));
                    }
                    IrInst::ConstBool { dst, .. } => {
                        mb = Some((*dst, 1));
                        next = Some((*dst, ValExt::ZeroExt8));
                    }
                    IrInst::LoadPtr { dst, ty, .. } => {
                        let sz = program.type_size(ty);
                        let signed = is_signed_ty(ty);
                        if !signed && matches!(sz, 1 | 2) {
                            mb = Some((*dst, (sz * 8) as u8));
                        }
                        next = Some((*dst, ValExt::from_load(sz, signed)));
                    }
                    IrInst::LoadLocal { dst, slot, ty } => {
                        if !is_slot_in_reg(*slot) {
                            let sz = program.type_size(ty);
                            let signed = is_signed_ty(ty);
                            if !signed && matches!(sz, 1 | 2) {
                                mb = Some((*dst, (sz * 8) as u8));
                            }
                            next = Some((*dst, ValExt::from_load(sz, signed)));
                        } else if let Some(&sb) = slot_max_bits.get(slot) {
                            mb = Some((*dst, sb));
                        } else if let Some(&se) = slot_signed_ext.get(slot) {
                            next = Some((*dst, se));
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::BitAnd,
                        lhs,
                        rhs,
                        ..
                    } => {
                        if let Some(mask) = get_const_u32(*rhs).or_else(|| get_const_u32(*lhs)) {
                            mb = Some((*dst, bits_u64(u64::from(mask))));
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Shr,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if !is_signed_ty(ty) => {
                        let sz = program.type_size(ty);
                        let ty_bits = (sz * 8).min(32) as u8;
                        if let Some(k) = get_const_u32(*rhs) {
                            let sh = (k & (u32::from(ty_bits) - 1)) as u8;
                            let src_b = max_bits.get(lhs).copied().unwrap_or(ty_bits).min(ty_bits);
                            mb = Some((*dst, src_b.saturating_sub(sh)));
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if !is_signed_ty(ty) => {
                        let pair = get_const_u32(*rhs)
                            .map(|c| (*lhs, c))
                            .or_else(|| get_const_u32(*lhs).map(|c| (*rhs, c)));
                        if let Some((x, c)) = pair
                            && let Some(&xb) = max_bits.get(&x)
                            && xb <= 30
                        {
                            let max_v = ((1u64 << xb) - 1).saturating_add(u64::from(c));
                            let sz = program.type_size(ty);
                            let ty_max = (1u64 << ((sz * 8).min(32) as u32)) - 1;
                            if max_v <= ty_max {
                                mb = Some((*dst, bits_u64(max_v)));
                            }
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        let fsz = program.type_size(from_ty);
                        let tsz = program.type_size(to_ty);
                        let signed_from = is_signed_ty(from_ty);
                        if tsz >= fsz {
                            if !signed_from && matches!(fsz, 1 | 2) {
                                let b = max_bits
                                    .get(val)
                                    .copied()
                                    .unwrap_or((fsz * 8) as u8)
                                    .min((fsz * 8) as u8);
                                mb = Some((*dst, b));
                            }
                            next = Some((*dst, ValExt::from_load(fsz, signed_from)));
                        } else {
                            if let Some(&b) = max_bits.get(val) {
                                mb = Some((*dst, b));
                            }
                            next = out.get(val).copied().map(|e| (*dst, e));
                        }
                    }
                    IrInst::Phi { dst, ty, incoming } if !incoming.is_empty() => {
                        let sz = program.type_size(ty);
                        let unsigned_narrow = !is_signed_ty(ty) && matches!(sz, 1 | 2);
                        let ty_max = if sz == 1 { 255u32 } else { 65535u32 };
                        let mut max_in = 0u8;
                        let mut all_known = true;
                        for &(_, v) in incoming {
                            if let Some(&b) = max_bits.get(&v) {
                                max_in = max_in.max(b);
                            } else if unsigned_narrow
                                && let Some(&(base, step)) = inc_of.get(&v)
                                && base == *dst
                                && let Some(&ub) = upper_bound.get(dst)
                                && let Some(max_after) = ub.checked_add(step)
                                && max_after <= ty_max
                            {
                                max_in = max_in.max(bits_u64(u64::from(max_after)));
                            } else {
                                all_known = false;
                                break;
                            }
                        }
                        if all_known {
                            mb = Some((*dst, max_in));
                        }
                    }
                    _ => {}
                }
                if let Some((d, b)) = mb {
                    if max_bits.get(&d).copied() != Some(b) {
                        max_bits.insert(d, b);
                        changed = true;
                    }
                    if b <= 8 {
                        next = Some((d, ValExt::ZeroExt8));
                    } else if b <= 16 && next.is_none() {
                        next = Some((d, ValExt::ZeroExt16));
                    }
                }
                if let Some((d, e)) = next
                    && out.get(&d).copied() != Some(e)
                {
                    out.insert(d, e);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    out
}

/// Collects narrowing `Cast` values (`from_sz > to_sz`, `to_sz in {1, 2}`, non-`Bool`) whose
/// every use in `func` is a sub-word `StorePtr` (or non-canonical `StoreLocal`) of width
/// `<= to_sz`, so sign/zero extension on the cast result is unobservable (#917).
pub fn collect_trunc_store_only_casts(
    program: &IrProgram,
    func: &IrFunction,
    canon_slots: &HashSet<SlotId>,
) -> HashSet<ValueId> {
    let mut cands: HashMap<ValueId, u16> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::Cast {
                dst,
                from_ty,
                to_ty,
                ..
            } = inst
                && !matches!(to_ty, IrType::Bool)
            {
                let from_sz = program.type_size(from_ty);
                let to_sz = program.type_size(to_ty);
                if matches!(to_sz, 1 | 2) && to_sz < from_sz {
                    cands.insert(*dst, to_sz);
                }
            }
        }
    }
    if cands.is_empty() {
        return HashSet::new();
    }
    let mut has_valid_use: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StorePtr { addr, val, ty, .. } => {
                    cands.remove(addr);
                    if let Some(&to_sz) = cands.get(val) {
                        if program.type_size(ty) <= to_sz {
                            has_valid_use.insert(*val);
                        } else {
                            cands.remove(val);
                        }
                    }
                }
                IrInst::StoreLocal { slot, val, ty } => {
                    if let Some(&to_sz) = cands.get(val) {
                        if program.type_size(ty) <= to_sz && !canon_slots.contains(slot) {
                            has_valid_use.insert(*val);
                        } else {
                            cands.remove(val);
                        }
                    }
                }
                _ => {
                    inst.for_each_use(|u| {
                        cands.remove(&u);
                    });
                }
            }
        }
        bb.term.for_each_use(|u| {
            cands.remove(&u);
        });
    }
    cands
        .into_keys()
        .filter(|v| has_valid_use.contains(v))
        .collect()
}

/// Identifies spilled cross-block `LoadLocal` values whose defining `LocalSlot` frame bytes are
/// never physically overwritten while `dst` is live across the function CFG (#923, #926).
///
/// Aliasing `val_loc(fid, dst)` to `slot_loc(fid, slot)` eliminates redundant hot-block
/// slot-to-slot frame copies on every loop iteration.
#[allow(clippy::too_many_arguments)]
pub fn compute_aliased_spilled_loads(
    program: &IrProgram,
    func: &IrFunction,
    slot_addrs: &[u32],
    val_addrs: &HashMap<(u32, ValueId), u32>,
    is_slot_in_reg: impl Fn(SlotId) -> bool,
    is_val_in_reg: impl Fn(ValueId) -> bool,
    is_val_const: impl Fn(ValueId) -> bool,
) -> HashMap<ValueId, SlotId> {
    let mut out = HashMap::new();
    let n_bbs = func.blocks.len();
    if n_bbs < 2 {
        return out;
    }
    let mut addr_taken: HashSet<SlotId> = HashSet::new();
    let mut candidates: Vec<(usize, usize, ValueId, SlotId)> = Vec::new();
    for (bi, blk) in func.blocks.iter().enumerate() {
        for (ii, inst) in blk.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    addr_taken.insert(*slot);
                }
                IrInst::LoadLocal { dst, slot, ty } => {
                    let sz = program.type_size(ty);
                    let slot_sz = func
                        .locals
                        .get(*slot as usize)
                        .map_or(0, |l| program.type_size(&l.ty));
                    if matches!(sz, 1 | 2 | 4)
                        && sz == slot_sz
                        && !is_slot_in_reg(*slot)
                        && !is_val_in_reg(*dst)
                        && !is_val_const(*dst)
                    {
                        candidates.push((bi, ii, *dst, *slot));
                    }
                }
                _ => {}
            }
        }
    }
    if candidates.is_empty() {
        return out;
    }

    let bid_to_bi: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    for (bi, blk) in func.blocks.iter().enumerate() {
        blk.term.for_each_succ(|t| {
            if let Some(&ti) = bid_to_bi.get(&t)
                && !succs[bi].contains(&ti)
            {
                succs[bi].push(ti);
            }
        });
    }

    for (def_bi, def_ii, dst, slot) in candidates {
        if addr_taken.contains(&slot) {
            continue;
        }
        let mut used_in_def_bb = false;
        let mut has_other_bb_use = false;
        let mut has_phi_use = false;
        let mut bb_last_use: Vec<Option<usize>> = vec![None; n_bbs];
        for (bi, blk) in func.blocks.iter().enumerate() {
            for (ii, inst) in blk.insts.iter().enumerate() {
                if inst.uses_val(dst) {
                    if matches!(inst, IrInst::Phi { .. }) {
                        has_phi_use = true;
                    }
                    if bi == def_bi {
                        used_in_def_bb = true;
                    } else {
                        has_other_bb_use = true;
                    }
                    bb_last_use[bi] = Some(ii);
                }
            }
            if blk.term.uses_val(dst) {
                if bi == def_bi {
                    used_in_def_bb = true;
                } else {
                    has_other_bb_use = true;
                }
                bb_last_use[bi] = Some(blk.insts.len());
            }
        }
        if used_in_def_bb || !has_other_bb_use || has_phi_use {
            continue;
        }

        let mut live_in = vec![false; n_bbs];
        let mut live_out = vec![false; n_bbs];
        let mut changed = true;
        while changed {
            changed = false;
            for bi in (0..n_bbs).rev() {
                let lo = succs[bi].iter().any(|&s| live_in[s]);
                let li = if bi == def_bi {
                    false
                } else {
                    bb_last_use[bi].is_some() || lo
                };
                if lo != live_out[bi] || li != live_in[bi] {
                    live_out[bi] = lo;
                    live_in[bi] = li;
                    changed = true;
                }
            }
        }

        let start = slot_addrs[slot as usize];
        let end = start + program.type_size_u32(&func.locals[slot as usize].ty);
        let mut clobbered = false;
        for (bi, blk) in func.blocks.iter().enumerate() {
            let (check_start, check_end) = if bi == def_bi {
                if live_out[bi] {
                    (def_ii + 1, blk.insts.len())
                } else {
                    continue;
                }
            } else if live_in[bi] {
                if live_out[bi] {
                    (0, blk.insts.len())
                } else if let Some(lu) = bb_last_use[bi] {
                    (0, (lu + 1).min(blk.insts.len()))
                } else {
                    continue;
                }
            } else {
                continue;
            };
            for inst in &blk.insts[check_start..check_end] {
                let (addr, size) = if let IrInst::StoreLocal { slot: s, .. } = inst {
                    (
                        slot_addrs[*s as usize],
                        program.type_size_u32(&func.locals[*s as usize].ty),
                    )
                } else if let Some((v, size)) = program.inst_dst_and_size(inst) {
                    (val_addrs[&(func.id, v)], u32::from(size))
                } else {
                    continue;
                };
                if addr < end && start < addr + size {
                    clobbered = true;
                    break;
                }
            }
            if clobbered {
                break;
            }
        }
        if !clobbered {
            out.insert(dst, slot);
        }
    }
    out
}
