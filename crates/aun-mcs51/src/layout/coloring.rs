//! Byte-offset coloring of function-local slots and SSA temporaries.
use aun_ir::*;
use std::collections::{HashMap, HashSet};

/// Intra-function CFG liveness coloring for non-escaped, non-parameter `Data`-eligible
/// `LocalSlot`s (`locals[param_count..]`).
///
/// Parameters (`0..param_count`) keep distinct non-overlapping offsets `0..param_end`
/// because callers copy arguments directly into `slot_loc(callee, 0..param_count)`.
/// Non-parameter scalar locals that are never simultaneously live reuse the same IRAM
/// byte offsets, dramatically shrinking per-function `Data` frames (e.g. AES / USB / BLE).
pub(super) fn color_data_locals(
    program: &IrProgram,
    func: &IrFunction,
    escaped: &[bool],
    demote_non_scalars: bool,
    aliases: &HashMap<ValueId, SlotId>,
) -> (HashMap<SlotId, (bool, u16)>, u16, u16) {
    let n_locals = func.locals.len();
    let n_blocks = func.blocks.len();
    let mut result: HashMap<SlotId, (bool, u16)> = HashMap::new();
    let mut d_off = 0u16;
    let mut x_off = 0u16;

    // Collect any local whose address is taken via `AddrLocal` (even if `escaped_locals()`
    // treats direct LoadPtr/StorePtr as non-escaping): such locals are accessed indirectly
    // and must keep dedicated non-overlapping offsets.
    let mut addr_taken: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                addr_taken.insert(*slot);
            }
        }
    }

    // 1. Place parameters, addr-taken Data locals, and XData locals first.
    let mut colorable_locals: Vec<(usize, SlotId, u16)> = Vec::new();
    for (si, sl) in func.locals.iter().enumerate() {
        let sz = program.type_size(&sl.ty).max(1);
        let esc = escaped.get(si).copied().unwrap_or(false);
        let explicit_xdata = sl.space.as_deref().is_some_and(|sp_name| {
            program.target.as_ref().is_some_and(|t| {
                t.spaces
                    .iter()
                    .any(|sd| sd.name == sp_name && sd.kind == IrAddrSpace::XData)
            })
        });
        let demoted = demote_non_scalars
            && (matches!(sl.ty, IrType::Array { .. } | IrType::Struct(_))
                || (sz >= 4 && si >= func.param_count));
        let is_data_eligible = !explicit_xdata
            && !demoted
            && !esc
            && sz <= 4
            && !matches!(
                sl.ty,
                IrType::Machine(_) | IrType::Pool { .. } | IrType::Queue { .. }
            );
        if !is_data_eligible {
            result.insert(sl.id, (false, x_off));
            x_off += sz;
        } else if si < func.param_count || addr_taken.contains(&sl.id) {
            result.insert(sl.id, (true, d_off));
            d_off += sz;
        } else {
            colorable_locals.push((si, sl.id, sz));
        }
    }

    if colorable_locals.is_empty() || n_blocks == 0 {
        for (_, sid, sz) in colorable_locals {
            result.insert(sid, (true, d_off));
            d_off += sz;
        }
        return (result, d_off, x_off);
    }

    let slot_to_idx: HashMap<SlotId, usize> = func
        .locals
        .iter()
        .enumerate()
        .map(|(i, sl)| (sl.id, i))
        .collect();
    let colorable_set: HashSet<usize> = colorable_locals.iter().map(|&(si, _, _)| si).collect();

    // 2. CFG backward liveness on slot reads and writes for colorable locals.
    let cfg = aun_ir::cfg::Cfg::build(func);
    let bid_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let colorable_idx = |slot: &SlotId| {
        slot_to_idx
            .get(slot)
            .copied()
            .filter(|si| colorable_set.contains(si))
    };
    // A use of an aliased load reads its slot.
    let aliased_idx = |v: ValueId| aliases.get(&v).and_then(colorable_idx);
    let mut use_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut def_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut referenced: HashSet<usize> = HashSet::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut read = |si: usize, defs: &HashSet<usize>| {
            referenced.insert(si);
            if !defs.contains(&si) {
                use_sets[bi].insert(si);
            }
        };
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if let Some(si) = aliased_idx(v) {
                    read(si, &def_sets[bi]);
                }
            });
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(si) = colorable_idx(slot) {
                        read(si, &def_sets[bi]);
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(si) = colorable_idx(slot) {
                        def_sets[bi].insert(si);
                    }
                }
                _ => {}
            }
        }
        bb.term.for_each_use(|v| {
            if let Some(si) = aliased_idx(v) {
                read(si, &def_sets[bi]);
            }
        });
        referenced.extend(&def_sets[bi]);
    }

    let mut live_in: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut live_out: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blocks).rev() {
            let mut new_out = HashSet::new();
            for &succ_bid in cfg.succs(func.blocks[bi].id) {
                if let Some(&succ_idx) = bid_to_idx.get(&succ_bid) {
                    new_out.extend(live_in[succ_idx].iter().copied());
                }
            }
            let mut new_in = use_sets[bi].clone();
            for &s in &new_out {
                if !def_sets[bi].contains(&s) {
                    new_in.insert(s);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
    }

    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n_locals];
    let interfere = |adj: &mut Vec<HashSet<usize>>, si: usize, live: &HashSet<usize>| {
        for &other in live {
            if other != si {
                adj[si].insert(other);
                adj[other].insert(si);
            }
        }
    };
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        bb.term.for_each_use(|v| live.extend(aliased_idx(v)));
        for inst in bb.insts.iter().rev() {
            // Operands interfere with the stored slot so multi-byte copies never overlap.
            inst.for_each_use(|v| live.extend(aliased_idx(v)));
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(si) = colorable_idx(slot) {
                        interfere(&mut adj, si, &live);
                        live.remove(&si);
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(si) = colorable_idx(slot) {
                        interfere(&mut adj, si, &live);
                        live.insert(si);
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Greedy byte-offset packing for referenced colorable locals; dead locals get offset 0.
    let mut sizes = vec![0u16; n_locals];
    let mut active: Vec<(usize, SlotId, u16)> = Vec::new();
    for (si, sid, sz) in colorable_locals {
        sizes[si] = sz;
        if referenced.contains(&si) {
            active.push((si, sid, sz));
        } else {
            result.insert(sid, (true, 0));
        }
    }
    active.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| adj[b.0].len().cmp(&adj[a.0].len()))
            .then_with(|| a.0.cmp(&b.0))
    });
    let mut assigned: HashMap<usize, u16> = HashMap::new();
    let mut max_end = 0u16;
    for (si, sid, sz) in active {
        let mut blocked: Vec<(u16, u16)> = Vec::new();
        for &nbr in &adj[si] {
            if let Some(&n_off) = assigned.get(&nbr) {
                blocked.push((n_off, n_off + sizes[nbr]));
            }
        }
        blocked.sort_unstable();
        let mut off = 0u16;
        for (bs, be) in blocked {
            if off + sz <= bs {
                break;
            }
            if off < be {
                off = be;
            }
        }
        assigned.insert(si, off);
        max_end = max_end.max(off + sz);
        result.insert(sid, (true, d_off + off));
    }

    (result, d_off + max_end, x_off)
}

/// Intra-function SSA liveness interval coloring for `ValueId` slots.
///
/// Computes exact CFG backward liveness (`live_in`/`live_out`) and interference
/// between `ValueId`s, then packs non-interfering `Data` (`<= 4B`) and `XData`
/// (`> 4B`) temporaries into minimal byte offsets so normal functions fit in
/// 128 B IRAM (`Data`) instead of spilling their frames to `XData`.
pub(super) fn color_ssa_values(
    func: &IrFunction,
    vsizes: &[u16],
    d_base_off: u16,
    x_base_off: u16,
) -> (HashMap<ValueId, (bool, u16)>, u16, u16) {
    let n_vals = vsizes.len();
    let n_blocks = func.blocks.len();
    if n_vals == 0 || n_blocks == 0 {
        return (HashMap::new(), d_base_off, x_base_off);
    }

    let cfg = aun_ir::cfg::Cfg::build(func);
    let bid_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut use_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut def_sets: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];

    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|u| {
                let ui = u as usize;
                if ui < n_vals && !def_sets[bi].contains(&ui) {
                    use_sets[bi].insert(ui);
                }
            });
            if let Some(d) = inst.dst() {
                let di = d as usize;
                if di < n_vals {
                    def_sets[bi].insert(di);
                }
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                let vi = v as usize;
                if vi < n_vals && !def_sets[bi].contains(&vi) {
                    use_sets[bi].insert(vi);
                }
            }
            _ => {}
        }
    }

    let mut live_in: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut live_out: Vec<HashSet<usize>> = vec![HashSet::new(); n_blocks];
    let mut changed = true;
    while changed {
        changed = false;
        for bi in (0..n_blocks).rev() {
            let mut new_out = HashSet::new();
            for &succ_bid in cfg.succs(func.blocks[bi].id) {
                if let Some(&succ_idx) = bid_to_idx.get(&succ_bid) {
                    new_out.extend(live_in[succ_idx].iter().copied());
                }
            }
            let mut new_in = use_sets[bi].clone();
            for &v in &new_out {
                if !def_sets[bi].contains(&v) {
                    new_in.insert(v);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
    }

    let mut adj: Vec<HashSet<usize>> = vec![HashSet::new(); n_vals];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out[bi].clone();
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                let vi = v as usize;
                if vi < n_vals {
                    live.insert(vi);
                }
            }
            _ => {}
        }
        for inst in bb.insts.iter().rev() {
            // Mark `dst` as interfering with all operands of `inst` too so multi-byte
            // byte-by-byte ops never suffer partial overlap between dst and src.
            inst.for_each_use(|u| {
                let ui = u as usize;
                if ui < n_vals {
                    live.insert(ui);
                }
            });
            if let Some(d) = inst.dst() {
                let di = d as usize;
                if di < n_vals {
                    for &other in &live {
                        if other != di {
                            adj[di].insert(other);
                            adj[other].insert(di);
                        }
                    }
                    live.remove(&di);
                }
            }
        }
    }

    let pack_space = |candidates: &mut Vec<usize>, base_off: u16| -> (Vec<(usize, u16)>, u16) {
        candidates.sort_by(|&a, &b| {
            vsizes[b]
                .cmp(&vsizes[a])
                .then_with(|| adj[b].len().cmp(&adj[a].len()))
                .then_with(|| a.cmp(&b))
        });
        let mut assigned: HashMap<usize, u16> = HashMap::new();
        let mut max_end = 0u16;
        let mut out = Vec::with_capacity(candidates.len());
        for &v in candidates.iter() {
            let sz = vsizes[v];
            let mut blocked: Vec<(u16, u16)> = Vec::new();
            for &nbr in &adj[v] {
                if let Some(&n_off) = assigned.get(&nbr) {
                    blocked.push((n_off, n_off + vsizes[nbr]));
                }
            }
            blocked.sort_unstable();
            let mut off = 0u16;
            for (bs, be) in blocked {
                if off + sz <= bs {
                    break;
                }
                if off < be {
                    off = be;
                }
            }
            assigned.insert(v, off);
            max_end = max_end.max(off + sz);
            out.push((v, base_off + off));
        }
        (out, base_off + max_end)
    };

    let mut data_vals = Vec::new();
    let mut xdata_vals = Vec::new();
    for (vi, &vsz) in vsizes.iter().enumerate() {
        if vsz == 0 {
            continue;
        }
        if vsz <= 4 {
            data_vals.push(vi);
        } else {
            xdata_vals.push(vi);
        }
    }

    let (d_assigned, d_end) = pack_space(&mut data_vals, d_base_off);
    let (x_assigned, x_end) = pack_space(&mut xdata_vals, x_base_off);

    let mut result = HashMap::with_capacity(d_assigned.len() + x_assigned.len());
    for (v, off) in d_assigned {
        result.insert(v as ValueId, (true, off));
    }
    for (v, off) in x_assigned {
        result.insert(v as ValueId, (false, off));
    }
    (result, d_end, x_end)
}
