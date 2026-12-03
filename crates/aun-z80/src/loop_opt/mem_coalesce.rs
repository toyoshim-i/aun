use super::*;
use aun_ir::cfg::Cfg;
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

/// Coalesces non-loop `IndexAddr`s over sibling array fields of the same static global
/// sharing an immutable index slot and element size (e.g. `SH.x[si]`, `SH.y[si]`,
/// `SH.vx[si]`, `SH.vy[si]`) whose field offsets fit in Z80 `(ix + d)` displacement range
/// into a single base pointer local promoted to `IX` (#196).
pub(super) fn coalesce_sibling_static_index_addrs(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let escaped = func.escaped_locals();
    let mut store_counts = vec![0usize; func.locals.len()];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot, .. } = inst
                && (*slot as usize) < store_counts.len()
            {
                store_counts[*slot as usize] += 1;
            }
        }
    }

    let mut addr_global_of: HashMap<ValueId, u32> = HashMap::new();
    let mut field_addr_of: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    let mut val_idx_slot: HashMap<ValueId, SlotId> = HashMap::new();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    addr_global_of.insert(*dst, *global);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    field_addr_of.insert(*dst, (*base, *byte_offset));
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if (*slot as usize) < store_counts.len()
                        && store_counts[*slot as usize] == 0
                        && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                        && matches!(ty, IrType::Int(IntType::U8 | IntType::U16)) =>
                {
                    val_idx_slot.insert(*dst, *slot);
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                } => {
                    if let Some(&s) = val_idx_slot.get(val) {
                        val_idx_slot.insert(*dst, s);
                    }
                }
                _ => {}
            }
        }
    }

    let global_offset_of = |mut v: ValueId| -> Option<(u32, u16)> {
        let mut off = 0u16;
        loop {
            if let Some(&gid) = addr_global_of.get(&v) {
                return Some((gid, off));
            }
            if let Some(&(inner, foff)) = field_addr_of.get(&v) {
                off = off.checked_add(foff)?;
                v = inner;
            } else {
                return None;
            }
        }
    };

    #[derive(Clone)]
    struct SibSite {
        bid: BlockId,
        bi: usize,
        ii: usize,
        dst: ValueId,
        off: u16,
        len: u16,
        site_id: u16,
    }
    let mut buckets: std::collections::BTreeMap<(u32, SlotId, u16), Vec<SibSite>> =
        std::collections::BTreeMap::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        if in_loop.contains(&bb.id) {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                site_id,
            } = inst
                && *elem_size >= 1
                && let Some((gid, off)) = global_offset_of(*base)
                && let Some(&idx_slot) = val_idx_slot.get(index)
            {
                buckets
                    .entry((gid, idx_slot, *elem_size))
                    .or_default()
                    .push(SibSite {
                        bid: bb.id,
                        bi,
                        ii,
                        dst: *dst,
                        off,
                        len: *len,
                        site_id: *site_id,
                    });
            }
        }
    }

    let u16t = IrType::Int(IntType::U16);
    let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    // Planned per-block rewrites: (bi, ii, replacement_insts) and insertions before an anchor.
    let mut rewrites: HashMap<usize, Vec<(usize, Vec<IrInst>)>> = HashMap::new();
    let mut any_changed = false;

    for ((gid, idx_slot, elem_size), sites) in buckets {
        // Distinct offsets in this bucket.
        let mut distinct_offs: Vec<u16> = sites.iter().map(|s| s.off).collect();
        distinct_offs.sort_unstable();
        distinct_offs.dedup();
        if distinct_offs.len() < 2 {
            continue;
        }
        let max_disp = 127u16.saturating_sub(elem_size.saturating_sub(1));
        let mut clusters: Vec<(u16, Vec<u16>)> = Vec::new();
        for off in distinct_offs {
            if let Some((anchor_off, offs)) = clusters.last_mut()
                && off - *anchor_off <= max_disp
            {
                offs.push(off);
            } else {
                clusters.push((off, vec![off]));
            }
        }
        for (anchor_off, offs) in clusters {
            if offs.len() < 2 {
                continue;
            }
            let csites: Vec<&SibSite> = sites.iter().filter(|s| offs.contains(&s.off)).collect();
            // Pick the earliest site in RPO whose block dominates all sites in the cluster.
            let Some(dom_site) = csites
                .iter()
                .find(|cand| csites.iter().all(|other| cfg.dominates(cand.bid, other.bid)))
                .copied()
            else {
                continue;
            };
            // Among sites in `dom_site.bid`, anchor at the earliest instruction index.
            let anchor_site = csites
                .iter()
                .filter(|s| s.bid == dom_site.bid)
                .min_by_key(|s| s.ii)
                .copied()
                .unwrap();

            let ptr_slot = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id: ptr_slot,
                name: format!("__sib_ptr_{ptr_slot}"),
                ty: u16t.clone(),
                mutable: true,
            });
            let idx_ty = func.locals[idx_slot as usize].ty.clone();

            for s in &csites {
                let mut repl = Vec::new();
                if s.bi == anchor_site.bi && s.ii == anchor_site.ii {
                    let ga = alloc_val();
                    repl.push(IrInst::AddrGlobal { dst: ga, global: gid });
                    let base_v = if anchor_off == 0 {
                        ga
                    } else {
                        let fa = alloc_val();
                        repl.push(IrInst::FieldAddr {
                            dst: fa,
                            base: ga,
                            byte_offset: anchor_off,
                        });
                        fa
                    };
                    let iv = alloc_val();
                    repl.push(IrInst::LoadLocal {
                        dst: iv,
                        slot: idx_slot,
                        ty: idx_ty.clone(),
                    });
                    let pv = alloc_val();
                    repl.push(IrInst::IndexAddr {
                        dst: pv,
                        base: base_v,
                        index: iv,
                        elem_size,
                        len: s.len,
                        site_id: s.site_id,
                    });
                    repl.push(IrInst::StoreLocal {
                        slot: ptr_slot,
                        val: pv,
                        ty: u16t.clone(),
                    });
                }
                let disp = s.off - anchor_off;
                if disp == 0 {
                    repl.push(IrInst::LoadLocal {
                        dst: s.dst,
                        slot: ptr_slot,
                        ty: u16t.clone(),
                    });
                } else {
                    let lv = alloc_val();
                    repl.push(IrInst::LoadLocal {
                        dst: lv,
                        slot: ptr_slot,
                        ty: u16t.clone(),
                    });
                    repl.push(IrInst::FieldAddr {
                        dst: s.dst,
                        base: lv,
                        byte_offset: disp,
                    });
                }
                rewrites.entry(s.bi).or_default().push((s.ii, repl));
            }
            any_changed = true;
        }
    }

    if !any_changed {
        return false;
    }
    for (bi, mut list) in rewrites {
        list.sort_by_key(|(ii, _)| std::cmp::Reverse(*ii));
        for (ii, repl) in list {
            func.blocks[bi].insts.splice(ii..=ii, repl);
        }
    }
    func.next_val = next_val;
    remove_dead_pure_insts(func);
    true
}

/// Coalesces contiguous runs of non-volatile zero stores (`0u8`, `0i8`, `false`, `0u16`, `0i16`)
/// into adjacent struct fields on the same base pointer into a single `IrInst::MemSet` (>= 6 bytes).
pub fn coalesce_zero_field_stores(func: &mut IrFunction) -> bool {
    let mut changed = false;
    let mut next_val = func.next_val;
    let param_count = func.param_count;
    let mut ref_param_loads: HashSet<ValueId> = HashSet::new();
    let mut ref_param_addrs: HashSet<ValueId> = HashSet::new();
    for _ in 0..3 {
        let prev = ref_param_loads.len() + ref_param_addrs.len();
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. }
                        if (*slot as usize) < param_count
                            && matches!(func.locals[*slot as usize].ty, IrType::Ref { .. }) =>
                    {
                        ref_param_loads.insert(*dst);
                    }
                    IrInst::AddrLocal { dst, slot }
                        if (*slot as usize) < param_count
                            && matches!(func.locals[*slot as usize].ty, IrType::Ref { .. }) =>
                    {
                        ref_param_addrs.insert(*dst);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if ref_param_addrs.contains(addr) => {
                        ref_param_loads.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if ref_param_loads.contains(base) => {
                        ref_param_loads.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if ref_param_loads.len() + ref_param_addrs.len() == prev {
            break;
        }
    }

    for bb in &mut func.blocks {
        let mut field_base_off: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        let mut zero_consts: HashSet<ValueId> = HashSet::new();

        #[derive(Clone, Copy)]
        struct ZeroStoreRec {
            inst_idx: usize,
            root_base: ValueId,
            off: u16,
            size: u16,
        }

        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val: 0, .. } | IrInst::ConstBool { dst, val: false } => {
                    zero_consts.insert(*dst);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(root, base_off)) = field_base_off.get(base) {
                        if let Some(tot) = base_off.checked_add(*byte_offset) {
                            field_base_off.insert(*dst, (root, tot));
                        }
                    } else {
                        field_base_off.insert(*dst, (*base, *byte_offset));
                    }
                }
                _ => {}
            }
        }

        let mut runs: Vec<Vec<ZeroStoreRec>> = Vec::new();
        let mut cur_run: Vec<ZeroStoreRec> = Vec::new();

        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::FieldAddr { .. } => {}
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } if zero_consts.contains(val) => {
                    let w: u16 = match ty {
                        IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => 1,
                        IrType::Int(IntType::U16 | IntType::I16) => 2,
                        _ => 0,
                    };
                    if w > 0 {
                        let (root_base, off) =
                            field_base_off.get(addr).copied().unwrap_or((*addr, 0));
                        if cur_run
                            .last()
                            .is_some_and(|prev| prev.root_base != root_base)
                        {
                            runs.push(std::mem::take(&mut cur_run));
                        }
                        cur_run.push(ZeroStoreRec {
                            inst_idx: ii,
                            root_base,
                            off,
                            size: w,
                        });
                    } else if !cur_run.is_empty() {
                        runs.push(std::mem::take(&mut cur_run));
                    }
                }
                _ => {
                    if !cur_run.is_empty() {
                        runs.push(std::mem::take(&mut cur_run));
                    }
                }
            }
        }
        if !cur_run.is_empty() {
            runs.push(cur_run);
        }

        // Split any run that isn't strictly contiguous or has duplicates, and apply valid >= 6B runs
        // from right to left so instruction indices remain stable while splicing.
        let mut splices: Vec<(Vec<usize>, usize, ValueId, u16, u16)> = Vec::new();
        for run in runs {
            if run.len() < 3 {
                continue;
            }
            let root = run[0].root_base;
            let mut sorted = run;
            sorted.sort_by_key(|r| r.off);
            let mut valid = true;
            let mut cursor = sorted[0].off;
            for r in &sorted {
                if r.off != cursor {
                    valid = false;
                    break;
                }
                let Some(next) = cursor.checked_add(r.size) else {
                    valid = false;
                    break;
                };
                cursor = next;
            }
            let start_off = sorted[0].off;
            let total_bytes = cursor.saturating_sub(start_off);
            let min_bytes = if ref_param_loads.contains(&root) { 12 } else { 6 };
            if !valid || total_bytes < min_bytes {
                continue;
            }
            let mut idxs: Vec<usize> = sorted.iter().map(|r| r.inst_idx).collect();
            idxs.sort_unstable();
            let emit_after = *idxs.last().unwrap();
            splices.push((idxs, emit_after, root, start_off, total_bytes));
        }

        if splices.is_empty() {
            continue;
        }
        let drop_set: HashSet<usize> = splices.iter().flat_map(|s| s.0.iter().copied()).collect();
        let mut insert_at: HashMap<usize, Vec<IrInst>> = HashMap::new();
        let u8t = IrType::Int(IntType::U8);
        for (_, anchor, root, start_off, total_bytes) in splices {
            let mut seq = Vec::new();
            let dst_addr = if start_off == 0 {
                root
            } else {
                let fa_v = next_val;
                next_val += 1;
                seq.push(IrInst::FieldAddr {
                    dst: fa_v,
                    base: root,
                    byte_offset: start_off,
                });
                fa_v
            };
            let zero_v = next_val;
            next_val += 1;
            seq.push(IrInst::ConstInt {
                dst: zero_v,
                ty: u8t.clone(),
                val: 0,
            });
            seq.push(IrInst::MemSet {
                dst_addr,
                val: zero_v,
                len: total_bytes,
            });
            insert_at.entry(anchor).or_default().extend(seq);
        }

        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for (ii, inst) in bb.insts.iter().enumerate() {
            if !drop_set.contains(&ii) {
                new_insts.push(inst.clone());
            }
            if let Some(seq) = insert_at.remove(&ii) {
                new_insts.extend(seq);
            }
        }
        bb.insts = new_insts;
        changed = true;
    }

    func.next_val = next_val;
    if changed {
        remove_dead_pure_insts(func);
    }
    if coalesce_struct_init_spans(func) {
        changed = true;
    }
    changed
}

/// Lowers contiguous struct-initialization spans containing interleaved zero and non-zero
/// `StorePtr`s into a leading `IrInst::MemSet(..., 0, span_len)` followed by only the non-zero
/// stores. Soundness requires every byte in the span to be written before any read/alias, and
/// no non-zero write to be later overwritten by a zero write within the same window.
pub(super) fn coalesce_struct_init_spans(func: &mut IrFunction) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum ByteState {
        Uncovered,
        Zero,
        NonZero,
        Conflict,
    }

    #[derive(Clone, Copy)]
    struct SpanStore {
        inst_idx: usize,
        off: u16,
        size: u16,
        is_zero: bool,
    }

    let mut changed = false;
    let mut next_val = func.next_val;
    let escaped = collect_escaped_slots(func);
    let is_escaped = |s: SlotId| (s as usize) < escaped.len() && escaped[s as usize];
    let u8t = IrType::Int(IntType::U8);

    let mut zero_consts: HashSet<ValueId> = HashSet::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::ConstInt { dst, val: 0, .. }
            | IrInst::ConstBool { dst, val: false } = inst
            {
                zero_consts.insert(*dst);
            }
        }
    }

    let mut ref_param_slots: HashSet<SlotId> = HashSet::new();
    let mut addr_local_map: HashMap<ValueId, SlotId> = HashMap::new();
    for (si, loc) in func.locals.iter().enumerate() {
        if si < func.param_count && matches!(loc.ty, IrType::Ref { .. }) {
            ref_param_slots.insert(si as SlotId);
        }
    }
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::AddrLocal { dst, slot } = inst {
                addr_local_map.insert(*dst, *slot);
            }
        }
    }
    for b in &func.blocks {
        for inst in &b.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    ref_param_slots.remove(slot);
                }
                IrInst::StorePtr { addr, .. } => {
                    if let Some(&slot) = addr_local_map.get(addr) {
                        ref_param_slots.remove(&slot);
                    }
                }
                _ => {}
            }
        }
    }
    let mut ref_param_loads: HashMap<ValueId, (SlotId, ValueId)> = HashMap::new();
    for b in &func.blocks {
        for inst in &b.insts {
            if let IrInst::LoadPtr {
                dst,
                addr,
                ty: IrType::Ref { .. },
                volatile: false,
            } = inst
                && let Some(&slot) = addr_local_map.get(addr)
                && ref_param_slots.contains(&slot)
            {
                ref_param_loads.insert(*dst, (slot, *addr));
            }
        }
    }

    for bb in &mut func.blocks {
        let mut field_base_off: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        for inst in &bb.insts {
            if let IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } = inst
            {
                if let Some(&(root, base_off)) = field_base_off.get(base) {
                    if let Some(tot) = base_off.checked_add(*byte_offset) {
                        field_base_off.insert(*dst, (root, tot));
                    }
                } else {
                    field_base_off.insert(*dst, (*base, *byte_offset));
                }
            }
        }

        // Partition into alias-free windows of stores sharing one `root_base`.
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum RootKey {
            Val(ValueId),
            RefSlot(SlotId, ValueId),
        }
        let mut windows: Vec<(RootKey, ValueId, Vec<SpanStore>)> = Vec::new();
        let mut cur_key: Option<RootKey> = None;
        let mut cur_root_val: ValueId = 0;
        let mut cur_stores: Vec<SpanStore> = Vec::new();

        for (ii, inst) in bb.insts.iter().enumerate() {
            let allowed_non_store = match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::FixedInt { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrFn { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::Cast { .. } => true,
                IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } => {
                    !is_escaped(*slot)
                }
                IrInst::LoadPtr { dst, .. } => ref_param_loads.contains_key(dst),
                IrInst::UnOp { mode, .. } => *mode != ArithMode::Checked,
                IrInst::BinOp { op, mode, .. } => {
                    *mode != ArithMode::Checked && !matches!(op, IrBinOp::Div | IrBinOp::Rem)
                }
                _ => false,
            };
            if allowed_non_store {
                continue;
            }
            if let IrInst::MemSet { dst_addr, val, len } = inst
                && *len > 0
                && zero_consts.contains(val)
            {
                let (root_base, off) = field_base_off
                    .get(dst_addr)
                    .copied()
                    .unwrap_or((*dst_addr, 0));
                let rkey = match ref_param_loads.get(&root_base) {
                    Some(&(slot, al)) => RootKey::RefSlot(slot, al),
                    None => RootKey::Val(root_base),
                };
                if cur_key.is_some_and(|k| k != rkey) && !cur_stores.is_empty() {
                    windows.push((
                        cur_key.unwrap(),
                        cur_root_val,
                        std::mem::take(&mut cur_stores),
                    ));
                }
                if cur_key != Some(rkey) {
                    cur_key = Some(rkey);
                    cur_root_val = root_base;
                }
                cur_stores.push(SpanStore {
                    inst_idx: ii,
                    off,
                    size: *len,
                    is_zero: true,
                });
                continue;
            }
            if let IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile: false,
            } = inst
            {
                let w: u16 = match ty {
                    IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => 1,
                    IrType::Int(IntType::U16 | IntType::I16) => 2,
                    IrType::Int(IntType::U32 | IntType::I32) => 4,
                    _ => 0,
                };
                if w > 0 {
                    let (root_base, off) =
                        field_base_off.get(addr).copied().unwrap_or((*addr, 0));
                    let rkey = match ref_param_loads.get(&root_base) {
                        Some(&(slot, al)) => RootKey::RefSlot(slot, al),
                        None => RootKey::Val(root_base),
                    };
                    if cur_key.is_some_and(|k| k != rkey) && !cur_stores.is_empty() {
                        windows.push((
                            cur_key.unwrap(),
                            cur_root_val,
                            std::mem::take(&mut cur_stores),
                        ));
                    }
                    if cur_key != Some(rkey) {
                        cur_key = Some(rkey);
                        cur_root_val = root_base;
                    }
                    cur_stores.push(SpanStore {
                        inst_idx: ii,
                        off,
                        size: w,
                        is_zero: zero_consts.contains(val),
                    });
                    continue;
                }
            }
            if !cur_stores.is_empty() {
                windows.push((
                    cur_key.unwrap(),
                    cur_root_val,
                    std::mem::take(&mut cur_stores),
                ));
            }
            cur_key = None;
        }
        if !cur_stores.is_empty() {
            windows.push((cur_key.unwrap(), cur_root_val, cur_stores));
        }

        let mut drop_set: HashSet<usize> = HashSet::new();
        let mut insert_before: HashMap<usize, Vec<IrInst>> = HashMap::new();

        for (rkey, _root, stores) in windows {
            if stores.iter().filter(|s| s.is_zero).count() < 4 {
                continue;
            }
            let Some(max_end) = stores
                .iter()
                .filter_map(|s| s.off.checked_add(s.size))
                .max()
            else {
                continue;
            };
            if max_end == 0 || max_end > 256 {
                continue;
            }
            let mut bytes = vec![ByteState::Uncovered; max_end as usize];
            for s in &stores {
                let end = (s.off + s.size) as usize;
                if end > bytes.len() {
                    continue;
                }
                for b in &mut bytes[s.off as usize..end] {
                    if s.is_zero {
                        *b = match *b {
                            ByteState::NonZero | ByteState::Conflict => ByteState::Conflict,
                            ByteState::Uncovered | ByteState::Zero => ByteState::Zero,
                        };
                    } else if *b != ByteState::Conflict {
                        *b = ByteState::NonZero;
                    }
                }
            }

            let mut pos = 0usize;
            while pos < bytes.len() {
                if !matches!(bytes[pos], ByteState::Zero | ByteState::NonZero) {
                    pos += 1;
                    continue;
                }
                let start = pos;
                while pos < bytes.len() && matches!(bytes[pos], ByteState::Zero | ByteState::NonZero)
                {
                    pos += 1;
                }
                let end = pos;
                let zero_bytes = bytes[start..end]
                    .iter()
                    .filter(|&&b| b == ByteState::Zero)
                    .count();
                let in_span: Vec<&SpanStore> = stores
                    .iter()
                    .filter(|s| (s.off as usize) >= start && ((s.off + s.size) as usize) <= end)
                    .collect();
                let zero_stores: Vec<&SpanStore> =
                    in_span.iter().copied().filter(|s| s.is_zero).collect();
                let est_saved: usize = zero_stores
                    .iter()
                    .map(|s| match s.size {
                        1 => 3,
                        2 => 5,
                        _ => 9,
                    })
                    .sum();
                if zero_stores.len() < 4 || zero_bytes < 8 || est_saved < 18 {
                    continue;
                }
                let Some(first_idx) = in_span.iter().map(|s| s.inst_idx).min() else {
                    continue;
                };
                for s in zero_stores {
                    drop_set.insert(s.inst_idx);
                }
                let start_u16 = start as u16;
                let len_u16 = (end - start) as u16;
                let mut seq = Vec::new();
                let base_val = match rkey {
                    RootKey::Val(v) => v,
                    RootKey::RefSlot(slot, al) => {
                        let lv = next_val;
                        next_val += 1;
                        seq.push(IrInst::LoadPtr {
                            dst: lv,
                            addr: al,
                            ty: func.locals[slot as usize].ty.clone(),
                            volatile: false,
                        });
                        lv
                    }
                };
                let dst_addr = if start_u16 == 0 {
                    base_val
                } else {
                    let fa_v = next_val;
                    next_val += 1;
                    seq.push(IrInst::FieldAddr {
                        dst: fa_v,
                        base: base_val,
                        byte_offset: start_u16,
                    });
                    fa_v
                };
                let zero_v = next_val;
                next_val += 1;
                seq.push(IrInst::ConstInt {
                    dst: zero_v,
                    ty: u8t.clone(),
                    val: 0,
                });
                seq.push(IrInst::MemSet {
                    dst_addr,
                    val: zero_v,
                    len: len_u16,
                });
                insert_before.entry(first_idx).or_default().extend(seq);
            }
        }

        if drop_set.is_empty() {
            continue;
        }
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let Some(seq) = insert_before.remove(&ii) {
                new_insts.extend(seq);
            }
            if !drop_set.contains(&ii) {
                new_insts.push(inst.clone());
            }
        }
        bb.insts = new_insts;
        changed = true;
    }

    func.next_val = next_val;
    if changed {
        remove_dead_pure_insts(func);
        // Also drop `StoreLocal`s to non-escaped slots that now have zero `LoadLocal`s.
        let mut loaded_slots: HashSet<SlotId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::LoadLocal { slot, .. } = inst {
                    loaded_slots.insert(*slot);
                }
            }
        }
        for bb in &mut func.blocks {
            bb.insts.retain(|inst| {
                !matches!(
                    inst,
                    IrInst::StoreLocal { slot, .. } if !is_escaped(*slot) && !loaded_slots.contains(slot)
                )
            });
        }
        remove_dead_pure_insts(func);
    }
    changed
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum BaseRoot {
    Global(u32, u32),
    RomGlobal(u32, u32),
    Fixed(u32),
    Local(SlotId, u32),
    Slot(SlotId, u32),
    Val(ValueId, u32),
    Unknown,
}

pub(super) fn resolve_base_root(
    defs: &HashMap<ValueId, IrInst>,
    globals: &[IrGlobal],
    consts: &HashMap<ValueId, i64>,
    mut v: ValueId,
) -> BaseRoot {
    let mut off = 0u32;
    for _ in 0..8 {
        match defs.get(&v) {
            Some(IrInst::AddrGlobal { global, .. }) => {
                if globals.get(*global as usize).is_some_and(|g| g.in_rom) {
                    return BaseRoot::RomGlobal(*global, off);
                }
                if let Some(fa) = globals.get(*global as usize).and_then(|g| g.fixed_addr) {
                    return BaseRoot::Fixed((fa as u32).saturating_add(off));
                }
                return BaseRoot::Global(*global, off);
            }
            Some(IrInst::AddrLocal { slot, .. }) => return BaseRoot::Local(*slot, off),
            Some(IrInst::ConstInt { val, .. }) => {
                return BaseRoot::Fixed(((*val as u16) as u32).saturating_add(off));
            }
            Some(IrInst::FieldAddr {
                base, byte_offset, ..
            }) => {
                off = off.saturating_add(*byte_offset as u32);
                v = *base;
            }
            Some(IrInst::Cast {
                val,
                from_ty,
                to_ty,
                ..
            }) if matches!(
                from_ty,
                IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
            ) && matches!(
                to_ty,
                IrType::Int(IntType::U16 | IntType::I16) | IrType::Ref { .. }
            ) =>
            {
                v = *val;
            }
            Some(IrInst::BinOp {
                op: IrBinOp::Add,
                lhs,
                rhs,
                ..
            }) => {
                if let Some(&c) = consts.get(rhs) {
                    off = off.saturating_add((c as u16) as u32);
                    v = *lhs;
                } else if let Some(&c) = consts.get(lhs) {
                    off = off.saturating_add((c as u16) as u32);
                    v = *rhs;
                } else {
                    return BaseRoot::Val(v, off);
                }
            }
            Some(IrInst::LoadLocal { slot, .. }) => return BaseRoot::Slot(*slot, off),
            _ => return BaseRoot::Val(v, off),
        }
    }
    BaseRoot::Unknown
}

pub(super) fn non_overlapping_bases(
    defs: &HashMap<ValueId, IrInst>,
    globals: &[IrGlobal],
    consts: &HashMap<ValueId, i64>,
    src_base: ValueId,
    dst_base: ValueId,
    len: u16,
) -> bool {
    let n = len as u32;
    let r_src = resolve_base_root(defs, globals, consts, src_base);
    let r_dst = resolve_base_root(defs, globals, consts, dst_base);
    match (r_src, r_dst) {
        (BaseRoot::RomGlobal(..), _) => true,
        (BaseRoot::Global(g1, o1), BaseRoot::Global(g2, o2)) if g1 == g2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Local(s1, o1), BaseRoot::Local(s2, o2)) if s1 == s2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Fixed(a1), BaseRoot::Fixed(a2)) => a1 + n <= a2 || a2 + n <= a1,
        (BaseRoot::Slot(s1, o1), BaseRoot::Slot(s2, o2)) if s1 == s2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Val(v1, o1), BaseRoot::Val(v2, o2)) if v1 == v2 => {
            o1 + n <= o2 || o2 + n <= o1
        }
        (BaseRoot::Unknown, _) | (_, BaseRoot::Unknown) => false,
        _ => true,
    }
}

/// Lowers simple constant-trip counted byte fill/copy loops (`for i in 0..N`) directly into
/// `IrInst::MemSet` / `IrInst::MemCopy` (`LDIR`) before loop strength reduction/rotation.
pub fn lower_memset_memcpy_loops(func: &mut IrFunction, is_release: bool) -> bool {
    lower_memset_memcpy_loops_with_globals(func, &[], is_release)
}

/// Same as `lower_memset_memcpy_loops`, using `globals` metadata (`in_rom`, `fixed_addr`)
/// to validate aliasing for `mem_write_u8` / `mem_read_u8` copy loops.
pub fn lower_memset_memcpy_loops_with_globals(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    is_release: bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut any_changed = false;
    let mut processed_headers: HashSet<BlockId> = HashSet::new();

    loop {
        let cfg = Cfg::build(func);
        let Some(entry_id) = cfg.entry_block() else {
            break;
        };
        let mut by_header: HashMap<BlockId, (Vec<BlockId>, BTreeSet<BlockId>)> = HashMap::new();
        for lp in cfg.natural_loops() {
            let entry = by_header
                .entry(lp.header)
                .or_insert_with(|| (Vec::new(), BTreeSet::new()));
            entry.0.push(lp.latch);
            entry.1.extend(&lp.body);
        }
        let mut loops: Vec<(BlockId, BlockId, BTreeSet<BlockId>)> = by_header
            .into_iter()
            .filter_map(|(h, (latches, body))| {
                (h != entry_id
                    && latches.len() == 1
                    && body.len() == 2
                    && latches[0] != h
                    && !processed_headers.contains(&h))
                .then_some((h, latches[0], body))
            })
            .collect();
        loops.sort_by_key(|(h, _, _)| *h);
        let Some((header, body_id, body)) = loops.into_iter().next() else {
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
        let bb_idx_map: HashMap<BlockId, usize> =
            func.blocks.iter().enumerate().map(|(i, b)| (b.id, i)).collect();
        let (Some(&pre_idx), Some(&hdr_idx), Some(&body_idx)) = (
            bb_idx_map.get(&preheader_id),
            bb_idx_map.get(&header),
            bb_idx_map.get(&body_id),
        ) else {
            continue;
        };
        if !matches!(func.blocks[pre_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[hdr_idx].term
        else {
            continue;
        };
        if then_bb != body_id || body.contains(&else_bb) {
            continue;
        }
        if !matches!(func.blocks[body_idx].term, Terminator::Goto(t) if t == header) {
            continue;
        }
        let exit_bb = else_bb;

        let hdr_pure = func.blocks[hdr_idx].insts.iter().all(|inst| {
            matches!(
                inst,
                IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::LoadLocal { .. }
                    | IrInst::Cast { .. }
                    | IrInst::BinOp {
                        op: IrBinOp::Lt | IrBinOp::Le,
                        ..
                    }
            )
        });
        if !hdr_pure {
            continue;
        }

        let escaped = func.escaped_locals();
        let mut consts: HashMap<ValueId, i64> = HashMap::new();
        let mut all_defs: HashMap<ValueId, IrInst> = HashMap::new();
        let mut def_bb: HashMap<ValueId, BlockId> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let Some(d) = inst.dst() {
                    all_defs.insert(d, inst.clone());
                    def_bb.insert(d, bb.id);
                }
                if let IrInst::ConstInt { dst, val, .. } = inst {
                    consts.insert(*dst, *val);
                }
            }
        }

        // Verify no value defined inside `header` or `body_id` is used outside the loop.
        let mut loop_defs: HashSet<ValueId> = HashSet::new();
        for &bid in &[header, body_id] {
            for inst in &func.blocks[bb_idx_map[&bid]].insts {
                if let Some(d) = inst.dst() {
                    loop_defs.insert(d);
                }
            }
        }
        let mut used_outside = false;
        for bb in &func.blocks {
            if body.contains(&bb.id) {
                continue;
            }
            for inst in &bb.insts {
                inst.for_each_use(|v| {
                    if loop_defs.contains(&v) {
                        used_outside = true;
                    }
                });
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && loop_defs.contains(&v)
            {
                used_outside = true;
            }
        }
        if used_outside {
            continue;
        }

        // Extract counted header: `iv < N` / `iv <= N - 1` starting at `0`.
        let mut hdr_loads: HashMap<ValueId, SlotId> = HashMap::new();
        let mut hdr_defs: HashSet<ValueId> = HashSet::new();
        for inst in &func.blocks[hdr_idx].insts {
            if let Some(d) = inst.dst() {
                hdr_defs.insert(d);
            }
            if let IrInst::LoadLocal { dst, slot, .. } = inst {
                hdr_loads.insert(*dst, *slot);
            }
        }
        let Some(IrInst::BinOp {
            dst: cmp_dst,
            op: cmp_op @ (IrBinOp::Lt | IrBinOp::Le),
            ty: IrType::Int(iv_it @ (IntType::U8 | IntType::U16)),
            lhs,
            rhs,
            ..
        }) = func.blocks[hdr_idx].insts.last()
        else {
            continue;
        };
        if *cmp_dst != cond {
            continue;
        }
        let Some(&iv_slot) = hdr_loads.get(lhs) else {
            continue;
        };
        if (iv_slot as usize) >= escaped.len() || escaped[iv_slot as usize] {
            continue;
        }
        let Some(bound) = consts.get(rhs).copied() else {
            continue;
        };
        let Some(trip_count) = (if *cmp_op == IrBinOp::Lt {
            Some(bound)
        } else {
            bound.checked_add(1)
        }) else {
            continue;
        };
        let max_n = if *iv_it == IntType::U8 { 255 } else { 0xFFFF };
        if !(2..=max_n).contains(&trip_count) {
            continue;
        }
        if find_loop_iv_init(func, &cfg, preheader_id, iv_slot, &consts) != Some(0) {
            continue;
        }

        // Validate `body_bb` instructions: pure address arithmetic, optional single non-volatile
        // LoadPtr(u8), one StorePtr(u8, non-volatile), and one `iv = iv + 1` update.
        let body_bb = &func.blocks[body_idx];
        let mut has_disallowed = false;
        let mut store_locals: Vec<(usize, SlotId, ValueId)> = Vec::new();
        let mut store_ptrs: Vec<(usize, ValueId, ValueId)> = Vec::new();
        let mut load_ptrs: Vec<usize> = Vec::new();
        let mut body_inst_by_dst: HashMap<ValueId, (usize, IrInst)> = HashMap::new();

        for (ii, inst) in body_bb.insts.iter().enumerate() {
            if let Some(d) = inst.dst() {
                body_inst_by_dst.insert(d, (ii, inst.clone()));
            }
            match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::LoadLocal { .. }
                | IrInst::AddrGlobal { .. }
                | IrInst::AddrLocal { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::SlicePtr { .. }
                | IrInst::SliceLen { .. }
                | IrInst::Cast { .. }
                | IrInst::UnOp { .. }
                | IrInst::BinOp { .. } => {}
                IrInst::IndexAddr { elem_size, len, .. } => {
                    if *elem_size != 1 || (!is_release && *len > 0 && trip_count > *len as i64) {
                        has_disallowed = true;
                        break;
                    }
                }
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile,
                    ..
                } => {
                    let is_ref_param_reload = !*volatile
                        && matches!(ty, IrType::Ref { .. })
                        && matches!(
                            all_defs.get(addr),
                            Some(IrInst::AddrLocal { slot, .. }) if (*slot as usize) < func.param_count
                        );
                    if is_ref_param_reload {
                        // Pure reload of an immutable Ref parameter slot (not an array element read).
                    } else if *volatile
                        || !matches!(
                            ty,
                            IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                        )
                    {
                        has_disallowed = true;
                        break;
                    } else {
                        load_ptrs.push(ii);
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    store_locals.push((ii, *slot, *val));
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile,
                } => {
                    if *volatile
                        || !matches!(
                            ty,
                            IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool
                        )
                    {
                        has_disallowed = true;
                        break;
                    }
                    store_ptrs.push((ii, *addr, *val));
                }
                _ => {
                    has_disallowed = true;
                    break;
                }
            }
        }
        if has_disallowed
            || store_locals.len() != 1
            || store_ptrs.is_empty()
            || load_ptrs.len() > 1
            || (!load_ptrs.is_empty() && store_ptrs.len() != 1)
            || store_ptrs.len() > 4
        {
            continue;
        }
        let (_, sl_slot, sl_val) = store_locals[0];
        if sl_slot != iv_slot {
            continue;
        }
        let iv_step_ok = matches!(
            body_inst_by_dst.get(&sl_val),
            Some((_, IrInst::BinOp { op: IrBinOp::Add, lhs, rhs, .. }))
                if (matches!(body_inst_by_dst.get(lhs), Some((_, IrInst::LoadLocal { slot, .. })) if *slot == iv_slot)
                    && consts.get(rhs) == Some(&1))
                || (matches!(body_inst_by_dst.get(rhs), Some((_, IrInst::LoadLocal { slot, .. })) if *slot == iv_slot)
                    && consts.get(lhs) == Some(&1))
        );
        if !iv_step_ok {
            continue;
        }

        let is_iv_index = |idx_v: ValueId| -> bool {
            let mut cur = idx_v;
            if let Some((_, IrInst::Cast {
                val,
                from_ty: IrType::Int(IntType::U8),
                to_ty: IrType::Int(IntType::U16),
                ..
            })) = body_inst_by_dst.get(&cur)
            {
                cur = *val;
            }
            matches!(
                body_inst_by_dst.get(&cur),
                Some((_, IrInst::LoadLocal { slot, .. })) if *slot == iv_slot
            )
        };

        let extract_byte_indexed_base = |addr_v: ValueId| -> Option<(ValueId, Option<ValueId>)> {
            match body_inst_by_dst.get(&addr_v) {
                Some((
                    _,
                    IrInst::IndexAddr {
                        base,
                        index,
                        elem_size: 1,
                        ..
                    },
                )) if is_iv_index(*index) => Some((*base, None)),
                Some((
                    _,
                    IrInst::BinOp {
                        op: IrBinOp::Add,
                        mode,
                        ty: IrType::Int(IntType::U16),
                        lhs,
                        rhs,
                        ..
                    },
                )) if *mode != ArithMode::Saturating => {
                    if is_iv_index(*rhs) {
                        Some((*lhs, None))
                    } else if is_iv_index(*lhs) {
                        Some((*rhs, None))
                    } else {
                        let match_inner = |cand: ValueId| -> Option<ValueId> {
                            if let Some((
                                _,
                                IrInst::BinOp {
                                    op: IrBinOp::Add,
                                    mode: m2,
                                    ty: IrType::Int(IntType::U16),
                                    lhs: l2,
                                    rhs: r2,
                                    ..
                                },
                            )) = body_inst_by_dst.get(&cand)
                                && *m2 != ArithMode::Saturating
                            {
                                if is_iv_index(*r2) {
                                    return Some(*l2);
                                }
                                if is_iv_index(*l2) {
                                    return Some(*r2);
                                }
                            }
                            None
                        };
                        if let Some(k) = match_inner(*rhs) {
                            Some((*lhs, Some(k)))
                        } else {
                            match_inner(*lhs).map(|k| (*rhs, Some(k)))
                        }
                    }
                }
                _ => None,
            }
        };

        // Check whether `v` is loop-invariant and gather any `body_bb` helper instructions needed
        // to rematerialize `v` in `header`.
        fn can_materialize_in_header(
            v: ValueId,
            body_id: BlockId,
            iv_slot: SlotId,
            escaped: &[bool],
            hdr_defs: &HashSet<ValueId>,
            def_bb: &HashMap<ValueId, BlockId>,
            body_inst_by_dst: &HashMap<ValueId, (usize, IrInst)>,
            needed: &mut BTreeSet<usize>,
        ) -> bool {
            if hdr_defs.contains(&v) {
                return false;
            }
            if def_bb.get(&v).copied() != Some(body_id) {
                return true;
            }
            let Some((ii, inst)) = body_inst_by_dst.get(&v) else {
                return false;
            };
            let ok = match inst {
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::AddrGlobal { .. } => true,
                IrInst::AddrLocal { slot, .. } => *slot != iv_slot,
                IrInst::LoadLocal { slot, .. } => {
                    *slot != iv_slot && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                }
                IrInst::LoadPtr {
                    addr,
                    ty: IrType::Ref { .. },
                    volatile: false,
                    ..
                } => can_materialize_in_header(
                    *addr,
                    body_id,
                    iv_slot,
                    escaped,
                    hdr_defs,
                    def_bb,
                    body_inst_by_dst,
                    needed,
                ),
                IrInst::FieldAddr { base, .. } => can_materialize_in_header(
                    *base,
                    body_id,
                    iv_slot,
                    escaped,
                    hdr_defs,
                    def_bb,
                    body_inst_by_dst,
                    needed,
                ),
                IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => {
                    can_materialize_in_header(
                        *slice,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    )
                }
                IrInst::Cast { val, .. } => can_materialize_in_header(
                    *val,
                    body_id,
                    iv_slot,
                    escaped,
                    hdr_defs,
                    def_bb,
                    body_inst_by_dst,
                    needed,
                ),
                IrInst::UnOp { mode, val, .. } if *mode != ArithMode::Saturating => {
                    can_materialize_in_header(
                        *val,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    )
                }
                IrInst::BinOp {
                    op,
                    mode,
                    lhs,
                    rhs,
                    ..
                } if !matches!(op, IrBinOp::Div | IrBinOp::Rem)
                    && *mode != ArithMode::Saturating =>
                {
                    can_materialize_in_header(
                        *lhs,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    ) && can_materialize_in_header(
                        *rhs,
                        body_id,
                        iv_slot,
                        escaped,
                        hdr_defs,
                        def_bb,
                        body_inst_by_dst,
                        needed,
                    )
                }
                _ => false,
            };
            if ok {
                needed.insert(*ii);
            }
            ok
        }

        let mut needed_body_insts: BTreeSet<usize> = BTreeSet::new();
        enum BulkKind {
            Copy {
                dst_base: ValueId,
                dst_extra_off: Option<ValueId>,
                src_base: ValueId,
                src_extra_off: Option<ValueId>,
            },
            Set {
                dst_base: ValueId,
                dst_extra_off: Option<ValueId>,
                val: ValueId,
            },
        }
        let mut bulk_items: Vec<BulkKind> = Vec::new();
        let mut all_ok = true;
        if store_ptrs.len() == 1 && !load_ptrs.is_empty() {
            let (_, dst_elem, store_val) = store_ptrs[0];
            if let Some((dst_base, dst_extra_off)) = extract_byte_indexed_base(dst_elem)
                && can_materialize_in_header(
                    dst_base,
                    body_id,
                    iv_slot,
                    &escaped,
                    &hdr_defs,
                    &def_bb,
                    &body_inst_by_dst,
                    &mut needed_body_insts,
                )
                && dst_extra_off.is_none_or(|k| {
                    can_materialize_in_header(
                        k,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                })
                && let Some((_, IrInst::LoadPtr { addr: src_elem, .. })) =
                    body_inst_by_dst.get(&store_val)
                && let Some((src_base, src_extra_off)) = extract_byte_indexed_base(*src_elem)
                && src_extra_off.is_none_or(|k| {
                    can_materialize_in_header(
                        k,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                })
                && can_materialize_in_header(
                    src_base,
                    body_id,
                    iv_slot,
                    &escaped,
                    &hdr_defs,
                    &def_bb,
                    &body_inst_by_dst,
                    &mut needed_body_insts,
                )
                && non_overlapping_bases(
                    &all_defs,
                    globals,
                    &consts,
                    src_base,
                    dst_base,
                    trip_count as u16,
                )
            {
                bulk_items.push(BulkKind::Copy {
                    dst_base,
                    dst_extra_off,
                    src_base,
                    src_extra_off,
                });
            } else {
                all_ok = false;
            }
        } else if load_ptrs.is_empty() {
            for &(_, dst_elem, store_val) in &store_ptrs {
                if let Some((dst_base, dst_extra_off)) = extract_byte_indexed_base(dst_elem)
                    && can_materialize_in_header(
                        dst_base,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                    && dst_extra_off.is_none_or(|k| {
                        can_materialize_in_header(
                            k,
                            body_id,
                            iv_slot,
                            &escaped,
                            &hdr_defs,
                            &def_bb,
                            &body_inst_by_dst,
                            &mut needed_body_insts,
                        )
                    })
                    && can_materialize_in_header(
                        store_val,
                        body_id,
                        iv_slot,
                        &escaped,
                        &hdr_defs,
                        &def_bb,
                        &body_inst_by_dst,
                        &mut needed_body_insts,
                    )
                {
                    bulk_items.push(BulkKind::Set {
                        dst_base,
                        dst_extra_off,
                        val: store_val,
                    });
                } else {
                    all_ok = false;
                    break;
                }
            }
        } else {
            all_ok = false;
        }
        if !all_ok || bulk_items.is_empty() {
            continue;
        }

        let iv_read_after = func.blocks.iter().any(|b| {
            !body.contains(&b.id)
                && b.insts
                    .iter()
                    .any(|i| matches!(i, IrInst::LoadLocal { slot, .. } if *slot == iv_slot))
        });

        let mut new_hdr_insts: Vec<IrInst> = needed_body_insts
            .into_iter()
            .map(|ii| body_bb.insts[ii].clone())
            .collect();
        let u16t = IrType::Int(IntType::U16);
        for bulk_kind in bulk_items {
            let (dst_base, dst_extra_off) = match &bulk_kind {
                BulkKind::Copy {
                    dst_base,
                    dst_extra_off,
                    ..
                }
                | BulkKind::Set {
                    dst_base,
                    dst_extra_off,
                    ..
                } => (*dst_base, *dst_extra_off),
            };
            let eff_dst_base = if let Some(k) = dst_extra_off {
                let d_v = func.next_val;
                func.next_val += 1;
                new_hdr_insts.push(IrInst::BinOp {
                    dst: d_v,
                    op: IrBinOp::Add,
                    mode: ArithMode::Wrapping,
                    ty: u16t.clone(),
                    lhs: dst_base,
                    rhs: k,
                    site_id: 0,
                });
                d_v
            } else {
                dst_base
            };
            let bulk_inst = match bulk_kind {
                BulkKind::Copy {
                    src_base,
                    src_extra_off,
                    ..
                } => {
                    let eff_src_base = if let Some(k) = src_extra_off {
                        let s_v = func.next_val;
                        func.next_val += 1;
                        new_hdr_insts.push(IrInst::BinOp {
                            dst: s_v,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u16t.clone(),
                            lhs: src_base,
                            rhs: k,
                            site_id: 0,
                        });
                        s_v
                    } else {
                        src_base
                    };
                    IrInst::MemCopy {
                        dst_addr: eff_dst_base,
                        src_addr: eff_src_base,
                        len: trip_count as u16,
                    }
                }
                BulkKind::Set { val, .. } => IrInst::MemSet {
                    dst_addr: eff_dst_base,
                    val,
                    len: trip_count as u16,
                },
            };
            new_hdr_insts.push(bulk_inst);
        }
        if iv_read_after {
            let n_v = func.next_val;
            func.next_val += 1;
            let iv_ty = IrType::Int(*iv_it);
            new_hdr_insts.push(IrInst::ConstInt {
                dst: n_v,
                ty: iv_ty.clone(),
                val: trip_count,
            });
            new_hdr_insts.push(IrInst::StoreLocal {
                slot: iv_slot,
                val: n_v,
                ty: iv_ty,
            });
        }
        func.blocks[hdr_idx].insts = new_hdr_insts;
        func.blocks[hdr_idx].term = Terminator::Goto(exit_bb);
        any_changed = true;
    }

    if any_changed {
        remove_dead_unreachable_blocks(func);
        merge_single_pred_gotos(func);
        remove_dead_pure_insts(func);
    }
    any_changed
}
