use super::*;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{BTreeSet, HashMap, HashSet};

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

    let mut addr_taken_slots: HashSet<u32> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                addr_taken_slots.insert(*slot);
            }
        }
    }

    for bb in &mut func.blocks {
        let mut field_base_off: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
        let mut zero_consts: HashSet<ValueId> = HashSet::new();
        let mut written_or_addr_slots: HashSet<u32> = HashSet::new();
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } => {
                    written_or_addr_slots.insert(*slot);
                }
                _ => {}
            }
        }
        let mut slot_canon: HashMap<u32, ValueId> = HashMap::new();
        let mut val_canon: HashMap<ValueId, ValueId> = HashMap::new();

        #[derive(Clone, Copy)]
        struct ZeroStoreRec {
            inst_idx: usize,
            root_base: ValueId,
            off: u16,
            size: u16,
            is_memset: bool,
        }

        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val: 0, .. } | IrInst::ConstBool { dst, val: false } => {
                    zero_consts.insert(*dst);
                }
                IrInst::LoadLocal { dst, slot, .. } if !written_or_addr_slots.contains(slot) => {
                    let canon = *slot_canon.entry(*slot).or_insert(*dst);
                    val_canon.insert(*dst, canon);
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
                        let canon_base = val_canon.get(base).copied().unwrap_or(*base);
                        field_base_off.insert(*dst, (canon_base, *byte_offset));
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
                IrInst::LoadLocal { slot, .. } if !written_or_addr_slots.contains(slot) => {}
                IrInst::StoreLocal { slot, .. } if !addr_taken_slots.contains(slot) => {}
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
                        let (root_base, off) = field_base_off
                            .get(addr)
                            .copied()
                            .unwrap_or_else(|| (val_canon.get(addr).copied().unwrap_or(*addr), 0));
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
                            is_memset: false,
                        });
                    } else if !cur_run.is_empty() {
                        runs.push(std::mem::take(&mut cur_run));
                    }
                }
                IrInst::MemSet { dst_addr, val, len } if zero_consts.contains(val) && *len > 0 => {
                    let (root_base, off) =
                        field_base_off.get(dst_addr).copied().unwrap_or_else(|| {
                            (val_canon.get(dst_addr).copied().unwrap_or(*dst_addr), 0)
                        });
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
                        size: *len,
                        is_memset: true,
                    });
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
            let memset_count = run.iter().filter(|r| r.is_memset).count();
            if run.len() < 2 || (memset_count == 0 && run.len() < 3) {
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
            let min_bytes = if memset_count >= 2 {
                2
            } else if ref_param_loads.contains(&root) {
                12
            } else {
                6
            };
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
pub fn coalesce_struct_init_spans(func: &mut IrFunction) -> bool {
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
            if let IrInst::ConstInt { dst, val: 0, .. } | IrInst::ConstBool { dst, val: false } =
                inst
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
                    let (root_base, off) = field_base_off.get(addr).copied().unwrap_or((*addr, 0));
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
                while pos < bytes.len()
                    && matches!(bytes[pos], ByteState::Zero | ByteState::NonZero)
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
pub enum BaseRoot {
    Global(u32, u32),
    RomGlobal(u32, u32),
    Fixed(u32),
    Local(SlotId, u32),
    Slot(SlotId, u32),
    Val(ValueId, u32),
    Unknown,
}

pub fn resolve_base_root(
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
                    return BaseRoot::Fixed(fa.saturating_add(off));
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

pub fn non_overlapping_bases(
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
        (BaseRoot::Val(v1, o1), BaseRoot::Val(v2, o2)) if v1 == v2 => o1 + n <= o2 || o2 + n <= o1,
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
        let bb_idx_map: HashMap<BlockId, usize> = func
            .blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.id, i))
            .collect();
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
            ty: IrType::Int(iv_it @ (IntType::U8 | IntType::U16 | IntType::U32)),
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
        // LoadPtr(u8), StorePtr(s) / MemSet(s), and one `iv = iv + 1` update.
        let scalar_byte_size = |ty: &IrType| -> Option<u16> {
            match ty {
                IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool => Some(1),
                IrType::Int(IntType::U16 | IntType::I16) => Some(2),
                IrType::Int(IntType::U32 | IntType::I32) => Some(4),
                _ => None,
            }
        };
        let body_bb = &func.blocks[body_idx];
        let mut has_disallowed = false;
        let mut store_locals: Vec<(usize, SlotId, ValueId)> = Vec::new();
        let mut store_ptrs: Vec<(usize, ValueId, ValueId, u16)> = Vec::new();
        let mut mem_sets: Vec<(usize, ValueId, ValueId, u16)> = Vec::new();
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
                    if *elem_size == 0 || (!is_release && *len > 0 && trip_count > *len as i64) {
                        has_disallowed = true;
                        break;
                    }
                }
                IrInst::LoadPtr {
                    addr, ty, volatile, ..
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
                        || !matches!(ty, IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool)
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
                    let Some(sz) = (!*volatile).then(|| scalar_byte_size(ty)).flatten() else {
                        has_disallowed = true;
                        break;
                    };
                    store_ptrs.push((ii, *addr, *val, sz));
                }
                IrInst::MemSet { dst_addr, val, len } => {
                    mem_sets.push((ii, *dst_addr, *val, *len));
                }
                _ => {
                    has_disallowed = true;
                    break;
                }
            }
        }
        if has_disallowed
            || store_locals.len() != 1
            || (store_ptrs.is_empty() && mem_sets.is_empty())
            || load_ptrs.len() > 1
            || (!load_ptrs.is_empty()
                && (!mem_sets.is_empty() || store_ptrs.len() != 1 || store_ptrs[0].3 != 1))
            || store_ptrs.len() + mem_sets.len() > 32
        {
            continue;
        }
        let (_, sl_slot, sl_val) = store_locals[0];
        if sl_slot != iv_slot {
            continue;
        }
        let is_iv_load = |v: ValueId| -> bool {
            hdr_loads.get(&v) == Some(&iv_slot)
                || matches!(
                    body_inst_by_dst.get(&v),
                    Some((_, IrInst::LoadLocal { slot, .. })) if *slot == iv_slot
                )
        };
        let iv_step_ok = matches!(
            body_inst_by_dst.get(&sl_val),
            Some((_, IrInst::BinOp { op: IrBinOp::Add, lhs, rhs, .. }))
                if (is_iv_load(*lhs) && consts.get(rhs) == Some(&1))
                || (is_iv_load(*rhs) && consts.get(lhs) == Some(&1))
        );
        if !iv_step_ok {
            continue;
        }

        let is_iv_index = |idx_v: ValueId| -> bool {
            let mut cur = idx_v;
            if let Some((
                _,
                IrInst::Cast {
                    val,
                    from_ty: IrType::Int(IntType::U8 | IntType::U16),
                    to_ty: IrType::Int(IntType::U16 | IntType::U32),
                    ..
                },
            )) = body_inst_by_dst.get(&cur)
            {
                cur = *val;
            }
            is_iv_load(cur)
        };

        let extract_strided_indexed_base = |mut addr_v: ValueId| -> Option<(ValueId, u16, u16)> {
            let mut field_off = 0u16;
            for _ in 0..8 {
                match body_inst_by_dst.get(&addr_v) {
                    Some((
                        _,
                        IrInst::FieldAddr {
                            base, byte_offset, ..
                        },
                    )) => {
                        field_off = field_off.checked_add(*byte_offset)?;
                        addr_v = *base;
                    }
                    Some((
                        _,
                        IrInst::IndexAddr {
                            base,
                            index,
                            elem_size,
                            ..
                        },
                    )) if *elem_size >= 1 && is_iv_index(*index) => {
                        return Some((*base, *elem_size, field_off));
                    }
                    _ => return None,
                }
            }
            None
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
                        ty: IrType::Int(IntType::U16 | IntType::U32),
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
                                    ty: IrType::Int(IntType::U16 | IntType::U32),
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
        struct MatHeaderCtx<'a> {
            body_id: BlockId,
            iv_slot: SlotId,
            escaped: &'a [bool],
            hdr_defs: &'a HashSet<ValueId>,
            def_bb: &'a HashMap<ValueId, BlockId>,
            body_inst_by_dst: &'a HashMap<ValueId, (usize, IrInst)>,
        }
        fn can_materialize_in_header(
            v: ValueId,
            ctx: &MatHeaderCtx<'_>,
            needed: &mut BTreeSet<usize>,
        ) -> bool {
            if ctx.hdr_defs.contains(&v) {
                return false;
            }
            if ctx.def_bb.get(&v).copied() != Some(ctx.body_id) {
                return true;
            }
            let Some((ii, inst)) = ctx.body_inst_by_dst.get(&v) else {
                return false;
            };
            let ok = match inst {
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } | IrInst::AddrGlobal { .. } => {
                    true
                }
                IrInst::AddrLocal { slot, .. } => *slot != ctx.iv_slot,
                IrInst::LoadLocal { slot, .. } => {
                    *slot != ctx.iv_slot
                        && ((*slot as usize) >= ctx.escaped.len() || !ctx.escaped[*slot as usize])
                }
                IrInst::LoadPtr {
                    addr,
                    ty: IrType::Ref { .. },
                    volatile: false,
                    ..
                } => can_materialize_in_header(*addr, ctx, needed),
                IrInst::FieldAddr { base, .. } => can_materialize_in_header(*base, ctx, needed),
                IrInst::SlicePtr { slice, .. } | IrInst::SliceLen { slice, .. } => {
                    can_materialize_in_header(*slice, ctx, needed)
                }
                IrInst::Cast { val, .. } => can_materialize_in_header(*val, ctx, needed),
                IrInst::UnOp { mode, val, .. } if *mode != ArithMode::Saturating => {
                    can_materialize_in_header(*val, ctx, needed)
                }
                IrInst::BinOp {
                    op, mode, lhs, rhs, ..
                } if !matches!(op, IrBinOp::Div | IrBinOp::Rem)
                    && *mode != ArithMode::Saturating =>
                {
                    can_materialize_in_header(*lhs, ctx, needed)
                        && can_materialize_in_header(*rhs, ctx, needed)
                }
                _ => false,
            };
            if ok {
                needed.insert(*ii);
            }
            ok
        }

        let mat_ctx = MatHeaderCtx {
            body_id,
            iv_slot,
            escaped: &escaped,
            hdr_defs: &hdr_defs,
            def_bb: &def_bb,
            body_inst_by_dst: &body_inst_by_dst,
        };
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
                val: Option<ValueId>,
                len: u16,
            },
        }
        let mut bulk_items: Vec<BulkKind> = Vec::new();
        let mut all_ok = true;
        if store_ptrs.len() == 1 && !load_ptrs.is_empty() {
            let (_, dst_elem, store_val, _) = store_ptrs[0];
            if let Some((dst_base, dst_extra_off)) = extract_byte_indexed_base(dst_elem)
                && can_materialize_in_header(dst_base, &mat_ctx, &mut needed_body_insts)
                && dst_extra_off
                    .is_none_or(|k| can_materialize_in_header(k, &mat_ctx, &mut needed_body_insts))
                && let Some((_, IrInst::LoadPtr { addr: src_elem, .. })) =
                    body_inst_by_dst.get(&store_val)
                && let Some((src_base, src_extra_off)) = extract_byte_indexed_base(*src_elem)
                && src_extra_off
                    .is_none_or(|k| can_materialize_in_header(k, &mat_ctx, &mut needed_body_insts))
                && can_materialize_in_header(src_base, &mat_ctx, &mut needed_body_insts)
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
            let is_plain_byte_set = mem_sets.is_empty()
                && store_ptrs.len() <= 4
                && store_ptrs.iter().all(|&(_, dst_elem, _, sz)| {
                    sz == 1 && extract_byte_indexed_base(dst_elem).is_some()
                });
            if is_plain_byte_set {
                for &(_, dst_elem, store_val, _) in &store_ptrs {
                    if let Some((dst_base, dst_extra_off)) = extract_byte_indexed_base(dst_elem)
                        && can_materialize_in_header(dst_base, &mat_ctx, &mut needed_body_insts)
                        && dst_extra_off.is_none_or(|k| {
                            can_materialize_in_header(k, &mat_ctx, &mut needed_body_insts)
                        })
                        && can_materialize_in_header(store_val, &mat_ctx, &mut needed_body_insts)
                    {
                        bulk_items.push(BulkKind::Set {
                            dst_base,
                            dst_extra_off,
                            val: Some(store_val),
                            len: trip_count as u16,
                        });
                    } else {
                        all_ok = false;
                        break;
                    }
                }
            } else if store_ptrs.is_empty() && mem_sets.len() <= 4 {
                // #588: Whole-element fill loop (`for i in 0..N { arr[i] = T { .. }; }`),
                // where each iteration emits `MemSet(IndexAddr(arr, i, elem_sz), fill_val, elem_sz)`.
                for &(_, dst_elem, fill_val, fill_len) in &mem_sets {
                    if let Some((arr_base, elem_size, 0)) = extract_strided_indexed_base(dst_elem)
                        && fill_len == elem_size
                        && let Some(total_len) = (trip_count as u32)
                            .checked_mul(elem_size as u32)
                            .and_then(|v| u16::try_from(v).ok())
                        && total_len >= 2
                        && can_materialize_in_header(arr_base, &mat_ctx, &mut needed_body_insts)
                        && can_materialize_in_header(fill_val, &mat_ctx, &mut needed_body_insts)
                    {
                        bulk_items.push(BulkKind::Set {
                            dst_base: arr_base,
                            dst_extra_off: None,
                            val: Some(fill_val),
                            len: total_len,
                        });
                    } else {
                        all_ok = false;
                        break;
                    }
                }
            } else {
                // #588: Full-element zeroing loop via per-field zero stores (and/or partial zero
                // MemSets) covering all bytes `[0..elem_size]` of `IndexAddr(arr, i, elem_size)`.
                let mut target: Option<(ValueId, u16)> = None;
                let mut covered: Vec<bool> = Vec::new();
                for &(_, dst_elem, store_val, sz) in &store_ptrs {
                    if consts.get(&store_val) != Some(&0) {
                        all_ok = false;
                        break;
                    }
                    let Some((arr_base, elem_size, field_off)) =
                        extract_strided_indexed_base(dst_elem)
                    else {
                        all_ok = false;
                        break;
                    };
                    if !(2..=256).contains(&elem_size) {
                        all_ok = false;
                        break;
                    }
                    if let Some((tb, ts)) = target {
                        if tb != arr_base || ts != elem_size {
                            all_ok = false;
                            break;
                        }
                    } else {
                        target = Some((arr_base, elem_size));
                        covered = vec![false; elem_size as usize];
                    }
                    let start = field_off as usize;
                    let end = start + sz as usize;
                    if end > covered.len() {
                        all_ok = false;
                        break;
                    }
                    for b in &mut covered[start..end] {
                        *b = true;
                    }
                }
                if all_ok {
                    for &(_, dst_elem, fill_val, fill_len) in &mem_sets {
                        if consts.get(&fill_val) != Some(&0) {
                            all_ok = false;
                            break;
                        }
                        let Some((arr_base, elem_size, field_off)) =
                            extract_strided_indexed_base(dst_elem)
                        else {
                            all_ok = false;
                            break;
                        };
                        if !(2..=256).contains(&elem_size) {
                            all_ok = false;
                            break;
                        }
                        if let Some((tb, ts)) = target {
                            if tb != arr_base || ts != elem_size {
                                all_ok = false;
                                break;
                            }
                        } else {
                            target = Some((arr_base, elem_size));
                            covered = vec![false; elem_size as usize];
                        }
                        let start = field_off as usize;
                        let end = start + fill_len as usize;
                        if end > covered.len() {
                            all_ok = false;
                            break;
                        }
                        for b in &mut covered[start..end] {
                            *b = true;
                        }
                    }
                }
                if all_ok
                    && let Some((arr_base, elem_size)) = target
                    && covered.iter().all(|&b| b)
                    && let Some(total_len) = (trip_count as u32)
                        .checked_mul(elem_size as u32)
                        .and_then(|v| u16::try_from(v).ok())
                    && total_len >= 2
                    && can_materialize_in_header(arr_base, &mat_ctx, &mut needed_body_insts)
                {
                    bulk_items.push(BulkKind::Set {
                        dst_base: arr_base,
                        dst_extra_off: None,
                        val: None,
                        len: total_len,
                    });
                } else {
                    all_ok = false;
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
                BulkKind::Set { val, len, .. } => {
                    let fill_val = match val {
                        Some(v) => v,
                        None => {
                            let z_v = func.next_val;
                            func.next_val += 1;
                            new_hdr_insts.push(IrInst::ConstInt {
                                dst: z_v,
                                ty: IrType::Int(IntType::U8),
                                val: 0,
                            });
                            z_v
                        }
                    };
                    IrInst::MemSet {
                        dst_addr: eff_dst_base,
                        val: fill_val,
                        len,
                    }
                }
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

/// Coalesces contiguous runs of non-volatile scalar struct/array field copies
/// (`LoadPtr(src + s_off) -> StorePtr(dst + d_off)`) within a basic block into a single
/// `IrInst::MemCopy` (`>= 6` bytes, or `>= 3` bytes under `goal = "size"`).
pub fn coalesce_field_copies(
    func: &mut IrFunction,
    globals: &[IrGlobal],
    pointer_bytes: u16,
    size_mode: bool,
) -> bool {
    let min_bytes: u16 = if size_mode { 3 } else { 6 };
    let mut defs: HashMap<ValueId, IrInst> = HashMap::new();
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                defs.insert(d, inst.clone());
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                consts.insert(*dst, *val);
            }
            inst.for_each_use(|u| {
                *use_counts.entry(u).or_insert(0) += 1;
            });
        }
        match bb.term {
            Terminator::Return(Some(u)) | Terminator::Branch { cond: u, .. } => {
                *use_counts.entry(u).or_insert(0) += 1;
            }
            Terminator::Return(None) | Terminator::Goto(_) | Terminator::Unreachable => {}
        }
    }

    let scalar_size = |ty: &IrType| -> Option<u16> {
        match ty {
            IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => Some(1),
            IrType::Int(IntType::U16 | IntType::I16) => Some(2),
            IrType::Int(IntType::U32 | IntType::I32) => Some(4),
            IrType::Ref { .. } => Some(pointer_bytes),
            _ => None,
        }
    };

    #[derive(Clone, Copy)]
    struct CopyItem {
        load_idx: usize,
        store_idx: usize,
        src_base: ValueId,
        src_off: u16,
        dst_base: ValueId,
        dst_off: u16,
        size: u16,
    }

    let mut next_val = func.next_val;
    let mut any_changed = false;

    // Collect locals whose address is taken anywhere in the function (could be aliased via
    // `StorePtr`). Plain `StoreLocal`s (e.g. strength-reduced loop pointer increments at the
    // end of a loop body) are handled sequentially during the block walk (#897).
    let mut addr_taken_slots: HashSet<u32> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                addr_taken_slots.insert(*slot);
            }
        }
    }

    for bb in &mut func.blocks {
        let mut slot_canon: HashMap<u32, ValueId> = HashMap::new();
        let mut global_canon: HashMap<u32, ValueId> = HashMap::new();
        let mut local_addr_canon: HashMap<u32, ValueId> = HashMap::new();
        let mut val_canon: HashMap<ValueId, ValueId> = HashMap::new();
        let mut field_base_off: HashMap<ValueId, (ValueId, u16)> = HashMap::new();

        // Track pending single-use non-volatile `LoadPtr` values in the current straight-line
        // memory-barrier-free window.
        let mut pending_loads: HashMap<ValueId, (usize, ValueId, u16, u16)> = HashMap::new();
        let mut run: Vec<CopyItem> = Vec::new();
        let mut to_delete: HashSet<usize> = HashSet::new();
        let mut insertions: HashMap<usize, Vec<IrInst>> = HashMap::new();

        let flush_run = |run: &mut Vec<CopyItem>,
                         to_delete: &mut HashSet<usize>,
                         insertions: &mut HashMap<usize, Vec<IrInst>>,
                         next_val: &mut u32,
                         any_changed: &mut bool| {
            if run.len() < 2 {
                run.clear();
                return;
            }
            let src_base = run[0].src_base;
            let dst_base = run[0].dst_base;
            // Never coalesce raw integer-literal pointers (MMIO safety).
            if matches!(defs.get(&src_base), Some(IrInst::ConstInt { .. }))
                || matches!(defs.get(&dst_base), Some(IrInst::ConstInt { .. }))
            {
                run.clear();
                return;
            }
            let mut sorted = run.clone();
            sorted.sort_by_key(|it| it.src_off);

            // Partition `sorted` into maximal contiguous sub-runs (#897) so a gap or out-of-order
            // field between two struct subsets does not discard valid contiguous sub-runs.
            let mut sub_start = 0usize;
            while sub_start < sorted.len() {
                let min_s = sorted[sub_start].src_off;
                let min_d = sorted[sub_start].dst_off;
                let mut cur_s = min_s;
                let mut cur_d = min_d;
                let mut sub_end = sub_start;
                while sub_end < sorted.len() {
                    let it = &sorted[sub_end];
                    if it.src_off != cur_s || it.dst_off != cur_d {
                        break;
                    }
                    match (cur_s.checked_add(it.size), cur_d.checked_add(it.size)) {
                        (Some(ns), Some(nd)) => {
                            cur_s = ns;
                            cur_d = nd;
                            sub_end += 1;
                        }
                        _ => break,
                    }
                }
                if sub_end == sub_start {
                    sub_start += 1;
                    continue;
                }
                let sub = &sorted[sub_start..sub_end];
                let total_len = cur_s.saturating_sub(min_s);
                sub_start = sub_end;
                if sub.len() < 2 || total_len < min_bytes {
                    continue;
                }

                // Verify non-overlapping source and destination ranges.
                let disjoint = if src_base == dst_base {
                    let self_disjoint = (min_s as u32) + (total_len as u32) <= (min_d as u32)
                        || (min_d as u32) + (total_len as u32) <= (min_s as u32);
                    if !self_disjoint {
                        false
                    } else if sub.len() < sorted.len() {
                        // Partial sub-run within the same base: ensure no other copy in `run`
                        // overlaps this sub-run's source or destination range.
                        let s_lo = min_s as u32;
                        let s_hi = s_lo + (total_len as u32);
                        let d_lo = min_d as u32;
                        let d_hi = d_lo + (total_len as u32);
                        let sub_stores: HashSet<usize> =
                            sub.iter().map(|it| it.store_idx).collect();
                        run.iter().all(|other| {
                            if sub_stores.contains(&other.store_idx) {
                                return true;
                            }
                            let os_lo = other.src_off as u32;
                            let os_hi = os_lo + (other.size as u32);
                            let od_lo = other.dst_off as u32;
                            let od_hi = od_lo + (other.size as u32);
                            let dst_ov_s = od_lo < s_hi && s_lo < od_hi;
                            let dst_ov_d = od_lo < d_hi && d_lo < od_hi;
                            let src_ov_d = os_lo < d_hi && d_lo < os_hi;
                            !dst_ov_s && !dst_ov_d && !src_ov_d
                        })
                    } else {
                        true
                    }
                } else {
                    let r_src = resolve_base_root(&defs, globals, &consts, src_base);
                    let r_dst = resolve_base_root(&defs, globals, &consts, dst_base);
                    let n = total_len as u32;
                    let s_off = min_s as u32;
                    let d_off = min_d as u32;
                    match (r_src, r_dst) {
                        (BaseRoot::RomGlobal(..), _) => true,
                        (BaseRoot::Global(g1, o1), BaseRoot::Global(g2, o2)) if g1 == g2 => {
                            o1 + s_off + n <= o2 + d_off || o2 + d_off + n <= o1 + s_off
                        }
                        (BaseRoot::Local(s1, o1), BaseRoot::Local(s2, o2)) if s1 == s2 => {
                            o1 + s_off + n <= o2 + d_off || o2 + d_off + n <= o1 + s_off
                        }
                        (BaseRoot::Fixed(a1), BaseRoot::Fixed(a2)) => {
                            a1 + s_off + n <= a2 + d_off || a2 + d_off + n <= a1 + s_off
                        }
                        (BaseRoot::Slot(s1, o1), BaseRoot::Slot(s2, o2)) if s1 == s2 => {
                            o1 + s_off + n <= o2 + d_off || o2 + d_off + n <= o1 + s_off
                        }
                        (BaseRoot::Val(v1, o1), BaseRoot::Val(v2, o2)) if v1 == v2 => {
                            o1 + s_off + n <= o2 + d_off || o2 + d_off + n <= o1 + s_off
                        }
                        (BaseRoot::Unknown, _) | (_, BaseRoot::Unknown) => false,
                        _ => true,
                    }
                };
                if !disjoint {
                    continue;
                }
                let emit_at = sub.iter().map(|it| it.store_idx).max().unwrap();
                for it in sub {
                    to_delete.insert(it.load_idx);
                    to_delete.insert(it.store_idx);
                }
                let mut emit = Vec::with_capacity(3);
                let eff_src = if min_s == 0 {
                    src_base
                } else {
                    let v = *next_val;
                    *next_val += 1;
                    emit.push(IrInst::FieldAddr {
                        dst: v,
                        base: src_base,
                        byte_offset: min_s,
                    });
                    v
                };
                let eff_dst = if min_d == 0 {
                    dst_base
                } else {
                    let v = *next_val;
                    *next_val += 1;
                    emit.push(IrInst::FieldAddr {
                        dst: v,
                        base: dst_base,
                        byte_offset: min_d,
                    });
                    v
                };
                emit.push(IrInst::MemCopy {
                    dst_addr: eff_dst,
                    src_addr: eff_src,
                    len: total_len,
                });
                insertions.entry(emit_at).or_default().extend(emit);
                *any_changed = true;
            }
            run.clear();
        };

        for (idx, inst) in bb.insts.iter().enumerate() {
            let resolve_ptr = |p: ValueId,
                               field_base_off: &HashMap<ValueId, (ValueId, u16)>,
                               val_canon: &HashMap<ValueId, ValueId>|
             -> (ValueId, u16) {
                if let Some(&(root, off)) = field_base_off.get(&p) {
                    (root, off)
                } else {
                    (val_canon.get(&p).copied().unwrap_or(p), 0)
                }
            };
            match inst {
                IrInst::LoadPtr {
                    dst,
                    addr,
                    ty,
                    volatile: false,
                } if use_counts.get(dst).copied() == Some(1) => {
                    if let Some(sz) = scalar_size(ty) {
                        let (sb, so) = resolve_ptr(*addr, &field_base_off, &val_canon);
                        pending_loads.insert(*dst, (idx, sb, so, sz));
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => {
                    if let Some(sz) = scalar_size(ty)
                        && let Some((load_idx, src_base, src_off, lsz)) = pending_loads.remove(val)
                        && lsz == sz
                    {
                        let (dst_base, dst_off) = resolve_ptr(*addr, &field_base_off, &val_canon);
                        if !run.is_empty()
                            && (run[0].src_base != src_base || run[0].dst_base != dst_base)
                        {
                            flush_run(
                                &mut run,
                                &mut to_delete,
                                &mut insertions,
                                &mut next_val,
                                &mut any_changed,
                            );
                        }
                        run.push(CopyItem {
                            load_idx,
                            store_idx: idx,
                            src_base,
                            src_off,
                            dst_base,
                            dst_off,
                            size: sz,
                        });
                    } else {
                        flush_run(
                            &mut run,
                            &mut to_delete,
                            &mut insertions,
                            &mut next_val,
                            &mut any_changed,
                        );
                        pending_loads.clear();
                    }
                }
                IrInst::MemCopy {
                    dst_addr,
                    src_addr,
                    len,
                } if *len > 0 => {
                    let (src_base, src_off) = resolve_ptr(*src_addr, &field_base_off, &val_canon);
                    let (dst_base, dst_off) = resolve_ptr(*dst_addr, &field_base_off, &val_canon);
                    if !run.is_empty()
                        && (run[0].src_base != src_base || run[0].dst_base != dst_base)
                    {
                        flush_run(
                            &mut run,
                            &mut to_delete,
                            &mut insertions,
                            &mut next_val,
                            &mut any_changed,
                        );
                    }
                    run.push(CopyItem {
                        load_idx: idx,
                        store_idx: idx,
                        src_base,
                        src_off,
                        dst_base,
                        dst_off,
                        size: *len,
                    });
                    pending_loads.clear();
                }
                // Pure address / constant / unmodified-local ops may sit between loads and stores.
                IrInst::AddrGlobal { dst, global } => {
                    let canon = *global_canon.entry(*global).or_insert(*dst);
                    val_canon.insert(*dst, canon);
                }
                IrInst::AddrLocal { dst, slot } => {
                    let canon = *local_addr_canon.entry(*slot).or_insert(*dst);
                    val_canon.insert(*dst, canon);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    let cbase = val_canon.get(base).copied().unwrap_or(*base);
                    let (root, prev_off) = field_base_off
                        .get(&cbase)
                        .copied()
                        .or_else(|| field_base_off.get(base).copied())
                        .unwrap_or((cbase, 0));
                    if let Some(off) = prev_off.checked_add(*byte_offset) {
                        field_base_off.insert(*dst, (root, off));
                    }
                }
                IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {}
                IrInst::LoadLocal { dst, slot, .. } if !addr_taken_slots.contains(slot) => {
                    let canon = *slot_canon.entry(*slot).or_insert(*dst);
                    val_canon.insert(*dst, canon);
                }
                IrInst::StoreLocal { slot, .. } => {
                    flush_run(
                        &mut run,
                        &mut to_delete,
                        &mut insertions,
                        &mut next_val,
                        &mut any_changed,
                    );
                    pending_loads.clear();
                    slot_canon.remove(slot);
                }
                _ => {
                    flush_run(
                        &mut run,
                        &mut to_delete,
                        &mut insertions,
                        &mut next_val,
                        &mut any_changed,
                    );
                    pending_loads.clear();
                }
            }
        }
        flush_run(
            &mut run,
            &mut to_delete,
            &mut insertions,
            &mut next_val,
            &mut any_changed,
        );

        if !to_delete.is_empty() {
            let mut new_insts = Vec::with_capacity(bb.insts.len());
            for (idx, inst) in bb.insts.iter().enumerate() {
                if !to_delete.contains(&idx) {
                    new_insts.push(inst.clone());
                }
                if let Some(ins) = insertions.remove(&idx) {
                    new_insts.extend(ins);
                }
            }
            bb.insts = new_insts;
        }
    }

    if any_changed {
        func.next_val = next_val;
        remove_dead_pure_insts(func);
    }
    any_changed
}
