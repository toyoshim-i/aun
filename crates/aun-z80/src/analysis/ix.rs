use super::*;
use aun_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

pub(super) fn can_use_ix_in_fn(program: &IrProgram, func: &IrFunction) -> bool {
    if func.interrupt_source.is_some() {
        return false;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::InlineAsm { .. } => return false,
                IrInst::ExternCall { extern_fn, .. } => {
                    if let Some(ef) = program.externs.get(*extern_fn as usize)
                        && ef
                            .clobbers
                            .as_deref()
                            .is_some_and(|cs| cs.iter().any(|c| c.eq_ignore_ascii_case("ix")))
                    {
                        return false;
                    }
                }
                IrInst::CallIndirect {
                    sig: Some(sig_id), ..
                } => {
                    if let Some(fsig) = program.fn_ptr_sigs.get(*sig_id as usize)
                        && (fsig
                            .clobbers
                            .as_deref()
                            .is_some_and(|cs| cs.iter().any(|c| c.eq_ignore_ascii_case("ix")))
                            || fsig
                                .params
                                .iter()
                                .any(|(_, r)| r.eq_ignore_ascii_case("ix")))
                    {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Returns `Some(slot)` (`0` or `1`) if param `slot` is a 2-byte `&T`/`&mut T` whose value
/// (and every transitive `FieldAddr` derived from it) is strictly consumed by `FieldAddr`
/// (within `-128..=125`), `IndexAddr(base)`, `LoadPtr(addr)`, `StorePtr(addr)`, or `Call` (`disp == 0`).
pub(super) fn detect_ix_param(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
) -> Option<(SlotId, HashMap<SlotId, i8>)> {
    if !can_use_ix_in_fn(program, func) || func.param_count == 0 {
        return None;
    }
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut addr_local_defs: HashMap<ValueId, SlotId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { dst, slot } if (*slot as usize) < addr_escaped.len() => {
                    addr_local_defs.insert(*dst, *slot);
                }
                IrInst::StoreLocal { slot, .. } if (*slot as usize) < store_counts.len() => {
                    store_counts[*slot as usize] += 1;
                }
                _ => {}
            }
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            for (&av, &slot) in &addr_local_defs {
                if inst.uses_val(av)
                    && !matches!(inst, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == av)
                {
                    addr_escaped[slot as usize] = true;
                }
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&slot) = addr_local_defs.get(&v)
        {
            addr_escaped[slot as usize] = true;
        }
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut visit_order: Vec<usize> = cfg.rpo_indices().to_vec();
    let mut seen_bi = vec![false; func.blocks.len()];
    for &bi in &visit_order {
        if bi < seen_bi.len() {
            seen_bi[bi] = true;
        }
    }
    for (bi, &visited) in seen_bi.iter().enumerate() {
        if !visited {
            visit_order.push(bi);
        }
    }
    let max_cand = if reg_p1 { func.param_count.min(2) } else { 1 };
    for cand in 0..max_cand {
        let IrType::Ref { ref inner, .. } = func.locals[cand].ty else {
            continue;
        };
        // A slice data pointer is walked element by element, which `(ix + d)` cannot help.
        if matches!(**inner, IrType::Array { len: 0, .. }) {
            continue;
        }
        let cslot = cand as SlotId;
        let mut addr_of_p: HashMap<ValueId, ()> = HashMap::new();
        let mut addr_of_alias: HashMap<ValueId, i8> = HashMap::new();
        let mut ix_vals: HashMap<ValueId, i32> = HashMap::new();
        let mut alias_slots: HashMap<SlotId, i8> = HashMap::new();
        let mut bad_alias_slots: HashSet<SlotId> = HashSet::new();
        let mut bad = false;

        for &bi in &visit_order {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::StoreLocal { slot, .. } if *slot == cslot => {
                        bad = true;
                        break;
                    }
                    IrInst::AddrLocal { dst, slot } if *slot == cslot => {
                        addr_of_p.insert(*dst, ());
                    }
                    IrInst::AddrLocal { dst, slot }
                        if alias_slots.contains_key(slot) && !bad_alias_slots.contains(slot) =>
                    {
                        addr_of_alias.insert(*dst, alias_slots[slot]);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        ix_vals.insert(*dst, 0);
                    }
                    IrInst::LoadLocal { dst, slot, .. }
                        if alias_slots.contains_key(slot) && !bad_alias_slots.contains(slot) =>
                    {
                        ix_vals.insert(*dst, alias_slots[slot] as i32);
                    }
                    IrInst::StoreLocal { slot, val, .. }
                        if (*slot as usize) >= func.param_count
                            && (*slot as usize) < addr_escaped.len()
                            && !addr_escaped[*slot as usize]
                            && store_counts[*slot as usize] == 1
                            && !bad_alias_slots.contains(slot) =>
                    {
                        if let Some(&disp) = ix_vals.get(val)
                            && (-128..=124).contains(&disp)
                        {
                            let d8 = disp as i8;
                            match alias_slots.get(slot) {
                                Some(&prev) if prev != d8 => {
                                    alias_slots.remove(slot);
                                    bad_alias_slots.insert(*slot);
                                }
                                None => {
                                    alias_slots.insert(*slot, d8);
                                }
                                _ => {}
                            }
                        } else if alias_slots.remove(slot).is_some() {
                            bad_alias_slots.insert(*slot);
                        }
                    }
                    IrInst::LoadPtr { dst, addr, .. } if addr_of_p.contains_key(addr) => {
                        ix_vals.insert(*dst, 0);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if addr_of_alias.contains_key(addr) => {
                        ix_vals.insert(*dst, addr_of_alias[addr] as i32);
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if ix_vals.contains_key(base) => {
                        let new_disp = ix_vals[base] + (*byte_offset as i32);
                        if !(-128..=124).contains(&new_disp) {
                            bad = true;
                            break;
                        }
                        ix_vals.insert(*dst, new_disp);
                    }
                    _ => {}
                }
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }

        for bb in &func.blocks {
            for inst in &bb.insts {
                for &v in addr_of_p.keys() {
                    if inst.uses_val(v)
                        && !matches!(inst, IrInst::LoadPtr { addr, .. } if *addr == v)
                    {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    break;
                }
                for (&v, &disp) in &ix_vals {
                    if inst.uses_val(v) {
                        let ok = match inst {
                            IrInst::FieldAddr { base, .. } => *base == v,
                            IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                            IrInst::LoadPtr { addr, .. } => *addr == v,
                            IrInst::StorePtr { addr, val, .. } => *addr == v && *val != v,
                            IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
                            IrInst::MemCopy {
                                dst_addr, src_addr, ..
                            } => *dst_addr == v || *src_addr == v,
                            IrInst::StateTag { machine_addr, .. } => {
                                *machine_addr == v && disp == 0
                            }
                            IrInst::StateTransition {
                                machine_addr,
                                field_vals,
                                ..
                            } => {
                                *machine_addr == v
                                    && disp == 0
                                    && field_vals.iter().all(|(_, fv, _)| *fv != v)
                            }
                            IrInst::StoreLocal { val, .. } => *val == v,
                            IrInst::Call { .. } => disp == 0,
                            _ => false,
                        };
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
            }
            if bad {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && (addr_of_p.contains_key(&v) || ix_vals.contains_key(&v))
            {
                bad = true;
                break;
            }
        }
        if !bad {
            // Ensure no LoadLocal from an alias_slot was seen before its StoreLocal or
            // invalidated by a conflicting later StoreLocal.
            let invalid_alias = func.blocks.iter().any(|bb| {
                bb.insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::LoadLocal { dst, slot, .. }
                            if alias_slots.contains_key(slot) && !ix_vals.contains_key(dst)
                    )
                })
            });
            if !invalid_alias {
                return Some((cslot, alias_slots));
            }
        }
    }
    None
}

/// Promotes a hot non-param 2-byte local pointer (or loop-OSR pointer induction variable)
/// to `IX` when every loaded value and `FieldAddr` derived from it is consumed in the same
/// basic block and before any `StoreLocal` to that slot, and updates are either arbitrary
/// reloads or single-use `p + const_i16` steps.
pub(super) type IxLocalResult = (SlotId, usize, bool, HashMap<BlockId, Vec<(ValueId, i8)>>);

pub(super) fn detect_ix_local(
    program: &IrProgram,
    func: &IrFunction,
    byte_copy_loops: &[ByteCopyLoop],
    wanted_ix_keys: &HashSet<(u32, u16, u16)>,
    wanted_fn_keys: &[HashSet<(SlotId, u32, u16, u16)>],
) -> Option<IxLocalResult> {
    if !can_use_ix_in_fn(program, func) {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let mut addr_escaped = vec![false; func.locals.len()];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst
                && (*slot as usize) < addr_escaped.len()
            {
                addr_escaped[*slot as usize] = true;
            }
        }
    }

    type IxBestCandidate = (
        (bool, bool, usize),
        SlotId,
        bool,
        HashMap<BlockId, Vec<(ValueId, i8)>>,
    );
    let mut best: Option<IxBestCandidate> = None;
    for (s, local) in func.locals.iter().enumerate().skip(func.param_count) {
        let cslot = s as SlotId;
        if byte_copy_loops
            .iter()
            .any(|b| b.src_slot == cslot || b.dst_slot == cslot || b.cnt_slot == cslot)
        {
            continue;
        }
        if addr_escaped[s]
            || program.type_size(&local.ty) != 2
            || !matches!(local.ty, IrType::Ref { .. } | IrType::Int(IntType::U16))
        {
            continue;
        }
        let mut last_epoch = vec![0u32; func.blocks.len()];
        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut ep = 0u32;
            for inst in &bb.insts {
                if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == cslot) {
                    ep += 1;
                }
            }
            last_epoch[bi] = ep;
        }
        // True iff `cslot` (held in `IX`) cannot be modified on any path from
        // `(def_bi, def_ep)` to `(use_bi, use_ep)` (#186).
        let ix_val_valid_at = |def_bi: usize, def_ep: u32, use_bi: usize, use_ep: u32| -> bool {
            if use_bi == def_bi {
                return use_ep == def_ep;
            }
            let def_id = func.blocks[def_bi].id;
            let use_id = func.blocks[use_bi].id;
            if def_ep != last_epoch[def_bi] || use_ep != 0 || !cfg.dominates(def_id, use_id) {
                return false;
            }
            let mut visited = vec![false; func.blocks.len()];
            let mut work = VecDeque::new();
            for &pid in cfg.preds(use_id) {
                if let Some(&p) = id_to_idx.get(&pid)
                    && p != def_bi
                    && !visited[p]
                {
                    visited[p] = true;
                    work.push_back(p);
                }
            }
            while let Some(cur) = work.pop_front() {
                if last_epoch[cur] > 0 {
                    return false;
                }
                for &pid in cfg.preds(func.blocks[cur].id) {
                    if let Some(&p) = id_to_idx.get(&pid)
                        && p != def_bi
                        && !visited[p]
                    {
                        visited[p] = true;
                        work.push_back(p);
                    }
                }
            }
            true
        };

        let mut ix_vals: HashMap<ValueId, (i32, usize, u32)> = HashMap::new();
        let mut step_vals: HashMap<ValueId, (usize, u32)> = HashMap::new();
        let mut store_count = 0usize;
        let mut bad = false;

        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            let mut epoch = 0u32;
            let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_ints.insert(*dst, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        ix_vals.insert(*dst, (0, bi, epoch));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if ix_vals.contains_key(base) => {
                        let (d, b, e) = ix_vals[base];
                        if !ix_val_valid_at(b, e, bi, epoch) {
                            bad = true;
                            break;
                        }
                        let new_disp = d + (*byte_offset as i32);
                        if !(-128..=124).contains(&new_disp) {
                            bad = true;
                            break;
                        }
                        ix_vals.insert(*dst, (new_disp, bi, epoch));
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if program.type_size(ty) == 2 => {
                        let is_step = (ix_vals.get(lhs) == Some(&(0, bi, epoch))
                            && const_ints
                                .get(rhs)
                                .is_some_and(|&k| (-32768..=32767).contains(&k)))
                            || (ix_vals.get(rhs) == Some(&(0, bi, epoch))
                                && const_ints
                                    .get(lhs)
                                    .is_some_and(|&k| (-32768..=32767).contains(&k)));
                        if is_step {
                            step_vals.insert(*dst, (bi, epoch));
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } if *slot == cslot => {
                        store_count += 1;
                        if let Some(&(sb, se)) = step_vals.get(val)
                            && (sb != bi || se != epoch)
                        {
                            bad = true;
                            break;
                        }
                        if let Some(&(_, vb, ve)) = ix_vals.get(val)
                            && !ix_val_valid_at(vb, ve, bi, epoch)
                        {
                            bad = true;
                            break;
                        }
                        epoch += 1;
                    }
                    _ => {}
                }
            }
            if bad {
                break;
            }
        }
        if bad || store_count == 0 {
            continue;
        }
        if step_vals.keys().any(|&v| count_val_uses(func, v) != 1) {
            continue;
        }

        let mut score = 0usize;
        let mut deref_or_field_count = 0usize;
        let mut has_nonzero_field = false;
        let mut used_in_loop = false;
        let mut entry_addrs: HashMap<BlockId, Vec<(ValueId, i8)>> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            let bb_in_loop = in_loop.contains(&bb.id);
            let weight = if bb_in_loop { 8 } else { 1 };
            let mut epoch = 0u32;
            for inst in &bb.insts {
                for (&v, &(def_bi, def_ep)) in &step_vals {
                    if inst.uses_val(v) {
                        let ok = bi == def_bi
                            && epoch == def_ep
                            && matches!(
                                inst,
                                IrInst::StoreLocal { slot, val, .. } if *slot == cslot && *val == v
                            );
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
                for (&v, &(disp, def_bi, def_ep)) in &ix_vals {
                    if inst.uses_val(v) {
                        if !ix_val_valid_at(def_bi, def_ep, bi, epoch) {
                            bad = true;
                            break;
                        }
                        if bi != def_bi {
                            let list = entry_addrs.entry(bb.id).or_default();
                            if !list.iter().any(|&(ev, _)| ev == v) {
                                list.push((v, disp as i8));
                            }
                        }
                        if disp != 0 {
                            has_nonzero_field = true;
                        }
                        let ok = match inst {
                            IrInst::FieldAddr {
                                base, byte_offset, ..
                            } => {
                                if *base == v {
                                    if *byte_offset != 0 {
                                        has_nonzero_field = true;
                                    }
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                            IrInst::LoadPtr { addr, .. } => {
                                if *addr == v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::StorePtr { addr, val, .. } => {
                                if *addr == v && *val != v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::MemSet { dst_addr, val, .. } => {
                                if *dst_addr == v && *val != v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::MemCopy {
                                dst_addr, src_addr, ..
                            } => {
                                if *dst_addr == v || *src_addr == v {
                                    score += weight;
                                    deref_or_field_count += 1;
                                    if bb_in_loop {
                                        used_in_loop = true;
                                    }
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::Call { .. } => disp == 0,
                            IrInst::BinOp { dst, .. } if step_vals.contains_key(dst) => disp == 0,
                            // Another local may take a copy (e.g. the start of an inner loop
                            // over a field array); codegen materializes `IX + disp` for it.
                            IrInst::StoreLocal { val, .. } => *val == v,
                            _ => false,
                        };
                        if !ok {
                            bad = true;
                            break;
                        }
                    }
                }
                if bad {
                    break;
                }
                if matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == cslot) {
                    epoch += 1;
                }
            }
            if bad {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && (ix_vals.contains_key(&v) || step_vals.contains_key(&v))
            {
                bad = true;
                break;
            }
        }
        if !bad && score >= 4 && deref_or_field_count >= 1 {
            let feeds_ix_callee = detect_ix_loop_lockstep(program, func, cslot).is_some_and(|ls| {
                wanted_ix_keys.contains(&(ls.global, ls.base_offset, ls.elem_size))
                    && ls.loop_bbs.iter().any(|&bid| {
                        func.blocks.iter().find(|b| b.id == bid).is_some_and(|b| {
                            let limit = if bid == ls.latch_bb {
                                ls.latch_call_limit_ii
                            } else {
                                b.insts.len()
                            };
                            b.insts[..limit].iter().any(|inst| {
                                let IrInst::Call {
                                    func: cid, args, ..
                                } = inst
                                else {
                                    return false;
                                };
                                let cidx = *cid as usize;
                                wanted_fn_keys.get(cidx).is_some_and(|keys| {
                                    keys.iter().any(|&(hp, g, off, esz)| {
                                        g == ls.global
                                            && off == ls.base_offset
                                            && esz == ls.elem_size
                                            && args
                                                .get(hp as usize)
                                                .is_some_and(|v| ls.iv_vals.contains(v))
                                    })
                                })
                            })
                        })
                    })
            });
            // In a scan loop (`header` guards a 1-byte field and jumps directly to `latch`
            // `ptr += stride`), the hot loop already runs in `HL`. With only `(ix + 0)`
            // accesses and no IX callee to feed, promoting to `IX` only adds `push/pop ix`,
            // `HL<->IX` transfers, and 3-4 B indexed encodings in the cold path (#127).
            if !feeds_ix_callee
                && !has_nonzero_field
                && is_scan_loop_ptr_slot(program, func, &cfg, cslot)
            {
                continue;
            }
            let rank = (feeds_ix_callee, has_nonzero_field, score);
            if best.as_ref().is_none_or(|(br, _, _, _)| rank > *br) {
                best = Some((rank, cslot, used_in_loop, entry_addrs));
            }
        }
    }
    best.map(|(rank, s, il, entry_addrs)| (s, rank.2, il, entry_addrs))
}

pub(super) struct IxParamStats {
    pub(super) score: usize,
    pub(super) access_count: usize,
    pub(super) max_disp: u16,
    pub(super) in_loop: bool,
    pub(super) in_call: bool,
    pub(super) only_entry_bb: bool,
    pub(super) has_store: bool,
    pub(super) all_byte_reads: bool,
}

pub(super) fn ix_param_stats(
    program: &IrProgram,
    func: &IrFunction,
    cslot: SlotId,
    alias_slots: &HashMap<SlotId, i8>,
) -> IxParamStats {
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop_bbs: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop_bbs.extend(lp.body.iter().copied());
    }
    let mut addr_of_p: HashSet<ValueId> = HashSet::new();
    let mut ix_vals: HashMap<ValueId, u16> = HashMap::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { dst, slot }
                    if *slot == cslot || alias_slots.contains_key(slot) =>
                {
                    addr_of_p.insert(*dst);
                }
                IrInst::LoadLocal { dst, slot, .. }
                    if *slot == cslot || alias_slots.contains_key(slot) =>
                {
                    let base_off = alias_slots.get(slot).copied().unwrap_or(0).max(0) as u16;
                    ix_vals.insert(*dst, base_off);
                }
                IrInst::LoadPtr { dst, addr, .. } if addr_of_p.contains(addr) => {
                    ix_vals.insert(*dst, 0);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                    ..
                } if ix_vals.contains_key(base) => {
                    let off = ix_vals[base].saturating_add(*byte_offset);
                    ix_vals.insert(*dst, off);
                }
                _ => {}
            }
        }
    }
    let mut stats = IxParamStats {
        score: 0,
        access_count: 0,
        max_disp: 0,
        in_loop: false,
        in_call: false,
        only_entry_bb: true,
        has_store: false,
        all_byte_reads: true,
    };
    for (bi, bb) in func.blocks.iter().enumerate() {
        let bb_in_loop = in_loop_bbs.contains(&bb.id);
        let weight = if bb_in_loop { 8 } else { 1 };
        for inst in &bb.insts {
            let mut touches = false;
            match inst {
                IrInst::FieldAddr { base, .. } if ix_vals.contains_key(base) => {
                    touches = true;
                    stats.score += weight;
                }
                IrInst::LoadPtr { addr, ty, .. } if ix_vals.contains_key(addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.max_disp = stats.max_disp.max(ix_vals[addr]);
                    if program.type_size(ty) != 1 {
                        stats.all_byte_reads = false;
                    }
                }
                IrInst::StorePtr { addr, .. } if ix_vals.contains_key(addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.max_disp = stats.max_disp.max(ix_vals[addr]);
                    stats.has_store = true;
                    stats.all_byte_reads = false;
                }
                IrInst::MemSet { dst_addr, .. } if ix_vals.contains_key(dst_addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.max_disp = stats.max_disp.max(ix_vals[dst_addr]);
                    stats.has_store = true;
                    stats.all_byte_reads = false;
                }
                IrInst::MemCopy {
                    dst_addr, src_addr, ..
                } if ix_vals.contains_key(dst_addr) || ix_vals.contains_key(src_addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    if let Some(&d) = ix_vals.get(dst_addr) {
                        stats.max_disp = stats.max_disp.max(d);
                        stats.has_store = true;
                    }
                    if let Some(&s) = ix_vals.get(src_addr) {
                        stats.max_disp = stats.max_disp.max(s);
                    }
                    stats.all_byte_reads = false;
                }
                IrInst::StateTag { machine_addr, .. } if ix_vals.contains_key(machine_addr) => {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.max_disp = stats.max_disp.max(ix_vals[machine_addr]);
                }
                IrInst::StateTransition { machine_addr, .. }
                    if ix_vals.contains_key(machine_addr) =>
                {
                    touches = true;
                    stats.score += weight;
                    stats.access_count += 1;
                    stats.max_disp = stats.max_disp.max(ix_vals[machine_addr]);
                    stats.has_store = true;
                    stats.all_byte_reads = false;
                }
                IrInst::Call { args, .. } if args.iter().any(|a| ix_vals.contains_key(a)) => {
                    touches = true;
                    stats.in_call = true;
                }
                IrInst::IndexAddr { base, .. } if ix_vals.contains_key(base) => {
                    touches = true;
                    stats.score += weight;
                    stats.all_byte_reads = false;
                }
                _ => {}
            }
            if touches {
                if bb_in_loop {
                    stats.in_loop = true;
                }
                if bi != 0 {
                    stats.only_entry_bb = false;
                }
            }
        }
    }
    stats
}

pub(super) fn ix_static_elem_score(func: &IrFunction, ise: &IxStaticElem) -> (usize, bool) {
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop_bbs: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop_bbs.extend(lp.body.iter().copied());
    }
    let mut vals: HashSet<ValueId> = ise.index_vals.iter().copied().collect();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::LoadLocal { dst, slot, .. } if ise.alias_slots.contains_key(slot) => {
                    vals.insert(*dst);
                }
                IrInst::FieldAddr { dst, base, .. } if vals.contains(base) => {
                    vals.insert(*dst);
                }
                _ => {}
            }
        }
    }
    let mut score = 0usize;
    let mut used_in_loop = false;
    for bb in &func.blocks {
        let bb_in_loop = in_loop_bbs.contains(&bb.id);
        let weight = if bb_in_loop { 8 } else { 1 };
        for inst in &bb.insts {
            match inst {
                IrInst::FieldAddr { base, .. }
                | IrInst::LoadPtr { addr: base, .. }
                | IrInst::StorePtr { addr: base, .. }
                | IrInst::MemSet { dst_addr: base, .. }
                    if vals.contains(base) =>
                {
                    score += weight;
                    if bb_in_loop {
                        used_in_loop = true;
                    }
                }
                IrInst::MemCopy {
                    dst_addr, src_addr, ..
                } if vals.contains(dst_addr) || vals.contains(src_addr) => {
                    score += weight;
                    if bb_in_loop {
                        used_in_loop = true;
                    }
                }
                _ => {}
            }
        }
    }
    (score, used_in_loop)
}

/// Returns `true` when `ptr_slot` is the stepped pointer of a scan-loop shape (`header` loads
/// a single 1-byte field from `ptr_slot` and branches directly to `latch`, where `ptr_slot` is
/// incremented by a constant stride), so `detect_scan_loops` will keep it in `HL` on the hot path.
pub(super) fn is_scan_loop_ptr_slot(
    program: &IrProgram,
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    ptr_slot: SlotId,
) -> bool {
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    for lp in cfg.natural_loops() {
        let (Some(&hdr_bi), Some(&latch_bi)) =
            (id_to_idx.get(&lp.header), id_to_idx.get(&lp.latch))
        else {
            continue;
        };
        if hdr_bi == latch_bi {
            continue;
        }
        let hdr_bb = &func.blocks[hdr_bi];
        let Terminator::Branch {
            then_bb, else_bb, ..
        } = hdr_bb.term
        else {
            continue;
        };
        if then_bb != lp.latch && else_bb != lp.latch {
            continue;
        }
        let latch_bb = &func.blocks[latch_bi];
        let latch_updates_ptr = latch_bb
            .insts
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == ptr_slot));
        if !latch_updates_ptr {
            continue;
        }
        // Header reads `ptr_slot` and performs a single 1-byte `LoadPtr` (no calls or stores).
        let mut reads_ptr = false;
        let mut load1_count = 0usize;
        let mut hdr_ok = true;
        for inst in &hdr_bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } if *slot == ptr_slot => reads_ptr = true,
                IrInst::LoadPtr {
                    ty,
                    volatile: false,
                    ..
                } if program.type_size(ty) == 1 => load1_count += 1,
                IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::BinOp {
                    op: IrBinOp::Eq | IrBinOp::Ne,
                    ..
                } => {}
                _ => {
                    hdr_ok = false;
                    break;
                }
            }
        }
        if hdr_ok && reads_ptr && load1_count == 1 {
            return true;
        }
    }
    false
}

pub(super) fn is_plain_2b_cast(program: &IrProgram, from_ty: &IrType, to_ty: &IrType) -> bool {
    program.type_size(from_ty) == 2
        && program.type_size(to_ty) == 2
        && !matches!(from_ty, IrType::Fixed { .. })
        && !matches!(to_ty, IrType::Fixed { .. })
}

pub(super) struct IxStaticCand {
    global: u32,
    base_offset: u16,
    elem_size: u16,
    len: u16,
    hoist_param: Option<SlotId>,
    roots: BTreeSet<ValueId>,
}

pub(super) struct IxStaticEvalCtx<'a> {
    pub program: &'a IrProgram,
    pub func: &'a IrFunction,
    pub cfg: &'a aun_ir::cfg::Cfg,
    pub in_loop: &'a HashSet<BlockId>,
    pub slot_store_vals: &'a HashMap<SlotId, Vec<ValueId>>,
    pub slot_addr_vals: &'a HashMap<SlotId, Vec<ValueId>>,
}

pub(super) fn eval_ix_static_cand(
    ctx: &IxStaticEvalCtx<'_>,
    cand: &IxStaticCand,
    require_min_accesses: bool,
) -> Option<((usize, bool, usize), IxStaticElem)> {
    let IxStaticEvalCtx {
        program,
        func,
        cfg,
        in_loop,
        slot_store_vals,
        slot_addr_vals,
    } = *ctx;
    let mut ix_vals: HashMap<ValueId, i32> = cand.roots.iter().map(|&r| (r, 0)).collect();
    let mut candidate_alias_slots: BTreeMap<SlotId, i8> = BTreeMap::new();
    let mut alias_addr_vals: HashMap<ValueId, i8> = HashMap::new();

    loop {
        let mut changed = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&d) = candidate_alias_slots.get(slot) {
                            let prev = ix_vals.insert(*dst, d as i32);
                            if prev != Some(d as i32) {
                                changed = true;
                            }
                        }
                    }
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } => {
                        if let Some(&d) = alias_addr_vals.get(addr) {
                            let prev = ix_vals.insert(*dst, d as i32);
                            if prev != Some(d as i32) {
                                changed = true;
                            }
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if is_plain_2b_cast(program, from_ty, to_ty) => {
                        if let Some(&d) = ix_vals.get(val) {
                            let prev = ix_vals.insert(*dst, d);
                            if prev != Some(d) {
                                changed = true;
                            }
                        }
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&d) = ix_vals.get(base) {
                            let new_disp = d + (*byte_offset as i32);
                            if !(-128..=124).contains(&new_disp) {
                                return None;
                            }
                            let prev = ix_vals.insert(*dst, new_disp);
                            if prev != Some(new_disp) {
                                changed = true;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for (&slot, vals) in slot_store_vals {
            if candidate_alias_slots.contains_key(&slot) || vals.is_empty() {
                continue;
            }
            if let Some(&first_d) = ix_vals.get(&vals[0])
                && (-128..=124).contains(&first_d)
                && vals.iter().all(|v| ix_vals.get(v) == Some(&first_d))
            {
                let addrs = slot_addr_vals.get(&slot).map(Vec::as_slice).unwrap_or(&[]);
                let addrs_only_loadptr = addrs.iter().all(|&av| {
                    func.blocks.iter().all(|b| {
                        b.insts.iter().all(|u| {
                            !u.uses_val(av)
                                || matches!(u, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == av)
                        }) && !matches!(
                            b.term,
                            Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == av
                        )
                    })
                });
                if addrs_only_loadptr {
                    let disp_i8 = first_d as i8;
                    candidate_alias_slots.insert(slot, disp_i8);
                    for &av in addrs {
                        alias_addr_vals.insert(av, disp_i8);
                    }
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }

    let mut access_count = 0usize;
    let mut in_loop_access_count = 0usize;
    let mut access_score = 0usize;
    for bb in &func.blocks {
        let in_lp = in_loop.contains(&bb.id);
        let weight = if in_lp { 8 } else { 1 };
        for inst in &bb.insts {
            for (&v, &disp) in &ix_vals {
                if !inst.uses_val(v) {
                    continue;
                }
                let ok = match inst {
                    IrInst::FieldAddr { base, .. } => *base == v,
                    IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                    IrInst::Cast { dst, val, .. } => *val == v && ix_vals.contains_key(dst),
                    IrInst::StoreLocal { slot, val, .. } => {
                        candidate_alias_slots.get(slot).copied() == Some(disp as i8) && *val == v
                    }
                    IrInst::LoadPtr { addr, .. } => {
                        if *addr == v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::StorePtr { addr, val, .. } => {
                        if *addr == v && *val != v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MemSet { dst_addr, val, .. } => {
                        if *dst_addr == v && *val != v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MemCopy {
                        dst_addr, src_addr, ..
                    } => {
                        if *dst_addr == v || *src_addr == v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MemFill { dst_addr, .. } => {
                        if *dst_addr == v {
                            access_count += 1;
                            if in_lp {
                                in_loop_access_count += 1;
                            }
                            access_score += weight;
                            true
                        } else {
                            false
                        }
                    }
                    IrInst::MakeSlice { ptr, len, .. } => *ptr == v && *len != v,
                    IrInst::StateTag { machine_addr, .. } => *machine_addr == v && disp == 0,
                    IrInst::StateTransition {
                        machine_addr,
                        field_vals,
                        ..
                    } => {
                        *machine_addr == v
                            && disp == 0
                            && field_vals.iter().all(|(_, fv, _)| *fv != v)
                    }
                    IrInst::CallIndirect { addr, .. } => *addr != v,
                    IrInst::Call { .. } | IrInst::ExternCall { .. } => true,
                    _ => false,
                };
                if !ok {
                    return None;
                }
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && ix_vals.contains_key(&v)
        {
            return None;
        }
    }

    let rank = (access_score, cand.hoist_param.is_some(), access_count);
    Some((
        rank,
        IxStaticElem {
            global: cand.global,
            base_offset: cand.base_offset,
            elem_size: cand.elem_size,
            len: cand.len,
            hoist_param: cand.hoist_param,
            index_vals: cand.roots.clone(),
            alias_slots: candidate_alias_slots,
            hoist_param_vals: HashSet::new(),
            hoist_param_dead_in_body: false,
            hoist_local: None,
            hoist_local_inst_idx: None,
            hoist_local_vals: HashSet::new(),
        },
    ))
    .filter(|_| {
        access_count >= 1
            && (!require_min_accesses || access_count >= 3 || in_loop_access_count >= 2)
    })
}

/// Collects mapping `ValueId -> (param SlotId, narrowed)` for unmodified scalar unsigned params and
/// their single-store immutable alias locals within `func`.
pub(super) fn collect_param_idx_vals(
    program: &IrProgram,
    func: &IrFunction,
) -> HashMap<ValueId, (SlotId, bool)> {
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut single_store: Vec<Option<(BlockId, usize, ValueId)>> = vec![None; func.locals.len()];
    let mut load_locs: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); func.locals.len()];
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < store_counts.len() {
                        store_counts[s] += 1;
                        if store_counts[s] == 1 {
                            single_store[s] = Some((bb.id, ii, *val));
                        } else {
                            single_store[s] = None;
                        }
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < load_locs.len() {
                        load_locs[s].push((bb.id, ii));
                    }
                }
                _ => {}
            }
        }
    }

    let mut param_alias_slots: HashMap<SlotId, (SlotId, bool)> = HashMap::new();
    for (s, local) in func.locals.iter().enumerate().take(func.param_count) {
        if !addr_escaped[s]
            && store_counts[s] == 0
            && matches!(program.type_size(&local.ty), 1 | 2)
            && !is_signed_ty(&local.ty)
        {
            param_alias_slots.insert(s as SlotId, (s as SlotId, false));
        }
    }

    let mut param_idx_vals: HashMap<ValueId, (SlotId, bool)> = HashMap::new();
    loop {
        let mut added_slot = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        if let Some(&(slot, narrowed)) = param_idx_vals.get(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                        {
                            let from_sz = program.type_size(from_ty);
                            let to_sz = program.type_size(to_ty);
                            if matches!(from_sz, 1 | 2) && to_sz == 2 {
                                param_idx_vals.insert(*dst, (slot, narrowed));
                            } else if from_sz == 2 && to_sz == 1 {
                                param_idx_vals.insert(*dst, (slot, true));
                            }
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&(pslot, narrowed)) = param_alias_slots.get(slot) {
                            param_idx_vals.insert(*dst, (pslot, narrowed));
                        }
                    }
                    _ => {}
                }
            }
        }
        for s in func.param_count..func.locals.len() {
            let slot = s as SlotId;
            if param_alias_slots.contains_key(&slot)
                || addr_escaped[s]
                || store_counts[s] != 1
                || !matches!(program.type_size(&func.locals[s].ty), 1 | 2)
                || is_signed_ty(&func.locals[s].ty)
            {
                continue;
            }
            if let Some((s_bb, s_ii, sval)) = single_store[s]
                && let Some(&(pslot, narrowed)) = param_idx_vals.get(&sval)
                && cfg.is_reachable(s_bb)
                && load_locs[s].iter().all(|&(l_bb, l_ii)| {
                    !cfg.is_reachable(l_bb)
                        || (if l_bb == s_bb {
                            s_ii < l_ii
                        } else {
                            cfg.dominates(s_bb, l_bb)
                        })
                })
            {
                param_alias_slots.insert(slot, (pslot, narrowed));
                added_slot = true;
            }
        }
        if !added_slot {
            break;
        }
    }
    param_idx_vals
}

/// Promotes a hot invariant `&STATIC_GLOBAL[.field*][idx]` element pointer to `IX` when `IX`
/// is otherwise unused and all derived field accesses fit `-128..=124`.
/// Returns `(strict_elem, hoist_param_cands)` where `strict_elem` requires `>= 3` accesses
/// (or `>= 2` in loop) and `hoist_param_cands` contains the best relaxed (`>= 1` access)
/// candidate for each distinct `(global, base_offset, elem_size, hoist_param)` key.
pub(super) fn detect_ix_static_elem(
    program: &IrProgram,
    func: &IrFunction,
) -> (Option<IxStaticElem>, Vec<IxStaticElem>) {
    if !can_use_ix_in_fn(program, func) || func.blocks.is_empty() {
        return (None, Vec::new());
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut single_store: Vec<Option<(BlockId, usize, ValueId)>> = vec![None; func.locals.len()];
    let mut load_locs: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); func.locals.len()];
    let mut slot_store_vals: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    let mut slot_addr_vals: HashMap<SlotId, Vec<ValueId>> = HashMap::new();
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, slot } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                    slot_addr_vals.entry(*slot).or_default().push(*dst);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < store_counts.len() {
                        store_counts[s] += 1;
                        if store_counts[s] == 1 {
                            single_store[s] = Some((bb.id, ii, *val));
                        } else {
                            single_store[s] = None;
                        }
                    }
                    if s >= func.param_count {
                        slot_store_vals.entry(*slot).or_default().push(*val);
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    let s = *slot as usize;
                    if s < load_locs.len() {
                        load_locs[s].push((bb.id, ii));
                    }
                }
                _ => {}
            }
        }
    }

    let mut param_alias_slots: HashMap<SlotId, (SlotId, bool)> = HashMap::new();
    for (s, local) in func.locals.iter().enumerate().take(func.param_count) {
        if !addr_escaped[s]
            && store_counts[s] == 0
            && matches!(program.type_size(&local.ty), 1 | 2)
            && !is_signed_ty(&local.ty)
        {
            param_alias_slots.insert(s as SlotId, (s as SlotId, false));
        }
    }

    let mut static_bases: HashMap<ValueId, (u32, u16)> = HashMap::new();
    let mut static_base_slots: HashMap<SlotId, (u32, u16)> = HashMap::new();
    let mut const_ints: HashSet<ValueId> = HashSet::new();
    let mut param_idx_vals: HashMap<ValueId, (SlotId, bool)> = HashMap::new();

    loop {
        let mut added_slot = false;
        for &bi in cfg.rpo_indices() {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, .. } => {
                        const_ints.insert(*dst);
                    }
                    IrInst::AddrGlobal { dst, global } => {
                        static_bases.insert(*dst, (*global, 0));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(gid, off)) = static_bases.get(base)
                            && let Some(new_off) = off.checked_add(*byte_offset)
                        {
                            static_bases.insert(*dst, (gid, new_off));
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } => {
                        if is_plain_2b_cast(program, from_ty, to_ty)
                            && let Some(&b) = static_bases.get(val)
                        {
                            static_bases.insert(*dst, b);
                        }
                        if let Some(&(slot, narrowed)) = param_idx_vals.get(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                        {
                            let from_sz = program.type_size(from_ty);
                            let to_sz = program.type_size(to_ty);
                            if matches!(from_sz, 1 | 2) && to_sz == 2 {
                                param_idx_vals.insert(*dst, (slot, narrowed));
                            } else if from_sz == 2 && to_sz == 1 {
                                param_idx_vals.insert(*dst, (slot, true));
                            }
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if let Some(&sb) = static_base_slots.get(slot) {
                            static_bases.insert(*dst, sb);
                        }
                        if let Some(&(pslot, narrowed)) = param_alias_slots.get(slot) {
                            param_idx_vals.insert(*dst, (pslot, narrowed));
                        }
                    }
                    _ => {}
                }
            }
        }
        for s in func.param_count..func.locals.len() {
            let slot = s as SlotId;
            if addr_escaped[s]
                || store_counts[s] != 1
                || !matches!(program.type_size(&func.locals[s].ty), 1 | 2)
            {
                continue;
            }
            let Some((s_bb, s_ii, sval)) = single_store[s] else {
                continue;
            };
            let dom_ok = cfg.is_reachable(s_bb)
                && load_locs[s].iter().all(|&(l_bb, l_ii)| {
                    !cfg.is_reachable(l_bb)
                        || (if l_bb == s_bb {
                            s_ii < l_ii
                        } else {
                            cfg.dominates(s_bb, l_bb)
                        })
                });
            if !dom_ok {
                continue;
            }
            if !static_base_slots.contains_key(&slot)
                && program.type_size(&func.locals[s].ty) == 2
                && let Some(&sb) = static_bases.get(&sval)
            {
                static_base_slots.insert(slot, sb);
                added_slot = true;
            }
            if !param_alias_slots.contains_key(&slot)
                && !is_signed_ty(&func.locals[s].ty)
                && let Some(&(pslot, narrowed)) = param_idx_vals.get(&sval)
            {
                param_alias_slots.insert(slot, (pslot, narrowed));
                added_slot = true;
            }
        }
        if !added_slot {
            break;
        }
    }

    #[derive(Clone, Copy)]
    struct SiteInfo {
        dst: ValueId,
        global: u32,
        base_offset: u16,
        elem_size: u16,
        len: u16,
        param_slot: Option<SlotId>,
    }
    let mut sites: Vec<SiteInfo> = Vec::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        for inst in &bb.insts {
            if let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                ..
            } = inst
                && *elem_size >= 1
                && !const_ints.contains(index)
                && static_bases.contains_key(base)
            {
                let (gid, base_off) = static_bases[base];
                let param_slot = param_idx_vals.get(index).and_then(|&(pslot, narrowed)| {
                    let allow = !narrowed
                        || (*len > 0 && *len <= 256)
                        || program.type_size(&func.locals[pslot as usize].ty) == 1;
                    allow.then_some(pslot)
                });
                sites.push(SiteInfo {
                    dst: *dst,
                    global: gid,
                    base_offset: base_off,
                    elem_size: *elem_size,
                    len: *len,
                    param_slot,
                });
            }
        }
    }

    if sites.is_empty() {
        return (None, Vec::new());
    }

    type StaticElemRank = (usize, bool, usize);
    type StaticElemKey = (u32, u16, u16, SlotId);
    let eval_ctx = IxStaticEvalCtx {
        program,
        func,
        cfg: &cfg,
        in_loop: &in_loop,
        slot_store_vals: &slot_store_vals,
        slot_addr_vals: &slot_addr_vals,
    };
    let mut best: Option<(StaticElemRank, IxStaticElem)> = None;
    let mut relaxed_by_key: HashMap<StaticElemKey, (StaticElemRank, IxStaticElem)> = HashMap::new();
    let mut record_relaxed = |rank: (usize, bool, usize), elem: IxStaticElem| {
        if let Some(hp) = elem.hoist_param {
            let key = (elem.global, elem.base_offset, elem.elem_size, hp);
            if relaxed_by_key.get(&key).is_none_or(|(br, _)| rank > *br) {
                relaxed_by_key.insert(key, (rank, elem));
            }
        }
    };
    let mut valid_single_sites: HashSet<ValueId> = HashSet::new();
    let mut by_param_key: HashMap<(u32, u16, SlotId, u16), Vec<SiteInfo>> = HashMap::new();
    for &s in &sites {
        if let Some(pslot) = s.param_slot {
            by_param_key
                .entry((s.global, s.base_offset, pslot, s.elem_size))
                .or_default()
                .push(s);
        }
        let cand = IxStaticCand {
            global: s.global,
            base_offset: s.base_offset,
            elem_size: s.elem_size,
            len: s.len,
            hoist_param: s.param_slot,
            roots: BTreeSet::from([s.dst]),
        };
        if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &cand, true) {
            valid_single_sites.insert(s.dst);
            if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                best = Some((rank, elem.clone()));
            }
            record_relaxed(rank, elem);
        } else if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &cand, false) {
            valid_single_sites.insert(s.dst);
            record_relaxed(rank, elem);
        }
    }

    let make_group_cand = |gid: u32, base_off: u16, pslot: SlotId, esz: u16, group: &[SiteInfo]| {
        let group_len = if group.iter().all(|s| s.len == 0) {
            0
        } else if group.iter().all(|s| s.len > 0) {
            group.iter().map(|s| s.len).max().unwrap_or(1)
        } else {
            u16::MAX
        };
        IxStaticCand {
            global: gid,
            base_offset: base_off,
            elem_size: esz,
            len: group_len,
            hoist_param: Some(pslot),
            roots: group.iter().map(|s| s.dst).collect(),
        }
    };

    for ((gid, base_off, pslot, esz), group) in by_param_key {
        if group.len() < 2 {
            continue;
        }
        let full_cand = make_group_cand(gid, base_off, pslot, esz, &group);
        if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &full_cand, true) {
            if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                best = Some((rank, elem.clone()));
            }
            record_relaxed(rank, elem);
            continue;
        } else if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &full_cand, false) {
            record_relaxed(rank, elem);
            continue;
        }
        let filtered: Vec<SiteInfo> = group
            .into_iter()
            .filter(|s| valid_single_sites.contains(&s.dst))
            .collect();
        if filtered.len() >= 2 {
            let sub_cand = make_group_cand(gid, base_off, pslot, esz, &filtered);
            if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &sub_cand, true) {
                if best.as_ref().is_none_or(|(br, _)| rank > *br) {
                    best = Some((rank, elem.clone()));
                }
                record_relaxed(rank, elem);
            } else if let Some((rank, elem)) = eval_ix_static_cand(&eval_ctx, &sub_cand, false) {
                record_relaxed(rank, elem);
            }
        }
    }

    let finalize = |mut elem: IxStaticElem, allow_hoist_local: bool| -> IxStaticElem {
        if let Some(hp) = elem.hoist_param {
            let allow_narrow = (elem.len > 0 && elem.len <= 256)
                || program.type_size(&func.locals[hp as usize].ty) == 1;
            elem.hoist_param_vals = param_idx_vals
                .iter()
                .filter_map(|(&vid, &(slot, narrowed))| {
                    (slot == hp && (!narrowed || allow_narrow)).then_some(vid)
                })
                .collect();
            elem.hoist_param_dead_in_body = is_hoist_param_dead_in_body(func, hp, &elem.index_vals);
        } else if allow_hoist_local && elem.index_vals.len() == 1 {
            populate_hoist_local(program, func, &addr_escaped, &mut elem);
        }
        elem
    };

    let mut hoist_cands: Vec<((usize, bool, usize), IxStaticElem)> = relaxed_by_key
        .into_values()
        .map(|(rank, elem)| (rank, finalize(elem, false)))
        .collect();
    hoist_cands.sort_by(|a, b| {
        b.0.cmp(&a.0).then_with(|| {
            (a.1.global, a.1.base_offset, a.1.elem_size, a.1.hoist_param).cmp(&(
                b.1.global,
                b.1.base_offset,
                b.1.elem_size,
                b.1.hoist_param,
            ))
        })
    });
    (
        best.map(|(_, elem)| finalize(elem, true)),
        hoist_cands.into_iter().map(|(_, e)| e).collect(),
    )
}

pub(super) fn populate_hoist_local(
    program: &IrProgram,
    func: &IrFunction,
    addr_escaped: &[bool],
    elem: &mut IxStaticElem,
) {
    let Some(&root_dst) = elem.index_vals.iter().next() else {
        return;
    };
    let mut def_loc: Option<(usize, usize, ValueId)> = None;
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::IndexAddr { dst, index, .. } = inst
                && *dst == root_dst
            {
                def_loc = Some((bi, ii, *index));
                break;
            }
        }
        if def_loc.is_some() {
            break;
        }
    }
    let Some((def_bi, def_ii, mut cur_v)) = def_loc else {
        return;
    };
    let def_bb = &func.blocks[def_bi];
    // Walk backward within `def_bb` through unsigned/plain casts to a `LoadLocal(iv_slot)`.
    let mut cast_end_ii = def_ii;
    let iv_slot = loop {
        let mut next: Option<(usize, ValueId)> = None;
        let mut found_slot: Option<(usize, SlotId)> = None;
        for (ii, inst) in def_bb.insts[..cast_end_ii].iter().enumerate().rev() {
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if *dst == cur_v
                    && !is_signed_ty(from_ty)
                    && matches!(program.type_size(from_ty), 1 | 2)
                    && program.type_size(to_ty) == 2
                    && !matches!(from_ty, IrType::Fixed { .. })
                    && !matches!(to_ty, IrType::Fixed { .. }) =>
                {
                    next = Some((ii, *val));
                    break;
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if *dst == cur_v
                        && !addr_escaped.get(*slot as usize).copied().unwrap_or(true)
                        && !is_signed_ty(ty)
                        && matches!(program.type_size(ty), 1 | 2) =>
                {
                    found_slot = Some((ii, *slot));
                    break;
                }
                _ => {}
            }
        }
        if let Some((load_ii, slot)) = found_slot {
            if def_bb.insts[(load_ii + 1)..def_ii]
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            {
                return;
            }
            break slot;
        } else if let Some((cii, prev_v)) = next {
            cast_end_ii = cii;
            cur_v = prev_v;
        } else {
            return;
        }
    };

    let mut vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && *slot == iv_slot
            {
                vals.insert(*dst);
            } else if let IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } = inst
                && vals.contains(val)
                && !is_signed_ty(from_ty)
                && matches!(program.type_size(from_ty), 1 | 2)
                && program.type_size(to_ty) == 2
                && !matches!(from_ty, IrType::Fixed { .. })
                && !matches!(to_ty, IrType::Fixed { .. })
            {
                vals.insert(*dst);
            }
        }
    }
    elem.hoist_local = Some((iv_slot, def_bb.id));
    elem.hoist_local_inst_idx = Some(def_ii);
    elem.hoist_local_vals = vals;
}

pub(super) fn collect_ise_derived_vals(
    program: &IrProgram,
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    ise: &IxStaticElem,
) -> HashSet<ValueId> {
    let mut vals: HashSet<ValueId> = ise.index_vals.iter().copied().collect();
    for _ in 0..4 {
        let mut added = false;
        for &bi in cfg.rpo_indices() {
            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if ise.alias_slots.contains_key(slot) => {
                        added |= vals.insert(*dst);
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if vals.contains(val) && is_plain_2b_cast(program, from_ty, to_ty) => {
                        added |= vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if vals.contains(base) => {
                        added |= vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }
    vals
}

pub(super) fn find_inner_loop_entry(
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    hdr: BlockId,
    inner_bbs: &HashSet<BlockId>,
) -> Option<(usize, Option<BlockId>)> {
    let mut outside_hdr_preds = cfg
        .reachable_preds(hdr)
        .into_iter()
        .filter(|p| !inner_bbs.contains(p));
    let pre_bb_id = outside_hdr_preds.next()?;
    if outside_hdr_preds.next().is_some() {
        return None;
    }
    let non_hdr_outside_pred = inner_bbs.iter().any(|&b| {
        b != hdr
            && cfg
                .reachable_preds(b)
                .into_iter()
                .any(|p| !inner_bbs.contains(&p))
    });
    if non_hdr_outside_pred {
        return None;
    }
    let pre_bb_idx = func.blocks.iter().position(|b| b.id == pre_bb_id)?;
    let skip_bb = match func.blocks[pre_bb_idx].term {
        Terminator::Goto(t) if t == hdr => None,
        Terminator::Branch {
            then_bb, else_bb, ..
        } if then_bb == hdr && !inner_bbs.contains(&else_bb) => Some(else_bb),
        Terminator::Branch {
            then_bb, else_bb, ..
        } if else_bb == hdr && !inner_bbs.contains(&then_bb) => Some(then_bb),
        _ => return None,
    };
    Some((pre_bb_idx, skip_bb))
}

pub(super) fn partition_inner_exits(
    cfg: &aun_ir::cfg::Cfg,
    inner_bbs: &HashSet<BlockId>,
    pre_branch_skip_bb: Option<BlockId>,
) -> (HashSet<BlockId>, HashSet<BlockId>) {
    let mut pure_exit_bbs = HashSet::new();
    let mut mixed_exit_bbs = HashSet::new();
    for &b in inner_bbs {
        for &succ in cfg.succs(b) {
            if !inner_bbs.contains(&succ) {
                let is_pure = pre_branch_skip_bb != Some(succ)
                    && cfg
                        .reachable_preds(succ)
                        .into_iter()
                        .all(|p| inner_bbs.contains(&p));
                if is_pure {
                    pure_exit_bbs.insert(succ);
                } else {
                    mixed_exit_bbs.insert(succ);
                }
            }
        }
    }
    (pure_exit_bbs, mixed_exit_bbs)
}

/// Checks if an inner loop using `lslot` (`ix_local_slot`) can coexist with outer `outer_ise`
/// by bracketing with `push ix`/`pop ix` (and spilling outer IX to scratch when interleaved).
pub(super) fn detect_ix_inner_region_local(
    program: &IrProgram,
    func: &IrFunction,
    lslot: SlotId,
    outer_ise: &IxStaticElem,
) -> Option<IxInnerRegion> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    for (bi, bb) in func.blocks.iter().enumerate() {
        if !cfg.is_reachable(func.blocks[bi].id) {
            continue;
        }
        if bb
            .insts
            .iter()
            .any(|inst| matches!(inst, IrInst::AddrLocal { slot, .. } if *slot == lslot))
        {
            return None;
        }
    }

    let ise_vals = collect_ise_derived_vals(program, func, &cfg, outer_ise);

    let mut by_header: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for lp in loops {
        by_header
            .entry(lp.header)
            .or_default()
            .extend(lp.body.iter().copied());
    }

    let mut lslot_vals: HashSet<ValueId> = HashSet::new();
    for _ in 0..4 {
        let mut added = false;
        for &bi in cfg.rpo_indices() {
            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == lslot => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if lslot_vals.contains(base) => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                    } if lslot_vals.contains(val) && is_plain_2b_cast(program, from_ty, to_ty) => {
                        added |= lslot_vals.insert(*dst);
                    }
                    IrInst::BinOp { dst, lhs, rhs, .. }
                        if lslot_vals.contains(lhs) || lslot_vals.contains(rhs) =>
                    {
                        added |= lslot_vals.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if !added {
            break;
        }
    }

    for (hdr, inner_bbs) in by_header {
        let Some((pre_bb_idx, pre_branch_skip_bb)) =
            find_inner_loop_entry(func, &cfg, hdr, &inner_bbs)
        else {
            continue;
        };

        let mut init_inst_idx = None;
        let mut valid_lslot_scope = true;
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) || inner_bbs.contains(&bb.id) {
                continue;
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                match inst {
                    IrInst::StoreLocal { slot, .. } if *slot == lslot => {
                        if bi == pre_bb_idx && init_inst_idx.is_none() {
                            init_inst_idx = Some(ii);
                        } else {
                            valid_lslot_scope = false;
                            break;
                        }
                    }
                    IrInst::LoadLocal { slot, .. } if *slot == lslot => {
                        valid_lslot_scope = false;
                        break;
                    }
                    _ if lslot_vals.iter().any(|&v| inst.uses_val(v)) => {
                        valid_lslot_scope = false;
                        break;
                    }
                    _ => {}
                }
            }
            if !valid_lslot_scope {
                break;
            }
            if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                && lslot_vals.contains(&v)
            {
                valid_lslot_scope = false;
                break;
            }
        }
        let Some(init_ii) = init_inst_idx else {
            continue;
        };
        if !valid_lslot_scope {
            continue;
        }

        // Check whether outer `ise` is accessed inside `pre_bb[init_ii..]` (not supported for
        // non-spilled path; if inside `inner_bbs`, mark `spill_outer_ix = true`).
        let pre_after_touches_outer = func.blocks[pre_bb_idx].insts[init_ii..].iter().any(|inst| {
            inst.dst().is_some_and(|d| ise_vals.contains(&d))
                || ise_vals.iter().any(|&v| inst.uses_val(v))
                || matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                        if outer_ise.alias_slots.contains_key(slot)
                )
        });
        if pre_after_touches_outer {
            continue;
        }

        let spill_outer_ix = func.blocks.iter().any(|bb| {
            inner_bbs.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    inst.dst().is_some_and(|d| ise_vals.contains(&d))
                        || ise_vals.iter().any(|&v| inst.uses_val(v))
                        || matches!(
                            inst,
                            IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                                if outer_ise.alias_slots.contains_key(slot)
                        )
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if ise_vals.contains(&v)
                ))
        });

        let (pure_exit_bbs, mixed_exit_bbs) =
            partition_inner_exits(&cfg, &inner_bbs, pre_branch_skip_bb);
        return Some(IxInnerRegion {
            pre_bb_idx,
            header_id: hdr,
            kind: IxInnerKind::LocalSlot {
                init_inst_idx: init_ii,
            },
            inner_bbs,
            pure_exit_bbs,
            mixed_exit_bbs,
            pre_branch_skip_bb,
            spill_outer_ix,
            use_iy: false,
        });
    }
    None
}

/// Checks if an inner loop using a non-hoisted inner `IxStaticElem` (`inner_ise`) can coexist
/// with an outer param-hoisted `outer_ise` via `push ix` on entry and `pop ix` on exit (spilling
/// outer `IX` to cross-block scratch whenever `outer_ise` pointers/calls are interleaved).
pub(super) fn detect_ix_inner_region_static(
    program: &IrProgram,
    func: &IrFunction,
    inner_ise: &IxStaticElem,
    outer_ise: &IxStaticElem,
) -> Option<IxInnerRegion> {
    if func.blocks.is_empty() || inner_ise.hoist_param.is_some() || outer_ise.hoist_param.is_none()
    {
        return None;
    }
    if inner_ise
        .index_vals
        .iter()
        .any(|v| outer_ise.index_vals.contains(v))
        || inner_ise
            .alias_slots
            .keys()
            .any(|s| outer_ise.alias_slots.contains_key(s))
    {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    let inner_vals = collect_ise_derived_vals(program, func, &cfg, inner_ise);
    let outer_vals = collect_ise_derived_vals(program, func, &cfg, outer_ise);
    if inner_vals.iter().any(|v| outer_vals.contains(v)) {
        return None;
    }

    // Every block defining/using `inner_vals` or accessing `inner_ise.alias_slots` must lie
    // inside the chosen inner loop's blocks.
    let mut required_bbs: HashSet<BlockId> = HashSet::new();
    for bb in &func.blocks {
        if !cfg.is_reachable(bb.id) {
            continue;
        }
        let touches_inner = bb.insts.iter().any(|inst| {
            inst.dst().is_some_and(|d| inner_vals.contains(&d))
                || inner_vals.iter().any(|&v| inst.uses_val(v))
                || matches!(
                    inst,
                    IrInst::LoadLocal { slot, .. }
                        | IrInst::StoreLocal { slot, .. }
                        | IrInst::AddrLocal { slot, .. }
                        if inner_ise.alias_slots.contains_key(slot)
                )
        }) || matches!(
            bb.term,
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                if inner_vals.contains(&v)
        );
        if touches_inner {
            required_bbs.insert(bb.id);
        }
    }
    if required_bbs.is_empty() {
        return None;
    }

    let mut by_header: HashMap<BlockId, HashSet<BlockId>> = HashMap::new();
    for lp in loops {
        by_header
            .entry(lp.header)
            .or_default()
            .extend(lp.body.iter().copied());
    }

    // Prefer the smallest enclosing loop whose body contains all `required_bbs`.
    let mut cands: Vec<(usize, BlockId, HashSet<BlockId>)> = by_header
        .into_iter()
        .filter(|(_, body)| required_bbs.is_subset(body))
        .map(|(h, body)| (body.len(), h, body))
        .collect();
    cands.sort_by_key(|&(len, h, _)| (len, h));

    for (_, hdr, inner_bbs) in cands {
        let Some((pre_bb_idx, pre_branch_skip_bb)) =
            find_inner_loop_entry(func, &cfg, hdr, &inner_bbs)
        else {
            continue;
        };
        let spill_outer_ix = func.blocks.iter().any(|bb| {
            inner_bbs.contains(&bb.id)
                && (bb.insts.iter().any(|inst| {
                    inst.dst().is_some_and(|d| outer_vals.contains(&d))
                        || outer_vals.iter().any(|&v| inst.uses_val(v))
                        || matches!(
                            inst,
                            IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. }
                                if outer_ise.alias_slots.contains_key(slot)
                        )
                }) || matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if outer_vals.contains(&v)
                ))
        });
        let (pure_exit_bbs, mixed_exit_bbs) =
            partition_inner_exits(&cfg, &inner_bbs, pre_branch_skip_bb);
        return Some(IxInnerRegion {
            pre_bb_idx,
            header_id: hdr,
            kind: IxInnerKind::StaticElem(inner_ise.clone()),
            inner_bbs,
            pure_exit_bbs,
            mixed_exit_bbs,
            pre_branch_skip_bb,
            spill_outer_ix,
            use_iy: false,
        });
    }
    None
}

/// Detects an outer loop where `lslot` (`ix_local_slot`) steps through `&G[0] + base_offset` by
/// `elem_size` in lockstep with a scalar induction variable `iv_slot` (`0, 1, ...`).
pub(super) fn detect_ix_loop_lockstep(
    program: &IrProgram,
    func: &IrFunction,
    lslot: SlotId,
) -> Option<IxLoopLockstep> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return None;
    }

    let mut addr_escaped = vec![false; func.locals.len()];
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut static_addrs: HashMap<ValueId, (u32, u16)> = HashMap::new();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    if (*slot as usize) < addr_escaped.len() {
                        addr_escaped[*slot as usize] = true;
                    }
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrGlobal { dst, global } => {
                    static_addrs.insert(*dst, (*global, 0));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    if let Some(&(gid, off)) = static_addrs.get(base)
                        && let Some(no) = off.checked_add(*byte_offset)
                    {
                        static_addrs.insert(*dst, (gid, no));
                    }
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if is_plain_2b_cast(program, from_ty, to_ty) => {
                    if let Some(&sa) = static_addrs.get(val) {
                        static_addrs.insert(*dst, sa);
                    }
                }
                _ => {}
            }
        }
    }

    // Helper: trace a stepped `val` in `bb` back to `LoadLocal(slot) + k` before `store_ii`.
    let match_slot_step =
        |bb: &BasicBlock, target_slot: SlotId, store_ii: usize, val: ValueId| -> Option<i64> {
            let mut slot_loads: HashSet<ValueId> = HashSet::new();
            let mut step_vals: HashMap<ValueId, i64> = HashMap::new();
            for inst in &bb.insts[..store_ii] {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } if *slot == target_slot => {
                        slot_loads.insert(*dst);
                    }
                    IrInst::StoreLocal { slot, .. } if *slot == target_slot => {
                        slot_loads.clear();
                        step_vals.clear();
                    }
                    IrInst::Cast {
                        dst,
                        val: cv,
                        from_ty,
                        to_ty,
                    } if !is_signed_ty(from_ty)
                        && matches!(program.type_size(from_ty), 1 | 2)
                        && matches!(program.type_size(to_ty), 1 | 2) =>
                    {
                        if slot_loads.contains(cv) {
                            slot_loads.insert(*dst);
                        }
                        if let Some(&k) = step_vals.get(cv) {
                            step_vals.insert(*dst, k);
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } => {
                        if slot_loads.contains(lhs)
                            && let Some(&k) = const_ints.get(rhs)
                        {
                            step_vals.insert(*dst, k);
                        } else if slot_loads.contains(rhs)
                            && let Some(&k) = const_ints.get(lhs)
                        {
                            step_vals.insert(*dst, k);
                        }
                    }
                    _ => {}
                }
            }
            step_vals.get(&val).copied()
        };

    let mut by_header: HashMap<BlockId, Vec<&aun_ir::cfg::NaturalLoop>> = HashMap::new();
    for lp in loops {
        by_header.entry(lp.header).or_default().push(lp);
    }

    let mut best: Option<(usize, IxLoopLockstep)> = None;
    for (hdr, grp) in by_header {
        if grp.len() != 1 {
            continue;
        }
        let lp = grp[0];
        let mut outside_hdr_preds = cfg
            .reachable_preds(hdr)
            .into_iter()
            .filter(|p| !lp.body.contains(p));
        let Some(pre_id) = outside_hdr_preds.next() else {
            continue;
        };
        if outside_hdr_preds.next().is_some() {
            continue;
        }
        if lp.body.iter().any(|&b| {
            b != hdr
                && cfg
                    .reachable_preds(b)
                    .into_iter()
                    .any(|p| !lp.body.contains(&p))
        }) {
            continue;
        }
        let Some(pre_bi) = func.blocks.iter().position(|b| b.id == pre_id) else {
            continue;
        };
        let pre_entry_ok = match func.blocks[pre_bi].term {
            Terminator::Goto(t) => t == hdr,
            Terminator::Branch {
                then_bb, else_bb, ..
            } => {
                (then_bb == hdr && !lp.body.contains(&else_bb))
                    || (else_bb == hdr && !lp.body.contains(&then_bb))
            }
            _ => false,
        };
        if !pre_entry_ok {
            continue;
        }
        let Some(latch_bi) = func.blocks.iter().position(|b| b.id == lp.latch) else {
            continue;
        };

        // Preheader must initialize `lslot` to `&STATIC_GLOBAL + base_offset`.
        let pre_ptr_val = func.blocks[pre_bi].insts.iter().rev().find_map(|inst| {
            matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == lslot).then(|| match inst {
                IrInst::StoreLocal { val, .. } => *val,
                _ => unreachable!(),
            })
        });
        let Some((global, base_offset)) = pre_ptr_val.and_then(|v| static_addrs.get(&v).copied())
        else {
            continue;
        };

        // Check `lslot` stores across `lp.body`: only in `latch_bi`, exactly once, stepping by `elem_size >= 1`.
        let lslot_clean = lp.body.iter().all(|&bid| {
            bid == lp.latch
                || func.blocks.iter().find(|b| b.id == bid).is_some_and(|b| {
                    !b.insts
                        .iter()
                        .any(|i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == lslot))
                })
        });
        if !lslot_clean {
            continue;
        }
        let latch_bb = &func.blocks[latch_bi];
        let lslot_stores: Vec<(usize, ValueId)> = latch_bb
            .insts
            .iter()
            .enumerate()
            .filter_map(|(ii, inst)| match inst {
                IrInst::StoreLocal { slot, val, .. } if *slot == lslot => Some((ii, *val)),
                _ => None,
            })
            .collect();
        if lslot_stores.len() != 1 {
            continue;
        }
        let (lslot_store_ii, lslot_step_v) = lslot_stores[0];
        let Some(step_k) = match_slot_step(latch_bb, lslot, lslot_store_ii, lslot_step_v) else {
            continue;
        };
        let Ok(elem_size) = u16::try_from(step_k) else {
            continue;
        };
        if elem_size == 0 {
            continue;
        }

        // Find a matching `iv_slot` initialized to `0` along `pre_id`'s single-pred chain and
        // stepped by `+1` in `latch_bi`.
        for (s_idx, local) in func.locals.iter().enumerate() {
            let iv_slot = s_idx as SlotId;
            if iv_slot == lslot
                || addr_escaped[s_idx]
                || is_signed_ty(&local.ty)
                || !matches!(program.type_size(&local.ty), 1 | 2)
            {
                continue;
            }
            let pre_iv_zero = {
                let mut found = None;
                let mut cur = pre_id;
                for _ in 0..3 {
                    if let Some(bb) = func.blocks.iter().find(|b| b.id == cur)
                        && let Some(is_zero) = bb.insts.iter().rev().find_map(|inst| {
                            matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == iv_slot)
                                .then(|| match inst {
                                    IrInst::StoreLocal { val, .. } => {
                                        const_ints.get(val) == Some(&0)
                                    }
                                    _ => unreachable!(),
                                })
                        })
                    {
                        found = Some(is_zero);
                        break;
                    }
                    let preds = cfg.reachable_preds(cur);
                    if preds.len() == 1 {
                        cur = preds[0];
                    } else {
                        break;
                    }
                }
                found
            };
            if pre_iv_zero != Some(true) {
                continue;
            }
            let iv_clean = lp.body.iter().all(|&bid| {
                bid == lp.latch
                    || func.blocks.iter().find(|b| b.id == bid).is_some_and(|b| {
                        !b.insts.iter().any(
                            |i| matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot),
                        )
                    })
            });
            if !iv_clean {
                continue;
            }
            let iv_stores: Vec<(usize, ValueId)> = latch_bb
                .insts
                .iter()
                .enumerate()
                .filter_map(|(ii, inst)| match inst {
                    IrInst::StoreLocal { slot, val, .. } if *slot == iv_slot => Some((ii, *val)),
                    _ => None,
                })
                .collect();
            if iv_stores.len() != 1 {
                continue;
            }
            let (iv_store_ii, iv_step_v) = iv_stores[0];
            if match_slot_step(latch_bb, iv_slot, iv_store_ii, iv_step_v) != Some(1) {
                continue;
            }
            let latch_call_limit_ii = lslot_store_ii.min(iv_store_ii);
            if latch_bb.insts[latch_call_limit_ii..].iter().any(|i| {
                matches!(
                    i,
                    IrInst::Call { .. } | IrInst::ExternCall { .. } | IrInst::CallIndirect { .. }
                )
            }) {
                continue;
            }

            let mut iv_vals: HashSet<ValueId> = HashSet::new();
            let mut call_cnt = 0usize;
            for &bi in cfg.rpo_indices() {
                let b = &func.blocks[bi];
                if !lp.body.contains(&b.id) {
                    continue;
                }
                let limit = if b.id == lp.latch {
                    latch_call_limit_ii
                } else {
                    b.insts.len()
                };
                for inst in &b.insts[..limit] {
                    match inst {
                        IrInst::LoadLocal { dst, slot, .. } if *slot == iv_slot => {
                            iv_vals.insert(*dst);
                        }
                        IrInst::Cast {
                            dst,
                            val,
                            from_ty,
                            to_ty,
                        } if iv_vals.contains(val)
                            && !is_signed_ty(from_ty)
                            && !is_signed_ty(to_ty)
                            && !matches!(from_ty, IrType::Fixed { .. })
                            && !matches!(to_ty, IrType::Fixed { .. })
                            && matches!(program.type_size(from_ty), 1 | 2)
                            && matches!(program.type_size(to_ty), 1 | 2) =>
                        {
                            iv_vals.insert(*dst);
                        }
                        IrInst::Call { .. } => call_cnt += 1,
                        _ => {}
                    }
                }
            }
            let loop_bbs: HashSet<BlockId> = lp.body.iter().copied().collect();
            if best.as_ref().is_none_or(|(bc, _)| call_cnt > *bc) {
                best = Some((
                    call_cnt,
                    IxLoopLockstep {
                        global,
                        base_offset,
                        elem_size,
                        iv_slot,
                        iv_vals,
                        loop_bbs,
                        latch_bb: lp.latch,
                        latch_call_limit_ii,
                    },
                ));
            }
        }
    }
    best.map(|(_, ls)| ls)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn call_site_matches_callee_ix(
    caller: &IrFunction,
    caller_fa: &FnAnalysis,
    caller_cfg: Option<&aun_ir::cfg::Cfg>,
    bb_idx: usize,
    bb_id: BlockId,
    inst_idx: usize,
    args: &[ValueId],
    callee_ise: &IxStaticElem,
    callee_hp: SlotId,
) -> bool {
    let Some(&arg_v) = args.get(callee_hp as usize) else {
        return false;
    };
    if let Some(ref reg) = caller_fa.ix_inner_region
        && !reg.use_iy
        && let IxInnerKind::LocalSlot { init_inst_idx } = reg.kind
        && reg.pre_bb_idx == bb_idx
        && inst_idx >= init_inst_idx
    {
        return false;
    }
    // Inside `inner_bbs`, allow fast calls only when outer IX is spilled to scratch
    // (and note `Analyze` sets `spill_outer_ix = true` whenever any call inside `inner_bbs` matches!).
    if let Some(c_ise) = caller_fa.ix_static_elem.as_ref()
        && c_ise.global == callee_ise.global
        && c_ise.base_offset == callee_ise.base_offset
        && c_ise.elem_size == callee_ise.elem_size
    {
        if c_ise.hoist_param.is_some() && c_ise.hoist_param_vals.contains(&arg_v) {
            return true;
        }
        if let (Some((iv_slot, def_bb)), Some(def_ii), Some(cfg)) =
            (c_ise.hoist_local, c_ise.hoist_local_inst_idx, caller_cfg)
            && c_ise.hoist_local_vals.contains(&arg_v)
            && cfg.dominates(def_bb, bb_id)
            && (bb_id != def_bb || inst_idx > def_ii)
        {
            let clobbers = |i: &IrInst| {
                matches!(i, IrInst::StoreLocal { slot, .. } if *slot == iv_slot || caller_fa.ix_local_slot == Some(*slot))
                    || matches!(i, IrInst::IndexAddr { dst, .. } if c_ise.index_vals.contains(dst))
            };
            if bb_id == def_bb {
                if !caller.blocks[bb_idx].insts[(def_ii + 1)..inst_idx]
                    .iter()
                    .any(clobbers)
                {
                    return true;
                }
            } else if let Some(def_bi) = caller.blocks.iter().position(|b| b.id == def_bb)
                && !caller.blocks[def_bi].insts[(def_ii + 1)..]
                    .iter()
                    .any(clobbers)
                && !caller.blocks[bb_idx].insts[..inst_idx].iter().any(clobbers)
            {
                let mut visited: HashSet<BlockId> = HashSet::new();
                let mut stack: Vec<BlockId> = Vec::new();
                for p in cfg.reachable_preds(bb_id) {
                    if p != def_bb && visited.insert(p) {
                        stack.push(p);
                    }
                }
                let mut ok = true;
                while let Some(cur) = stack.pop() {
                    if let Some(c_bb) = caller.blocks.iter().find(|b| b.id == cur)
                        && c_bb.insts.iter().any(clobbers)
                    {
                        ok = false;
                        break;
                    }
                    for p in cfg.reachable_preds(cur) {
                        if p != def_bb && visited.insert(p) {
                            stack.push(p);
                        }
                    }
                }
                if ok {
                    return true;
                }
            }
        }
    }
    if let Some(ref ls) = caller_fa.ix_loop_lockstep
        && ls.global == callee_ise.global
        && ls.base_offset == callee_ise.base_offset
        && ls.elem_size == callee_ise.elem_size
        && ls.loop_bbs.contains(&bb_id)
        && (bb_id != ls.latch_bb || inst_idx < ls.latch_call_limit_ii)
        && ls.iv_vals.contains(&arg_v)
    {
        return true;
    }
    false
}

pub(super) fn is_hoist_param_dead_in_body(
    func: &IrFunction,
    hp: SlotId,
    index_vals: &BTreeSet<ValueId>,
) -> bool {
    static EMPTY_FAST: std::sync::LazyLock<HashSet<(usize, usize)>> =
        std::sync::LazyLock::new(HashSet::new);
    is_hoist_param_dead_in_body_with_calls(func, hp, index_vals, 0, &EMPTY_FAST, &[])
}

pub(super) fn is_hoist_param_dead_in_body_with_calls(
    func: &IrFunction,
    hp: SlotId,
    index_vals: &BTreeSet<ValueId>,
    caller_len: u16,
    fast_calls: &HashSet<(usize, usize)>,
    fns: &[FnAnalysis],
) -> bool {
    let mut load_vals: Vec<ValueId> = Vec::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } if *slot == hp => return false,
                IrInst::LoadLocal { dst, slot, .. } if *slot == hp => {
                    load_vals.push(*dst);
                }
                _ => {}
            }
        }
    }
    if load_vals.is_empty() {
        return true;
    }
    let is_dead_call = |bi: usize, ii: usize, cid: u32, args: &[ValueId], v: ValueId| -> bool {
        if !fast_calls.contains(&(bi, ii)) {
            return false;
        }
        let Some(c_fa) = fns.get(cid as usize) else {
            return false;
        };
        let Some(c_ise) = c_fa.ix_static_elem.as_ref() else {
            return false;
        };
        if !c_fa.has_ix_static_fast_entry
            || !c_ise.hoist_param_dead_in_body
            || !(c_ise.len == 0 || caller_len > 0)
        {
            return false;
        }
        let Some(k_hp) = c_ise.hoist_param else {
            return false;
        };
        args.get(k_hp as usize) == Some(&v)
            && args
                .iter()
                .enumerate()
                .all(|(j, &av)| j == k_hp as usize || av != v)
    };
    let is_dead_direct_use = |bi: usize, ii: usize, inst: &IrInst, v: ValueId| -> bool {
        match inst {
            IrInst::IndexAddr { dst, index, .. } if index_vals.contains(dst) && *index == v => true,
            IrInst::Call {
                func: cid, args, ..
            } => is_dead_call(bi, ii, *cid, args, v),
            _ => false,
        }
    };
    let only_used_by_promoted_or_dead_call = |v: ValueId| -> bool {
        for (bi, bb) in func.blocks.iter().enumerate() {
            for (ii, inst) in bb.insts.iter().enumerate() {
                if !inst.uses_val(v) {
                    continue;
                }
                match inst {
                    IrInst::Cast { dst, val, .. } if *val == v => {
                        for (bi2, bb2) in func.blocks.iter().enumerate() {
                            for (ii2, inst2) in bb2.insts.iter().enumerate() {
                                if inst2.uses_val(*dst)
                                    && !is_dead_direct_use(bi2, ii2, inst2, *dst)
                                {
                                    return false;
                                }
                            }
                            if matches!(
                                bb2.term,
                                Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. }
                                    if tv == *dst
                            ) {
                                return false;
                            }
                        }
                    }
                    _ if is_dead_direct_use(bi, ii, inst, v) => {}
                    _ => return false,
                }
            }
            if matches!(
                bb.term,
                Terminator::Return(Some(tv)) | Terminator::Branch { cond: tv, .. } if tv == v
            ) {
                return false;
            }
        }
        true
    };
    load_vals
        .into_iter()
        .all(only_used_by_promoted_or_dead_call)
}
