mod regions;
pub(super) use regions::*;

use super::*;
use aun_ir::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

/// Returns `true` when every `ExternCall` parameter bound to `v` is a 2-byte register/stack
/// operand that Z80 `ExternCall` codegen can materialize directly from `IX` at `disp == 0` (#639).
fn extern_call_ix_arg_supported(
    program: &IrProgram,
    extern_fn: u32,
    args: &[ValueId],
    v: ValueId,
) -> bool {
    let Some(ef) = program.externs.get(extern_fn as usize) else {
        return false;
    };
    args.iter()
        .zip(ef.params.iter())
        .all(|(&arg_val, (_, pty, reg))| {
            if arg_val != v {
                return true;
            }
            program.type_size(pty) == 2
                && matches!(
                    reg.to_ascii_lowercase().as_str(),
                    "ix" | "iy" | "hl" | "de" | "bc" | "stack"
                )
        })
}

pub(super) fn can_use_ix_in_fn(program: &IrProgram, func: &IrFunction) -> bool {
    if func.interrupt_source.is_some()
        || matches!(
            program.target.as_ref().map(|t| t.resolved_cpu()),
            Some(Ok(aun_ir::TargetCpu::Z80(v))) if !v.has_index_regs()
        )
        || program
            .target
            .as_ref()
            .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("ix")))
    {
        return false;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::InlineAsm(asm) => {
                    let touches_ix =
                        |r: &str| matches!(r.to_ascii_lowercase().as_str(), "ix" | "ixh" | "ixl");
                    let safe = asm.clobbers.as_deref().is_some_and(|cs| {
                        !cs.iter().any(|c| touches_ix(c))
                            && !asm.inputs.iter().any(|(r, _, _)| touches_ix(r))
                            && !asm.outputs.iter().any(|(r, _, _)| touches_ix(r))
                            && !asm.dst.iter().any(|(r, _, _)| touches_ix(r))
                    });
                    if !safe {
                        return false;
                    }
                }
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
                        // #959: Keep in-range offsets in `ix_vals`; leave out-of-range fields
                        // (> +124) unpromoted so codegen materializes `HL = IX + off` only there.
                        if (-128..=124).contains(&new_disp) {
                            ix_vals.insert(*dst, new_disp);
                        }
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
                            // #959: Call sites materialize `IX + disp` for non-zero sub-field args.
                            IrInst::Call { .. } => true,
                            IrInst::StateDispatch { .. } => disp == 0,
                            IrInst::ExternCall {
                                extern_fn, args, ..
                            } => {
                                disp == 0
                                    && extern_call_ix_arg_supported(program, *extern_fn, args, v)
                            }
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
pub(super) type IxLocalResult = (
    SlotId,
    Vec<SlotId>,
    usize,
    bool,
    HashMap<BlockId, Vec<(ValueId, i8)>>,
);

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
    let mut cands: Vec<IxBestCandidate> = Vec::new();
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
                        op: op @ (IrBinOp::Add | IrBinOp::Sub),
                        mode,
                        ty,
                        lhs,
                        rhs,
                        ..
                    } if *mode != ArithMode::Saturating && program.type_size(ty) == 2 => {
                        let is_step = match op {
                            IrBinOp::Add => {
                                (ix_vals.get(lhs) == Some(&(0, bi, epoch))
                                    && const_ints
                                        .get(rhs)
                                        .is_some_and(|&k| (-32768..=32767).contains(&k)))
                                    || (ix_vals.get(rhs) == Some(&(0, bi, epoch))
                                        && const_ints
                                            .get(lhs)
                                            .is_some_and(|&k| (-32768..=32767).contains(&k)))
                            }
                            IrBinOp::Sub => {
                                ix_vals.get(lhs) == Some(&(0, bi, epoch))
                                    && const_ints
                                        .get(rhs)
                                        .is_some_and(|&k| (-32767..=32768).contains(&k))
                            }
                            _ => false,
                        };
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
                            IrInst::Call { .. } | IrInst::StateDispatch { .. } => disp == 0,
                            IrInst::ExternCall {
                                extern_fn, args, ..
                            } => {
                                disp == 0
                                    && extern_call_ix_arg_supported(program, *extern_fn, args, v)
                            }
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
            // #942: Skip IX promotion for a non-loop single-BB write-only contiguous 1-byte
            // struct initialization (`v.x0 = x0; v.y0 = y0; ...`): walking `HL` with `ld (hl), r;
            // inc hl` avoids `push ix; push hl; pop ix; pop ix` (54T) and 19T `(ix + d)` stores.
            if !used_in_loop && deref_or_field_count >= 2 && {
                let disp_map: HashMap<ValueId, i32> =
                    ix_vals.iter().map(|(&k, &(d, _, _))| (k, d)).collect();
                is_single_bb_write_only_seq_byte_stores(
                    program,
                    func,
                    &disp_map,
                    |inst| matches!(inst, IrInst::StoreLocal { slot, .. } if *slot == cslot),
                    |slot| slot == cslot,
                )
            } {
                continue;
            }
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
            // `ptr += stride`), or a call-free single-pointer 1-byte loop where every access
            // has `disp == 0`, the hot loop already runs in `HL` without needing `IX`'s
            // displacement offset. Promoting to `IX` only adds `push/pop ix`, `HL<->IX`
            // transfers, and 3-4 B DD-prefixed encodings (#127, #607, #608).
            if !feeds_ix_callee
                && !has_nonzero_field
                && (is_scan_loop_ptr_slot(program, func, &cfg, cslot)
                    || is_simple_disp0_byte_loop_ptr(program, func, &cfg, cslot))
            {
                continue;
            }
            let rank = (feeds_ix_callee, has_nonzero_field, score);
            cands.push((rank, cslot, used_in_loop, entry_addrs));
        }
    }
    if cands.is_empty() {
        return None;
    }
    // #650: If candidate `alias` is solely written by copying another candidate `root` (e.g.
    // an inlined `&T` helper parameter inside a loop whose induction pointer is `root`),
    // credit `alias`'s rank/score to `root` and prefer `root` over `alias`. That lets `root`
    // win `IX` and `detect_ix_local_alias_slots` absorb `alias` at zero runtime cost instead
    // of placing `alias` in `IX` and `root` in `IY` with a per-iteration `push iy; pop ix`.
    let mut alias_of: HashMap<SlotId, SlotId> = HashMap::new();
    if cands.len() >= 2 {
        let cand_slots: HashSet<SlotId> = cands.iter().map(|c| c.1).collect();
        let mut val_root: HashMap<ValueId, SlotId> = HashMap::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::LoadLocal { dst, slot, .. } = inst
                    && cand_slots.contains(slot)
                {
                    val_root.insert(*dst, *slot);
                }
            }
        }
        loop {
            let before = val_root.len();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } = inst
                        && *byte_offset <= 127
                        && !val_root.contains_key(dst)
                        && let Some(&rs) = val_root.get(base)
                    {
                        val_root.insert(*dst, rs);
                    }
                }
            }
            if val_root.len() == before {
                break;
            }
        }
        for &cslot in &cand_slots {
            let mut single_root: Option<SlotId> = None;
            let mut ok = true;
            let mut has_store = false;
            for bb in &func.blocks {
                for inst in &bb.insts {
                    if let IrInst::StoreLocal { slot, val, .. } = inst
                        && *slot == cslot
                    {
                        has_store = true;
                        let Some(&rs) = val_root.get(val) else {
                            ok = false;
                            break;
                        };
                        if rs == cslot {
                            ok = false;
                            break;
                        }
                        if let Some(prev) = single_root {
                            if prev != rs {
                                ok = false;
                                break;
                            }
                        } else {
                            single_root = Some(rs);
                        }
                    }
                }
                if !ok {
                    break;
                }
            }
            if ok
                && has_store
                && let Some(root) = single_root
            {
                alias_of.insert(cslot, root);
            }
        }
        // Resolve transitive alias chains while guarding against cycles.
        let mut resolved: HashMap<SlotId, SlotId> = HashMap::new();
        for (&a, &r0) in &alias_of {
            let mut cur = r0;
            let mut seen = HashSet::from([a]);
            while let Some(&nxt) = alias_of.get(&cur) {
                if !seen.insert(cur) {
                    cur = a;
                    break;
                }
                cur = nxt;
            }
            if cur != a {
                resolved.insert(a, cur);
            }
        }
        alias_of = resolved;
        if !alias_of.is_empty() {
            let mut bonus: HashMap<SlotId, (bool, bool, usize)> = HashMap::new();
            for &(rank, cslot, _, _) in &cands {
                if let Some(&root) = alias_of.get(&cslot) {
                    let entry = bonus.entry(root).or_insert((false, false, 0));
                    entry.0 |= rank.0;
                    entry.1 |= rank.1;
                    entry.2 = entry.2.saturating_add(rank.2);
                }
            }
            for (rank, cslot, _, _) in &mut cands {
                if let Some(&(f_ix, nz, sc)) = bonus.get(cslot) {
                    rank.0 |= f_ix;
                    rank.1 |= nz;
                    rank.2 = rank.2.saturating_add(sc);
                }
            }
        }
    }
    cands.sort_by(|a, b| {
        let a_root = !alias_of.contains_key(&a.1);
        let b_root = !alias_of.contains_key(&b.1);
        (b.0.0, b_root, b.0.1, b.0.2)
            .cmp(&(a.0.0, a_root, a.0.1, a.0.2))
            .then_with(|| a.1.cmp(&b.1))
    });
    let (best_rank, best_slot, best_in_loop, mut merged_entry_addrs) = cands.remove(0);
    let mut extra_slots: Vec<SlotId> = Vec::new();
    if !cands.is_empty() {
        // Compute per-slot block occupancy (live_in, live_out, def, use, entry_addrs) so
        // non-overlapping pointer slots in disjoint loops can reuse `IX` at zero extra cost (#250).
        let cand_slot_set: HashSet<SlotId> = std::iter::once(best_slot)
            .chain(cands.iter().map(|c| c.1))
            .collect();
        let slot_live = aun_ir::cfg::LocalSlotLiveness::compute(&cfg, func, &cand_slot_set);
        let span_blocks = |slot: SlotId, entry_addrs: &HashMap<BlockId, Vec<(ValueId, i8)>>| {
            let mut bbs = slot_live.active_blocks(slot);
            for &bid in entry_addrs.keys() {
                if let Some(&bi) = id_to_idx.get(&bid) {
                    bbs.insert(bi);
                }
            }
            bbs
        };
        let mut used_blocks = span_blocks(best_slot, &merged_entry_addrs);
        for (_, cand_slot, _, cand_entry_addrs) in cands {
            let cand_bbs = span_blocks(cand_slot, &cand_entry_addrs);
            if !cand_bbs.is_empty() && cand_bbs.is_disjoint(&used_blocks) {
                used_blocks.extend(cand_bbs);
                for (bid, entries) in cand_entry_addrs {
                    merged_entry_addrs.entry(bid).or_default().extend(entries);
                }
                extra_slots.push(cand_slot);
            }
        }
    }
    Some((
        best_slot,
        extra_slots,
        best_rank.2,
        best_in_loop,
        merged_entry_addrs,
    ))
}

pub(super) struct IxParamStats {
    pub(super) score: usize,
    pub(super) access_count: usize,
    pub(super) byte_access_count: usize,
    pub(super) wide_access_count: usize,
    pub(super) far_field_count: usize,
    pub(super) nonzero_call_count: usize,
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
    let mut far_field_count = 0usize;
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
                    if off <= 124 {
                        ix_vals.insert(*dst, off);
                    } else {
                        far_field_count += 1;
                    }
                }
                _ => {}
            }
        }
    }
    let mut stats = IxParamStats {
        score: 0,
        access_count: 0,
        byte_access_count: 0,
        wide_access_count: 0,
        far_field_count,
        nonzero_call_count: 0,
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
                IrInst::FieldAddr { dst, base, .. } if ix_vals.contains_key(base) => {
                    if ix_vals.contains_key(dst) {
                        touches = true;
                        stats.score += weight;
                    }
                }
                IrInst::LoadPtr { addr, ty, .. } if ix_vals.contains_key(addr) => {
                    touches = true;
                    let sz = program.type_size(ty);
                    // #960: 1-byte `(ix+d)` is 3 B / 19 T (big win), while 2-byte `(ix+d)` is
                    // 6 B / 38 T; weight 1-byte accesses higher than 2/4-byte accesses.
                    if sz == 1 {
                        stats.byte_access_count += 1;
                        stats.score += weight * 2;
                    } else {
                        stats.wide_access_count += 1;
                        stats.score += weight;
                        stats.all_byte_reads = false;
                    }
                    stats.access_count += 1;
                    stats.max_disp = stats.max_disp.max(ix_vals[addr]);
                }
                IrInst::StorePtr { addr, ty, .. } if ix_vals.contains_key(addr) => {
                    touches = true;
                    let sz = program.type_size(ty);
                    if sz == 1 {
                        stats.byte_access_count += 1;
                        stats.score += weight * 2;
                    } else {
                        stats.wide_access_count += 1;
                        stats.score += weight;
                    }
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
                IrInst::Call { args, .. } | IrInst::ExternCall { args, .. }
                    if args.iter().any(|a| ix_vals.contains_key(a)) =>
                {
                    touches = true;
                    if args.iter().any(|a| ix_vals.get(a).is_some_and(|&d| d != 0)) {
                        stats.nonzero_call_count += 1;
                    } else {
                        stats.in_call = true;
                    }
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

/// Returns `true` when `ptr_slot` is only dereferenced inside call-free single-pointer 1-byte
/// loops (with `disp == 0` and no competing 16-bit arithmetic or secondary pointers), so keeping
/// the pointer in `HL`/`DE` avoids `push/pop ix` and DD-prefix bloat without needing post-codegen
/// IX->HL loop demotion (#607, #608).
fn is_simple_disp0_byte_loop_ptr(
    program: &IrProgram,
    func: &IrFunction,
    cfg: &aun_ir::cfg::Cfg,
    ptr_slot: SlotId,
) -> bool {
    let loops = cfg.natural_loops();
    if loops.is_empty() {
        return false;
    }
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut ptr_vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::LoadLocal { dst, slot, .. } = inst
                && *slot == ptr_slot
            {
                ptr_vals.insert(*dst);
            }
        }
    }
    if ptr_vals.is_empty() {
        return false;
    }
    let mut touching_loops: Vec<usize> = Vec::new();
    for (li, lp) in loops.iter().enumerate() {
        let mut reads = false;
        let mut stores = false;
        for &bid in &lp.body {
            let Some(&bi) = id_to_idx.get(&bid) else {
                continue;
            };
            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::LoadLocal { slot, .. } if *slot == ptr_slot => reads = true,
                    IrInst::StoreLocal { slot, .. } if *slot == ptr_slot => stores = true,
                    _ => {}
                }
            }
        }
        if reads && stores {
            touching_loops.push(li);
        }
    }
    if touching_loops.is_empty() {
        return false;
    }
    let mut loop_bbs: HashSet<BlockId> = HashSet::new();
    for &li in &touching_loops {
        loop_bbs.extend(loops[li].body.iter().copied());
    }
    // Reject if `ptr_slot` is dereferenced outside the touching loops.
    for bb in &func.blocks {
        if loop_bbs.contains(&bb.id) {
            continue;
        }
        for inst in &bb.insts {
            if matches!(inst, IrInst::LoadLocal { slot, .. } if *slot == ptr_slot) {
                return false;
            }
        }
    }
    // Every touching loop body must be call-free, touch only `ptr_slot` for memory ops,
    // and perform no competing 16-bit arithmetic outside stepping `ptr_slot`.
    let mut ptr_step_vals: HashSet<ValueId> = HashSet::new();
    for &bid in &loop_bbs {
        let Some(&bi) = id_to_idx.get(&bid) else {
            return false;
        };
        for inst in &func.blocks[bi].insts {
            if let IrInst::StoreLocal { slot, val, .. } = inst
                && *slot == ptr_slot
            {
                ptr_step_vals.insert(*val);
            }
        }
    }
    for &bid in &loop_bbs {
        let Some(&bi) = id_to_idx.get(&bid) else {
            return false;
        };
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::LoadPtr { addr, ty, .. } => {
                    if !ptr_vals.contains(addr) || program.type_size(ty) != 1 {
                        return false;
                    }
                }
                IrInst::StorePtr { addr, ty, .. } => {
                    if !ptr_vals.contains(addr) || program.type_size(ty) != 1 {
                        return false;
                    }
                }
                IrInst::BinOp {
                    dst, op, ty, lhs, ..
                } => {
                    if program.type_size(ty) > 1
                        && !(*op == IrBinOp::Add
                            && ptr_step_vals.contains(dst)
                            && ptr_vals.contains(lhs))
                    {
                        return false;
                    }
                }
                IrInst::Call { .. }
                | IrInst::ExternCall { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::InlineAsm(_)
                | IrInst::MemCopy { .. }
                | IrInst::MemSet { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::AddrGlobal { .. } => return false,
                _ => {}
            }
        }
    }
    true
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

/// #942: Returns `true` when all definitions and uses of `ix_vals` occur in a single basic block
/// and consist solely of contiguous, monotonically non-decreasing (step `<= 2`) non-volatile
/// 1-byte `StorePtr`s with no `HL`-clobbering instructions in between.
fn is_single_bb_write_only_seq_byte_stores(
    program: &IrProgram,
    func: &IrFunction,
    ix_vals: &HashMap<ValueId, i32>,
    is_root_inst: impl Fn(&IrInst) -> bool,
    is_alias_slot: impl Fn(SlotId) -> bool,
) -> bool {
    let mut single_bb: Option<usize> = None;
    for (bi, bb) in func.blocks.iter().enumerate() {
        let touches = bb
            .insts
            .iter()
            .any(|inst| is_root_inst(inst) || ix_vals.keys().any(|&v| inst.uses_val(v)));
        if touches {
            if single_bb.is_some() {
                return false;
            }
            single_bb = Some(bi);
        }
    }
    let Some(bi) = single_bb else {
        return false;
    };
    let bb = &func.blocks[bi];
    let first_root_idx = bb.insts.iter().position(&is_root_inst);
    let last_use_idx = bb
        .insts
        .iter()
        .rposition(|inst| ix_vals.keys().any(|&v| inst.uses_val(v)));
    let (Some(first_i), Some(last_i)) = (first_root_idx, last_use_idx) else {
        return false;
    };
    if first_i >= last_i {
        return false;
    }
    let mut cur_off = 0i32;
    let mut seq_stores = 0usize;
    for inst in &bb.insts[(first_i + 1)..=last_i] {
        match inst {
            IrInst::StorePtr {
                addr,
                ty,
                volatile: false,
                ..
            } if ix_vals.contains_key(addr) => {
                let disp = ix_vals[addr];
                if program.type_size(ty) != 1 || disp < cur_off || disp - cur_off > 2 {
                    return false;
                }
                cur_off = disp;
                seq_stores += 1;
            }
            IrInst::FieldAddr { base, .. } if ix_vals.contains_key(base) => {}
            IrInst::Cast {
                dst,
                val,
                from_ty,
                to_ty,
            } if (ix_vals.contains_key(val) && ix_vals.contains_key(dst))
                || (program.type_size(from_ty) == 1 && program.type_size(to_ty) == 1) => {}
            IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {}
            IrInst::AddrLocal { slot, .. } if is_alias_slot(*slot) => {}
            IrInst::LoadPtr {
                dst,
                volatile: false,
                ..
            } if ix_vals.contains_key(dst) => {}
            IrInst::StoreLocal { slot, .. } if is_alias_slot(*slot) => {}
            IrInst::LoadLocal { dst, ty, .. }
                if ix_vals.contains_key(dst) || program.type_size(ty) == 1 => {}
            _ => return false,
        }
    }
    seq_stores >= 2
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

    // #942: When a non-loop static element is only written sequentially in a single basic block
    // via contiguous 1-byte `StorePtr`s (e.g. pushing a 5-byte queue entry `v.x0 = x0; ...`),
    // walking `HL` (`ld (hl), r; inc hl`) avoids `push ix; push hl; pop ix; pop ix` (54T) and
    // 19T `ld (ix + d), r` stores (~90T saved). Skip IX promotion in that case.
    if cand.hoist_param.is_none()
        && in_loop_access_count == 0
        && access_count >= 2
        && is_single_bb_write_only_seq_byte_stores(
            program,
            func,
            &ix_vals,
            |inst| inst.dst().is_some_and(|d| cand.roots.contains(&d)),
            |slot| candidate_alias_slots.contains_key(&slot),
        )
    {
        return None;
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

/// Returns `true` when `func` is a single-block, call-free leaf function whose parameter 0
/// (`pslot == 0`, passed in `HL`) is only accessed via small sequential 1-byte pointer offsets
/// (step `<= 2`, no `HL`-clobbering instructions between accesses). Walking `HL` directly with
/// `(hl)` + `inc hl`/`dec hl` avoids `push ix; push hl; pop ix; ...; pop ix` and 19 T `(ix+d)`
/// traffic (#591).
pub(in crate::analysis) fn is_sequential_hl_leaf_ptr(
    program: &IrProgram,
    func: &IrFunction,
    pslot: SlotId,
) -> bool {
    if pslot != 0 || func.blocks.len() != 1 || func.param_count == 0 {
        return false;
    }
    if func.param_count > 2 || (func.param_count == 2 && program.type_size(&func.locals[1].ty) != 1)
    {
        return false;
    }
    let bb = &func.blocks[0];
    let mut consts: HashMap<ValueId, i64> = HashMap::new();
    let mut ptr_off: HashMap<ValueId, i32> = HashMap::new();
    let mut last_off = 0i32;
    let mut access_count = 0usize;
    for inst in &bb.insts {
        match inst {
            IrInst::ConstInt { dst, val, .. } => {
                consts.insert(*dst, *val);
            }
            IrInst::ConstBool { .. } => {}
            IrInst::LoadLocal { dst, slot, ty } => {
                if *slot == 0 {
                    ptr_off.insert(*dst, 0);
                } else if program.type_size(ty) != 1 {
                    return false;
                }
            }
            IrInst::StoreLocal { slot, ty, .. } => {
                if *slot == 0 || program.type_size(ty) != 1 {
                    return false;
                }
            }
            IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } => {
                let Some(&base_off) = ptr_off.get(base) else {
                    return false;
                };
                ptr_off.insert(*dst, base_off + i32::from(*byte_offset));
            }
            IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                ..
            } => {
                let (Some(&base_off), Some(&idx)) = (ptr_off.get(base), consts.get(index)) else {
                    return false;
                };
                let Some(off) = idx
                    .checked_mul(i64::from(*elem_size))
                    .and_then(|o| i32::try_from(o).ok())
                    .and_then(|o| base_off.checked_add(o))
                else {
                    return false;
                };
                ptr_off.insert(*dst, off);
            }
            IrInst::LoadPtr {
                addr, ty, volatile, ..
            }
            | IrInst::StorePtr {
                addr, ty, volatile, ..
            } => {
                if *volatile || program.type_size(ty) != 1 {
                    return false;
                }
                let Some(&off) = ptr_off.get(addr) else {
                    return false;
                };
                if (off - last_off).abs() > 2 {
                    return false;
                }
                last_off = off;
                access_count += 1;
            }
            IrInst::Cast { from_ty, to_ty, .. } => {
                if program.type_size(from_ty) != 1 || program.type_size(to_ty) != 1 {
                    return false;
                }
            }
            IrInst::UnOp { ty, .. } => {
                if program.type_size(ty) != 1 {
                    return false;
                }
            }
            IrInst::BinOp { op, ty, .. } => {
                if program.type_size(ty) != 1
                    || matches!(op, IrBinOp::Mul | IrBinOp::Div | IrBinOp::Rem)
                {
                    return false;
                }
            }
            _ => return false,
        }
    }
    access_count >= 1
}

/// Detects non-escaping 2-byte local slots that solely alias an active `ix_local_slot` (or
/// `ix_extra_local_slots`) at a fixed signed displacement `IX + disp` — for example, the
/// parameter slot of an inlined `&T` helper called inside a counted struct-array loop (#593).
///
/// Every store to an alias slot must copy a valid `IX + disp` value (at the same constant
/// displacement), every load from the alias slot must be preceded on all incoming CFG paths by a
/// store to that alias slot with no intervening store to any `IX` local slot, and every use of a
/// value derived from the alias slot must remain valid under the same `IX` epoch and only appear
/// in `IX`-compatible instructions.
pub(in crate::analysis) fn detect_ix_local_alias_slots(
    program: &IrProgram,
    func: &IrFunction,
    primary_slot: SlotId,
    extra_slots: &[SlotId],
    byte_copy_loops: &[ByteCopyLoop],
    entry_addrs: &mut HashMap<BlockId, Vec<(ValueId, i8)>>,
) -> HashMap<SlotId, i8> {
    let mut all_ix_slots: HashSet<SlotId> = HashSet::new();
    all_ix_slots.insert(primary_slot);
    all_ix_slots.extend(extra_slots.iter().copied());

    let cfg = aun_ir::cfg::Cfg::build(func);
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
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

    // Track epochs of writes to ANY promoted `IX` local slot.
    let mut last_epoch = vec![0u32; func.blocks.len()];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut ep = 0u32;
        for inst in &bb.insts {
            if matches!(inst, IrInst::StoreLocal { slot, .. } if all_ix_slots.contains(slot)) {
                ep += 1;
            }
        }
        last_epoch[bi] = ep;
    }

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

    // Fixed-point: start with `all_ix_slots` (disp 0) and iteratively discover alias slots.
    let mut alias_slots: HashMap<SlotId, i8> = HashMap::new();
    let mut rejected: HashSet<SlotId> = HashSet::new();

    loop {
        // Compute all values currently known to hold `IX + disp` at `(def_bi, def_ep)`.
        let mut ix_vals: HashMap<ValueId, (i32, usize, u32)> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut ep = 0u32;
            for inst in &bb.insts {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if all_ix_slots.contains(slot) {
                            ix_vals.insert(*dst, (0, bi, ep));
                        } else if let Some(&d8) = alias_slots.get(slot) {
                            ix_vals.insert(*dst, (i32::from(d8), bi, ep));
                        }
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } => {
                        if let Some(&(d, dbi, dep)) = ix_vals.get(base) {
                            let nd = d + i32::from(*byte_offset);
                            if (-128..=127).contains(&nd) && ix_val_valid_at(dbi, dep, bi, ep) {
                                ix_vals.insert(*dst, (nd, dbi, dep));
                            }
                        }
                    }
                    IrInst::StoreLocal { slot, .. } if all_ix_slots.contains(slot) => {
                        ep += 1;
                    }
                    _ => {}
                }
            }
        }

        // Gather all candidate slots written solely from valid `ix_vals` at a single constant disp.
        let mut cand_disp: HashMap<SlotId, Option<i8>> = HashMap::new();
        let mut store_sites: HashMap<SlotId, Vec<(usize, usize, u32)>> = HashMap::new();
        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut ep = 0u32;
            for (ii, inst) in bb.insts.iter().enumerate() {
                if let IrInst::StoreLocal { slot, val, .. } = inst {
                    let s = *slot;
                    if all_ix_slots.contains(&s) {
                        ep += 1;
                        continue;
                    }
                    if (s as usize) < func.param_count
                        || alias_slots.contains_key(&s)
                        || rejected.contains(&s)
                    {
                        continue;
                    }
                    if addr_escaped[s as usize]
                        || program.type_size(&func.locals[s as usize].ty) != 2
                        || !matches!(
                            func.locals[s as usize].ty,
                            IrType::Ref { .. } | IrType::Int(IntType::U16)
                        )
                        || byte_copy_loops
                            .iter()
                            .any(|b| b.src_slot == s || b.dst_slot == s || b.cnt_slot == s)
                    {
                        rejected.insert(s);
                        continue;
                    }
                    if let Some(&(disp, dbi, dep)) = ix_vals.get(val)
                        && (-128..=127).contains(&disp)
                        && ix_val_valid_at(dbi, dep, bi, ep)
                    {
                        let d8 = disp as i8;
                        match cand_disp.get(&s) {
                            None => {
                                cand_disp.insert(s, Some(d8));
                            }
                            Some(Some(prev)) if *prev == d8 => {}
                            _ => {
                                cand_disp.insert(s, None);
                            }
                        }
                        store_sites.entry(s).or_default().push((bi, ii, ep));
                    } else {
                        cand_disp.insert(s, None);
                    }
                }
            }
        }

        let mut newly_added = false;
        let mut cands_sorted: Vec<(SlotId, i8)> = cand_disp
            .into_iter()
            .filter_map(|(s, d)| d.map(|d8| (s, d8)))
            .collect();
        cands_sorted.sort_unstable_by_key(|&(s, _)| s);

        for (aslot, d8) in cands_sorted {
            let sites = &store_sites[&aslot];
            if sites.is_empty() {
                rejected.insert(aslot);
                continue;
            }
            // Verify every `LoadLocal(aslot)` is guaranteed to see a store in `sites` with no
            // intervening `IX` write on ANY CFG path from function entry.
            let mut loads_ok = true;
            let mut derived_vals: HashMap<ValueId, (i32, usize, u32)> = HashMap::new();
            for (bi, bb) in func.blocks.iter().enumerate() {
                if !cfg.is_reachable(bb.id) {
                    continue;
                }
                let mut ep = 0u32;
                for (ii, inst) in bb.insts.iter().enumerate() {
                    match inst {
                        IrInst::LoadLocal { dst, slot, .. } if *slot == aslot => {
                            // Check if a store to `aslot` occurs earlier in `bb` in the SAME epoch.
                            let same_bb_store = sites
                                .iter()
                                .any(|&(sbi, sii, sep)| sbi == bi && sep == ep && sii < ii);
                            if !same_bb_store {
                                // Must be in epoch 0 of `bb`, and every backward path from `bb`'s
                                // predecessors must hit a block whose last store to `aslot` is in
                                // its `last_epoch` before hitting an `IX` store or `bb0` entry.
                                if ep != 0 || bi == 0 {
                                    loads_ok = false;
                                    break;
                                }
                                let mut visited = vec![false; func.blocks.len()];
                                let mut work = VecDeque::new();
                                for &pid in cfg.preds(bb.id) {
                                    if let Some(&p) = id_to_idx.get(&pid)
                                        && !visited[p]
                                    {
                                        visited[p] = true;
                                        work.push_back(p);
                                    }
                                }
                                if work.is_empty() {
                                    loads_ok = false;
                                    break;
                                }
                                while let Some(cur) = work.pop_front() {
                                    let cur_has_tail_store = sites
                                        .iter()
                                        .any(|&(sbi, _, sep)| sbi == cur && sep == last_epoch[cur]);
                                    if cur_has_tail_store {
                                        continue;
                                    }
                                    if last_epoch[cur] > 0 || cur == 0 {
                                        loads_ok = false;
                                        break;
                                    }
                                    for &pid in cfg.preds(func.blocks[cur].id) {
                                        if let Some(&p) = id_to_idx.get(&pid)
                                            && !visited[p]
                                        {
                                            visited[p] = true;
                                            work.push_back(p);
                                        }
                                    }
                                }
                                if !loads_ok {
                                    break;
                                }
                            }
                            derived_vals.insert(*dst, (i32::from(d8), bi, ep));
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&(d, dbi, dep)) = derived_vals.get(base) {
                                let nd = d + i32::from(*byte_offset);
                                if (-128..=127).contains(&nd) && ix_val_valid_at(dbi, dep, bi, ep) {
                                    derived_vals.insert(*dst, (nd, dbi, dep));
                                } else {
                                    loads_ok = false;
                                    break;
                                }
                            }
                        }
                        IrInst::StoreLocal { slot, .. } if all_ix_slots.contains(slot) => {
                            ep += 1;
                        }
                        _ => {}
                    }
                }
                if !loads_ok {
                    break;
                }
            }
            if !loads_ok || derived_vals.is_empty() {
                rejected.insert(aslot);
                continue;
            }

            // Verify every use of `derived_vals` is IX-valid and record cross-block entry addrs.
            let mut uses_ok = true;
            let mut new_entries: Vec<(BlockId, ValueId, i8)> = Vec::new();
            for (bi, bb) in func.blocks.iter().enumerate() {
                if !cfg.is_reachable(bb.id) {
                    continue;
                }
                let mut ep = 0u32;
                for inst in &bb.insts {
                    for (&v, &(disp, dbi, dep)) in &derived_vals {
                        if inst.uses_val(v) {
                            if !ix_val_valid_at(dbi, dep, bi, ep) {
                                uses_ok = false;
                                break;
                            }
                            let ok = match inst {
                                IrInst::FieldAddr { base, .. } => *base == v,
                                IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                                IrInst::LoadPtr { addr, .. } => *addr == v,
                                IrInst::StorePtr { addr, val, .. } => *addr == v && *val != v,
                                IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
                                IrInst::MemCopy {
                                    dst_addr, src_addr, ..
                                } => *dst_addr == v || *src_addr == v,
                                IrInst::Call { .. } | IrInst::StateDispatch { .. } => disp == 0,
                                IrInst::ExternCall {
                                    extern_fn, args, ..
                                } => {
                                    disp == 0
                                        && extern_call_ix_arg_supported(
                                            program, *extern_fn, args, v,
                                        )
                                }
                                IrInst::StoreLocal { val, .. } => *val == v,
                                _ => false,
                            };
                            if !ok {
                                uses_ok = false;
                                break;
                            }
                            if bi != dbi {
                                new_entries.push((bb.id, v, disp as i8));
                            }
                        }
                    }
                    if !uses_ok {
                        break;
                    }
                    if matches!(inst, IrInst::StoreLocal { slot, .. } if all_ix_slots.contains(slot))
                    {
                        ep += 1;
                    }
                }
                if !uses_ok {
                    break;
                }
                if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
                    && derived_vals.contains_key(&v)
                {
                    uses_ok = false;
                    break;
                }
            }
            if !uses_ok {
                rejected.insert(aslot);
                continue;
            }
            for (bid, v, disp) in new_entries {
                let list = entry_addrs.entry(bid).or_default();
                if !list.iter().any(|&(ev, _)| ev == v) {
                    list.push((v, disp));
                }
            }
            alias_slots.insert(aslot, d8);
            newly_added = true;
        }
        if !newly_added {
            break;
        }
    }

    alias_slots
}
