use super::*;
use aun_ir::*;
use std::collections::{HashMap, HashSet};

pub(super) fn can_use_iy_in_fn(program: &IrProgram, func: &IrFunction) -> bool {
    if func.interrupt_source.is_some() {
        return false;
    }
    if program
        .target
        .as_ref()
        .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("iy")))
    {
        return false;
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                // 32-bit multiply/divide helpers preserve `IY`.
                IrInst::CallIndirect { .. } => return false,
                IrInst::InlineAsm {
                    inputs,
                    outputs,
                    dst,
                    clobbers,
                    ..
                } => {
                    let touches_iy =
                        |r: &str| matches!(r.to_ascii_lowercase().as_str(), "iy" | "iyh" | "iyl");
                    let safe = clobbers.as_deref().is_some_and(|cs| {
                        !cs.iter().any(|c| touches_iy(c))
                            && !inputs.iter().any(|(r, _, _)| touches_iy(r))
                            && !outputs.iter().any(|(r, _, _)| touches_iy(r))
                            && !dst.iter().any(|(r, _, _)| touches_iy(r))
                    });
                    if !safe {
                        return false;
                    }
                }
                IrInst::ExternCall { extern_fn, .. } => {
                    let safe = program.externs.get(*extern_fn as usize).is_some_and(|ef| {
                        ef.clobbers
                            .as_deref()
                            .is_some_and(|cs| !cs.iter().any(|c| c.eq_ignore_ascii_case("iy")))
                    });
                    if !safe {
                        return false;
                    }
                }
                _ => {}
            }
        }
    }
    true
}

/// Promotes a second read-only `&T`/`&mut T` parameter (e.g. `seg: &WallSeg` in
/// `collide_wall_seg(b: &mut Ball, seg: &WallSeg)` when `IX` already holds `b`) to `IY`
/// across the whole function, along with any single-store local alias slots derived from it (#547).
pub(super) fn detect_iy_param(
    program: &IrProgram,
    func: &IrFunction,
    reg_p1: bool,
    reg_p2: bool,
    ix_slots: &HashSet<SlotId>,
    ix_param_alias_slots: &HashMap<SlotId, i8>,
    ix_static_elem: Option<&IxStaticElem>,
) -> Option<(SlotId, HashMap<SlotId, i8>)> {
    if func.param_count == 0 || func.blocks.is_empty() {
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

    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    type IyParamCand = (SlotId, HashMap<SlotId, i8>);
    let mut best: Option<(IyParamCand, usize)> = None;
    for p in 0..func.param_count {
        let cslot = p as SlotId;
        if ix_slots.contains(&cslot)
            || ix_param_alias_slots.contains_key(&cslot)
            || ix_static_elem.is_some_and(|ise| ise.alias_slots.contains_key(&cslot))
            || store_counts[p] > 0
            || addr_escaped[p]
            || program.type_size(&func.locals[p].ty) != 2
            || !matches!(func.locals[p].ty, IrType::Ref { .. })
        {
            continue;
        }
        let mut iy_vals: HashMap<ValueId, i32> = HashMap::new();
        let mut alias_slots: HashMap<SlotId, i8> = HashMap::new();
        let mut bad_alias_slots: HashSet<SlotId> = HashSet::new();
        let mut addr_of_p: HashMap<ValueId, ()> = HashMap::new();
        let mut addr_of_alias: HashMap<ValueId, i8> = HashMap::new();
        let mut bad = false;

        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrLocal { dst, slot } if *slot == cslot => {
                        addr_of_p.insert(*dst, ());
                    }
                    IrInst::AddrLocal { dst, slot }
                        if alias_slots.contains_key(slot) && !bad_alias_slots.contains(slot) =>
                    {
                        addr_of_alias.insert(*dst, alias_slots[slot]);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        iy_vals.insert(*dst, 0);
                    }
                    IrInst::LoadLocal { dst, slot, .. }
                        if alias_slots.contains_key(slot) && !bad_alias_slots.contains(slot) =>
                    {
                        iy_vals.insert(*dst, alias_slots[slot] as i32);
                    }
                    IrInst::StoreLocal { slot, val, .. }
                        if (*slot as usize) >= func.param_count
                            && (*slot as usize) < addr_escaped.len()
                            && !addr_escaped[*slot as usize]
                            && store_counts[*slot as usize] == 1
                            && !ix_slots.contains(slot)
                            && !ix_param_alias_slots.contains_key(slot)
                            && !ix_static_elem
                                .is_some_and(|ise| ise.alias_slots.contains_key(slot))
                            && !bad_alias_slots.contains(slot) =>
                    {
                        if let Some(&disp) = iy_vals.get(val)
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
                        iy_vals.insert(*dst, 0);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if addr_of_alias.contains_key(addr) => {
                        iy_vals.insert(*dst, addr_of_alias[addr] as i32);
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if iy_vals.contains_key(base) => {
                        let new_disp = iy_vals[base] + (*byte_offset as i32);
                        if !(-128..=124).contains(&new_disp) {
                            bad = true;
                            break;
                        }
                        iy_vals.insert(*dst, new_disp);
                    }
                    _ => {}
                }
            }
            if bad {
                break;
            }
        }
        if bad || iy_vals.is_empty() {
            continue;
        }

        let mut accesses = 0usize;
        let mut wide_accesses = 0usize;
        let mut access_blocks: HashSet<BlockId> = HashSet::new();
        let mut est_savings = 0usize;
        for bb in &func.blocks {
            for inst in &bb.insts {
                for &av in addr_of_p.keys().chain(addr_of_alias.keys()) {
                    if inst.uses_val(av)
                        && !matches!(inst, IrInst::LoadPtr { addr, volatile: false, .. } if *addr == av)
                    {
                        bad = true;
                        break;
                    }
                }
                if bad {
                    break;
                }
                for (&v, &disp) in &iy_vals {
                    if inst.uses_val(v) {
                        let ok = match inst {
                            IrInst::FieldAddr { base, .. } => *base == v,
                            IrInst::IndexAddr { base, index, .. } => *base == v && *index != v,
                            IrInst::LoadPtr {
                                addr,
                                ty,
                                volatile: false,
                                ..
                            } if *addr == v => {
                                let sz = program.type_size(ty);
                                if matches!(sz, 1 | 2 | 4)
                                    && crate::codegen::index_disp_fits(disp as i8, sz)
                                {
                                    accesses += 1;
                                    if sz >= 2 {
                                        wide_accesses += 1;
                                    }
                                    access_blocks.insert(bb.id);
                                    est_savings += if disp == 0 { 2 } else { 5 };
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::StorePtr {
                                addr,
                                val,
                                ty,
                                volatile: false,
                            } if *addr == v && *val != v => {
                                let sz = program.type_size(ty);
                                if matches!(sz, 1 | 2 | 4)
                                    && crate::codegen::index_disp_fits(disp as i8, sz)
                                {
                                    accesses += 1;
                                    if sz >= 2 {
                                        wide_accesses += 1;
                                    }
                                    access_blocks.insert(bb.id);
                                    est_savings += if disp == 0 { 2 } else { 5 };
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::MemSet { dst_addr, val, .. } => *dst_addr == v && *val != v,
                            IrInst::MemCopy {
                                dst_addr, src_addr, ..
                            } => *dst_addr == v || *src_addr == v,
                            IrInst::StoreLocal { slot, val, .. } => {
                                *val == v && alias_slots.contains_key(slot)
                            }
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
                && (addr_of_p.contains_key(&v) || iy_vals.contains_key(&v))
            {
                bad = true;
                break;
            }
        }
        if bad || accesses < 2 || (access_blocks.len() < 2 && wide_accesses < 2) {
            continue;
        }
        let invalid_alias = func.blocks.iter().any(|bb| {
            bb.insts.iter().any(|inst| {
                matches!(
                    inst,
                    IrInst::LoadLocal { dst, slot, .. }
                        if alias_slots.contains_key(slot) && !iy_vals.contains_key(dst)
                )
            })
        });
        if invalid_alias {
            continue;
        }
        let is_reg_p = p == 0 || (p == 1 && reg_p1) || (p == 2 && reg_p2);
        let init_overhead = if is_reg_p { 0 } else { 4 };
        // Account for eliminated spill stores on alias slots too (+3 B each).
        let total_savings = est_savings + alias_slots.len() * 3;
        if total_savings > iy_save_overhead + init_overhead
            && best.as_ref().is_none_or(|(_, s)| total_savings > *s)
        {
            best = Some(((cslot, alias_slots), total_savings));
        }
    }
    best.map(|(pair, _)| pair)
}

/// Promotes a single multi-block local pointer slot (from `demote_cross_block_ssa` on a
/// secondary `IndexAddr`) to `IY` across the whole function (e.g. `&S1_TARGETS[ti]` in
/// `check_target_hit_bi` when `IX` already holds `&BALLS[bi]`).
pub(super) fn detect_iy_local_slot(
    program: &IrProgram,
    func: &IrFunction,
    ix_slots: &HashSet<SlotId>,
    ix_param_alias_slots: &HashMap<SlotId, i8>,
    ix_static_elem: Option<&IxStaticElem>,
) -> Option<(SlotId, ValueId)> {
    if func.blocks.is_empty() {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut addr_escaped = vec![false; func.locals.len()];
    let mut addr_local_defs: HashMap<ValueId, SlotId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { dst, slot } = inst
                && (*slot as usize) < addr_escaped.len()
            {
                addr_local_defs.insert(*dst, *slot);
            }
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            for (&av, &slot) in &addr_local_defs {
                if inst.uses_val(av)
                    && !matches!(
                        inst,
                        IrInst::LoadPtr { addr, ty, volatile: false, .. }
                            if *addr == av && program.type_size(ty) == 2
                    )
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
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    // Collect IndexAddr definitions (elem_size > 1, not already IX-promoted).
    let mut struct_index_vals: HashSet<ValueId> = HashSet::new();
    let mut fn_const_vals: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    fn_const_vals.insert(*dst, *val);
                }
                IrInst::IndexAddr { dst, elem_size, .. }
                    if *elem_size > 1
                        && !ix_static_elem.is_some_and(|ise| ise.index_vals.contains(dst)) =>
                {
                    struct_index_vals.insert(*dst);
                }
                _ => {}
            }
        }
    }
    if struct_index_vals.is_empty() {
        return None;
    }

    // Find non-escaping 2-byte local slots with exactly one StoreLocal whose source is a
    // struct IndexAddr.
    let mut store_counts: HashMap<SlotId, usize> = HashMap::new();
    let mut single_store: HashMap<SlotId, (usize, BlockId, usize, ValueId)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::StoreLocal { slot, val, .. } = inst {
                *store_counts.entry(*slot).or_insert(0) += 1;
                single_store.insert(*slot, (bi, bb.id, ii, *val));
            }
        }
    }

    let mut best: Option<((SlotId, ValueId), usize)> = None;
    for (s_idx, local) in func.locals.iter().enumerate() {
        let slot = local.id;
        if s_idx < func.param_count
            || addr_escaped.get(s_idx).copied().unwrap_or(false)
            || program.type_size(&local.ty) != 2
            || ix_slots.contains(&slot)
            || ix_param_alias_slots.contains_key(&slot)
            || ix_static_elem.is_some_and(|ise| ise.alias_slots.contains_key(&slot))
            || store_counts.get(&slot).copied() != Some(1)
        {
            continue;
        }
        let Some(&(def_bi, def_bb, def_ii, src_val)) = single_store.get(&slot) else {
            continue;
        };
        if !cfg.is_reachable(def_bb) || !struct_index_vals.contains(&src_val) {
            continue;
        }

        // Collect `src_val`, all LoadLocal(slot) / LoadPtr(AddrLocal(slot)) values, and derived
        // FieldAddr/Add values across the function.
        let mut derived_disps: HashMap<ValueId, i32> = HashMap::from([(src_val, 0)]);
        let mut valid = true;
        let mut load_count = 0usize;
        for (bi, bb) in func.blocks.iter().enumerate() {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            for (ii, inst) in bb.insts.iter().enumerate() {
                let load_dst = match inst {
                    IrInst::LoadLocal { dst, slot: ls, .. } if *ls == slot => Some(*dst),
                    IrInst::LoadPtr {
                        dst,
                        addr,
                        volatile: false,
                        ..
                    } if addr_local_defs.get(addr) == Some(&slot) => Some(*dst),
                    _ => None,
                };
                if let Some(dst) = load_dst {
                    if !cfg.dominates(def_bb, bb.id) || (bi == def_bi && ii <= def_ii) {
                        valid = false;
                        break;
                    }
                    derived_disps.insert(dst, 0);
                    load_count += 1;
                }
            }
            if !valid {
                break;
            }
        }
        if !valid || load_count == 0 {
            continue;
        }

        loop {
            let mut changed = false;
            for bb in &func.blocks {
                if !cfg.is_reachable(bb.id) {
                    continue;
                }
                for inst in &bb.insts {
                    match inst {
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } if derived_disps.contains_key(base)
                            && !derived_disps.contains_key(dst) =>
                        {
                            let nd = derived_disps[base] + (*byte_offset as i32);
                            if !(0..=125).contains(&nd) {
                                valid = false;
                                break;
                            }
                            derived_disps.insert(*dst, nd);
                            changed = true;
                        }
                        IrInst::BinOp {
                            dst,
                            op: IrBinOp::Add,
                            mode,
                            lhs,
                            rhs,
                            ty,
                            ..
                        } if *mode != ArithMode::Saturating
                            && program.type_size(ty) == 2
                            && !derived_disps.contains_key(dst)
                            && (derived_disps.contains_key(lhs)
                                || derived_disps.contains_key(rhs)) =>
                        {
                            let pair = if let Some(&d) = derived_disps.get(lhs) {
                                fn_const_vals.get(rhs).map(|&c| (d, c))
                            } else if let Some(&d) = derived_disps.get(rhs) {
                                fn_const_vals.get(lhs).map(|&c| (d, c))
                            } else {
                                None
                            };
                            let Some((d, c)) = pair else {
                                valid = false;
                                break;
                            };
                            let nd = d + (c as i16 as i32);
                            if !(0..=125).contains(&nd) {
                                valid = false;
                                break;
                            }
                            derived_disps.insert(*dst, nd);
                            changed = true;
                        }
                        _ => {}
                    }
                }
                if !valid {
                    break;
                }
            }
            if !valid || !changed {
                break;
            }
        }
        if !valid {
            continue;
        }

        let mut accesses = 0usize;
        let mut est_savings = 0usize;
        for bb in &func.blocks {
            if !cfg.is_reachable(bb.id) {
                continue;
            }
            if matches!(
                bb.term,
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                    if derived_disps.contains_key(&v)
            ) {
                valid = false;
                break;
            }
            for inst in &bb.insts {
                if !derived_disps.keys().any(|&v| inst.uses_val(v)) {
                    continue;
                }
                match inst {
                    IrInst::StoreLocal { slot: ss, val, .. } if *ss == slot && *val == src_val => {}
                    IrInst::FieldAddr { dst, .. } | IrInst::BinOp { dst, .. }
                        if derived_disps.contains_key(dst) => {}
                    IrInst::LoadPtr {
                        addr,
                        ty,
                        volatile: false,
                        ..
                    } if derived_disps.contains_key(addr) => {
                        let sz = program.type_size(ty);
                        let d = derived_disps[addr];
                        if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                            valid = false;
                            break;
                        }
                        accesses += 1;
                        est_savings += if d == 0 { 2 } else { 5 };
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if derived_disps.contains_key(addr) && !derived_disps.contains_key(val) => {
                        let sz = program.type_size(ty);
                        let d = derived_disps[addr];
                        if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                            valid = false;
                            break;
                        }
                        accesses += 1;
                        est_savings += if d == 0 { 2 } else { 5 };
                    }
                    _ => {
                        valid = false;
                        break;
                    }
                }
            }
            if !valid {
                break;
            }
        }
        if !valid || accesses < 2 {
            continue;
        }
        if est_savings > iy_save_overhead && best.is_none_or(|(_, s)| est_savings > s) {
            best = Some(((slot, src_val), est_savings));
        }
    }
    best.map(|(pair, _)| pair)
}

/// Promotes a multi-store loop-carried 2-byte local pointer (e.g. an OSR stride pointer
/// initialized before a loop and stepped by `+elem_size` at the latch) to `IY` when `IX`
/// is already occupied (#124).
pub(super) fn detect_iy_stepped_slot(
    program: &IrProgram,
    func: &IrFunction,
    byte_copy_loops: &[ByteCopyLoop],
    ix_slots: &HashSet<SlotId>,
    ix_param_alias_slots: &HashMap<SlotId, i8>,
    ix_static_elem: Option<&IxStaticElem>,
) -> Option<(SlotId, Vec<SlotId>, bool)> {
    if func.blocks.len() < 2 {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    let mut in_call_loop: HashSet<BlockId> = HashSet::new();
    let id_to_idx: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
        let has_call = lp.body.iter().any(|bid| {
            id_to_idx.get(bid).is_some_and(|&bi| {
                func.blocks[bi].insts.iter().any(|i| {
                    matches!(
                        i,
                        IrInst::Call { .. }
                            | IrInst::ExternCall { .. }
                            | IrInst::CallIndirect { .. }
                    )
                })
            })
        });
        if has_call {
            in_call_loop.extend(lp.body.iter().copied());
        }
    }
    if in_loop.is_empty() {
        return None;
    }
    let escaped = func.escaped_locals();
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    // Z80 CFG tail-merging shares duplicate `pop iy; ret` epilogues (#605).
    let iy_save_overhead = 2 + 2 * num_returns.min(2);

    let mut cands: Vec<((bool, usize), SlotId, usize)> = Vec::new();
    for s in func.param_count..func.locals.len() {
        let local = &func.locals[s];
        let cslot = s as SlotId;
        if escaped.get(s).copied().unwrap_or(false)
            || ix_slots.contains(&cslot)
            || ix_param_alias_slots.contains_key(&cslot)
            || ix_static_elem.is_some_and(|ise| ise.alias_slots.contains_key(&cslot))
            || byte_copy_loops
                .iter()
                .any(|b| b.src_slot == cslot || b.dst_slot == cslot || b.cnt_slot == cslot)
            || program.type_size(&local.ty) != 2
            || !matches!(local.ty, IrType::Ref { .. } | IrType::Int(IntType::U16))
        {
            continue;
        }
        let mut iy_vals: HashMap<ValueId, (i32, usize, u32)> = HashMap::new();
        let mut step_vals: HashMap<ValueId, (usize, u32)> = HashMap::new();
        let mut store_count = 0usize;
        let mut bad = false;

        for (bi, bb) in func.blocks.iter().enumerate() {
            let mut epoch = 0u32;
            let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        const_ints.insert(*dst, *val);
                    }
                    IrInst::LoadLocal { dst, slot, .. } if *slot == cslot => {
                        iy_vals.insert(*dst, (0, bi, epoch));
                    }
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if iy_vals.contains_key(base) => {
                        let (d, b, e) = iy_vals[base];
                        if b != bi || e != epoch {
                            bad = true;
                            break;
                        }
                        let new_disp = d + (*byte_offset as i32);
                        if !(-128..=124).contains(&new_disp) {
                            bad = true;
                            break;
                        }
                        iy_vals.insert(*dst, (new_disp, bi, epoch));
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
                                (iy_vals.get(lhs) == Some(&(0, bi, epoch))
                                    && const_ints
                                        .get(rhs)
                                        .is_some_and(|&k| (-32768..=32767).contains(&k)))
                                    || (iy_vals.get(rhs) == Some(&(0, bi, epoch))
                                        && const_ints
                                            .get(lhs)
                                            .is_some_and(|&k| (-32768..=32767).contains(&k)))
                            }
                            IrBinOp::Sub => {
                                iy_vals.get(lhs) == Some(&(0, bi, epoch))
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
                        if let Some(&(_, vb, ve)) = iy_vals.get(val)
                            && (vb != bi || ve != epoch)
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
        if bad || store_count < 2 || step_vals.is_empty() {
            continue;
        }
        if step_vals.keys().any(|&v| count_val_uses(func, v) != 1) {
            continue;
        }

        let mut score = 0usize;
        let mut deref_count = 0usize;
        let mut has_nonzero_field = false;
        let mut in_loop_deref = false;
        let mut in_loop_step = false;
        let mut in_call_loop_step = false;
        // Promoting a spilled pointer init `ld hl, BASE; ld (M), hl` (6 B) to `ld iy, BASE` (4 B)
        // saves 2 bytes up front (#605).
        let mut est_savings = 2usize;
        for (bi, bb) in func.blocks.iter().enumerate() {
            let is_loop_bb = in_loop.contains(&bb.id);
            let weight = if is_loop_bb { 8 } else { 1 };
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
                        if is_loop_bb {
                            in_loop_step = true;
                            if in_call_loop.contains(&bb.id) {
                                in_call_loop_step = true;
                                est_savings += 4;
                            } else {
                                est_savings += 3;
                            }
                        }
                    }
                }
                if bad {
                    break;
                }
                for (&v, &(disp, def_bi, def_ep)) in &iy_vals {
                    if inst.uses_val(v) {
                        if bi != def_bi || epoch != def_ep {
                            bad = true;
                            break;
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
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::LoadPtr {
                                addr,
                                ty,
                                volatile: false,
                                ..
                            } => {
                                let sz = program.type_size(ty);
                                if *addr == v
                                    && matches!(sz, 1 | 2 | 4)
                                    && disp + (sz as i32) - 1 <= 127
                                {
                                    score += weight;
                                    deref_count += 1;
                                    if is_loop_bb {
                                        in_loop_deref = true;
                                    }
                                    est_savings += if disp == 0 { 2 } else { 5 };
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::StorePtr {
                                addr,
                                val,
                                ty,
                                volatile: false,
                            } => {
                                let sz = program.type_size(ty);
                                if *addr == v
                                    && *val != v
                                    && matches!(sz, 1 | 2 | 4)
                                    && disp + (sz as i32) - 1 <= 127
                                {
                                    score += weight;
                                    deref_count += 1;
                                    if is_loop_bb {
                                        in_loop_deref = true;
                                    }
                                    est_savings += if disp == 0 { 2 } else { 5 };
                                    true
                                } else {
                                    false
                                }
                            }
                            IrInst::MemCopy {
                                dst_addr, src_addr, ..
                            } if (*dst_addr == v || *src_addr == v)
                                && (0..=127).contains(&disp) =>
                            {
                                score += weight;
                                deref_count += 1;
                                if is_loop_bb {
                                    in_loop_deref = true;
                                }
                                est_savings += 3;
                                true
                            }
                            IrInst::Call { .. } => disp == 0,
                            IrInst::BinOp { dst, .. } if step_vals.contains_key(dst) => disp == 0,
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
                && (iy_vals.contains_key(&v) || step_vals.contains_key(&v))
            {
                bad = true;
                break;
            }
        }
        // `detect_iy_stepped_slot` is only invoked when `IX` is already used in this function
        // (via `ix_param_slot`, `ix_local_slots`, `ix_static_elem`, `ix_fn_ptr`, etc.), so any
        // stepped loop pointer is a secondary loop pointer competing for `IY` (#605).
        let dual_loop_ptr_ok = in_loop_deref && in_loop_step && deref_count >= 1;
        if !bad
            && ((has_nonzero_field && deref_count >= 2) || dual_loop_ptr_ok)
            && est_savings >= 3
            && (in_call_loop_step || !is_scan_loop_ptr_slot(program, func, &cfg, cslot))
        {
            let rank = (has_nonzero_field, score);
            cands.push((rank, cslot, est_savings));
        }
    }
    if cands.is_empty() {
        return None;
    }
    cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let ((mut any_nonzero, _), best_slot, best_savings) = cands.remove(0);
    let mut total_savings = best_savings;
    let mut extra_slots: Vec<SlotId> = Vec::new();
    if !cands.is_empty() {
        // Greedily reuse `IY` for additional stepped pointer slots whose block occupancy
        // is strictly disjoint from all already-selected `IY` slots (#251, #252).
        let cand_slot_set: HashSet<SlotId> = std::iter::once(best_slot)
            .chain(cands.iter().map(|&(_, s, _)| s))
            .collect();
        let slot_live = aun_ir::cfg::LocalSlotLiveness::compute(&cfg, func, &cand_slot_set);
        let mut used_blocks = slot_live.active_blocks(best_slot);
        for ((cand_nonzero, _), cand_slot, cand_sav) in cands {
            let cand_bbs = slot_live.active_blocks(cand_slot);
            if cand_bbs.is_disjoint(&used_blocks) {
                used_blocks.extend(cand_bbs);
                extra_slots.push(cand_slot);
                total_savings += cand_sav;
                any_nonzero |= cand_nonzero;
            }
        }
    }
    if total_savings <= iy_save_overhead {
        return None;
    }
    Some((best_slot, extra_slots, any_nonzero))
}

/// Promotes a single multi-block SSA `IndexAddr` (`elem_size > 1`, not already IX-promoted)
/// to `IY` across the whole function when `IX` is already taken.
pub(super) fn detect_iy_fn_ptr(
    program: &IrProgram,
    func: &IrFunction,
    ix_static_elem: Option<&IxStaticElem>,
) -> Option<ValueId> {
    if func.blocks.len() < 2 {
        return None;
    }
    let cfg = aun_ir::cfg::Cfg::build(func);
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    let mut fn_const_vals: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                fn_const_vals.insert(*dst, *val);
            }
        }
    }

    // Only promote pointers computed in the entry block so rarely-taken cold branches
    // do not pay `push iy` / `pop iy` overhead on fast early-return paths.
    let def_bi = 0usize;
    let def_bb = &func.blocks[0];
    let mut best: Option<(ValueId, usize)> = None;
    {
        for (def_ii, inst) in def_bb.insts.iter().enumerate() {
            let IrInst::IndexAddr { dst, elem_size, .. } = inst else {
                continue;
            };
            let cand_v = *dst;
            if *elem_size <= 1 || ix_static_elem.is_some_and(|ise| ise.index_vals.contains(&cand_v))
            {
                continue;
            }
            let mut derived_disps: HashMap<ValueId, i32> = HashMap::from([(cand_v, 0)]);
            let mut valid = true;
            loop {
                let mut changed = false;
                for (bi, bb) in func.blocks.iter().enumerate() {
                    if !cfg.is_reachable(bb.id) {
                        continue;
                    }
                    for (ii, uinst) in bb.insts.iter().enumerate() {
                        match uinst {
                            IrInst::FieldAddr {
                                dst,
                                base,
                                byte_offset,
                            } if derived_disps.contains_key(base)
                                && !derived_disps.contains_key(dst) =>
                            {
                                let nd = derived_disps[base] + (*byte_offset as i32);
                                if !(0..=125).contains(&nd)
                                    || !cfg.dominates(def_bb.id, bb.id)
                                    || (bi == def_bi && ii <= def_ii)
                                {
                                    valid = false;
                                    break;
                                }
                                derived_disps.insert(*dst, nd);
                                changed = true;
                            }
                            IrInst::BinOp {
                                dst,
                                op: IrBinOp::Add,
                                mode,
                                lhs,
                                rhs,
                                ty,
                                ..
                            } if *mode != ArithMode::Saturating
                                && program.type_size(ty) == 2
                                && !derived_disps.contains_key(dst)
                                && (derived_disps.contains_key(lhs)
                                    || derived_disps.contains_key(rhs)) =>
                            {
                                let pair = if let Some(&d) = derived_disps.get(lhs) {
                                    fn_const_vals.get(rhs).map(|&c| (d, c))
                                } else if let Some(&d) = derived_disps.get(rhs) {
                                    fn_const_vals.get(lhs).map(|&c| (d, c))
                                } else {
                                    None
                                };
                                let Some((d, c)) = pair else {
                                    valid = false;
                                    break;
                                };
                                let nd = d + (c as i16 as i32);
                                if !(0..=125).contains(&nd)
                                    || !cfg.dominates(def_bb.id, bb.id)
                                    || (bi == def_bi && ii <= def_ii)
                                {
                                    valid = false;
                                    break;
                                }
                                derived_disps.insert(*dst, nd);
                                changed = true;
                            }
                            _ => {}
                        }
                    }
                    if !valid {
                        break;
                    }
                }
                if !valid || !changed {
                    break;
                }
            }
            if !valid {
                continue;
            }
            let mut accesses = 0usize;
            let mut cross_block_accesses = 0usize;
            let mut est_savings = 0usize;
            for (bi, bb) in func.blocks.iter().enumerate() {
                if !cfg.is_reachable(bb.id) {
                    continue;
                }
                if matches!(
                    bb.term,
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. }
                        if derived_disps.contains_key(&v)
                ) {
                    valid = false;
                    break;
                }
                for (ii, uinst) in bb.insts.iter().enumerate() {
                    if bi == def_bi && ii == def_ii {
                        continue;
                    }
                    if !derived_disps.keys().any(|&v| uinst.uses_val(v)) {
                        continue;
                    }
                    if !cfg.dominates(def_bb.id, bb.id) || (bi == def_bi && ii <= def_ii) {
                        valid = false;
                        break;
                    }
                    match uinst {
                        IrInst::FieldAddr { dst, .. } | IrInst::BinOp { dst, .. }
                            if derived_disps.contains_key(dst) => {}
                        IrInst::LoadPtr {
                            addr,
                            ty,
                            volatile: false,
                            ..
                        } if derived_disps.contains_key(addr) => {
                            let sz = program.type_size(ty);
                            let d = derived_disps[addr];
                            if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                                valid = false;
                                break;
                            }
                            accesses += 1;
                            if bi != def_bi {
                                cross_block_accesses += 1;
                            }
                            est_savings += if d == 0 { 2 } else { 5 };
                        }
                        IrInst::StorePtr {
                            addr,
                            val,
                            ty,
                            volatile: false,
                        } if derived_disps.contains_key(addr)
                            && !derived_disps.contains_key(val) =>
                        {
                            let sz = program.type_size(ty);
                            let d = derived_disps[addr];
                            if !(sz == 1 || sz == 2) || d + (sz as i32) > 127 {
                                valid = false;
                                break;
                            }
                            accesses += 1;
                            if bi != def_bi {
                                cross_block_accesses += 1;
                            }
                            est_savings += if d == 0 { 2 } else { 5 };
                        }
                        _ => {
                            valid = false;
                            break;
                        }
                    }
                }
                if !valid {
                    break;
                }
            }
            if !valid || cross_block_accesses < 1 || accesses < 3 {
                continue;
            }
            if est_savings > iy_save_overhead + 3 && best.is_none_or(|(_, s)| est_savings > s) {
                best = Some((cand_v, est_savings));
            }
        }
    }
    best.map(|(v, _)| v)
}

pub(super) fn detect_iy_bb_ptrs(
    program: &IrProgram,
    func: &IrFunction,
    ix_slots: &HashSet<SlotId>,
    ix_param_alias_slots: &HashMap<SlotId, i8>,
    ix_static_elem: Option<&IxStaticElem>,
    ix_inner_region: Option<&IxInnerRegion>,
) -> HashMap<usize, ValueId> {
    let num_returns = func
        .blocks
        .iter()
        .filter(|b| matches!(b.term, Terminator::Return(_)))
        .count();
    let iy_save_overhead = 2 + 2 * num_returns;

    let mut selected: HashMap<usize, ValueId> = HashMap::new();
    let mut total_est_savings = 0usize;

    // Precompute function-wide constant-address and IX-promoted values so cross-block
    // derived FieldAddr/Cast/IndexAddr values are never shadowed into IY.
    let mut fn_const_vals: HashMap<ValueId, i64> = HashMap::new();
    let mut fn_const_addr_vals: HashSet<ValueId> = HashSet::new();
    let mut fn_ix_param_addr_vals: HashSet<ValueId> = HashSet::new();
    let mut fn_ix_vals: HashSet<ValueId> = HashSet::new();
    loop {
        let mut changed = false;
        for bb in &func.blocks {
            let in_inner = ix_inner_region.is_some_and(|r| r.inner_bbs.contains(&bb.id));
            for inst in &bb.insts {
                match inst {
                    IrInst::ConstInt { dst, val, .. } => {
                        if fn_const_vals.insert(*dst, *val).is_none() {
                            changed = true;
                        }
                    }
                    IrInst::AddrLocal { dst, slot } => {
                        changed |= fn_const_addr_vals.insert(*dst);
                        if ix_slots.contains(slot) || ix_param_alias_slots.contains_key(slot) {
                            changed |= fn_ix_param_addr_vals.insert(*dst);
                        }
                    }
                    IrInst::AddrGlobal { dst, .. } | IrInst::AddrFn { dst, .. } => {
                        changed |= fn_const_addr_vals.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } => {
                        if fn_const_addr_vals.contains(base) {
                            changed |= fn_const_addr_vals.insert(*dst);
                        }
                        if fn_ix_vals.contains(base) {
                            changed |= fn_ix_vals.insert(*dst);
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. }
                        if ix_slots.contains(slot) || ix_param_alias_slots.contains_key(slot) =>
                    {
                        changed |= fn_ix_vals.insert(*dst);
                    }
                    IrInst::LoadPtr { dst, addr, .. } if fn_ix_param_addr_vals.contains(addr) => {
                        changed |= fn_ix_vals.insert(*dst);
                    }
                    IrInst::Cast { dst, val, .. } if fn_ix_vals.contains(val) => {
                        changed |= fn_ix_vals.insert(*dst);
                    }
                    IrInst::IndexAddr {
                        dst, base, index, ..
                    } => {
                        if ix_static_elem.is_some_and(|ise| ise.index_vals.contains(dst))
                            || (in_inner
                                && ix_inner_region.is_some_and(|r| match &r.kind {
                                    IxInnerKind::StaticElem(ise) => ise.index_vals.contains(dst),
                                    IxInnerKind::LocalSlot { .. } => false,
                                }))
                        {
                            changed |= fn_ix_vals.insert(*dst);
                        } else if fn_const_addr_vals.contains(base)
                            && fn_const_vals.contains_key(index)
                        {
                            changed |= fn_const_addr_vals.insert(*dst);
                        }
                    }
                    _ => {}
                }
            }
        }
        if !changed {
            break;
        }
    }

    for (bb_idx, bb) in func.blocks.iter().enumerate() {
        let mut const_vals: HashMap<ValueId, i64> = HashMap::new();
        let mut best: Option<(ValueId, usize)> = None;

        for (def_ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_vals.insert(*dst, *val);
                continue;
            }
            let inst_dst = match inst {
                IrInst::IndexAddr { dst, .. }
                | IrInst::FieldAddr { dst, .. }
                | IrInst::LoadPtr {
                    dst,
                    volatile: false,
                    ..
                }
                | IrInst::LoadLocal { dst, .. }
                | IrInst::BinOp { dst, .. } => Some(*dst),
                _ => None,
            };
            if inst_dst.is_some_and(|d| fn_const_addr_vals.contains(&d) || fn_ix_vals.contains(&d))
            {
                continue;
            }

            let cand_v = match inst {
                IrInst::IndexAddr { dst, .. } | IrInst::FieldAddr { dst, .. } => Some(*dst),
                IrInst::LoadPtr {
                    dst,
                    ty,
                    volatile: false,
                    ..
                } if program.type_size(ty) == 2 => Some(*dst),
                IrInst::LoadLocal { dst, slot, .. }
                    if program.type_size(&func.locals[*slot as usize].ty) == 2 =>
                {
                    Some(*dst)
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    mode,
                    ty,
                    ..
                } if *mode != ArithMode::Saturating && program.type_size(ty) == 2 => Some(*dst),
                _ => None,
            };

            let Some(cand_v) = cand_v else {
                continue;
            };
            let term_uses_val = |v: ValueId| {
                matches!(
                    bb.term,
                    Terminator::Return(Some(x)) | Terminator::Branch { cond: x, .. } if x == v
                )
            };
            if func
                .blocks
                .iter()
                .enumerate()
                .any(|(bi, b)| bi != bb_idx && bb_uses_val(b, cand_v))
                || term_uses_val(cand_v)
            {
                continue;
            }

            let mut derived_disps: HashMap<ValueId, i32> = HashMap::from([(cand_v, 0)]);
            let mut scan_consts = const_vals.clone();
            let mut accesses = 0usize;
            let mut est_savings = 0usize;
            let mut prev_disp: Option<i32> = None;
            let mut saw_clobber_since_prev = false;
            let mut valid = true;

            for uinst in &bb.insts[def_ii + 1..] {
                if let IrInst::ConstInt { dst, val, .. } = uinst {
                    scan_consts.insert(*dst, *val);
                    continue;
                }
                match uinst {
                    IrInst::FieldAddr {
                        dst,
                        base,
                        byte_offset,
                    } if derived_disps.contains_key(base) => {
                        let nd = derived_disps[base] + (*byte_offset as i32);
                        if !(0..=125).contains(&nd)
                            || func
                                .blocks
                                .iter()
                                .enumerate()
                                .any(|(bi, b)| bi != bb_idx && bb_uses_val(b, *dst))
                            || term_uses_val(*dst)
                        {
                            valid = false;
                            break;
                        }
                        derived_disps.insert(*dst, nd);
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        mode,
                        lhs,
                        rhs,
                        ty,
                        ..
                    } if *mode != ArithMode::Saturating
                        && program.type_size(ty) == 2
                        && (derived_disps.contains_key(lhs) || derived_disps.contains_key(rhs)) =>
                    {
                        let pair = if let Some(&d) = derived_disps.get(lhs) {
                            scan_consts.get(rhs).map(|&c| (d, c))
                        } else if let Some(&d) = derived_disps.get(rhs) {
                            scan_consts.get(lhs).map(|&c| (d, c))
                        } else {
                            None
                        };
                        let Some((d, c)) = pair else {
                            valid = false;
                            break;
                        };
                        let nd = d + (c as i32);
                        if !(0..=125).contains(&nd)
                            || func
                                .blocks
                                .iter()
                                .enumerate()
                                .any(|(bi, b)| bi != bb_idx && bb_uses_val(b, *dst))
                            || term_uses_val(*dst)
                        {
                            valid = false;
                            break;
                        }
                        derived_disps.insert(*dst, nd);
                    }
                    IrInst::LoadPtr {
                        addr,
                        ty,
                        volatile: false,
                        ..
                    } if derived_disps.contains_key(addr) => {
                        let d = derived_disps[addr];
                        let sz = program.type_size(ty) as i32;
                        if !(sz == 1 || sz == 2) || d + sz - 1 > 127 {
                            valid = false;
                            break;
                        }
                        if prev_disp.is_some_and(|pd| saw_clobber_since_prev || (d - pd).abs() > 2)
                        {
                            est_savings += 4;
                        }
                        prev_disp = Some(d);
                        saw_clobber_since_prev = false;
                        accesses += 1;
                    }
                    IrInst::StorePtr {
                        addr,
                        val,
                        ty,
                        volatile: false,
                    } if derived_disps.contains_key(addr) => {
                        let d = derived_disps[addr];
                        let sz = program.type_size(ty) as i32;
                        if derived_disps.contains_key(val)
                            || !(sz == 1 || sz == 2 || sz == 4)
                            || d + sz - 1 > 127
                        {
                            valid = false;
                            break;
                        }
                        if prev_disp.is_some_and(|pd| saw_clobber_since_prev || (d - pd).abs() > 2)
                        {
                            est_savings += 4;
                        }
                        prev_disp = Some(d);
                        saw_clobber_since_prev = false;
                        accesses += 1;
                    }
                    other if derived_disps.keys().any(|k| other.uses_val(*k)) => {
                        valid = false;
                        break;
                    }
                    IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::StateDispatch { .. } => {
                        saw_clobber_since_prev = true;
                    }
                    _ => {}
                }
            }

            if valid
                && accesses >= 4
                && est_savings >= 8
                && best.is_none_or(|(_, b_sav)| est_savings > b_sav)
            {
                best = Some((cand_v, est_savings));
            }
        }

        if let Some((v, sav)) = best {
            selected.insert(bb_idx, v);
            total_est_savings += sav;
        }
    }

    if total_est_savings > iy_save_overhead {
        selected
    } else {
        HashMap::new()
    }
}
