use super::*;
use crate::*;
use std::collections::{HashMap, HashSet};

/// Converts `AddrLocal(slot)` + `LoadPtr`/`StorePtr` pairs on non-escaping local
/// references bound exclusively to static addresses (e.g. `let ids: &[u8; 4] = &G.hand_id;`)
/// into direct `LoadLocal`/`StoreLocal` instructions so `mem2reg` and local forwarding
/// fold every use to a compile-time fixed address without disturbing runtime IX alias slots.
///
/// When `promote_ref_params` is `true` (32/64-bit register-rich targets such as ARM), also
/// converts non-escaping read-only `AddrLocal(param_slot)` + `LoadPtr` on `&T`/`&mut T`
/// parameters (e.g. `&mut self`) into direct `LoadLocal(param_slot)` so the parameter stays
/// in a callee-saved register instead of spilling to its static param slot (#750).
pub(super) fn lower_non_escaping_scalar_addr_locals(
    func: &mut IrFunction,
    promote_ref_params: bool,
) -> bool {
    // First collect ValueIds known to be compile-time static addresses.
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut static_addrs: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }
    let mut addr_taken_slots: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                addr_taken_slots.insert(*slot);
            }
        }
    }
    loop {
        let before = static_addrs.len();
        let mut slot_has_static: HashSet<SlotId> = HashSet::new();
        let mut slot_has_non_static: HashSet<SlotId> = HashSet::new();
        for bb in &func.blocks {
            for inst in &bb.insts {
                if let IrInst::StoreLocal { slot, val, .. } = inst {
                    if static_addrs.contains(val) {
                        slot_has_static.insert(*slot);
                    } else {
                        slot_has_non_static.insert(*slot);
                    }
                }
            }
        }
        for bb in &func.blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::AddrGlobal { dst, .. } | IrInst::AddrLocal { dst, .. } => {
                        static_addrs.insert(*dst);
                    }
                    IrInst::FieldAddr { dst, base, .. } if static_addrs.contains(base) => {
                        static_addrs.insert(*dst);
                    }
                    IrInst::IndexAddr {
                        dst, base, index, ..
                    } if static_addrs.contains(base) && const_ints.contains_key(index) => {
                        static_addrs.insert(*dst);
                    }
                    IrInst::LoadLocal { dst, slot, .. }
                        if (*slot as usize) >= func.param_count
                            && !addr_taken_slots.contains(slot)
                            && slot_has_static.contains(slot)
                            && !slot_has_non_static.contains(slot) =>
                    {
                        static_addrs.insert(*dst);
                    }
                    IrInst::Select {
                        dst,
                        true_val,
                        false_val,
                        ..
                    } if static_addrs.contains(true_val) && static_addrs.contains(false_val) => {
                        static_addrs.insert(*dst);
                    }
                    IrInst::Phi { dst, incoming, .. }
                        if !incoming.is_empty()
                            && incoming.iter().all(|(_, v)| static_addrs.contains(v)) =>
                    {
                        static_addrs.insert(*dst);
                    }
                    _ => {}
                }
            }
        }
        if static_addrs.len() == before {
            break;
        }
    }

    // Track which non-param Ref local slots only ever receive static addresses.
    let mut has_static_store: HashSet<SlotId> = HashSet::new();
    let mut non_static_slot: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot, val, .. } = inst {
                if static_addrs.contains(val) {
                    has_static_store.insert(*slot);
                } else {
                    non_static_slot.insert(*slot);
                }
            }
        }
    }

    let mut addr_defs: HashMap<ValueId, (SlotId, IrType)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { dst, slot } = inst
                && let Some(local) = func.locals.get(*slot as usize)
                && matches!(local.ty, IrType::Ref { .. })
            {
                let is_static_non_param = (*slot as usize) >= func.param_count
                    && has_static_store.contains(slot)
                    && !non_static_slot.contains(slot);
                let is_ref_param = promote_ref_params && (*slot as usize) < func.param_count;
                if is_static_non_param || is_ref_param {
                    addr_defs.insert(*dst, (*slot, local.ty.clone()));
                }
            }
        }
    }
    if addr_defs.is_empty() {
        return false;
    }

    // Disqualify any AddrLocal value that is used as anything other than a non-volatile
    // LoadPtr (or static-address StorePtr for non-param locals) matching the local's exact type.
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile: false,
                    ..
                } => {
                    if let Some((_, lty)) = addr_defs.get(addr)
                        && ty != lty
                    {
                        addr_defs.remove(addr);
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    ty,
                    volatile: false,
                } => {
                    addr_defs.remove(val);
                    if let Some((slot, lty)) = addr_defs.get(addr)
                        && ((*slot as usize) < func.param_count
                            || ty != lty
                            || !static_addrs.contains(val))
                    {
                        addr_defs.remove(addr);
                    }
                }
                _ => {
                    inst.for_each_use(|v| {
                        addr_defs.remove(&v);
                    });
                }
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                addr_defs.remove(&v);
            }
            _ => {}
        }
    }
    if addr_defs.is_empty() {
        return false;
    }

    let mut changed = false;
    for bb in &mut func.blocks {
        let mut drop = vec![false; bb.insts.len()];
        for (ii, inst) in bb.insts.iter_mut().enumerate() {
            match inst {
                IrInst::AddrLocal { dst, .. } if addr_defs.contains_key(dst) => {
                    drop[ii] = true;
                    changed = true;
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } => {
                    if let Some((slot, ty)) = addr_defs.get(addr) {
                        *inst = IrInst::LoadLocal {
                            dst: *dst,
                            slot: *slot,
                            ty: ty.clone(),
                        };
                        changed = true;
                    }
                }
                IrInst::StorePtr {
                    addr,
                    val,
                    volatile: false,
                    ..
                } => {
                    if let Some((slot, ty)) = addr_defs.get(addr) {
                        *inst = IrInst::StoreLocal {
                            slot: *slot,
                            val: *val,
                            ty: ty.clone(),
                        };
                        changed = true;
                    }
                }
                _ => {}
            }
        }
        if drop.iter().any(|&d| d) {
            let mut keep = drop.into_iter();
            bb.insts.retain(|_| !keep.next().unwrap_or(false));
        }
    }
    changed
}

/// Retypes a `u16` local to `u8` when every value stored to it is a zero-extended byte and
/// every read only feeds a truncation back to `u8` or an unsigned comparison with another
/// zero-extended byte. Typical source: `let n: u16 = s.len();` with a byte-sized length.
pub fn narrow_zero_extended_locals(func: &mut IrFunction) -> bool {
    let u8t = IrType::Int(IntType::U8);
    let u16t = IrType::Int(IntType::U16);
    let n_slots = func.locals.len();
    let mut defs: HashMap<ValueId, IrInst> = HashMap::new();
    let mut ok: Vec<bool> = (0..n_slots)
        .map(|s| s >= func.param_count && func.locals[s].ty == u16t)
        .collect();
    let mut loads: HashMap<ValueId, usize> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some(d) = inst.dst() {
            defs.insert(d, inst.clone());
        }
        match inst {
            IrInst::AddrLocal { slot, .. } => ok[*slot as usize] = false,
            IrInst::LoadLocal { dst, slot, .. } => {
                loads.insert(*dst, *slot as usize);
            }
            _ => {}
        }
    }
    // The byte a 16-bit value is known to zero-extend: a `u8` value or a small constant.
    let byte_of = |v: ValueId| -> Option<Result<ValueId, i64>> {
        match defs.get(&v)? {
            IrInst::Cast {
                val,
                from_ty,
                to_ty,
                ..
            } if *from_ty == u8t && *to_ty == u16t => Some(Ok(*val)),
            IrInst::ConstInt { val, .. } if (0..=255).contains(val) => Some(Err(*val)),
            _ => None,
        }
    };
    let narrowable_operand = |v: ValueId| byte_of(v).is_some() || loads.contains_key(&v);
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, val, .. } => {
                    if byte_of(*val).is_none() {
                        ok[*slot as usize] = false;
                    }
                    if let Some(&s) = loads.get(val) {
                        ok[s] = false;
                    }
                }
                IrInst::Cast {
                    val,
                    from_ty,
                    to_ty,
                    ..
                } if *from_ty == u16t && *to_ty == u8t => {}
                IrInst::BinOp {
                    op:
                        IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if *ty == u16t && narrowable_operand(*lhs) && narrowable_operand(*rhs) => {
                    // A load compared with another load needs both slots narrowed.
                    if let (Some(&a), Some(&b)) = (loads.get(lhs), loads.get(rhs))
                        && ok[a] != ok[b]
                    {
                        ok[a] = false;
                        ok[b] = false;
                    }
                }
                _ => inst.for_each_use(|v| {
                    if let Some(&s) = loads.get(&v) {
                        ok[s] = false;
                    }
                }),
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term
            && let Some(&s) = loads.get(&v)
        {
            ok[s] = false;
        }
    }
    // Comparisons of two loads: settle the pairing after the demotions above.
    loop {
        let mut again = false;
        for inst in func.blocks.iter().flat_map(|b| &b.insts) {
            if let IrInst::BinOp { ty, lhs, rhs, .. } = inst
                && *ty == u16t
                && let (Some(&a), Some(&b)) = (loads.get(lhs), loads.get(rhs))
                && ok[a] != ok[b]
            {
                ok[a] = false;
                ok[b] = false;
                again = true;
            }
        }
        if !again {
            break;
        }
    }
    if !ok.iter().any(|&f| f) {
        return false;
    }
    let narrowed_load = |v: ValueId| loads.get(&v).is_some_and(|&s| ok[s]);

    let mut next_val = func.next_val;
    let mut remap: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &mut func.blocks {
        let mut out = Vec::with_capacity(bb.insts.len());
        for mut inst in std::mem::take(&mut bb.insts) {
            let mut byte = |v: ValueId, out: &mut Vec<IrInst>| -> ValueId {
                match byte_of(v) {
                    Some(Ok(b)) => b,
                    Some(Err(c)) => {
                        let d = next_val;
                        next_val += 1;
                        out.push(IrInst::ConstInt {
                            dst: d,
                            ty: u8t.clone(),
                            val: c,
                        });
                        d
                    }
                    None => v,
                }
            };
            match &mut inst {
                IrInst::StoreLocal { slot, val, ty } if ok[*slot as usize] => {
                    *val = byte(*val, &mut out);
                    *ty = u8t.clone();
                }
                IrInst::LoadLocal { slot, ty, .. } if ok[*slot as usize] => *ty = u8t.clone(),
                IrInst::Cast {
                    dst, val, from_ty, ..
                } if *from_ty == u16t && narrowed_load(*val) => {
                    remap.insert(*dst, *val);
                    continue;
                }
                IrInst::BinOp { ty, lhs, rhs, .. }
                    if *ty == u16t && (narrowed_load(*lhs) || narrowed_load(*rhs)) =>
                {
                    if !narrowed_load(*lhs) {
                        *lhs = byte(*lhs, &mut out);
                    }
                    if !narrowed_load(*rhs) {
                        *rhs = byte(*rhs, &mut out);
                    }
                    *ty = u8t.clone();
                }
                _ => {}
            }
            out.push(inst);
        }
        bb.insts = out;
    }
    func.next_val = next_val;
    for (s, local) in func.locals.iter_mut().enumerate() {
        if ok[s] {
            local.ty = u8t.clone();
        }
    }
    if !remap.is_empty() {
        apply_val_remap(func, &remap);
    }
    true
}

/// Demand-narrows 16-bit bitwise/wrapping add/sub expressions whose sole consumer is a
/// truncating cast to `u8`/`i8`, and collapses round-trip `u8/i8 -> u16/i16 -> u8/i8` casts.
pub(super) fn narrow_truncating_binops(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *use_counts.entry(v).or_insert(0) += 1);
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                *use_counts.entry(v).or_insert(0) += 1;
            }
            _ => {}
        }
    }

    let mut changed = false;
    let mut next_val = func.next_val;
    for bb in &mut func.blocks {
        // Map ValueId -> Cast source within this block to collapse widening->narrowing round trips.
        let mut blk_casts: HashMap<ValueId, (IrType, ValueId)> = HashMap::new();
        let mut blk_narrowable: HashMap<ValueId, (usize, IrBinOp, IrType, ValueId, ValueId, u16)> =
            HashMap::new();

        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if matches!(from_ty, IrType::Int(IntType::U8 | IntType::I8))
                    && matches!(to_ty, IrType::Int(IntType::U16 | IntType::I16)) =>
                {
                    blk_casts.insert(*dst, (from_ty.clone(), *val));
                }
                IrInst::BinOp {
                    dst,
                    op:
                        op @ (IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor
                        | IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::Mul),
                    mode,
                    ty: ty @ IrType::Int(IntType::U16 | IntType::I16),
                    lhs,
                    rhs,
                    site_id,
                } if (matches!(op, IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor)
                    || *mode == ArithMode::Wrapping)
                    && use_counts.get(dst).copied().unwrap_or(0) == 1 =>
                {
                    blk_narrowable.insert(*dst, (ii, *op, ty.clone(), *lhs, *rhs, *site_id));
                }
                _ => {}
            }
        }

        let mut i = 0;
        while i < bb.insts.len() {
            let mut handled_roundtrip = false;
            if let IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U16 | IntType::I16),
                to_ty: to_ty @ IrType::Int(IntType::U8 | IntType::I8),
            } = &bb.insts[i]
                && let Some((orig_ty, orig_val)) = blk_casts.get(val).cloned()
            {
                let d = *dst;
                let t = to_ty.clone();
                bb.insts[i] = IrInst::Cast {
                    dst: d,
                    val: orig_val,
                    from_ty: orig_ty,
                    to_ty: t,
                };
                changed = true;
                handled_roundtrip = true;
            }
            if handled_roundtrip {
                i += 1;
                continue;
            }

            if let IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U16 | IntType::I16),
                to_ty: to_ty @ IrType::Int(IntType::U8 | IntType::I8),
            } = &bb.insts[i]
                && let Some((b_ii, op, from_ty, lhs, rhs, site_id)) = blk_narrowable.remove(val)
            {
                let d = *dst;
                let t = to_ty.clone();
                let c_lhs = next_val;
                next_val += 1;
                let c_rhs = next_val;
                next_val += 1;
                // Place narrowed BinOp in-place at `i` (where `Cast` was), with `c_lhs`/`c_rhs` right before it.
                // Mark old 16-bit BinOp as a self-identity Cast or replace directly? Replacing `b_ii` with
                // `ConstInt(0)` / noop isn't clean; remove `b_ii` if earlier than `i` and adjust `i`.
                let mut replacement = vec![
                    IrInst::Cast {
                        dst: c_lhs,
                        val: lhs,
                        from_ty: from_ty.clone(),
                        to_ty: t.clone(),
                    },
                    IrInst::Cast {
                        dst: c_rhs,
                        val: rhs,
                        from_ty,
                        to_ty: t.clone(),
                    },
                    IrInst::BinOp {
                        dst: d,
                        op,
                        mode: ArithMode::Wrapping,
                        ty: t,
                        lhs: c_lhs,
                        rhs: c_rhs,
                        site_id,
                    },
                ];
                bb.insts.splice(i..=i, replacement.drain(..));
                if b_ii < i {
                    bb.insts.remove(b_ii);
                    // Adjust remaining indices in `blk_narrowable`? Break & let outer loop re-run!
                    changed = true;
                    break;
                }
                changed = true;
                i += 3;
                continue;
            }
            i += 1;
        }
    }
    func.next_val = next_val;
    changed
}

/// B2b (#97): packs 2..=8 non-escaped `Bool` flag locals (whose stores are constant
/// booleans) into a single `u8` bitfield local slot, reducing RAM/register pressure and
/// letting consecutive flag initializations fold into a single `u8` mask write.
pub fn pack_bool_locals(func: &mut IrFunction) -> bool {
    let n_slots = func.locals.len();
    let mut const_bools: HashMap<ValueId, bool> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstBool { dst, val } = inst {
                const_bools.insert(*dst, *val);
            }
        }
    }

    let mut eligible: Vec<bool> = (0..n_slots)
        .map(|s| s >= func.param_count && func.locals[s].ty == IrType::Bool)
        .collect();
    let mut has_load = vec![false; n_slots];
    let mut has_store = vec![false; n_slots];

    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    if let Some(e) = eligible.get_mut(*slot as usize) {
                        *e = false;
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(l) = has_load.get_mut(*slot as usize) {
                        *l = true;
                    }
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    let s = *slot as usize;
                    if s < n_slots {
                        has_store[s] = true;
                        if !const_bools.contains_key(val) {
                            eligible[s] = false;
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let cands: Vec<u32> = (0..n_slots)
        .filter(|&s| eligible[s] && has_load[s] && has_store[s])
        .map(|s| s as u32)
        .take(64)
        .collect();
    if cands.len() < 2 {
        return false;
    }

    // Compute exact slot-level liveness over candidate bools so we only pack flags whose
    // live ranges actually overlap. Packing disjoint if/else flags (e.g. `applied` in `if`
    // and `done` in `else`, #138) saves zero RAM (Uchiguri already overlaps them), extends
    // live ranges across unrelated calls, and steals a register from hotter values.
    let mut slot_to_ci: HashMap<u32, usize> = HashMap::with_capacity(cands.len());
    for (ci, &s) in cands.iter().enumerate() {
        slot_to_ci.insert(s, ci);
    }
    let cfg = crate::cfg::Cfg::build(func);
    let n_bbs = func.blocks.len();
    let mut bb_id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(n_bbs);
    for (bi, bb) in func.blocks.iter().enumerate() {
        bb_id_to_idx.insert(bb.id, bi);
    }
    let mut bb_use = vec![0u64; n_bbs];
    let mut bb_def = vec![0u64; n_bbs];
    let mut cand_touch_bbs: Vec<Vec<usize>> = vec![Vec::new(); cands.len()];
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut defined = 0u64;
        let mut used = 0u64;
        let mut touched = 0u64;
        for inst in &bb.insts {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        if (defined & bit) == 0 {
                            used |= bit;
                        }
                        touched |= bit;
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        defined |= bit;
                        touched |= bit;
                    }
                }
                _ => {}
            }
        }
        bb_use[bi] = used;
        bb_def[bi] = defined;
        for (ci, touch_bbs) in cand_touch_bbs.iter_mut().enumerate().take(cands.len()) {
            if (touched & (1u64 << ci)) != 0 {
                touch_bbs.push(bi);
            }
        }
    }

    let mut live_in = vec![0u64; n_bbs];
    let mut live_out = vec![0u64; n_bbs];
    loop {
        let mut changed = false;
        for bi in (0..n_bbs).rev() {
            let mut out_mask = 0u64;
            for &succ_id in cfg.succs(func.blocks[bi].id) {
                if let Some(&si) = bb_id_to_idx.get(&succ_id) {
                    out_mask |= live_in[si];
                }
            }
            let in_mask = bb_use[bi] | (out_mask & !bb_def[bi]);
            if out_mask != live_out[bi] || in_mask != live_in[bi] {
                live_out[bi] = out_mask;
                live_in[bi] = in_mask;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Build interference adjacency matrix over `cands`.
    let mut adj = vec![0u64; cands.len()];
    let add_clique = |adj: &mut [u64], mask: u64| {
        if mask.count_ones() < 2 {
            return;
        }
        let mut m = mask;
        while m != 0 {
            let ci = m.trailing_zeros() as usize;
            adj[ci] |= mask & !(1u64 << ci);
            m &= m - 1;
        }
    };
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut live = live_out[bi];
        add_clique(&mut adj, live);
        for inst in bb.insts.iter().rev() {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        let others = live & !bit;
                        if others != 0 {
                            adj[ci] |= others;
                            let mut m = others;
                            while m != 0 {
                                let o = m.trailing_zeros() as usize;
                                adj[o] |= bit;
                                m &= m - 1;
                            }
                        }
                        live &= !bit;
                    }
                }
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(&ci) = slot_to_ci.get(slot) {
                        let bit = 1u64 << ci;
                        let others = live & !bit;
                        if others != 0 {
                            adj[ci] |= others;
                            let mut m = others;
                            while m != 0 {
                                let o = m.trailing_zeros() as usize;
                                adj[o] |= bit;
                                m &= m - 1;
                            }
                        }
                        live |= bit;
                    }
                }
                _ => {}
            }
        }
        add_clique(&mut adj, live);
    }

    // Extract connected components of size >= 2 (disjoint bools are left unpacked).
    let mut visited = vec![false; cands.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for start in 0..cands.len() {
        if visited[start] || adj[start] == 0 {
            continue;
        }
        let mut comp = Vec::new();
        let mut stack = vec![start];
        visited[start] = true;
        while let Some(u) = stack.pop() {
            comp.push(u);
            let mut nbrs = adj[u];
            while nbrs != 0 {
                let v = nbrs.trailing_zeros() as usize;
                nbrs &= nbrs - 1;
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        for chunk in comp.chunks(8) {
            if chunk.len() >= 2 {
                groups.push(chunk.to_vec());
            }
        }
    }
    if groups.is_empty() {
        return false;
    }

    let mut in_any_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_any_loop.extend(lp.body.iter().copied());
    }

    let u8_ty = IrType::Int(IntType::U8);
    let mut slot_to_pack: HashMap<u32, (u32, u8)> = HashMap::new();
    let mut pack_inits_by_bb: HashMap<usize, Vec<u32>> = HashMap::new();
    for (gi, group) in groups.iter().enumerate() {
        let pack_slot = func.locals.len() as u32;
        func.locals.push(LocalSlot {
            id: pack_slot,
            name: format!("__aun_bool_pack_{gi}"),
            ty: u8_ty.clone(),
            mutable: true,
        });
        // Place the packed byte's zero-init at the lowest common dominator of all blocks
        // touching this group (hoisted out of any natural loop so loop-carried flags aren't reset).
        let mut common_dom: Option<BlockId> = None;
        for &ci in group {
            for &bi in &cand_touch_bbs[ci] {
                let bid = func.blocks[bi].id;
                common_dom = Some(match common_dom {
                    None => bid,
                    Some(mut cur) => {
                        while !cfg.dominates(cur, bid) {
                            let Some(parent) = cfg.idom(cur) else {
                                break;
                            };
                            if parent == cur {
                                break;
                            }
                            cur = parent;
                        }
                        cur
                    }
                });
            }
        }
        let mut init_bid = common_dom.unwrap_or_else(|| func.blocks[0].id);
        while in_any_loop.contains(&init_bid) {
            let Some(parent) = cfg.idom(init_bid) else {
                break;
            };
            if parent == init_bid {
                break;
            }
            init_bid = parent;
        }
        let init_bi = bb_id_to_idx.get(&init_bid).copied().unwrap_or(0);
        pack_inits_by_bb.entry(init_bi).or_default().push(pack_slot);
        for (bit, &ci) in group.iter().enumerate() {
            slot_to_pack.insert(cands[ci], (pack_slot, bit as u8));
        }
    }
    if slot_to_pack.is_empty() {
        return false;
    }

    let mut next_val = func.next_val;
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let old = std::mem::take(&mut bb.insts);
        let init_slots = pack_inits_by_bb.get(&bi);
        let extra = init_slots.map(|v| v.len() * 2).unwrap_or(0);
        let mut out = Vec::with_capacity(old.len() + extra);
        if let Some(ps_list) = init_slots {
            for &ps in ps_list {
                let z = next_val;
                next_val += 1;
                out.push(IrInst::ConstInt {
                    dst: z,
                    ty: u8_ty.clone(),
                    val: 0,
                });
                out.push(IrInst::StoreLocal {
                    slot: ps,
                    val: z,
                    ty: u8_ty.clone(),
                });
            }
        }
        for inst in old {
            match inst {
                IrInst::StoreLocal { slot, val, .. } if slot_to_pack.contains_key(&slot) => {
                    let (ps, bit) = slot_to_pack[&slot];
                    let b = const_bools[&val];
                    let mask = 1i64 << bit;
                    let cur = next_val;
                    let m = next_val + 1;
                    let upd = next_val + 2;
                    next_val += 3;
                    out.push(IrInst::LoadLocal {
                        dst: cur,
                        slot: ps,
                        ty: u8_ty.clone(),
                    });
                    out.push(IrInst::ConstInt {
                        dst: m,
                        ty: u8_ty.clone(),
                        val: if b { mask } else { (!mask) & 0xFF },
                    });
                    out.push(IrInst::BinOp {
                        dst: upd,
                        op: if b { IrBinOp::BitOr } else { IrBinOp::BitAnd },
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: cur,
                        rhs: m,
                        site_id: 0,
                    });
                    out.push(IrInst::StoreLocal {
                        slot: ps,
                        val: upd,
                        ty: u8_ty.clone(),
                    });
                }
                IrInst::LoadLocal { dst, slot, .. } if slot_to_pack.contains_key(&slot) => {
                    let (ps, bit) = slot_to_pack[&slot];
                    let mask = 1i64 << bit;
                    let cur = next_val;
                    let m = next_val + 1;
                    let masked = next_val + 2;
                    let z = next_val + 3;
                    next_val += 4;
                    out.push(IrInst::LoadLocal {
                        dst: cur,
                        slot: ps,
                        ty: u8_ty.clone(),
                    });
                    out.push(IrInst::ConstInt {
                        dst: m,
                        ty: u8_ty.clone(),
                        val: mask,
                    });
                    out.push(IrInst::BinOp {
                        dst: masked,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: cur,
                        rhs: m,
                        site_id: 0,
                    });
                    out.push(IrInst::ConstInt {
                        dst: z,
                        ty: u8_ty.clone(),
                        val: 0,
                    });
                    out.push(IrInst::BinOp {
                        dst,
                        op: IrBinOp::Ne,
                        mode: ArithMode::Wrapping,
                        ty: u8_ty.clone(),
                        lhs: masked,
                        rhs: z,
                        site_id: 0,
                    });
                }
                other => out.push(other),
            }
        }
        bb.insts = out;
    }
    func.next_val = next_val;
    true
}

/// Narrows `IndexAddr { index: Cast(u8 -> u16) }` directly to the underlying `u8` index.
/// Running this in SSA before `gvn` ensures that sibling `IndexAddr`s exposed by `mem2reg`
/// (e.g. `let bi = i as u16; if A[bi].f != 0 { A[bi].g = ... }`) share the same narrowed index
/// and CSE together instead of diverging and spilling `bi`.
pub(super) fn narrow_index_addr_u8_casts(func: &mut IrFunction) -> bool {
    let mut u8_zext_vals: HashMap<ValueId, ValueId> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U8),
                to_ty: IrType::Int(IntType::U16),
            } = inst
            {
                u8_zext_vals.insert(*dst, *val);
            }
        }
    }
    if u8_zext_vals.is_empty() {
        return false;
    }
    let mut changed = false;
    for bb in &mut func.blocks {
        for inst in &mut bb.insts {
            if let IrInst::IndexAddr { index, .. } = inst
                && let Some(&u8_v) = u8_zext_vals.get(index)
            {
                *index = u8_v;
                changed = true;
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue649_propagates_static_addrs_through_if_temp_local_for_diamond_fusion() {
        let u8t = IrType::Int(IntType::U8);
        let ref_u8 = IrType::Ref {
            mutable: false,
            inner: Box::new(u8t.clone()),
        };
        // Models:
        //   let a: &u8 = if flag { &G[0] } else { &G[1] };
        //   let px: u8 = if flag { 153u8 } else { 200u8 };
        //   *a +% px
        // where `a` is accessed via `AddrLocal(slot 2) + LoadPtr` after copying from `if` temp `slot 1`.
        let mut func = IrFunction {
            id: 0,
            name: "select_ref_and_u8".into(),
            is_pub: true,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![
                LocalSlot {
                    id: 0,
                    name: "flag".into(),
                    ty: IrType::Bool,
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "if_tmp".into(),
                    ty: ref_u8.clone(),
                    mutable: true,
                },
                LocalSlot {
                    id: 2,
                    name: "a".into(),
                    ty: ref_u8.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 3,
                    name: "px_tmp".into(),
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
                    insts: vec![IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: IrType::Bool,
                    }],
                    term: Terminator::Branch {
                        cond: 0,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 1, global: 0 },
                        IrInst::FieldAddr {
                            dst: 2,
                            base: 1,
                            byte_offset: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 2,
                            ty: ref_u8.clone(),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::AddrGlobal { dst: 3, global: 0 },
                        IrInst::FieldAddr {
                            dst: 4,
                            base: 3,
                            byte_offset: 1,
                        },
                        IrInst::StoreLocal {
                            slot: 1,
                            val: 4,
                            ty: ref_u8.clone(),
                        },
                    ],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 5,
                            slot: 1,
                            ty: ref_u8.clone(),
                        },
                        IrInst::StoreLocal {
                            slot: 2,
                            val: 5,
                            ty: ref_u8.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 0,
                            ty: IrType::Bool,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 4,
                        else_bb: 5,
                    },
                },
                BasicBlock {
                    id: 4,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 7,
                            ty: u8t.clone(),
                            val: 153,
                        },
                        IrInst::StoreLocal {
                            slot: 3,
                            val: 7,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(6),
                },
                BasicBlock {
                    id: 5,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 8,
                            ty: u8t.clone(),
                            val: 200,
                        },
                        IrInst::StoreLocal {
                            slot: 3,
                            val: 8,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(6),
                },
                BasicBlock {
                    id: 6,
                    insts: vec![
                        IrInst::AddrLocal { dst: 9, slot: 2 },
                        IrInst::LoadPtr {
                            dst: 10,
                            addr: 9,
                            ty: ref_u8,
                            volatile: false,
                        },
                        IrInst::LoadPtr {
                            dst: 11,
                            addr: 10,
                            ty: u8t.clone(),
                            volatile: false,
                        },
                        IrInst::LoadLocal {
                            dst: 12,
                            slot: 3,
                            ty: u8t.clone(),
                        },
                        IrInst::BinOp {
                            dst: 13,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t,
                            lhs: 11,
                            rhs: 12,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Return(Some(13)),
                },
            ],
            next_val: 14,
        };
        assert!(lower_non_escaping_scalar_addr_locals(&mut func, false));
        assert!(
            !func
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i, IrInst::AddrLocal { .. })),
            "AddrLocal on static-ref local `a` must lower to LoadLocal"
        );
        optimize_function_ssa_with_config(&mut func, &OptConfig::z80());
        let branch_count = func
            .blocks
            .iter()
            .filter(|b| matches!(b.term, Terminator::Branch { .. }))
            .count();
        assert_eq!(
            branch_count, 1,
            "issue #649: ref select and u8 select on same bool must fuse to 1 branch"
        );
    }
}
