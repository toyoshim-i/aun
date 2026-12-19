//! Late local scheduling of non-trapping SSA arithmetic to shorten live ranges.
use crate::{ArithMode, IrBinOp, IrFunction, IrInst, IrType, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

// Score pressure after each instruction. Constants are rematerialized, and values
// used outside the block remain live through its end. Prefer lower peak pressure,
// then less total pressure; never trade a peak increase for a shorter interval.
fn pressure(insts: &[IrInst], live_out: &HashSet<ValueId>) -> (usize, usize) {
    let mut last = HashMap::new();
    for (i, inst) in insts.iter().enumerate() {
        inst.for_each_use(|v| {
            last.insert(v, i);
        });
    }
    for &v in live_out {
        last.insert(v, insts.len());
    }
    let mut live = Vec::new();
    let mut peak = 0;
    let mut area = 0;
    for (i, inst) in insts.iter().enumerate() {
        live.retain(|end| *end > i);
        if !matches!(
            inst,
            IrInst::ConstInt { .. } | IrInst::ConstBool { .. } | IrInst::FieldAddr { .. }
        ) && let Some(dst) = inst.dst()
            && let Some(&end) = last.get(&dst)
            && end > i
        {
            live.push(end);
        }
        peak = peak.max(live.len());
        area += live.len() * live.len();
    }
    (peak, area)
}

pub(crate) fn sink_product_chains(func: &mut IrFunction) {
    let mut use_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                use_blocks.entry(v).or_default().insert(bi);
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            use_blocks.entry(v).or_default().insert(bi);
        }
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut live_out: HashSet<_> = use_blocks
            .iter()
            .filter(|(_, blocks)| blocks.iter().any(|&b| b != bi))
            .map(|(&v, _)| v)
            .collect();
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            live_out.insert(v);
        }
        sink_products(&mut bb.insts, &live_out, true);
        sink_const_shifts_to_first_use(&mut bb.insts, &live_out);
    }
}

/// Sinks pure constant-amount shifts (`x >> C`, `x << C`, optionally followed by a single-use
/// integer `Cast`) right before their first use when the shifted operand `x` is already live
/// at or past that first use (so sinking never extends `x`'s live range and frees 1 register
/// across the gap, e.g. `f = (pos_lo >> 17) as i32` in unrolled Catmull-Rom loops, #783).
fn sink_const_shifts_to_first_use(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>) {
    if insts.len() < 8 {
        return;
    }
    let mut shifts: HashSet<ValueId> = HashSet::new();
    for inst in insts.iter() {
        if let IrInst::ConstInt {
            dst, val: 0..=31, ..
        } = inst
        {
            shifts.insert(*dst);
        }
    }
    if shifts.is_empty() {
        return;
    }
    for _ in 0..16 {
        let mut first_use: HashMap<ValueId, usize> = HashMap::new();
        let mut last_use: HashMap<ValueId, usize> = HashMap::new();
        let mut use_cnt: HashMap<ValueId, usize> = HashMap::new();
        for (i, inst) in insts.iter().enumerate() {
            inst.for_each_use(|v| {
                first_use.entry(v).or_insert(i);
                last_use.insert(v, i);
                *use_cnt.entry(v).or_default() += 1;
            });
        }
        for &v in live_out {
            last_use.insert(v, insts.len());
        }
        let mut moved = false;
        for i in (0..insts.len()).rev() {
            let IrInst::BinOp {
                dst,
                op: IrBinOp::Shr | IrBinOp::Shl,
                lhs,
                rhs,
                ty: IrType::Int(it),
                ..
            } = &insts[i]
            else {
                continue;
            };
            if it.byte_size() > 4 || !shifts.contains(rhs) || live_out.contains(dst) {
                continue;
            }
            let (dst, lhs) = (*dst, *lhs);
            // Optionally pair with a single-use integer `Cast` immediately following `i`.
            let (group_end, leaf_dst) = if i + 1 < insts.len()
                && use_cnt.get(&dst) == Some(&1)
                && let IrInst::Cast {
                    dst: cdst,
                    val,
                    from_ty: IrType::Int(_),
                    to_ty: IrType::Int(_),
                } = &insts[i + 1]
                && *val == dst
                && !live_out.contains(cdst)
            {
                (i + 1, *cdst)
            } else {
                (i, dst)
            };
            let Some(&fu) = first_use.get(&leaf_dst) else {
                continue;
            };
            if fu <= group_end + 3 {
                continue;
            }
            // Only sink when `lhs` is already live at or past `fu` so sinking extends 0 live ranges.
            if last_use.get(&lhs).copied().unwrap_or(0) < fu {
                continue;
            }
            if group_end == i + 1 {
                let c_inst = insts.remove(i + 1);
                let s_inst = insts.remove(i);
                insts.insert(fu - 2, s_inst);
                insts.insert(fu - 1, c_inst);
            } else {
                let s_inst = insts.remove(i);
                insts.insert(fu - 1, s_inst);
            }
            moved = true;
            break;
        }
        if !moved {
            break;
        }
    }
}

pub(crate) fn sink_scalar_temps(func: &mut IrFunction) {
    let mut use_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                use_blocks.entry(v).or_default().insert(bi);
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            use_blocks.entry(v).or_default().insert(bi);
        }
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut live_out: HashSet<_> = use_blocks
            .iter()
            .filter(|(_, blocks)| blocks.iter().any(|&b| b != bi))
            .map(|(&v, _)| v)
            .collect();
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            live_out.insert(v);
        }
        sink_products(&mut bb.insts, &live_out, false);
        // Bound compile time and avoid repeatedly rescheduling entire large blocks.
        for _ in 0..2 {
            let mut changed = false;
            for i in (0..bb.insts.len()).rev() {
                let IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add | IrBinOp::Sub,
                    mode: ArithMode::Wrapping,
                    ty: IrType::Int(ty),
                    ..
                } = &bb.insts[i]
                else {
                    continue;
                };
                if ty.byte_size() > 4 || live_out.contains(dst) {
                    continue;
                }
                let dst = *dst;
                let uses: Vec<_> = bb
                    .insts
                    .iter()
                    .enumerate()
                    .filter_map(|(j, inst)| {
                        let mut used = false;
                        inst.for_each_use(|v| used |= v == dst);
                        used.then_some(j)
                    })
                    .collect();
                let Some(&first) = uses.first() else {
                    continue;
                };
                if uses.len() > 2 || first <= i + 2 || first > i + 96 {
                    continue;
                }
                // SSA operands are immutable; the wrapping operation cannot trap or
                // access memory, so it can move across side effects within this block.
                let mut best_score = pressure(&bb.insts, &live_out);
                let mut best = i;
                for j in i + 1..first {
                    let mut candidate = bb.insts.clone();
                    let inst = candidate.remove(i);
                    candidate.insert(j, inst);
                    let score = pressure(&candidate, &live_out);
                    if score < best_score {
                        best_score = score;
                        best = j;
                    }
                }
                if best != i {
                    let inst = bb.insts.remove(i);
                    bb.insts.insert(best, inst);
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }
}

/// Pairs disjoint non-volatile `StorePtr`s to distinct constant offsets of the same base pointer
/// whose pure producer chains consume the same `(u, v)` butterfly pair (`u + v` and `u - v`),
/// moving the second store's chain immediately after the first when doing so reduces peak register
/// pressure (#782).
fn pair_butterfly_stores(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>) -> bool {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum BaseKey {
        Val(ValueId),
        Local(u32),
        Global(u32),
    }

    fn resolve_base_off(
        addr: ValueId,
        defs: &HashMap<ValueId, usize>,
        insts: &[IrInst],
    ) -> ((BaseKey, Option<ValueId>), u32) {
        let mut cur = addr;
        let mut total_off = 0u32;
        let mut idx_var: Option<ValueId> = None;
        for _ in 0..4 {
            let Some(&idx) = defs.get(&cur) else { break };
            match &insts[idx] {
                IrInst::FieldAddr {
                    base, byte_offset, ..
                } => {
                    total_off = total_off.saturating_add(u32::from(*byte_offset));
                    cur = *base;
                }
                IrInst::IndexAddr {
                    base,
                    index,
                    elem_size,
                    ..
                } if idx_var.is_none() => {
                    if let Some(&ii) = defs.get(index)
                        && let IrInst::BinOp {
                            op: IrBinOp::Add,
                            lhs,
                            rhs,
                            ..
                        } = &insts[ii]
                    {
                        if let Some(&ci) = defs.get(rhs)
                            && let IrInst::ConstInt { val, .. } = &insts[ci]
                            && *val >= 0
                        {
                            total_off =
                                total_off.saturating_add((*val as u32) * u32::from(*elem_size));
                            idx_var = Some(*lhs);
                            cur = *base;
                            continue;
                        }
                        if let Some(&ci) = defs.get(lhs)
                            && let IrInst::ConstInt { val, .. } = &insts[ci]
                            && *val >= 0
                        {
                            total_off =
                                total_off.saturating_add((*val as u32) * u32::from(*elem_size));
                            idx_var = Some(*rhs);
                            cur = *base;
                            continue;
                        }
                    }
                    idx_var = Some(*index);
                    cur = *base;
                }
                IrInst::LoadLocal { slot, .. } => {
                    return ((BaseKey::Local(*slot), idx_var), total_off);
                }
                IrInst::AddrGlobal { global, .. } => {
                    return ((BaseKey::Global(*global), idx_var), total_off);
                }
                _ => break,
            }
        }
        ((BaseKey::Val(cur), idx_var), total_off)
    }

    fn is_pure_butterfly_node(inst: &IrInst) -> bool {
        matches!(
            inst,
            IrInst::ConstInt { .. }
                | IrInst::ConstBool { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::Cast { .. }
                | IrInst::FixedInt { .. }
                | IrInst::Select { .. }
                | IrInst::UnOp {
                    mode: ArithMode::Wrapping | ArithMode::Saturating,
                    ..
                }
                | IrInst::BinOp {
                    op: IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::Mul
                        | IrBinOp::Shl
                        | IrBinOp::Shr
                        | IrBinOp::BitAnd
                        | IrBinOp::BitOr
                        | IrBinOp::BitXor,
                    mode: ArithMode::Wrapping | ArithMode::Saturating,
                    ..
                }
                | IrInst::BinOp {
                    op: IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                }
                | IrInst::BinOp {
                    op: IrBinOp::Mul,
                    ty: IrType::Fixed { .. },
                    ..
                }
        )
    }

    fn find_butterfly_root(
        val: ValueId,
        defs: &HashMap<ValueId, usize>,
        use_cnt: &HashMap<ValueId, usize>,
        insts: &[IrInst],
        depth: usize,
    ) -> Option<(ValueId, ValueId, bool)> {
        if depth > 12 {
            return None;
        }
        let &idx = defs.get(&val)?;
        match &insts[idx] {
            IrInst::BinOp {
                op: IrBinOp::Add | IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                lhs,
                rhs,
                ..
            } => {
                // Only match if both operands are non-constants (or check deeper if one is a const).
                let l_const = defs
                    .get(lhs)
                    .is_some_and(|&i| matches!(insts[i], IrInst::ConstInt { .. }));
                let r_const = defs
                    .get(rhs)
                    .is_some_and(|&i| matches!(insts[i], IrInst::ConstInt { .. }));
                if !l_const && !r_const {
                    // Check if a child is itself a butterfly root (e.g. `mul(u+v, C) + x`):
                    if let Some(sub) = find_butterfly_root(*lhs, defs, use_cnt, insts, depth + 1) {
                        return Some(sub);
                    }
                    if let Some(sub) = find_butterfly_root(*rhs, defs, use_cnt, insts, depth + 1) {
                        return Some(sub);
                    }
                    if use_cnt.get(&val).copied().unwrap_or(0) != 1 {
                        return None;
                    }
                    let (a, b) = if *lhs <= *rhs {
                        (*lhs, *rhs)
                    } else {
                        (*rhs, *lhs)
                    };
                    let is_add = matches!(
                        insts[idx],
                        IrInst::BinOp {
                            op: IrBinOp::Add,
                            ..
                        }
                    );
                    return Some((a, b, is_add));
                }
                if !l_const {
                    return find_butterfly_root(*lhs, defs, use_cnt, insts, depth + 1);
                }
                if !r_const {
                    return find_butterfly_root(*rhs, defs, use_cnt, insts, depth + 1);
                }
                None
            }
            IrInst::BinOp {
                mode: ArithMode::Wrapping | ArithMode::Saturating,
                lhs,
                rhs,
                ..
            }
            | IrInst::BinOp {
                op: IrBinOp::Mul,
                ty: IrType::Fixed { .. },
                lhs,
                rhs,
                ..
            } => find_butterfly_root(*lhs, defs, use_cnt, insts, depth + 1)
                .or_else(|| find_butterfly_root(*rhs, defs, use_cnt, insts, depth + 1)),
            IrInst::Select {
                true_val,
                false_val,
                ..
            } => find_butterfly_root(*true_val, defs, use_cnt, insts, depth + 1)
                .or_else(|| find_butterfly_root(*false_val, defs, use_cnt, insts, depth + 1)),
            IrInst::Cast { val, .. } | IrInst::FixedInt { val, .. } | IrInst::UnOp { val, .. } => {
                find_butterfly_root(*val, defs, use_cnt, insts, depth + 1)
            }
            _ => None,
        }
    }

    let orig_score = pressure(insts, live_out);
    let mut work = insts.clone();
    let mut any_moved = false;
    for _ in 0..8 {
        let mut defs: HashMap<ValueId, usize> = HashMap::new();
        let mut use_cnt: HashMap<ValueId, usize> = HashMap::new();
        for (i, inst) in work.iter().enumerate() {
            if let Some(d) = inst.dst() {
                defs.insert(d, i);
            }
            inst.for_each_use(|v| *use_cnt.entry(v).or_default() += 1);
        }
        type StoreEntry = (
            usize,
            (BaseKey, Option<ValueId>),
            u32,
            u32,
            ValueId,
            ValueId,
            bool,
        );
        let mut stores: Vec<StoreEntry> = Vec::new();
        for (i, inst) in work.iter().enumerate() {
            if let IrInst::StorePtr {
                addr,
                val,
                ty,
                volatile: false,
            } = inst
            {
                let sz = match ty {
                    IrType::Int(it) => u32::from(it.byte_size()),
                    IrType::Fixed { base, .. } => u32::from(base.byte_size()),
                    _ => continue,
                };
                if let Some((u, v, is_add)) = find_butterfly_root(*val, &defs, &use_cnt, &work, 0) {
                    let (base, off) = resolve_base_off(*addr, &defs, &work);
                    stores.push((i, base, off, sz, u, v, is_add));
                }
            }
        }
        let mut moved = false;
        for si in 0..stores.len() {
            let (ia, base_a, off_a, sz_a, ua, va, add_a) = stores[si];
            let Some(&(ib, base_b, off_b, sz_b, _, _, _)) = stores[si + 1..].iter().find(|s| {
                s.1 == base_a
                    && s.4 == ua
                    && s.5 == va
                    && s.6 != add_a
                    && s.0 > ia + 1
                    && (s.2 + s.3 <= off_a || off_a + sz_a <= s.2)
            }) else {
                continue;
            };
            // Skip if `ib` is already immediately after `ia` (no other StorePtr between them).
            if !work[ia + 1..ib]
                .iter()
                .any(|m| matches!(m, IrInst::StorePtr { .. }))
            {
                continue;
            }
            // Ensure no conflicting memory ops or side effects between `ia + 1` and `ib`.
            let mut safe = true;
            for mid in &work[ia + 1..ib] {
                match mid {
                    IrInst::StorePtr {
                        addr,
                        ty,
                        volatile: false,
                        ..
                    } => {
                        let sz = match ty {
                            IrType::Int(it) => u32::from(it.byte_size()),
                            IrType::Fixed { base, .. } => u32::from(base.byte_size()),
                            _ => {
                                safe = false;
                                break;
                            }
                        };
                        let (mb, mo) = resolve_base_off(*addr, &defs, &work);
                        if mb != base_b || !(mo + sz <= off_b || off_b + sz_b <= mo) {
                            safe = false;
                            break;
                        }
                    }
                    inst if is_pure_butterfly_node(inst) => {}
                    _ => {
                        safe = false;
                        break;
                    }
                }
            }
            if !safe {
                continue;
            }
            // Collect `ib` and its pure producer chain defined in `ia + 1..ib`.
            let mut move_set: HashSet<usize> = HashSet::new();
            let mut stack = vec![ib];
            let mut chain_ok = true;
            while let Some(idx) = stack.pop() {
                if !move_set.insert(idx) {
                    continue;
                }
                if idx != ib && !is_pure_butterfly_node(&work[idx]) {
                    chain_ok = false;
                    break;
                }
                work[idx].for_each_use(|u| {
                    if let Some(&di) = defs.get(&u)
                        && di > ia
                        && di < ib
                    {
                        stack.push(di);
                    }
                });
            }
            if !chain_ok {
                continue;
            }
            let mut move_indices: Vec<usize> = move_set.into_iter().collect();
            move_indices.sort_unstable();
            // Build candidate with `move_indices` placed immediately after `ia`.
            let mut candidate = Vec::with_capacity(work.len());
            candidate.extend(work[..=ia].iter().cloned());
            for &mi in &move_indices {
                candidate.push(work[mi].clone());
            }
            for (k, inst) in work.iter().enumerate().skip(ia + 1) {
                if move_indices.binary_search(&k).is_err() {
                    candidate.push(inst.clone());
                }
            }
            work = candidate;
            any_moved = true;
            moved = true;
            break;
        }
        if !moved {
            break;
        }
    }
    if any_moved && pressure(&work, live_out) < orig_score {
        *insts = work;
        return true;
    }
    false
}

/// Folds single-use `select(x < 0, q -% 1, q)` (and reversed-operand variants) into
/// branchless `q +% (x >> 31)`, eliminating the comparison, zero constant, and decrement.
pub(crate) fn fold_sign_decrements(func: &mut IrFunction) {
    let mut uses = HashMap::<ValueId, usize>::new();
    let mut constants = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| *uses.entry(v).or_default() += 1);
            if let IrInst::ConstInt { dst, val, .. } = inst {
                constants.insert(*dst, *val);
            }
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            *uses.entry(v).or_default() += 1;
        }
    }
    let ty = IrType::Int(crate::IntType::I32);
    for bb in &mut func.blocks {
        let mut defs = HashMap::new();
        let mut remove = HashSet::new();
        let mut replacements = HashMap::new();
        for (i, inst) in bb.insts.iter().enumerate() {
            if let Some(dst) = inst.dst() {
                defs.insert(dst, i);
            }
            let IrInst::Select {
                dst,
                cond,
                true_val,
                false_val,
                ty: t,
            } = inst
            else {
                continue;
            };
            if *t != ty {
                continue;
            }
            let Some(&cmp) = defs.get(cond) else { continue };
            let IrInst::BinOp {
                op,
                lhs,
                rhs,
                ty: cmp_ty,
                ..
            } = &bb.insts[cmp]
            else {
                continue;
            };
            if *cmp_ty != ty {
                continue;
            }
            let (x, dec, q) = match op {
                IrBinOp::Lt if constants.get(rhs) == Some(&0) => (lhs, true_val, false_val),
                IrBinOp::Ge if constants.get(rhs) == Some(&0) => (lhs, false_val, true_val),
                IrBinOp::Gt if constants.get(lhs) == Some(&0) => (rhs, true_val, false_val),
                IrBinOp::Le if constants.get(lhs) == Some(&0) => (rhs, false_val, true_val),
                _ => continue,
            };
            let Some(&sub) = defs.get(dec) else { continue };
            let IrInst::BinOp {
                op: IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                lhs: base,
                rhs: one,
                ty: sub_ty,
                site_id,
                ..
            } = &bb.insts[sub]
            else {
                continue;
            };
            if *sub_ty != ty
                || base != q
                || constants.get(one) != Some(&1)
                || uses.get(cond) != Some(&1)
                || uses.get(dec) != Some(&1)
            {
                continue;
            }
            remove.insert(cmp);
            remove.insert(sub);
            replacements.insert(i, (*dst, *x, *q, *site_id));
        }
        if replacements.is_empty() {
            continue;
        }
        let old = std::mem::take(&mut bb.insts);
        for (i, inst) in old.into_iter().enumerate() {
            if let Some(&(dst, x, q, site_id)) = replacements.get(&i) {
                let shift = func.next_val;
                let mask = shift + 1;
                func.next_val += 2;
                bb.insts.push(IrInst::ConstInt {
                    dst: shift,
                    val: 31,
                    ty: ty.clone(),
                });
                for (dst, op, lhs, rhs) in
                    [(mask, IrBinOp::Shr, x, shift), (dst, IrBinOp::Add, q, mask)]
                {
                    bb.insts.push(IrInst::BinOp {
                        dst,
                        op,
                        lhs,
                        rhs,
                        ty: ty.clone(),
                        mode: ArithMode::Wrapping,
                        site_id,
                    });
                }
            } else if !remove.contains(&i) {
                bb.insts.push(inst);
            }
        }
    }
}

// #521 / #652: sinking just the final add can extend the live range of the shift.
// Move the whole single-use multiply/shift+add chain together instead.
fn sink_products(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>, extended: bool) {
    if insts.len() > 256 {
        return;
    }
    let mut mul_count = 0usize;
    let mut shr_count = 0usize;
    for i in &*insts {
        if let IrInst::BinOp { op, .. } = i {
            match op {
                IrBinOp::Mul => mul_count += 1,
                IrBinOp::Shr => shr_count += 1,
                _ => {}
            }
        }
    }
    if mul_count < 2 && (!extended || shr_count < 2) {
        return;
    }
    let mut counts = HashMap::<ValueId, usize>::new();
    let mut shifts = HashSet::new();
    for inst in &*insts {
        inst.for_each_use(|v| *counts.entry(v).or_default() += 1);
        if let IrInst::ConstInt {
            dst, val: 0..=31, ..
        } = inst
        {
            shifts.insert(*dst);
        }
    }
    let mut score = pressure(insts, live_out);
    for end in (1..insts.len()).rev() {
        let mut remaining = counts.clone();
        let mut needed = HashSet::new();
        insts[end].for_each_use(|v| {
            needed.insert(v);
            if let Some(c) = remaining.get_mut(&v) {
                *c = c.saturating_sub(1);
            }
        });
        let mut group = vec![];
        let mut has_mul_or_shr = false;
        let mut written_slots: HashSet<u32> = HashSet::new();
        for i in (end.saturating_sub(48)..end).rev() {
            if let IrInst::StoreLocal { slot, .. } | IrInst::AddrLocal { slot, .. } = &insts[i] {
                written_slots.insert(*slot);
                continue;
            }
            let closed = |dst: &ValueId| {
                needed.contains(dst)
                    && !live_out.contains(dst)
                    && if extended {
                        remaining.get(dst) == Some(&0)
                    } else {
                        counts.get(dst) == Some(&1)
                    }
            };
            match &insts[i] {
                IrInst::LoadLocal { dst, slot, .. } if extended => {
                    if !closed(dst) || written_slots.contains(slot) {
                        continue;
                    }
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    rhs,
                    ty,
                    ..
                } => {
                    let ty_ok = matches!(ty, IrType::Int(crate::IntType::I32))
                        || (extended && matches!(ty, IrType::Fixed { .. }));
                    if !ty_ok || !closed(dst) {
                        continue;
                    }
                    match op {
                        IrBinOp::Shr if shifts.contains(rhs) => {
                            if extended {
                                has_mul_or_shr = true;
                            }
                        }
                        IrBinOp::Mul if *mode == ArithMode::Wrapping => has_mul_or_shr = true,
                        IrBinOp::Add | IrBinOp::Sub if *mode == ArithMode::Wrapping => {}
                        IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge
                        | IrBinOp::Eq
                        | IrBinOp::Ne
                            if extended => {}
                        _ => continue,
                    }
                }
                IrInst::Select { dst, .. }
                | IrInst::Cast {
                    dst,
                    from_ty: IrType::Int(_) | IrType::Fixed { .. },
                    to_ty: IrType::Int(_) | IrType::Fixed { .. },
                    ..
                } if extended => {
                    if !closed(dst) {
                        continue;
                    }
                }
                _ => continue,
            }
            group.push(i);
            insts[i].for_each_use(|v| {
                needed.insert(v);
                if let Some(c) = remaining.get_mut(&v) {
                    *c = c.saturating_sub(1);
                }
            });
        }
        if !has_mul_or_shr || group.len() < 2 || group.last() == Some(&(end - group.len())) {
            continue;
        }
        let mut candidate = insts.clone();
        for (k, &i) in group.iter().enumerate() {
            let inst = candidate.remove(i);
            candidate.insert(end - 1 - k, inst);
        }
        let next = pressure(&candidate, live_out);
        if next < score {
            *insts = candidate;
            score = next;
        }
    }
}

/// #768: Hoists 32-bit wrapping `Add`/`Sub` butterfly pairs (`a +% b`, `a -% b`) up to right
/// after `max(def_pos(a), def_pos(b))` when `a` and `b` have no other uses in the block.
/// Multi-stage butterflies (e.g. 8-point Hadamard in `rv_mix`) collapse `(h0,h1)->(t0,t1)`,
/// `(h2,h3)->(t2,t3)`, `(t0..t3)->(u0..u3)` before `h4..h7` are loaded, slashing peak pressure.
/// Commits only when the full hoist strictly improves `(peak, area)`.
pub fn hoist_butterfly_pairs(func: &mut IrFunction) {
    let mut use_blocks: HashMap<ValueId, HashSet<usize>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                use_blocks.entry(v).or_default().insert(bi);
            });
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            use_blocks.entry(v).or_default().insert(bi);
        }
    }
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut live_out: HashSet<_> = use_blocks
            .iter()
            .filter(|(_, blocks)| blocks.iter().any(|&b| b != bi))
            .map(|(&v, _)| v)
            .collect();
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            live_out.insert(v);
        }
        hoist_butterfly_pairs_for_pressure(&mut bb.insts, &live_out);
        if pair_butterfly_stores(&mut bb.insts, &live_out) {
            sink_loads_to_first_use(&mut bb.insts, &live_out);
            hoist_butterfly_pairs_for_pressure(&mut bb.insts, &live_out);
        }
    }
}

/// Sinks non-volatile `LoadPtr` instructions past pure instructions and other non-volatile
/// `LoadPtr`s (never across stores, calls, or volatile ops) to just before their first use
/// when doing so strictly reduces `(peak, area)` register pressure (#782).
fn sink_loads_to_first_use(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>) {
    if insts.len() < 8 {
        return;
    }
    let mut cur_score = pressure(insts, live_out);
    if cur_score.0 <= 7 {
        return;
    }
    for _ in 0..8 {
        let mut changed = false;
        for i in (0..insts.len()).rev() {
            let IrInst::LoadPtr {
                dst,
                volatile: false,
                ..
            } = &insts[i]
            else {
                continue;
            };
            let dst = *dst;
            if live_out.contains(&dst) {
                continue;
            }
            // Find the furthest safe position before the first use of `dst` and before any
            // side-effecting instruction (store, call, volatile op, assert, etc.).
            let mut limit = i;
            for (j, inst) in insts.iter().enumerate().skip(i + 1) {
                let mut uses_dst = false;
                inst.for_each_use(|v| uses_dst |= v == dst);
                if uses_dst {
                    limit = j;
                    break;
                }
                let can_pass = matches!(
                    inst,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::AddrGlobal { .. }
                        | IrInst::LoadLocal { .. }
                        | IrInst::FieldAddr { .. }
                        | IrInst::IndexAddr { .. }
                        | IrInst::LoadPtr {
                            volatile: false,
                            ..
                        }
                        | IrInst::Cast { .. }
                        | IrInst::FixedInt { .. }
                        | IrInst::Select { .. }
                        | IrInst::UnOp {
                            mode: ArithMode::Wrapping | ArithMode::Saturating,
                            ..
                        }
                        | IrInst::BinOp {
                            op: IrBinOp::Add
                                | IrBinOp::Sub
                                | IrBinOp::Mul
                                | IrBinOp::Shl
                                | IrBinOp::Shr
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor,
                            mode: ArithMode::Wrapping | ArithMode::Saturating,
                            ..
                        }
                        | IrInst::BinOp {
                            op: IrBinOp::Eq
                                | IrBinOp::Ne
                                | IrBinOp::Lt
                                | IrBinOp::Le
                                | IrBinOp::Gt
                                | IrBinOp::Ge,
                            ..
                        }
                        | IrInst::BinOp {
                            op: IrBinOp::Mul,
                            ty: IrType::Fixed { .. },
                            ..
                        }
                );
                if !can_pass {
                    limit = j;
                    break;
                }
            }
            if limit <= i + 2 {
                continue;
            }
            let target = limit - 1;
            let mut cand = insts.clone();
            let inst = cand.remove(i);
            cand.insert(target, inst);
            let score = pressure(&cand, live_out);
            if score < cur_score {
                *insts = cand;
                cur_score = score;
                changed = true;
                break;
            }
        }
        if !changed {
            break;
        }
    }
}

fn hoist_butterfly_pairs_for_pressure(insts: &mut Vec<IrInst>, live_out: &HashSet<ValueId>) {
    if insts.len() < 8 {
        return;
    }
    let init_score = pressure(insts, live_out);
    if init_score.0 <= 7 {
        return;
    }
    let mut cand = insts.clone();
    let mut best_score = init_score;
    let mut best_cand: Option<Vec<IrInst>> = None;
    for _ in 0..16 {
        let mut def_pos: HashMap<ValueId, usize> = HashMap::new();
        let mut use_count: HashMap<ValueId, usize> = HashMap::new();
        for (i, inst) in cand.iter().enumerate() {
            if let Some(d) = inst.dst() {
                def_pos.insert(d, i);
            }
            inst.for_each_use(|v| {
                *use_count.entry(v).or_insert(0) += 1;
            });
        }
        let mut pair_ops: HashMap<(ValueId, ValueId), Vec<usize>> = HashMap::new();
        for (i, inst) in cand.iter().enumerate() {
            if let IrInst::BinOp {
                op: IrBinOp::Add | IrBinOp::Sub,
                mode: ArithMode::Wrapping,
                ty: IrType::Int(it),
                lhs,
                rhs,
                ..
            } = inst
                && it.byte_size() == 4
                && lhs != rhs
                && !live_out.contains(lhs)
                && !live_out.contains(rhs)
                && def_pos.contains_key(lhs)
                && def_pos.contains_key(rhs)
            {
                let key = ((*lhs).min(*rhs), (*lhs).max(*rhs));
                pair_ops.entry(key).or_default().push(i);
            }
        }
        let mut best_move: Option<(usize, usize, usize)> = None; // (target, i1, i2)
        for ((a, b), idxs) in pair_ops {
            if idxs.len() != 2 {
                continue;
            }
            if use_count.get(&a).copied().unwrap_or(0) != 2
                || use_count.get(&b).copied().unwrap_or(0) != 2
            {
                continue;
            }
            let (i1, i2) = (idxs[0], idxs[1]);
            let target = def_pos[&a].max(def_pos[&b]) + 1;
            if (target < i1 || (target == i1 && i2 > i1 + 1))
                && best_move.is_none_or(|(bt, bi1, _)| (target, i1) < (bt, bi1))
            {
                best_move = Some((target, i1, i2));
            }
        }
        let Some((target, i1, i2)) = best_move else {
            break;
        };
        let inst2 = cand.remove(i2);
        let inst1 = cand.remove(i1);
        cand.insert(target, inst1);
        cand.insert(target + 1, inst2);
        let cur_score = pressure(&cand, live_out);
        if cur_score < best_score {
            best_score = cur_score;
            best_cand = Some(cand.clone());
        }
    }
    if let Some(best) = best_cand {
        *insts = best;
    }
}
