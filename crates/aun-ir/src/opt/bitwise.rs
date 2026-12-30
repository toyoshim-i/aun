//! Bitwise constant chain folding, distributive `BitOr(BitAnd)` folding, and known-zero bit
//! mask elimination (#677).

use crate::{ArithMode, IntType, IrBinOp, IrFunction, IrInst, IrType, SlotId, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

fn int_mask(it: IntType) -> u64 {
    match it {
        IntType::U8 | IntType::I8 => 0xFF,
        IntType::U16 | IntType::I16 => 0xFFFF,
        IntType::U32 | IntType::I32 => 0xFFFF_FFFF,
    }
}

fn ty_mask(ty: &IrType) -> Option<u64> {
    match ty {
        IrType::Int(it) => Some(int_mask(*it)),
        IrType::Bool => Some(1),
        _ => None,
    }
}

/// Folds:
/// 1. Chained constant bitwise ops: `(x | c1) | c2 -> x | (c1 | c2)`, `(x & c1) & c2 -> x & (c1 & c2)`,
///    `(x ^ c1) ^ c2 -> x ^ (c1 ^ c2)`.
/// 2. Distributive `BitOr` of masked values on the same base: `(x & c1) | (x & c2) -> x & (c1 | c2)`.
/// 3. Redundant `BitAnd(x, c)` where every bit cleared by `c` is already known-zero via forward
///    dataflow over non-escaped scalar `LocalSlot`s and SSA values, plus now-redundant self-stores
///    `StoreLocal(s, LoadLocal(s))`.
pub(super) fn fold_bitwise_and_known_bits(func: &mut IrFunction) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let mut changed = false;
    changed |= fold_chained_and_distributive_bitwise(func);
    changed |= fold_known_zero_masks(func);
    changed
}

fn fold_chained_and_distributive_bitwise(func: &mut IrFunction) -> bool {
    let mut const_ints: HashMap<ValueId, (IntType, u64)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt {
                dst,
                ty: IrType::Int(it),
                val,
            } = inst
            {
                const_ints.insert(*dst, (*it, (*val as u64) & int_mask(*it)));
            }
        }
    }
    if const_ints.is_empty() {
        return false;
    }

    // Map `dst -> (op, base_val, const_mask, IntType)` for `BitAnd`/`BitOr`/`BitXor` with const.
    let mut bit_defs: HashMap<ValueId, (IrBinOp, ValueId, u64, IntType)> = HashMap::new();
    // Map `cmp_dst -> (base_val, single_bit_mask, IntType)` for `Ne(BitAnd(base, 1<<k), 0)`.
    let mut ne_zero_bit: HashMap<ValueId, (ValueId, u64, IntType)> = HashMap::new();
    // Map `cast_dst -> (base_val, single_bit_mask, IntType)` for `Cast(Bool -> Int(it), ne_zero_bit)`.
    let mut cast_ne_bit: HashMap<ValueId, (ValueId, u64, IntType)> = HashMap::new();
    // Track `LoadLocal(slot)` equivalence within a BB so `(LoadLocal(s) & c1) | (LoadLocal(s) & c2)`
    // folds even before local load forwarding merges the two loads.
    let mut changed = false;
    let mut next_val = func.next_val;
    let mut val_remap: HashMap<ValueId, ValueId> = HashMap::new();

    #[derive(Clone, Copy)]
    struct BitAffine {
        base: ValueId,
        keep: u64,
        set: u64,
        depth: u32,
        it: IntType,
    }

    for bb in &mut func.blocks {
        let mut slot_latest_load: HashMap<SlotId, ValueId> = HashMap::new();
        let mut load_canon: HashMap<ValueId, ValueId> = HashMap::new();
        let mut affine_defs: HashMap<ValueId, BitAffine> = HashMap::new();
        let mut possible_bits: HashMap<ValueId, u64> = HashMap::new();
        // Maps `v -> (base_x, keep_mask, or_terms, it)` for `((x & m) | t0 | t1 | ...)` chains.
        let mut masked_or_chains: HashMap<ValueId, (ValueId, u64, Vec<ValueId>, IntType)> =
            HashMap::new();
        let mut new_insts = Vec::with_capacity(bb.insts.len());

        for inst in std::mem::take(&mut bb.insts) {
            // Update conservative `possible_bits` for intra-BB bitwise/cast/shift defs.
            match &inst {
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(it),
                    val,
                } => {
                    possible_bits.insert(*dst, (*val as u64) & int_mask(*it));
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty: IrType::Int(tt),
                } => {
                    let bits = match from_ty {
                        IrType::Bool => 1,
                        IrType::Int(ft) if !ft.is_signed() => {
                            let sb = possible_bits.get(val).copied().unwrap_or(int_mask(*ft));
                            sb & int_mask(*ft) & int_mask(*tt)
                        }
                        _ => int_mask(*tt),
                    };
                    possible_bits.insert(*dst, bits);
                }
                IrInst::BinOp {
                    dst,
                    op,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    ..
                } => {
                    let full = int_mask(*it);
                    let lb = possible_bits
                        .get(lhs)
                        .copied()
                        .or_else(|| const_ints.get(lhs).map(|&(_, c)| c))
                        .unwrap_or(full);
                    let rb = possible_bits
                        .get(rhs)
                        .copied()
                        .or_else(|| const_ints.get(rhs).map(|&(_, c)| c))
                        .unwrap_or(full);
                    let bits = match op {
                        IrBinOp::BitAnd => (lb & rb) & full,
                        IrBinOp::BitOr | IrBinOp::BitXor => (lb | rb) & full,
                        IrBinOp::Shl => {
                            if let Some(&(_, k)) = const_ints.get(rhs)
                                && k < u64::from(it.bit_width())
                            {
                                (lb << k) & full
                            } else {
                                full
                            }
                        }
                        IrBinOp::Shr if !it.is_signed() => {
                            if let Some(&(_, k)) = const_ints.get(rhs)
                                && k < u64::from(it.bit_width())
                            {
                                (lb & full) >> k
                            } else {
                                full
                            }
                        }
                        _ => full,
                    };
                    possible_bits.insert(*dst, bits);
                }
                _ => {}
            }

            match &inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    let canon = *slot_latest_load.entry(*slot).or_insert(*dst);
                    load_canon.insert(*dst, canon);
                    new_insts.push(inst);
                    continue;
                }
                IrInst::StoreLocal { slot, .. } => {
                    slot_latest_load.remove(slot);
                    new_insts.push(inst);
                    continue;
                }
                IrInst::StorePtr { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::InlineAsm(_)
                | IrInst::MemCopy { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemFill { .. } => {
                    slot_latest_load.clear();
                    new_insts.push(inst);
                    continue;
                }
                _ => {}
            }

            match &inst {
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Ne,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    ..
                } => {
                    let other = if const_ints.get(rhs) == Some(&(*it, 0)) {
                        Some(*lhs)
                    } else if const_ints.get(lhs) == Some(&(*it, 0)) {
                        Some(*rhs)
                    } else {
                        None
                    };
                    if let Some(mval) = other
                        && let Some(&(IrBinOp::BitAnd, base, mask, it1)) = bit_defs.get(&mval)
                        && it1 == *it
                        && mask.is_power_of_two()
                    {
                        ne_zero_bit.insert(*dst, (base, mask, *it));
                    }
                    new_insts.push(inst);
                    continue;
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Bool,
                    to_ty: IrType::Int(it),
                } => {
                    if let Some(&(base, mask, it1)) = ne_zero_bit.get(val)
                        && it1 == *it
                    {
                        if mask == 1 {
                            let cv = next_val;
                            next_val += 1;
                            new_insts.push(IrInst::ConstInt {
                                dst: cv,
                                ty: IrType::Int(*it),
                                val: 1,
                            });
                            const_ints.insert(cv, (*it, 1));
                            new_insts.push(IrInst::BinOp {
                                dst: *dst,
                                op: IrBinOp::BitAnd,
                                mode: ArithMode::Wrapping,
                                ty: IrType::Int(*it),
                                lhs: base,
                                rhs: cv,
                                site_id: 0,
                            });
                            bit_defs.insert(*dst, (IrBinOp::BitAnd, base, 1, *it));
                            changed = true;
                            continue;
                        }
                        cast_ne_bit.insert(*dst, (base, mask, *it));
                    }
                    new_insts.push(inst);
                    continue;
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Shl,
                    mode,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    site_id,
                } => {
                    if let Some(&(_, k)) = const_ints.get(rhs)
                        && k < 64
                        && let Some(&(base, mask, it1)) = cast_ne_bit.get(lhs)
                        && it1 == *it
                        && mask == (1u64 << k)
                    {
                        let cv = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::ConstInt {
                            dst: cv,
                            ty: IrType::Int(*it),
                            val: mask as i64,
                        });
                        const_ints.insert(cv, (*it, mask));
                        new_insts.push(IrInst::BinOp {
                            dst: *dst,
                            op: IrBinOp::BitAnd,
                            mode: *mode,
                            ty: IrType::Int(*it),
                            lhs: base,
                            rhs: cv,
                            site_id: *site_id,
                        });
                        bit_defs.insert(*dst, (IrBinOp::BitAnd, base, mask, *it));
                        changed = true;
                        continue;
                    }
                }
                _ => {}
            }

            if let IrInst::BinOp {
                dst,
                op: op @ (IrBinOp::BitAnd | IrBinOp::BitOr | IrBinOp::BitXor),
                mode,
                ty: IrType::Int(it),
                lhs,
                rhs,
                site_id,
            } = inst
            {
                let canon_of = |v: ValueId| load_canon.get(&v).copied().unwrap_or(v);
                let full = int_mask(it);
                // 1. Constant-mask bitwise chains (`BitAnd`/`BitOr`/`BitXor`), including mixed
                //    affine chains `((x | c1) & c2) | c3 -> (x & m) | s` and disjoint masked-OR
                //    chains `(((x & m1) | v) & m2) -> (x & (m1 & m2)) | v` (#962).
                let const_pair = const_ints
                    .get(&rhs)
                    .filter(|&&(cit, _)| cit == it)
                    .map(|&(_, c)| (lhs, c))
                    .or_else(|| {
                        const_ints
                            .get(&lhs)
                            .filter(|&&(cit, _)| cit == it)
                            .map(|&(_, c)| (rhs, c))
                    });
                if let Some((mid, c2)) = const_pair {
                    // 1a. Non-const disjoint masked-OR chain: `((x & m1) | t0 | ...) & c2`
                    //     -> `(x & (m1 & c2)) | t0 | ...` (or `t0 | ...` when `m1 & c2 == 0`).
                    if op == IrBinOp::BitAnd
                        && let Some((base_x, m1, terms, it1)) = masked_or_chains.get(&mid).cloned()
                        && it1 == it
                        && terms.iter().all(|t| {
                            let tb = possible_bits
                                .get(t)
                                .copied()
                                .or_else(|| const_ints.get(t).map(|&(_, c)| c))
                                .unwrap_or(full);
                            (tb & !c2 & full) == 0
                        })
                    {
                        let comb_m = (m1 & c2) & full;
                        let mut acc = if comb_m == 0 {
                            terms[0]
                        } else {
                            let cv = next_val;
                            next_val += 1;
                            new_insts.push(IrInst::ConstInt {
                                dst: cv,
                                ty: IrType::Int(it),
                                val: comb_m as i64,
                            });
                            const_ints.insert(cv, (it, comb_m));
                            possible_bits.insert(cv, comb_m);
                            let mv = next_val;
                            next_val += 1;
                            new_insts.push(IrInst::BinOp {
                                dst: mv,
                                op: IrBinOp::BitAnd,
                                mode,
                                ty: IrType::Int(it),
                                lhs: base_x,
                                rhs: cv,
                                site_id,
                            });
                            bit_defs.insert(mv, (IrBinOp::BitAnd, base_x, comb_m, it));
                            affine_defs.insert(
                                mv,
                                BitAffine {
                                    base: base_x,
                                    keep: comb_m,
                                    set: 0,
                                    depth: 1,
                                    it,
                                },
                            );
                            mv
                        };
                        let start_idx = if comb_m == 0 { 1 } else { 0 };
                        if start_idx == terms.len() {
                            val_remap.insert(dst, acc);
                            changed = true;
                            continue;
                        }
                        for (ti, &term) in terms[start_idx..].iter().enumerate() {
                            let is_last = start_idx + ti + 1 == terms.len();
                            let out_v = if is_last {
                                dst
                            } else {
                                let nv = next_val;
                                next_val += 1;
                                nv
                            };
                            new_insts.push(IrInst::BinOp {
                                dst: out_v,
                                op: IrBinOp::BitOr,
                                mode,
                                ty: IrType::Int(it),
                                lhs: acc,
                                rhs: term,
                                site_id,
                            });
                            acc = out_v;
                        }
                        if comb_m != 0 {
                            masked_or_chains.insert(dst, (base_x, comb_m, terms, it));
                        }
                        changed = true;
                        continue;
                    }

                    // 1b. Canonical affine `BitAnd`/`BitOr` composition `(base & keep) | set`.
                    if matches!(op, IrBinOp::BitAnd | IrBinOp::BitOr) {
                        let base_aff = affine_defs
                            .get(&mid)
                            .copied()
                            .filter(|a| a.it == it)
                            .unwrap_or(BitAffine {
                                base: mid,
                                keep: full,
                                set: 0,
                                depth: 0,
                                it,
                            });
                        let (new_keep, new_set) = match op {
                            IrBinOp::BitAnd => {
                                (base_aff.keep & c2 & full, base_aff.set & c2 & full)
                            }
                            IrBinOp::BitOr => {
                                (base_aff.keep & !c2 & full, (base_aff.set | c2) & full)
                            }
                            _ => unreachable!(),
                        };
                        let new_depth = base_aff.depth + 1;
                        if new_keep == 0 {
                            new_insts.push(IrInst::ConstInt {
                                dst,
                                ty: IrType::Int(it),
                                val: new_set as i64,
                            });
                            const_ints.insert(dst, (it, new_set));
                            possible_bits.insert(dst, new_set);
                            changed = true;
                            continue;
                        }
                        if new_set == 0 && new_keep == full && new_depth > 0 {
                            val_remap.insert(dst, base_aff.base);
                            changed = true;
                            continue;
                        }
                        let needed_ops = if new_set == 0 || ((new_keep | new_set) & full) == full {
                            1u32
                        } else {
                            2u32
                        };
                        if new_depth > needed_ops {
                            if new_set == 0 {
                                let cv = next_val;
                                next_val += 1;
                                new_insts.push(IrInst::ConstInt {
                                    dst: cv,
                                    ty: IrType::Int(it),
                                    val: new_keep as i64,
                                });
                                const_ints.insert(cv, (it, new_keep));
                                possible_bits.insert(cv, new_keep);
                                new_insts.push(IrInst::BinOp {
                                    dst,
                                    op: IrBinOp::BitAnd,
                                    mode,
                                    ty: IrType::Int(it),
                                    lhs: base_aff.base,
                                    rhs: cv,
                                    site_id,
                                });
                                bit_defs
                                    .insert(dst, (IrBinOp::BitAnd, base_aff.base, new_keep, it));
                                affine_defs.insert(
                                    dst,
                                    BitAffine {
                                        base: base_aff.base,
                                        keep: new_keep,
                                        set: 0,
                                        depth: 1,
                                        it,
                                    },
                                );
                            } else if ((new_keep | new_set) & full) == full {
                                let cv = next_val;
                                next_val += 1;
                                new_insts.push(IrInst::ConstInt {
                                    dst: cv,
                                    ty: IrType::Int(it),
                                    val: new_set as i64,
                                });
                                const_ints.insert(cv, (it, new_set));
                                possible_bits.insert(cv, new_set);
                                new_insts.push(IrInst::BinOp {
                                    dst,
                                    op: IrBinOp::BitOr,
                                    mode,
                                    ty: IrType::Int(it),
                                    lhs: base_aff.base,
                                    rhs: cv,
                                    site_id,
                                });
                                bit_defs.insert(dst, (IrBinOp::BitOr, base_aff.base, new_set, it));
                                affine_defs.insert(
                                    dst,
                                    BitAffine {
                                        base: base_aff.base,
                                        keep: new_keep,
                                        set: new_set,
                                        depth: 1,
                                        it,
                                    },
                                );
                            } else {
                                // Emit `(base & (new_keep | new_set)) | new_set` so only the
                                // actually cleared bits are masked off.
                                let clear_mask = (new_keep | new_set) & full;
                                let cv1 = next_val;
                                next_val += 1;
                                new_insts.push(IrInst::ConstInt {
                                    dst: cv1,
                                    ty: IrType::Int(it),
                                    val: clear_mask as i64,
                                });
                                const_ints.insert(cv1, (it, clear_mask));
                                possible_bits.insert(cv1, clear_mask);
                                let mv = next_val;
                                next_val += 1;
                                new_insts.push(IrInst::BinOp {
                                    dst: mv,
                                    op: IrBinOp::BitAnd,
                                    mode,
                                    ty: IrType::Int(it),
                                    lhs: base_aff.base,
                                    rhs: cv1,
                                    site_id,
                                });
                                bit_defs
                                    .insert(mv, (IrBinOp::BitAnd, base_aff.base, clear_mask, it));
                                let cv2 = next_val;
                                next_val += 1;
                                new_insts.push(IrInst::ConstInt {
                                    dst: cv2,
                                    ty: IrType::Int(it),
                                    val: new_set as i64,
                                });
                                const_ints.insert(cv2, (it, new_set));
                                possible_bits.insert(cv2, new_set);
                                new_insts.push(IrInst::BinOp {
                                    dst,
                                    op: IrBinOp::BitOr,
                                    mode,
                                    ty: IrType::Int(it),
                                    lhs: mv,
                                    rhs: cv2,
                                    site_id,
                                });
                                bit_defs.insert(dst, (IrBinOp::BitOr, mv, new_set, it));
                                affine_defs.insert(
                                    dst,
                                    BitAffine {
                                        base: base_aff.base,
                                        keep: new_keep,
                                        set: new_set,
                                        depth: 2,
                                        it,
                                    },
                                );
                            }
                            changed = true;
                            continue;
                        }
                        affine_defs.insert(
                            dst,
                            BitAffine {
                                base: base_aff.base,
                                keep: new_keep,
                                set: new_set,
                                depth: new_depth,
                                it,
                            },
                        );
                        bit_defs.insert(dst, (op, mid, c2, it));
                        new_insts.push(inst);
                        continue;
                    }

                    // 1c. Chained `BitXor`: `(x ^ c1) ^ c2 -> x ^ (c1 ^ c2)`.
                    if let Some(&(op1, base, c1, it1)) = bit_defs.get(&mid)
                        && op1 == op
                        && it1 == it
                    {
                        let comb = (c1 ^ c2) & full;
                        let cv = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::ConstInt {
                            dst: cv,
                            ty: IrType::Int(it),
                            val: comb as i64,
                        });
                        const_ints.insert(cv, (it, comb));
                        new_insts.push(IrInst::BinOp {
                            dst,
                            op,
                            mode,
                            ty: IrType::Int(it),
                            lhs: base,
                            rhs: cv,
                            site_id,
                        });
                        bit_defs.insert(dst, (op, base, comb, it));
                        changed = true;
                        continue;
                    }
                    bit_defs.insert(dst, (op, mid, c2, it));
                    new_insts.push(inst);
                    continue;
                }

                // 2. Distributive `BitOr(BitAnd(x, c1), BitAnd(x, c2)) -> BitAnd(x, c1 | c2)`.
                if op == IrBinOp::BitOr
                    && let Some(&(IrBinOp::BitAnd, b1, c1, it1)) = bit_defs.get(&lhs)
                    && let Some(&(IrBinOp::BitAnd, b2, c2, it2)) = bit_defs.get(&rhs)
                    && it1 == it
                    && it2 == it
                    && canon_of(b1) == canon_of(b2)
                {
                    let base = canon_of(b1);
                    let comb = (c1 | c2) & full;
                    let cv = next_val;
                    next_val += 1;
                    new_insts.push(IrInst::ConstInt {
                        dst: cv,
                        ty: IrType::Int(it),
                        val: comb as i64,
                    });
                    const_ints.insert(cv, (it, comb));
                    new_insts.push(IrInst::BinOp {
                        dst,
                        op: IrBinOp::BitAnd,
                        mode,
                        ty: IrType::Int(it),
                        lhs: base,
                        rhs: cv,
                        site_id,
                    });
                    bit_defs.insert(dst, (IrBinOp::BitAnd, base, comb, it));
                    changed = true;
                    continue;
                }

                // 3. Track non-const `(x & m) | term` chains for downstream mask coalescing (#962).
                if op == IrBinOp::BitOr {
                    let try_chain =
                        |cand: ValueId,
                         other: ValueId|
                         -> Option<(ValueId, u64, Vec<ValueId>, IntType)> {
                            if let Some((bx, bm, mut terms, it1)) =
                                masked_or_chains.get(&cand).cloned()
                                && it1 == it
                                && terms.len() < 8
                            {
                                terms.push(other);
                                return Some((bx, bm, terms, it));
                            }
                            if let Some(&aff) = affine_defs.get(&cand)
                                && aff.it == it
                                && aff.set == 0
                                && aff.keep != full
                            {
                                return Some((aff.base, aff.keep, vec![other], it));
                            }
                            None
                        };
                    if let Some(chain) = try_chain(lhs, rhs).or_else(|| try_chain(rhs, lhs)) {
                        masked_or_chains.insert(dst, chain);
                    }
                }
            }
            new_insts.push(inst);
        }
        bb.insts = new_insts;
    }
    func.next_val = next_val;
    if !val_remap.is_empty() {
        super::apply_val_remap(func, &val_remap);
    }
    changed
}

fn fold_known_zero_masks(func: &mut IrFunction) -> bool {
    let n_slots = func.locals.len();
    let n_bbs = func.blocks.len();

    // Identify non-escaped scalar integer/bool local slots.
    let mut escaped: HashSet<SlotId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::AddrLocal { slot, .. } = inst {
                escaped.insert(*slot);
            }
        }
    }
    let trackable_slot: Vec<Option<u64>> = func
        .locals
        .iter()
        .enumerate()
        .map(|(i, l)| {
            if escaped.contains(&(i as SlotId)) {
                None
            } else {
                ty_mask(&l.ty)
            }
        })
        .collect();

    let id_to_idx: HashMap<u32, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    for (bi, bb) in func.blocks.iter().enumerate() {
        bb.term.for_each_succ(|t| {
            if let Some(&ti) = id_to_idx.get(&t) {
                preds[ti].push(bi);
            }
        });
    }

    // Collect constant ints for shift-amount lookup.
    let mut const_ints: HashMap<ValueId, (IntType, u64)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt {
                dst,
                ty: IrType::Int(it),
                val,
            } = inst
            {
                const_ints.insert(*dst, (*it, (*val as u64) & int_mask(*it)));
            }
        }
    }

    // Forward dataflow: `slot_out[bi][s]` = `Option<u64>` (`None` = unreachable, `Some(m)` = bits that may be 1).
    let mut slot_out: Vec<Vec<Option<u64>>> = vec![vec![None; n_slots]; n_bbs];
    let mut val_may1: HashMap<ValueId, u64> = HashMap::new();

    let mut converged = false;
    for _iter in 0..8 {
        let mut df_changed = false;
        for bi in 0..n_bbs {
            let mut cur: Vec<Option<u64>> = if bi == 0 {
                trackable_slot.clone()
            } else {
                let mut joined = vec![None; n_slots];
                let mut any_reach = false;
                for &pi in &preds[bi] {
                    if slot_out[pi].iter().any(|x| x.is_some()) {
                        any_reach = true;
                        for s in 0..n_slots {
                            if let Some(pm) = slot_out[pi][s] {
                                joined[s] = Some(joined[s].unwrap_or(0) | pm);
                            }
                        }
                    }
                }
                if !any_reach {
                    continue;
                }
                joined
            };

            for inst in &func.blocks[bi].insts {
                match inst {
                    IrInst::ConstInt {
                        dst,
                        ty: IrType::Int(it),
                        val,
                    } => {
                        let m = (*val as u64) & int_mask(*it);
                        if val_may1.insert(*dst, m) != Some(m) {
                            df_changed = true;
                        }
                    }
                    IrInst::ConstBool { dst, val } => {
                        let m = u64::from(*val);
                        if val_may1.insert(*dst, m) != Some(m) {
                            df_changed = true;
                        }
                    }
                    IrInst::LoadLocal { dst, slot, ty } => {
                        if let Some(tm) = ty_mask(ty) {
                            let m = cur[*slot as usize].unwrap_or(tm) & tm;
                            if val_may1.insert(*dst, m) != Some(m) {
                                df_changed = true;
                            }
                        }
                    }
                    IrInst::StoreLocal { slot, val, ty } => {
                        if let Some(tm) = trackable_slot[*slot as usize] {
                            let vm = val_may1
                                .get(val)
                                .copied()
                                .unwrap_or_else(|| ty_mask(ty).unwrap_or(tm))
                                & tm;
                            cur[*slot as usize] = Some(vm);
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op,
                        ty: IrType::Int(it),
                        lhs,
                        rhs,
                        ..
                    } => {
                        let tm = int_mask(*it);
                        let lm = val_may1.get(lhs).copied().unwrap_or(tm) & tm;
                        let rm = val_may1.get(rhs).copied().unwrap_or(tm) & tm;
                        let m = match op {
                            IrBinOp::BitAnd => lm & rm,
                            IrBinOp::BitOr | IrBinOp::BitXor => (lm | rm) & tm,
                            IrBinOp::Shl => {
                                if let Some(&(_, k)) = const_ints.get(rhs)
                                    && k < u64::from(it.bit_width())
                                {
                                    (lm << k) & tm
                                } else {
                                    tm
                                }
                            }
                            IrBinOp::Shr if !it.is_signed() => {
                                if let Some(&(_, k)) = const_ints.get(rhs)
                                    && k < u64::from(it.bit_width())
                                {
                                    lm >> k
                                } else {
                                    tm
                                }
                            }
                            _ => tm,
                        };
                        if val_may1.insert(*dst, m) != Some(m) {
                            df_changed = true;
                        }
                    }
                    IrInst::Cast {
                        dst,
                        val,
                        from_ty,
                        to_ty,
                        ..
                    } => {
                        if let Some(tm) = ty_mask(to_ty) {
                            let m = match (from_ty, to_ty) {
                                (IrType::Bool, IrType::Int(_)) => {
                                    val_may1.get(val).copied().unwrap_or(1) & 1
                                }
                                (IrType::Int(f), IrType::Int(t)) => {
                                    let fm = val_may1.get(val).copied().unwrap_or(int_mask(*f));
                                    if !f.is_signed() || t.bit_width() <= f.bit_width() {
                                        fm & tm
                                    } else {
                                        let sign_bit = 1u64 << (f.bit_width() - 1);
                                        if (fm & sign_bit) == 0 { fm & tm } else { tm }
                                    }
                                }
                                _ => tm,
                            };
                            if val_may1.insert(*dst, m) != Some(m) {
                                df_changed = true;
                            }
                        }
                    }
                    IrInst::Select {
                        dst,
                        true_val,
                        false_val,
                        ty,
                        ..
                    } => {
                        if let Some(tm) = ty_mask(ty) {
                            let m1 = val_may1.get(true_val).copied().unwrap_or(tm);
                            let m2 = val_may1.get(false_val).copied().unwrap_or(tm);
                            let m = (m1 | m2) & tm;
                            if val_may1.insert(*dst, m) != Some(m) {
                                df_changed = true;
                            }
                        }
                    }
                    IrInst::Phi { dst, ty, incoming } => {
                        if let Some(tm) = ty_mask(ty) {
                            let mut m = 0u64;
                            for &(_, v) in incoming {
                                m |= val_may1.get(&v).copied().unwrap_or(tm);
                            }
                            m &= tm;
                            if val_may1.insert(*dst, m) != Some(m) {
                                df_changed = true;
                            }
                        }
                    }
                    _ => {
                        if let Some(dst) = inst.dst()
                            && let Some(m) = inst_dst_ty_mask(inst)
                        {
                            val_may1.entry(dst).or_insert(m);
                        }
                    }
                }
            }
            if slot_out[bi] != cur {
                slot_out[bi] = cur;
                df_changed = true;
            }
        }
        if !df_changed {
            converged = true;
            break;
        }
    }
    // Loop backedges can still introduce set bits after the iteration limit (#901).
    if !converged {
        return false;
    }

    // Rewrite redundant `BitAnd`s whose cleared bits are already known-zero, and
    // `(x & mask) == y` / `!= y` (for non-const `y` with `y & !mask == 0`) into
    // `((x ^ y) & mask) == 0` / `!= 0` so backends avoid holding a scratch copy of `x & mask`
    // across loading `y` (#932).
    let mut aliases: HashMap<ValueId, ValueId> = HashMap::new();
    let mut zero_consts: HashMap<ValueId, IntType> = HashMap::new();
    let mut bitand_defs: HashMap<ValueId, (IntType, ValueId, ValueId, u64)> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|u| *use_counts.entry(u).or_default() += 1);
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::BitAnd,
                ty: IrType::Int(it),
                lhs,
                rhs,
                ..
            } = inst
            {
                let pair = const_ints
                    .get(rhs)
                    .filter(|&&(cit, _)| cit == *it)
                    .map(|&(_, c)| (*lhs, *rhs, c))
                    .or_else(|| {
                        const_ints
                            .get(lhs)
                            .filter(|&&(cit, _)| cit == *it)
                            .map(|&(_, c)| (*rhs, *lhs, c))
                    });
                if let Some((x, c_val, c)) = pair {
                    if let Some(&xm) = val_may1.get(&x) {
                        if (xm & !c) == 0 {
                            aliases.insert(*dst, x);
                            continue;
                        } else if (xm & c) == 0 {
                            zero_consts.insert(*dst, *it);
                            continue;
                        }
                    }
                    if c != 0 {
                        bitand_defs.insert(*dst, (*it, x, c_val, c));
                    }
                }
            }
        }
        match bb.term {
            Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) => {
                *use_counts.entry(cond).or_default() += 1;
            }
            _ => {}
        }
    }
    // Find `(x & mask) == y` / `!= y` candidates where `y` is non-const and `val_may1[y] & !mask == 0`.
    let mut masked_eq_rewrites: HashMap<ValueId, (IntType, ValueId, ValueId, ValueId, ValueId)> =
        HashMap::new();
    let mut masked_eq_and_dsts: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Eq | IrBinOp::Ne,
                ty: IrType::Int(it),
                lhs,
                rhs,
                ..
            } = inst
            {
                let cand = if let Some(&(ait, x, c_val, mask)) = bitand_defs.get(lhs)
                    && ait == *it
                    && use_counts.get(lhs).copied().unwrap_or(0) == 1
                    && !const_ints.contains_key(rhs)
                    && val_may1.get(rhs).is_some_and(|&ym| (ym & !mask) == 0)
                {
                    Some((*lhs, x, *rhs, c_val))
                } else if let Some(&(ait, x, c_val, mask)) = bitand_defs.get(rhs)
                    && ait == *it
                    && use_counts.get(rhs).copied().unwrap_or(0) == 1
                    && !const_ints.contains_key(lhs)
                    && val_may1.get(lhs).is_some_and(|&ym| (ym & !mask) == 0)
                {
                    Some((*rhs, x, *lhs, c_val))
                } else {
                    None
                };
                if let Some((and_dst, x, y, c_val)) = cand {
                    masked_eq_rewrites.insert(*dst, (*it, and_dst, x, y, c_val));
                    masked_eq_and_dsts.insert(and_dst);
                }
            }
        }
    }
    // `(y != 0) as T` is `y as T` when `y` is known to be 0 or 1, and `(y == 0) as T` is
    // `(y ^ 1) as T`: no comparison needs to be turned into a value.
    let mut zero_one_tests: HashMap<ValueId, (IntType, ValueId, bool)> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
        if let IrInst::BinOp {
            dst,
            op: op @ (IrBinOp::Eq | IrBinOp::Ne),
            ty: IrType::Int(it),
            lhs,
            rhs,
            ..
        } = inst
        {
            let is_zero_one = |v: &ValueId| val_may1.get(v).is_some_and(|m| m & !1 == 0);
            let (y, k) = match (const_ints.get(lhs), const_ints.get(rhs)) {
                (None, Some(&(_, k @ (0 | 1)))) if is_zero_one(lhs) => (*lhs, k),
                (Some(&(_, k @ (0 | 1))), None) if is_zero_one(rhs) => (*rhs, k),
                _ => continue,
            };
            zero_one_tests.insert(*dst, (*it, y, (*op == IrBinOp::Eq) == (k == 0)));
        }
    }
    let mut zero_one_casts: HashMap<ValueId, (IntType, ValueId, bool)> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
        if let IrInst::Cast {
            dst,
            val,
            from_ty: IrType::Bool,
            to_ty: IrType::Int(to),
        } = inst
            && let Some(&(it, y, inverted)) = zero_one_tests.get(val)
        {
            if it == *to && !inverted {
                aliases.insert(*dst, y);
            } else {
                zero_one_casts.insert(*dst, (it, y, inverted));
            }
        }
    }
    if aliases.is_empty()
        && zero_consts.is_empty()
        && masked_eq_rewrites.is_empty()
        && zero_one_casts.is_empty()
    {
        return false;
    }

    let resolve = |mut v: ValueId| -> ValueId {
        for _ in 0..8 {
            if let Some(&nxt) = aliases.get(&v) {
                v = nxt;
            } else {
                break;
            }
        }
        v
    };

    let mut next_val = func.next_val;
    for bb in &mut func.blocks {
        let mut load_slot_of: HashMap<ValueId, SlotId> = HashMap::new();
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for mut inst in std::mem::take(&mut bb.insts) {
            if let Some(d) = inst.dst() {
                if aliases.contains_key(&d) || masked_eq_and_dsts.contains(&d) {
                    continue;
                }
                if let Some(&it) = zero_consts.get(&d) {
                    new_insts.push(IrInst::ConstInt {
                        dst: d,
                        ty: IrType::Int(it),
                        val: 0,
                    });
                    continue;
                }
                if let Some(&(it, y, inverted)) = zero_one_casts.get(&d)
                    && let IrInst::Cast { to_ty, .. } = &inst
                {
                    let from_ty = IrType::Int(it);
                    let mut val = resolve(y);
                    if inverted {
                        let one = next_val;
                        next_val += 1;
                        new_insts.push(IrInst::ConstInt {
                            dst: one,
                            ty: from_ty.clone(),
                            val: 1,
                        });
                        let flipped = if *to_ty == from_ty { d } else { next_val };
                        next_val += 1;
                        new_insts.push(IrInst::BinOp {
                            dst: flipped,
                            op: IrBinOp::BitXor,
                            mode: ArithMode::Wrapping,
                            ty: from_ty.clone(),
                            lhs: val,
                            rhs: one,
                            site_id: 0,
                        });
                        val = flipped;
                    }
                    if val != d {
                        new_insts.push(IrInst::Cast {
                            dst: d,
                            val,
                            from_ty,
                            to_ty: to_ty.clone(),
                        });
                    }
                    continue;
                }
                if let Some(&(it, and_dst, x, y, c_val)) = masked_eq_rewrites.get(&d)
                    && let IrInst::BinOp { op, site_id, .. } = inst
                {
                    let rx = resolve(x);
                    let ry = resolve(y);
                    let rc = resolve(c_val);
                    let v_xor = next_val;
                    next_val += 1;
                    let v_zero = next_val;
                    next_val += 1;
                    new_insts.push(IrInst::BinOp {
                        dst: v_xor,
                        op: IrBinOp::BitXor,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(it),
                        lhs: rx,
                        rhs: ry,
                        site_id,
                    });
                    new_insts.push(IrInst::BinOp {
                        dst: and_dst,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(it),
                        lhs: v_xor,
                        rhs: rc,
                        site_id,
                    });
                    new_insts.push(IrInst::ConstInt {
                        dst: v_zero,
                        ty: IrType::Int(it),
                        val: 0,
                    });
                    new_insts.push(IrInst::BinOp {
                        dst: d,
                        op,
                        mode: ArithMode::Wrapping,
                        ty: IrType::Int(it),
                        lhs: and_dst,
                        rhs: v_zero,
                        site_id,
                    });
                    continue;
                }
            }
            inst.for_each_use_mut(|v| *v = resolve(*v));
            match &inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    load_slot_of.insert(*dst, *slot);
                    new_insts.push(inst);
                }
                IrInst::StoreLocal { slot, val, .. } => {
                    // Drop no-op self-store `StoreLocal(s, LoadLocal(s))` exposed by clearing
                    // a redundant `and 0xFE`/`and 0xFD` on a known-zero packed bool bit (#677).
                    if load_slot_of.get(val) == Some(slot) {
                        continue;
                    }
                    load_slot_of.retain(|_, s| s != slot);
                    new_insts.push(inst);
                }
                _ => {
                    new_insts.push(inst);
                }
            }
        }
        bb.insts = new_insts;
        match &mut bb.term {
            Terminator::Branch { cond, .. } | Terminator::Return(Some(cond)) => {
                *cond = resolve(*cond);
            }
            _ => {}
        }
    }
    func.next_val = next_val;
    true
}

fn inst_dst_ty_mask(inst: &IrInst) -> Option<u64> {
    match inst {
        IrInst::LoadPtr { ty, .. } | IrInst::UnOp { ty, .. } => ty_mask(ty),
        IrInst::PortIn { .. } => Some(0xFF),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BasicBlock, LocalSlot};

    #[test]
    fn issue962_folds_mixed_affine_and_disjoint_masked_or_chains() {
        let u8t = IrType::Int(IntType::U8);
        // 1. Mixed affine chain: `((x | 0x01) & 0xFD) | 0x08` -> `(x & 0xFD) | 0x09`.
        let mut f1 = IrFunction {
            id: 0,
            name: "affine".into(),
            param_count: 1,
            locals: vec![LocalSlot::new(0, "x".into(), u8t.clone(), false)],
            ret_ty: u8t.clone(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 0x01,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::BitOr,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 0xFD,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 0x08,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::BitOr,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 5,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(6)),
            }],
            next_val: 7,
            ..Default::default()
        };
        assert!(fold_chained_and_distributive_bitwise(&mut f1));
        assert!(
            f1.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstInt { val: 0x09, .. }))
        );

        // 2. Disjoint runtime masked-OR: `(((x & 0xF0) | (a & 0x0F)) & 0x0F)` -> `a & 0x0F`.
        let mut f2 = IrFunction {
            id: 0,
            name: "disjoint".into(),
            param_count: 2,
            locals: vec![
                LocalSlot::new(0, "x".into(), u8t.clone(), false),
                LocalSlot::new(1, "a".into(), u8t.clone(), false),
            ],
            ret_ty: u8t.clone(),
            blocks: vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 0xF0,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 4,
                        ty: u8t.clone(),
                        val: 0x0F,
                    },
                    IrInst::BinOp {
                        dst: 5,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 4,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::BitOr,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 3,
                        rhs: 5,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 7,
                        op: IrBinOp::BitAnd,
                        mode: ArithMode::Wrapping,
                        ty: u8t,
                        lhs: 6,
                        rhs: 4,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(7)),
            }],
            next_val: 8,
            ..Default::default()
        };
        assert!(fold_chained_and_distributive_bitwise(&mut f2));
        assert!(matches!(f2.blocks[0].term, Terminator::Return(Some(5))));
    }
}
