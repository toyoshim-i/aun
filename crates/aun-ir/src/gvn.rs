//! Scoped Dominator-Tree Global Value Numbering / CSE (Briggs, Cooper, Simpson 1997)
//! with local algebraic identity simplifications for `aun-ir` SSA form.

use crate::ArithMode;
use crate::cfg::Cfg;
use crate::opt::{apply_val_remap, truncate_int};
use crate::sccp::ConstVal;
use crate::ssa::simplify_trivial_phis;
use crate::{BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, IrUnOp, ValueId};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ExprKey {
    ConstInt(IrType, i64),
    ConstBool(bool),
    BinOp {
        op: IrBinOp,
        mode: crate::ArithMode,
        ty: IrType,
        lhs: ValueId,
        rhs: ValueId,
    },
    UnOp {
        op: IrUnOp,
        mode: crate::ArithMode,
        ty: IrType,
        val: ValueId,
    },
    BitCount {
        op: crate::BitCountOp,
        src_ty: IntType,
        val: ValueId,
    },
    AddCarry {
        part: crate::CarryPart,
        ty: IntType,
        lhs: ValueId,
        rhs: ValueId,
        carry: ValueId,
        subtract: bool,
    },
    Cast {
        bb_id: BlockId,
        val: ValueId,
        from_ty: IrType,
        to_ty: IrType,
    },
    FixedInt {
        val: ValueId,
        base: IntType,
        frac_bits: u8,
    },
    AddrLocal(u32),
    AddrGlobal(u32),
    LoadLocal(u32),
    SlicePtr {
        slice: ValueId,
        ty: IrType,
    },
    SliceLen(ValueId),
    FieldAddr {
        base: ValueId,
        byte_offset: u16,
    },
    IndexAddr {
        base: ValueId,
        index: ValueId,
        index_cast: Option<(IrType, IrType)>,
        elem_size: u16,
        len: u32,
    },
    Phi {
        bb_id: BlockId,
        ty: IrType,
        incoming: Vec<(BlockId, ValueId)>,
    },
}

fn is_commutative(op: IrBinOp) -> bool {
    matches!(
        op,
        IrBinOp::Add
            | IrBinOp::Mul
            | IrBinOp::MulFixedTrunc
            | IrBinOp::BitAnd
            | IrBinOp::BitOr
            | IrBinOp::BitXor
            | IrBinOp::Eq
            | IrBinOp::Ne
    )
}

enum IdentityResult {
    ReuseVal(ValueId),
    Const(ConstVal),
}

fn try_algebraic_identity(
    op: IrBinOp,
    ty: &IrType,
    lhs: ValueId,
    rhs: ValueId,
    consts: &HashMap<ValueId, ConstVal>,
) -> Option<IdentityResult> {
    let IrType::Int(it) = *ty else {
        return None;
    };
    let lc = match consts.get(&lhs) {
        Some(ConstVal::Int(_, v)) => Some(*v),
        _ => None,
    };
    let rc = match consts.get(&rhs) {
        Some(ConstVal::Int(_, v)) => Some(*v),
        _ => None,
    };

    let all_ones = truncate_int(-1, it);

    match op {
        IrBinOp::Add => {
            if rc == Some(0) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
            if lc == Some(0) {
                return Some(IdentityResult::ReuseVal(rhs));
            }
        }
        IrBinOp::Sub => {
            if rc == Some(0) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
            if lhs == rhs {
                return Some(IdentityResult::Const(ConstVal::Int(it, 0)));
            }
        }
        IrBinOp::Mul => {
            if rc == Some(1) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
            if lc == Some(1) {
                return Some(IdentityResult::ReuseVal(rhs));
            }
            if lc == Some(0) || rc == Some(0) {
                return Some(IdentityResult::Const(ConstVal::Int(it, 0)));
            }
        }
        IrBinOp::Div if !it.is_signed() => {
            if rc == Some(1) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
        }
        IrBinOp::Rem if !it.is_signed() => {
            if rc == Some(1) {
                return Some(IdentityResult::Const(ConstVal::Int(it, 0)));
            }
        }
        IrBinOp::BitAnd => {
            if lhs == rhs || rc == Some(all_ones) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
            if lc == Some(all_ones) {
                return Some(IdentityResult::ReuseVal(rhs));
            }
            if lc == Some(0) || rc == Some(0) {
                return Some(IdentityResult::Const(ConstVal::Int(it, 0)));
            }
        }
        IrBinOp::BitOr => {
            if lhs == rhs || rc == Some(0) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
            if lc == Some(0) {
                return Some(IdentityResult::ReuseVal(rhs));
            }
            if lc == Some(all_ones) || rc == Some(all_ones) {
                return Some(IdentityResult::Const(ConstVal::Int(it, all_ones)));
            }
        }
        IrBinOp::BitXor => {
            if rc == Some(0) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
            if lc == Some(0) {
                return Some(IdentityResult::ReuseVal(rhs));
            }
            if lhs == rhs {
                return Some(IdentityResult::Const(ConstVal::Int(it, 0)));
            }
        }
        IrBinOp::Shl | IrBinOp::Shr => {
            if rc == Some(0) {
                return Some(IdentityResult::ReuseVal(lhs));
            }
        }
        IrBinOp::Eq | IrBinOp::Le | IrBinOp::Ge if lhs == rhs => {
            return Some(IdentityResult::Const(ConstVal::Bool(true)));
        }
        IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Gt if lhs == rhs => {
            return Some(IdentityResult::Const(ConstVal::Bool(false)));
        }
        _ => {}
    }
    None
}

/// Reassociates chained constant integer additions `Add(Add(x, c1), c2) -> Add(x, c1 + c2)`
/// within `func` (#333). Sound for `Wrapping` unconditionally, and for `Checked` whenever
/// `c1 >= 0 && c2 >= 0` and `c1 + c2` fits in the non-negative range of the integer type.
fn fold_chained_const_adds(func: &mut IrFunction) -> bool {
    let mut const_ints: HashMap<ValueId, (IntType, i64)> = HashMap::new();
    let mut use_counts: HashMap<ValueId, usize> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt {
                dst,
                ty: IrType::Int(it),
                val,
            } = inst
            {
                const_ints.insert(*dst, (*it, truncate_int(*val, *it)));
            }
            inst.for_each_use(|u| {
                *use_counts.entry(u).or_default() += 1;
            });
        }
        bb.term.for_each_use(|v| {
            *use_counts.entry(v).or_default() += 1;
        });
    }
    if const_ints.is_empty() {
        return false;
    }

    let max_pos = |it: IntType| -> i64 {
        match it {
            IntType::U8 => i64::from(u8::MAX),
            IntType::U16 => i64::from(u16::MAX),
            IntType::U32 => i64::from(u32::MAX),
            IntType::I8 => i64::from(i8::MAX),
            IntType::I16 => i64::from(i16::MAX),
            IntType::I32 => i64::from(i32::MAX),
        }
    };

    // Maps `dst -> (base, it, signed_offset, mode, bb_idx, new_insts_idx)` where `signed_offset`
    // is the effective wrapping additive delta (`+c` for `Add`, `-c` for wrapping `Sub`).
    let mut add_defs: HashMap<ValueId, (ValueId, IntType, i64, ArithMode, usize, usize)> =
        HashMap::new();
    let mut changed = false;
    let mut next_val = func.next_val;
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        let mut dropped: Vec<bool> = Vec::with_capacity(bb.insts.len());
        for inst in std::mem::take(&mut bb.insts) {
            if let IrInst::BinOp {
                dst,
                op: op @ (IrBinOp::Add | IrBinOp::Sub),
                mode,
                ty: IrType::Int(it),
                lhs,
                rhs,
                site_id,
            } = inst
                && (op == IrBinOp::Add || mode == ArithMode::Wrapping)
            {
                let pair = match op {
                    IrBinOp::Add => const_ints
                        .get(&rhs)
                        .filter(|&&(cit, _)| cit == it)
                        .map(|&(_, c)| (lhs, truncate_int(c, it)))
                        .or_else(|| {
                            const_ints
                                .get(&lhs)
                                .filter(|&&(cit, _)| cit == it)
                                .map(|&(_, c)| (rhs, truncate_int(c, it)))
                        }),
                    IrBinOp::Sub => const_ints
                        .get(&rhs)
                        .filter(|&&(cit, _)| cit == it)
                        .map(|&(_, c)| (lhs, truncate_int(0i64.wrapping_sub(c), it))),
                    _ => None,
                };
                if let Some((mid, c2)) = pair {
                    if let Some(&(base, it1, c1, mode1, mid_bi, mid_idx)) = add_defs.get(&mid)
                        && it1 == it
                        && mode1 == mode
                    {
                        let combined = match mode {
                            ArithMode::Wrapping => Some(truncate_int(c1.wrapping_add(c2), it)),
                            ArithMode::Checked => {
                                if c1 >= 0 && c2 >= 0 {
                                    c1.checked_add(c2).filter(|&s| s <= max_pos(it))
                                } else {
                                    None
                                }
                            }
                            ArithMode::Saturating => None,
                        };
                        if let Some(sum) = combined {
                            // If `mid` has no other uses and is in the same BB with no intervening
                            // calls/stores, `dst`'s overflow check strictly subsumes `mid`'s, so
                            // drop `mid` directly (even for `Checked` arithmetic).
                            if mid_bi == bi
                                && use_counts.get(&mid).copied().unwrap_or(0) == 1
                                && !new_insts[mid_idx + 1..].iter().any(|m| {
                                    matches!(
                                        m,
                                        IrInst::StorePtr { .. }
                                            | IrInst::StoreLocal { .. }
                                            | IrInst::Call { .. }
                                            | IrInst::ExternCall { .. }
                                            | IrInst::CallIndirect { .. }
                                            | IrInst::InlineAsm(_)
                                            | IrInst::Assert { .. }
                                            | IrInst::Check { .. }
                                    )
                                })
                            {
                                dropped[mid_idx] = true;
                            }
                            // For wrapping negative small offsets (e.g. `-1..-4` or unsigned
                            // wrap-around `0xFE`/`0xFFFE`), emit `Sub(base, neg)` so Z80/16-bit
                            // backends can use `dec a`/`dec hl` instead of adding `0xFFFE` (#575).
                            let neg = truncate_int(0i64.wrapping_sub(sum), it);
                            let use_sub = mode == ArithMode::Wrapping
                                && sum != 0
                                && match it {
                                    IntType::U8 | IntType::U16 | IntType::U32 => {
                                        neg > 0 && neg <= 4 && neg < sum
                                    }
                                    IntType::I8 | IntType::I16 | IntType::I32 => {
                                        sum < 0 && neg > 0 && neg <= 4
                                    }
                                };
                            let (emit_op, emit_c) = if use_sub {
                                (IrBinOp::Sub, neg)
                            } else {
                                (IrBinOp::Add, sum)
                            };
                            let c_vid = next_val;
                            next_val += 1;
                            const_ints.insert(c_vid, (it, emit_c));
                            new_insts.push(IrInst::ConstInt {
                                dst: c_vid,
                                ty: IrType::Int(it),
                                val: emit_c,
                            });
                            dropped.push(false);
                            let dst_idx = new_insts.len();
                            new_insts.push(IrInst::BinOp {
                                dst,
                                op: emit_op,
                                mode,
                                ty: IrType::Int(it),
                                lhs: base,
                                rhs: c_vid,
                                site_id,
                            });
                            dropped.push(false);
                            add_defs.insert(dst, (base, it, sum, mode, bi, dst_idx));
                            changed = true;
                            continue;
                        }
                    }
                    let dst_idx = new_insts.len();
                    add_defs.insert(dst, (mid, it, c2, mode, bi, dst_idx));
                }
                new_insts.push(IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    site_id,
                });
                dropped.push(false);
            } else {
                new_insts.push(inst);
                dropped.push(false);
            }
        }
        bb.insts = new_insts
            .into_iter()
            .zip(dropped)
            .filter_map(|(inst, d)| (!d).then_some(inst))
            .collect();
    }
    func.next_val = next_val;
    changed
}

/// #874 / #878: Simplifies unsigned shift/mask idioms:
/// 1. Chained constant shifts: `(x << k1) << k2` -> `x << (k1 + k2)` (or `0` if `>= W`),
///    and `(x >> k1) >> k2` -> `x >> (k1 + k2)` (or `0` if `>= W`).
/// 2. Shift-mask-shift `((x >> r) & mask) << l` into a single shift (or none when `l == r`)
///    followed by a mask:
///    - `l == r`: `x & eff_mask`
///    - `l > r`:  `(x << (l - r)) & eff_mask`
///    - `l < r`:  `(x >> (r - l)) & eff_mask`
///
///    where `eff_mask = ((mask & ((1 << (W - r)) - 1)) << l) & ((1 << W) - 1)`.
/// 3. Zero-test of shifted mask: `((x << k) & mask) == 0` / `!= 0` -> `(x & (mask >> k)) == 0` / `!= 0`
///    so unrolled `fm = fm << 1; if (fm & 0x80) != 0` folds to `(fm_in & (0x80 >> k)) != 0` -> `bit (7-k), r`.
fn fold_shift_mask_shift(func: &mut IrFunction, shifted_operands: bool) -> bool {
    let mut const_ints: HashMap<ValueId, (IntType, u64)> = HashMap::new();
    let mut binops: HashMap<ValueId, (IrBinOp, IntType, ValueId, ValueId)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt {
                    dst,
                    ty: IrType::Int(it),
                    val,
                } if !it.is_signed() => {
                    let bits = u32::from(it.byte_size()) * 8;
                    let width_mask = if bits >= 64 {
                        u64::MAX
                    } else {
                        (1u64 << bits) - 1
                    };
                    const_ints.insert(*dst, (*it, (*val as u64) & width_mask));
                }
                IrInst::BinOp {
                    dst,
                    op,
                    ty: IrType::Int(it),
                    lhs,
                    rhs,
                    ..
                } if !it.is_signed()
                    && matches!(op, IrBinOp::Shr | IrBinOp::BitAnd | IrBinOp::Shl) =>
                {
                    binops.insert(*dst, (*op, *it, *lhs, *rhs));
                }
                _ => {}
            }
        }
    }
    if binops.is_empty() {
        return false;
    }

    // Helper: trace chained unsigned constant shifts of the same direction (`Shl` or `Shr`)
    // back to `(root_x, total_shift)`.
    let trace_const_shift = |mut v: ValueId, dir: IrBinOp, it: IntType| -> Option<(ValueId, u32)> {
        let mut total: u32 = 0;
        let mut steps = 0usize;
        while steps < 64
            && let Some(&(op, b_it, lhs, rhs)) = binops.get(&v)
            && op == dir
            && b_it == it
            && let Some(&(_, k)) = const_ints.get(&rhs)
        {
            total = total.saturating_add(k.min(64) as u32);
            v = lhs;
            steps += 1;
        }
        (steps > 0).then_some((v, total))
    };

    let mut changed = false;
    let mut next_val = func.next_val;
    for bb in &mut func.blocks {
        let mut new_insts = Vec::with_capacity(bb.insts.len());
        for inst in bb.insts.drain(..) {
            // #878: `((x << k) & mask) == 0` / `!= 0` -> `(x & (mask >> k)) == 0` / `!= 0`.
            if let IrInst::BinOp {
                dst,
                op: cmp_op @ (IrBinOp::Eq | IrBinOp::Ne),
                mode,
                ty: IrType::Int(it),
                lhs,
                rhs,
                site_id,
            } = &inst
                && !it.is_signed()
            {
                let (and_v, zero_v) = if const_ints.get(rhs).is_some_and(|&(_, z)| z == 0) {
                    (Some(*lhs), *rhs)
                } else if const_ints.get(lhs).is_some_and(|&(_, z)| z == 0) {
                    (Some(*rhs), *lhs)
                } else {
                    (None, 0)
                };
                if let Some(and_v) = and_v
                    && let Some(&(IrBinOp::BitAnd, and_it, a_lhs, a_rhs)) = binops.get(&and_v)
                    && and_it == *it
                {
                    let shl_and_mask = if let Some(&(_, m)) = const_ints.get(&a_rhs) {
                        Some((a_lhs, m))
                    } else {
                        const_ints.get(&a_lhs).map(|&(_, m)| (a_rhs, m))
                    };
                    let bits = u32::from(it.byte_size()) * 8;
                    if let Some((shl_val, mask)) = shl_and_mask
                        && let Some((root_x, total_k)) =
                            trace_const_shift(shl_val, IrBinOp::Shl, *it)
                        && total_k > 0
                        && total_k < bits
                    {
                        let eff_mask = mask >> total_k;
                        let ir_ty = IrType::Int(*it);
                        let mask_v = next_val;
                        let masked_v = next_val + 1;
                        next_val += 2;
                        new_insts.push(IrInst::ConstInt {
                            dst: mask_v,
                            ty: ir_ty.clone(),
                            val: eff_mask as i64,
                        });
                        new_insts.push(IrInst::BinOp {
                            dst: masked_v,
                            op: IrBinOp::BitAnd,
                            mode: *mode,
                            ty: ir_ty.clone(),
                            lhs: root_x,
                            rhs: mask_v,
                            site_id: *site_id,
                        });
                        new_insts.push(IrInst::BinOp {
                            dst: *dst,
                            op: *cmp_op,
                            mode: *mode,
                            ty: ir_ty,
                            lhs: masked_v,
                            rhs: zero_v,
                            site_id: *site_id,
                        });
                        changed = true;
                        continue;
                    }
                }
            }
            if let IrInst::BinOp {
                dst,
                op: IrBinOp::Shl,
                mode,
                ty: IrType::Int(it),
                lhs: shl_lhs,
                rhs: shl_rhs,
                site_id,
            } = &inst
                && !it.is_signed()
                && let Some(&(_, l_u64)) = const_ints.get(shl_rhs)
                && let bits = u32::from(it.byte_size()) * 8
                && l_u64 > 0
                && l_u64 < u64::from(bits)
                && let Some(&(IrBinOp::BitAnd, and_it, a_lhs, a_rhs)) = binops.get(shl_lhs)
                && and_it == *it
            {
                let shr_and_mask = if let Some(&(_, m)) = const_ints.get(&a_rhs) {
                    Some((a_lhs, m))
                } else {
                    const_ints.get(&a_lhs).map(|&(_, m)| (a_rhs, m))
                };
                if let Some((shr_val, mask)) = shr_and_mask
                    && let Some(&(IrBinOp::Shr, shr_it, x, shr_rhs)) = binops.get(&shr_val)
                    && shr_it == *it
                    && let Some(&(_, r_u64)) = const_ints.get(&shr_rhs)
                    && r_u64 > 0
                    && r_u64 < u64::from(bits)
                {
                    let l = l_u64 as u32;
                    let r = r_u64 as u32;
                    let width_mask = (1u64 << bits) - 1;
                    let shr_valid = (1u64 << (bits - r)) - 1;
                    let eff_mask = ((mask & shr_valid) << l) & width_mask;
                    if shifted_operands && l != r && eff_mask > 0xff {
                        // Both shifts can be free operands. If the left shift discards
                        // every masked-out bit, bypass the AND altogether (#911).
                        if eff_mask == (shr_valid << l) & width_mask {
                            new_insts.push(IrInst::BinOp {
                                dst: *dst,
                                op: IrBinOp::Shl,
                                mode: *mode,
                                ty: IrType::Int(*it),
                                lhs: shr_val,
                                rhs: *shl_rhs,
                                site_id: *site_id,
                            });
                            changed = true;
                        } else {
                            new_insts.push(inst);
                        }
                        continue;
                    }
                    let ir_ty = IrType::Int(*it);
                    let mask_v = next_val;
                    next_val += 1;
                    new_insts.push(IrInst::ConstInt {
                        dst: mask_v,
                        ty: ir_ty.clone(),
                        val: eff_mask as i64,
                    });
                    if l == r {
                        new_insts.push(IrInst::BinOp {
                            dst: *dst,
                            op: IrBinOp::BitAnd,
                            mode: *mode,
                            ty: ir_ty,
                            lhs: x,
                            rhs: mask_v,
                            site_id: *site_id,
                        });
                    } else {
                        let (shift_op, shift_amt) = if l > r {
                            (IrBinOp::Shl, l - r)
                        } else {
                            (IrBinOp::Shr, r - l)
                        };
                        let amt_v = next_val;
                        let shifted_v = next_val + 1;
                        next_val += 2;
                        new_insts.push(IrInst::ConstInt {
                            dst: amt_v,
                            ty: ir_ty.clone(),
                            val: i64::from(shift_amt),
                        });
                        new_insts.push(IrInst::BinOp {
                            dst: shifted_v,
                            op: shift_op,
                            mode: ArithMode::Wrapping,
                            ty: ir_ty.clone(),
                            lhs: x,
                            rhs: amt_v,
                            site_id: *site_id,
                        });
                        new_insts.push(IrInst::BinOp {
                            dst: *dst,
                            op: IrBinOp::BitAnd,
                            mode: *mode,
                            ty: ir_ty,
                            lhs: shifted_v,
                            rhs: mask_v,
                            site_id: *site_id,
                        });
                    }
                    changed = true;
                    continue;
                }
            }
            new_insts.push(inst);
        }
        bb.insts = new_insts;
    }
    func.next_val = next_val;
    changed
}

/// Runs scoped dominator-tree Global Value Numbering / CSE on `func`.
pub fn gvn(func: &mut IrFunction) -> bool {
    gvn_with_shifted_operands(func, false)
}

pub(crate) fn gvn_with_shifted_operands(func: &mut IrFunction, shifted_operands: bool) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let reassociated =
        fold_chained_const_adds(func) | fold_shift_mask_shift(func, shifted_operands);

    let cfg = Cfg::build(func);
    let Some(entry_id) = cfg.entry_block() else {
        return false;
    };
    let bb_map: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();

    struct GvnCtx<'a> {
        func: &'a mut IrFunction,
        cfg: &'a Cfg,
        bb_map: &'a HashMap<BlockId, usize>,
        immutable_param_slots: &'a HashSet<u32>,
        readonly_param_addr_vals: &'a HashMap<ValueId, u32>,
        table: HashMap<ExprKey, ValueId>,
        consts: HashMap<ValueId, ConstVal>,
        cast_unwraps: HashMap<ValueId, (ValueId, IrType, IrType)>,
        remap: HashMap<ValueId, ValueId>,
        drops: HashMap<BlockId, Vec<bool>>,
        changed: bool,
    }

    fn resolve(mut v: ValueId, remap: &HashMap<ValueId, ValueId>) -> ValueId {
        let mut hops = 0;
        while let Some(&next) = remap.get(&v) {
            if next == v || hops > 32 {
                break;
            }
            v = next;
            hops += 1;
        }
        v
    }

    fn insert_expr(
        table: &mut HashMap<ExprKey, ValueId>,
        scope_keys: &mut Vec<ExprKey>,
        key: ExprKey,
        dst: ValueId,
    ) -> Option<ValueId> {
        if let Some(&leader) = table.get(&key) {
            Some(leader)
        } else {
            table.insert(key.clone(), dst);
            scope_keys.push(key);
            None
        }
    }

    fn process_bb(ctx: &mut GvnCtx<'_>, bb_id: BlockId) -> Vec<ExprKey> {
        let mut scope_keys: Vec<ExprKey> = Vec::new();
        let bb_idx = ctx.bb_map[&bb_id];
        let inst_len = ctx.func.blocks[bb_idx].insts.len();
        let mut drop = vec![false; inst_len];

        for (idx, drop_flag) in drop.iter_mut().enumerate().take(inst_len) {
            let inst = &mut ctx.func.blocks[bb_idx].insts[idx];
            // Rewrite uses in this non-Phi instruction immediately from currently active leaders.
            if !matches!(inst, IrInst::Phi { .. }) {
                inst.for_each_use_mut(|v| *v = resolve(*v, &ctx.remap));
            }

            let mut maybe_key: Option<(ValueId, ExprKey)> = None;
            let mut identity_const: Option<(ValueId, ConstVal)> = None;
            let mut direct_alias: Option<(ValueId, ValueId)> = None;

            match inst {
                IrInst::ConstInt { dst, ty, val } => {
                    let norm_val = match ty {
                        IrType::Int(it) => {
                            let v = truncate_int(*val, *it);
                            ctx.consts.insert(*dst, ConstVal::Int(*it, v));
                            v
                        }
                        IrType::Fixed { base, frac_bits } => {
                            let v = truncate_int(*val, *base);
                            ctx.consts
                                .insert(*dst, ConstVal::Fixed(*base, *frac_bits, v));
                            v
                        }
                        _ => *val,
                    };
                    maybe_key = Some((*dst, ExprKey::ConstInt(ty.clone(), norm_val)));
                }
                IrInst::ConstBool { dst, val } => {
                    ctx.consts.insert(*dst, ConstVal::Bool(*val));
                    maybe_key = Some((*dst, ExprKey::ConstBool(*val)));
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } => {
                    if from_ty == to_ty {
                        direct_alias = Some((*dst, *val));
                    } else {
                        if matches!(from_ty, IrType::Int(_)) && matches!(to_ty, IrType::Int(_)) {
                            ctx.cast_unwraps
                                .insert(*dst, (*val, from_ty.clone(), to_ty.clone()));
                        }
                        maybe_key = Some((
                            *dst,
                            ExprKey::Cast {
                                bb_id,
                                val: *val,
                                from_ty: from_ty.clone(),
                                to_ty: to_ty.clone(),
                            },
                        ));
                    }
                }
                IrInst::AddCarry {
                    dst,
                    part,
                    ty,
                    lhs,
                    rhs,
                    carry,
                    subtract,
                } => {
                    // Both halves order commutative operands alike, so they stay a pair.
                    if !*subtract && *lhs > *rhs {
                        std::mem::swap(lhs, rhs);
                    }
                    maybe_key = Some((
                        *dst,
                        ExprKey::AddCarry {
                            part: *part,
                            ty: *ty,
                            lhs: *lhs,
                            rhs: *rhs,
                            carry: *carry,
                            subtract: *subtract,
                        },
                    ));
                }
                IrInst::BitCount {
                    dst,
                    op,
                    src_ty,
                    val,
                    ..
                } => {
                    maybe_key = Some((
                        *dst,
                        ExprKey::BitCount {
                            op: *op,
                            src_ty: *src_ty,
                            val: *val,
                        },
                    ));
                }
                IrInst::FixedInt {
                    dst,
                    val,
                    base,
                    frac_bits,
                } => {
                    maybe_key = Some((
                        *dst,
                        ExprKey::FixedInt {
                            val: *val,
                            base: *base,
                            frac_bits: *frac_bits,
                        },
                    ));
                }
                IrInst::AddrLocal { dst, slot } => {
                    maybe_key = Some((*dst, ExprKey::AddrLocal(*slot)));
                }
                IrInst::AddrGlobal { dst, global } => {
                    maybe_key = Some((*dst, ExprKey::AddrGlobal(*global)));
                }
                IrInst::LoadLocal { dst, slot, .. } if ctx.immutable_param_slots.contains(slot) => {
                    maybe_key = Some((*dst, ExprKey::LoadLocal(*slot)));
                }
                IrInst::LoadPtr {
                    dst,
                    addr,
                    volatile: false,
                    ..
                } if ctx.readonly_param_addr_vals.contains_key(addr) => {
                    let slot = ctx.readonly_param_addr_vals[addr];
                    maybe_key = Some((*dst, ExprKey::LoadLocal(slot)));
                }
                IrInst::SlicePtr { dst, slice, ty } => {
                    maybe_key = Some((
                        *dst,
                        ExprKey::SlicePtr {
                            slice: *slice,
                            ty: ty.clone(),
                        },
                    ));
                }
                IrInst::SliceLen { dst, slice } => {
                    maybe_key = Some((*dst, ExprKey::SliceLen(*slice)));
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    maybe_key = Some((
                        *dst,
                        ExprKey::FieldAddr {
                            base: *base,
                            byte_offset: *byte_offset,
                        },
                    ));
                }
                IrInst::IndexAddr {
                    dst,
                    base,
                    index,
                    elem_size,
                    len,
                    ..
                } => {
                    let (norm_idx, index_cast) =
                        if let Some((orig, fty, tty)) = ctx.cast_unwraps.get(index) {
                            (*orig, Some((fty.clone(), tty.clone())))
                        } else {
                            (*index, None)
                        };
                    maybe_key = Some((
                        *dst,
                        ExprKey::IndexAddr {
                            base: *base,
                            index: norm_idx,
                            index_cast,
                            elem_size: *elem_size,
                            len: *len,
                        },
                    ));
                }
                IrInst::UnOp {
                    dst,
                    op,
                    mode,
                    ty,
                    val,
                    ..
                } => {
                    if *op == IrUnOp::Not || *mode != crate::ArithMode::Checked {
                        maybe_key = Some((
                            *dst,
                            ExprKey::UnOp {
                                op: *op,
                                mode: *mode,
                                ty: ty.clone(),
                                val: *val,
                            },
                        ));
                    }
                }
                IrInst::BinOp {
                    dst,
                    op,
                    mode,
                    ty,
                    lhs,
                    rhs,
                    ..
                } => {
                    if let Some(id_res) = try_algebraic_identity(*op, ty, *lhs, *rhs, &ctx.consts) {
                        match id_res {
                            IdentityResult::ReuseVal(rep) => {
                                direct_alias = Some((*dst, rep));
                            }
                            IdentityResult::Const(cv) => {
                                identity_const = Some((*dst, cv));
                            }
                        }
                    } else {
                        let non_trapping = matches!(
                            op,
                            IrBinOp::Eq
                                | IrBinOp::Ne
                                | IrBinOp::Lt
                                | IrBinOp::Le
                                | IrBinOp::Gt
                                | IrBinOp::Ge
                                | IrBinOp::BitAnd
                                | IrBinOp::BitOr
                                | IrBinOp::BitXor
                                | IrBinOp::Shl
                                | IrBinOp::Shr
                        ) || (*mode != crate::ArithMode::Checked
                            && !matches!(op, IrBinOp::Div | IrBinOp::Rem));
                        let is_cheap_const_cmp = matches!(
                            op,
                            IrBinOp::Eq
                                | IrBinOp::Ne
                                | IrBinOp::Lt
                                | IrBinOp::Le
                                | IrBinOp::Gt
                                | IrBinOp::Ge
                        ) && matches!(ty, IrType::Int(_))
                            && (ctx.consts.contains_key(lhs) || ctx.consts.contains_key(rhs));
                        if non_trapping && !is_cheap_const_cmp {
                            let (l, r) = if is_commutative(*op) {
                                ((*lhs).min(*rhs), (*lhs).max(*rhs))
                            } else {
                                (*lhs, *rhs)
                            };
                            maybe_key = Some((
                                *dst,
                                ExprKey::BinOp {
                                    op: *op,
                                    mode: *mode,
                                    ty: ty.clone(),
                                    lhs: l,
                                    rhs: r,
                                },
                            ));
                        }
                    }
                }
                IrInst::Phi { dst, ty, incoming } => {
                    let mut sorted = incoming.clone();
                    sorted.sort_by_key(|&(pred, _)| pred);
                    maybe_key = Some((
                        *dst,
                        ExprKey::Phi {
                            bb_id,
                            ty: ty.clone(),
                            incoming: sorted,
                        },
                    ));
                }
                _ => {}
            }

            if let Some((dst, rep)) = direct_alias {
                ctx.remap.insert(dst, rep);
                *drop_flag = true;
                ctx.changed = true;
            } else if let Some((dst, cv)) = identity_const {
                ctx.consts.insert(dst, cv);
                let c_key = match cv {
                    ConstVal::Int(it, v) => ExprKey::ConstInt(IrType::Int(it), v),
                    ConstVal::Fixed(base, frac_bits, v) => {
                        ExprKey::ConstInt(IrType::Fixed { base, frac_bits }, v)
                    }
                    ConstVal::Bool(b) => ExprKey::ConstBool(b),
                };
                if let Some(leader) = insert_expr(&mut ctx.table, &mut scope_keys, c_key, dst) {
                    ctx.remap.insert(dst, leader);
                    *drop_flag = true;
                } else {
                    *inst = cv.to_inst(dst);
                }
                ctx.changed = true;
            } else if let Some((dst, key)) = maybe_key
                && let Some(leader) = insert_expr(&mut ctx.table, &mut scope_keys, key, dst)
            {
                ctx.remap.insert(dst, leader);
                *drop_flag = true;
                ctx.changed = true;
            }
        }

        ctx.drops.insert(bb_id, drop);
        scope_keys
    }

    let n_slots = func.locals.len();
    let mut has_store = vec![false; n_slots];
    let mut has_addr = vec![false; n_slots];
    let mut addr_val_slot: HashMap<ValueId, u32> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(flag) = has_store.get_mut(*slot as usize) {
                        *flag = true;
                    }
                }
                IrInst::AddrLocal { dst, slot } => {
                    if let Some(flag) = has_addr.get_mut(*slot as usize) {
                        *flag = true;
                    }
                    addr_val_slot.insert(*dst, *slot);
                }
                _ => {}
            }
        }
    }
    // Parameter slots whose address is taken ONLY for non-volatile whole-slot `LoadPtr`
    // (such as `&[T]` slice parameters lowered via `LoadPtr(AddrLocal(slot))`) are also
    // immutable across the function (#231).
    let mut addr_escapes = vec![false; n_slots];
    for bb in &func.blocks {
        for inst in &bb.insts {
            let safe_load_addr = match inst {
                IrInst::LoadPtr {
                    addr,
                    ty,
                    volatile: false,
                    ..
                } => addr_val_slot
                    .get(addr)
                    .copied()
                    .filter(|&s| {
                        (s as usize) < func.param_count
                            && !has_store[s as usize]
                            && func.locals.get(s as usize).is_some_and(|l| &l.ty == ty)
                    })
                    .map(|_| *addr),
                _ => None,
            };
            inst.for_each_use(|u| {
                if Some(u) != safe_load_addr
                    && let Some(&s) = addr_val_slot.get(&u)
                    && let Some(flag) = addr_escapes.get_mut(s as usize)
                {
                    *flag = true;
                }
            });
        }
        bb.term.for_each_use(|v| {
            if let Some(&s) = addr_val_slot.get(&v)
                && let Some(flag) = addr_escapes.get_mut(s as usize)
            {
                *flag = true;
            }
        });
    }
    let immutable_param_slots: HashSet<u32> = (0..func.param_count.min(n_slots))
        .filter(|&s| !has_store[s] && !has_addr[s])
        .map(|s| s as u32)
        .collect();
    let readonly_param_addr_vals: HashMap<ValueId, u32> = addr_val_slot
        .into_iter()
        .filter(|&(_, s)| {
            (s as usize) < func.param_count && !has_store[s as usize] && !addr_escapes[s as usize]
        })
        .collect();

    let mut ctx = GvnCtx {
        func,
        cfg: &cfg,
        bb_map: &bb_map,
        immutable_param_slots: &immutable_param_slots,
        readonly_param_addr_vals: &readonly_param_addr_vals,
        table: HashMap::new(),
        consts: HashMap::new(),
        cast_unwraps: HashMap::new(),
        remap: HashMap::new(),
        drops: HashMap::new(),
        changed: false,
    };
    enum GvnWork {
        Enter(BlockId),
        Exit(Vec<ExprKey>),
    }
    let mut work = vec![GvnWork::Enter(entry_id)];
    while let Some(item) = work.pop() {
        match item {
            GvnWork::Exit(scope_keys) => {
                for k in scope_keys {
                    ctx.table.remove(&k);
                }
            }
            GvnWork::Enter(bb_id) => {
                let scope_keys = process_bb(&mut ctx, bb_id);
                work.push(GvnWork::Exit(scope_keys));
                for &child in ctx.cfg.dom_children(bb_id).iter().rev() {
                    work.push(GvnWork::Enter(child));
                }
            }
        }
    }

    let changed = ctx.changed;
    let drops = ctx.drops;
    let remap = ctx.remap;
    if !changed {
        return reassociated;
    }

    for bb in &mut func.blocks {
        if let Some(drop) = drops.get(&bb.id) {
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let keep = !drop[idx];
                idx += 1;
                keep
            });
        }
    }

    apply_val_remap(func, &remap);
    simplify_trivial_phis(func);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::verify_program;
    use crate::{ArithMode, BasicBlock, IrProgram, Terminator};

    fn verify_prog(func: IrFunction) -> IrProgram {
        IrProgram {
            functions: vec![func],
            ..Default::default()
        }
    }

    fn base_fn(blocks: Vec<BasicBlock>, next_val: u32) -> IrFunction {
        IrFunction {
            id: 0,
            name: "test".into(),
            is_pub: false,
            inline_hint: Default::default(),
            is_hot: false,
            branch_hints: Default::default(),
            unroll_hints: Default::default(),
            param_count: 1,
            locals: vec![crate::LocalSlot::new(
                0,
                "x".into(),
                IrType::Int(IntType::U8),
                false,
            )],
            ret_ty: IrType::Int(IntType::U8),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            allow_regs: Vec::new(),
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            blocks,
            next_val,
            ..Default::default()
        }
    }

    #[test]
    fn gvn_eliminates_commutative_cse_and_field_addr_across_domtree() {
        let u8t = IrType::Int(IntType::U8);
        // bb0: x = LoadLocal(0), y = LoadLocal(0), addr0 = AddrLocal(0), fa1 = FieldAddr(addr0, 2)
        //      sum1 = x +% y -> Branch(cond, bb1, bb2)
        // bb1: sum2 = y +% x (commutative CSE with sum1!), fa2 = FieldAddr(addr0, 2) -> Return(sum2)
        // bb2: Return(sum1)
        let func = base_fn(
            vec![
                BasicBlock {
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
                            val: 3,
                        },
                        IrInst::AddrLocal { dst: 2, slot: 0 },
                        IrInst::FieldAddr {
                            dst: 3,
                            base: 2,
                            byte_offset: 2,
                        },
                        IrInst::BinOp {
                            dst: 4,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::ConstBool { dst: 5, val: true },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 0,
                            site_id: 0,
                        },
                        IrInst::FieldAddr {
                            dst: 7,
                            base: 2,
                            byte_offset: 2,
                        },
                        IrInst::StorePtr {
                            addr: 7,
                            val: 6,
                            ty: u8t,
                            volatile: false,
                        },
                    ],
                    term: Terminator::Return(Some(6)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(4)),
                },
            ],
            8,
        );

        let mut prog = verify_prog(func);
        assert!(gvn(&mut prog.functions[0]));
        verify_program(&prog).expect("GVN output must verify");

        // bb1 should have only StorePtr(addr=3, val=4) and Return(4).
        let bb1 = &prog.functions[0].blocks[1];
        assert_eq!(bb1.insts.len(), 1);
        assert!(matches!(
            bb1.insts[0],
            IrInst::StorePtr {
                addr: 3,
                val: 4,
                ..
            }
        ));
        assert!(matches!(bb1.term, Terminator::Return(Some(4))));
    }

    #[test]
    fn gvn_does_not_leak_across_sibling_branches() {
        let u8t = IrType::Int(IntType::U8);
        // bb0 -> bb1 | bb2; bb1 -> bb3; bb2 -> bb3
        // bb1 computes v3 = v0 +% v1; bb2 computes v4 = v0 +% v1 (sibling -> MUST NOT CSE with v3!)
        let func = base_fn(
            vec![
                BasicBlock {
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
                            val: 4,
                        },
                        IrInst::ConstBool { dst: 2, val: true },
                    ],
                    term: Terminator::Branch {
                        cond: 2,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    }],
                    term: Terminator::Goto(3),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::Phi {
                        dst: 5,
                        ty: u8t,
                        incoming: vec![(1, 3), (2, 4)],
                    }],
                    term: Terminator::Return(Some(5)),
                },
            ],
            6,
        );

        let mut prog = verify_prog(func);
        assert!(!gvn(&mut prog.functions[0]));
        verify_program(&prog).expect("sibling branches must remain valid");
        assert_eq!(prog.functions[0].blocks[2].insts.len(), 1);
    }

    #[test]
    fn gvn_simplifies_algebraic_identities() {
        let u8t = IrType::Int(IntType::U8);
        // v1 = v0 + 0 (alias v0); v2 = v0 - v0 (0); v3 = (v1 == v0) (true); return v2 + v3? return v2.
        let func = base_fn(
            vec![BasicBlock {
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
                        val: 0,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Checked,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 0,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Eq,
                        mode: ArithMode::Checked,
                        ty: u8t,
                        lhs: 2,
                        rhs: 0,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(3)),
            }],
            5,
        );

        let mut prog = verify_prog(func);
        assert!(gvn(&mut prog.functions[0]));
        verify_program(&prog).expect("algebraic identity output must verify");

        // v2 -> v0, v3 = v0 - v0 -> constant 0 -> CSE'd with v1 (ConstInt 0), v4 -> ConstBool(true).
        assert!(matches!(
            prog.functions[0].blocks[0].term,
            Terminator::Return(Some(1))
        ));
        assert!(
            prog.functions[0].blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::ConstBool { dst: 4, val: true }))
        );
    }

    #[test]
    fn gvn_eliminates_redundant_index_addr() {
        let u8t = IrType::Int(IntType::U8);
        let func = base_fn(
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::LoadLocal {
                        dst: 0,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::AddrLocal { dst: 1, slot: 0 },
                    IrInst::IndexAddr {
                        dst: 2,
                        base: 1,
                        index: 0,
                        elem_size: 4,
                        len: 8,
                        site_id: 0,
                    },
                    IrInst::IndexAddr {
                        dst: 3,
                        base: 1,
                        index: 0,
                        elem_size: 4,
                        len: 8,
                        site_id: 1,
                    },
                    IrInst::LoadPtr {
                        dst: 4,
                        addr: 2,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::StorePtr {
                        addr: 3,
                        val: 4,
                        ty: u8t,
                        volatile: false,
                    },
                ],
                term: Terminator::Return(Some(4)),
            }],
            5,
        );

        let mut prog = verify_prog(func);
        assert!(gvn(&mut prog.functions[0]));
        verify_program(&prog).expect("IndexAddr GVN output must verify");

        // Second IndexAddr eliminated and StorePtr reuses dst 2.
        assert_eq!(
            prog.functions[0].blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(i, IrInst::IndexAddr { .. }))
                .count(),
            1
        );
        assert!(prog.functions[0].blocks[0].insts.iter().any(|i| matches!(
            i,
            IrInst::StorePtr {
                addr: 2,
                val: 4,
                ..
            }
        )));
    }

    #[test]
    fn gvn_eliminates_immutable_param_load_and_index_addr_across_blocks() {
        let u8t = IrType::Int(IntType::U8);
        let u16t = IrType::Int(IntType::U16);
        let ref_arr_t = IrType::Ref {
            inner: Box::new(IrType::Array {
                elem: Box::new(u16t.clone()),
                len: 4,
            }),
            mutable: true,
        };
        let mut func = base_fn(
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: ref_arr_t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::Cast {
                            dst: 2,
                            val: 1,
                            from_ty: u8t.clone(),
                            to_ty: u16t.clone(),
                        },
                        IrInst::IndexAddr {
                            dst: 3,
                            base: 0,
                            index: 2,
                            elem_size: 2,
                            len: 4,
                            site_id: 0,
                        },
                        IrInst::LoadPtr {
                            dst: 4,
                            addr: 3,
                            ty: u16t.clone(),
                            volatile: false,
                        },
                        IrInst::ConstBool { dst: 5, val: true },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 6,
                            slot: 0,
                            ty: ref_arr_t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 7,
                            slot: 1,
                            ty: u8t.clone(),
                        },
                        IrInst::Cast {
                            dst: 8,
                            val: 7,
                            from_ty: u8t,
                            to_ty: u16t.clone(),
                        },
                        IrInst::IndexAddr {
                            dst: 9,
                            base: 6,
                            index: 8,
                            elem_size: 2,
                            len: 4,
                            site_id: 1,
                        },
                        IrInst::StorePtr {
                            addr: 9,
                            val: 4,
                            ty: u16t,
                            volatile: false,
                        },
                    ],
                    term: Terminator::Return(Some(1)),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(1)),
                },
            ],
            10,
        );
        func.param_count = 2;
        func.locals = vec![
            crate::LocalSlot::new(0, "arr".into(), ref_arr_t, false),
            crate::LocalSlot::new(1, "idx".into(), IrType::Int(IntType::U8), false),
        ];

        let mut prog = verify_prog(func);
        assert!(gvn(&mut prog.functions[0]));
        verify_program(&prog).expect("immutable param GVN output must verify");
        let idx_count: usize = prog.functions[0]
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter(|i| matches!(i, IrInst::IndexAddr { .. }))
            .count();
        assert_eq!(
            idx_count, 1,
            "redundant IndexAddr across blocks must CSE to 1"
        );
        assert!(matches!(
            prog.functions[0].blocks[1].insts.last(),
            Some(IrInst::StorePtr { addr: 3, .. })
        ));
    }

    #[test]
    fn issue575_reassociates_wrapping_add_sub_const_chains() {
        let u8t = IrType::Int(IntType::U8);
        // x = load slot 0
        // a = x +% 16
        // b = a -% 2   -> x +% 14
        // c = (x -% 10) +% 3 -> x +% 249
        // d = (x -% 1) -% 2  -> x -% 3
        let mut func = base_fn(
            vec![BasicBlock {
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
                        val: 16,
                    },
                    IrInst::BinOp {
                        dst: 2,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 1,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 3,
                        ty: u8t.clone(),
                        val: 2,
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 2,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 5,
                        ty: u8t.clone(),
                        val: 10,
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 5,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 7,
                        ty: u8t.clone(),
                        val: 3,
                    },
                    IrInst::BinOp {
                        dst: 8,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 6,
                        rhs: 7,
                        site_id: 0,
                    },
                    IrInst::ConstInt {
                        dst: 9,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 10,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 0,
                        rhs: 9,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 11,
                        op: IrBinOp::Sub,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 10,
                        rhs: 3,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 12,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 4,
                        rhs: 8,
                        site_id: 0,
                    },
                    IrInst::BinOp {
                        dst: 13,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 12,
                        rhs: 11,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(13)),
            }],
            14,
        );
        func.param_count = 1;
        func.locals = vec![crate::LocalSlot::new(0, "x".into(), u8t, false)];
        let mut prog = verify_prog(func);
        assert!(gvn(&mut prog.functions[0]));
        verify_program(&prog).expect("reassociated GVN output must verify");

        let insts = &prog.functions[0].blocks[0].insts;
        let const_of = |vid: ValueId| -> Option<i64> {
            insts.iter().find_map(|i| match *i {
                IrInst::ConstInt { dst, val, .. } if dst == vid => Some(val),
                _ => None,
            })
        };
        // dst 4 = x +% 14
        assert!(insts.iter().any(|i| matches!(
            *i,
            IrInst::BinOp { dst: 4, op: IrBinOp::Add, lhs: 0, rhs, .. } if const_of(rhs) == Some(14)
        )));
        // dst 8 = x +% 249
        assert!(insts.iter().any(|i| matches!(
            *i,
            IrInst::BinOp { dst: 8, op: IrBinOp::Add, lhs: 0, rhs, .. } if const_of(rhs) == Some(249)
        )));
        // dst 11 = x -% 3
        assert!(insts.iter().any(|i| matches!(
            *i,
            IrInst::BinOp { dst: 11, op: IrBinOp::Sub, lhs: 0, rhs, .. } if const_of(rhs) == Some(3)
        )));
    }
}
