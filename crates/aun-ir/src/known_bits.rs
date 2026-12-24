//! Target-independent 16-bit possible-bits (known-zero bits) MIR dataflow analysis.
use crate::*;
use std::collections::{HashMap, HashSet};

#[inline]
fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(it) | IrType::Enum { repr: it, .. } | IrType::Fixed { base: it, .. } => {
            it.is_signed()
        }
        _ => false,
    }
}

/// Returns the bitmask covering `0..=n` (`0` for `0`, `(1 << bits) - 1` otherwise).
#[inline]
pub fn mask_up_to(n: u16) -> u16 {
    if n == 0 {
        0
    } else {
        0xFFFFu16 >> n.leading_zeros()
    }
}

/// Returns the conservative 16-bit possible-1s mask for scalar types up to 2 bytes.
#[inline]
pub fn type_possible_mask(program: &IrProgram, ty: &IrType) -> Option<u16> {
    if *ty == IrType::Bool {
        Some(1)
    } else {
        match program.type_size(ty) {
            1 => Some(0x00FF),
            2 => Some(0xFFFF),
            _ => None,
        }
    }
}

/// Evaluates the conservative 16-bit possible-1s mask produced by a single MIR instruction.
pub fn eval_inst_possible_bits(
    program: &IrProgram,
    inst: &IrInst,
    u8_bound_vals: &HashSet<ValueId>,
    get_const: impl Fn(ValueId) -> Option<i64>,
    get_bits: impl Fn(ValueId) -> u16,
    get_slot_bits: impl Fn(SlotId, &IrType) -> Option<u16>,
) -> Option<u16> {
    match inst {
        IrInst::ConstInt { ty, val, .. } => {
            if *ty == IrType::Bool {
                Some(((*val != 0) as u16) & 1)
            } else {
                match program.type_size(ty) {
                    1 => Some((*val as u16) & 0x00FF),
                    2 => Some(*val as u16),
                    _ => None,
                }
            }
        }
        IrInst::ConstBool { val, .. } => Some(if *val { 1 } else { 0 }),
        IrInst::Cast {
            val,
            from_ty,
            to_ty,
            ..
        } => {
            let from_sz = program.type_size(from_ty);
            let to_sz = program.type_size(to_ty);
            if matches!(from_ty, IrType::Fixed { .. }) || matches!(to_ty, IrType::Fixed { .. }) {
                return type_possible_mask(program, to_ty);
            }
            if *to_ty == IrType::Bool {
                Some(1)
            } else if to_sz == 1 {
                Some(get_bits(*val) & 0x00FF)
            } else if to_sz == 2 {
                match from_sz {
                    1 if !is_signed_ty(from_ty) => Some(get_bits(*val) & 0x00FF),
                    1 => {
                        let vb = get_bits(*val) & 0x00FF;
                        Some(if (vb & 0x0080) == 0 { vb } else { 0xFFFF })
                    }
                    2 => Some(get_bits(*val)),
                    4 if u8_bound_vals.contains(val) => Some(0x00FF),
                    _ => Some(0xFFFF),
                }
            } else {
                None
            }
        }
        IrInst::BinOp {
            op,
            mode,
            ty,
            lhs,
            rhs,
            ..
        } => {
            let sz = program.type_size(ty);
            if matches!(
                op,
                IrBinOp::Eq | IrBinOp::Ne | IrBinOp::Lt | IrBinOp::Le | IrBinOp::Gt | IrBinOp::Ge
            ) || *ty == IrType::Bool
            {
                Some(1)
            } else if matches!(ty, IrType::Fixed { .. })
                && matches!(op, IrBinOp::Mul | IrBinOp::MulFixedTrunc | IrBinOp::Div)
            {
                type_possible_mask(program, ty)
            } else if sz == 1 {
                let signed = is_signed_ty(ty);
                let lb = get_bits(*lhs) & 0x00FF;
                let rb = get_bits(*rhs) & 0x00FF;
                let b = match op {
                    IrBinOp::BitAnd => lb & rb,
                    IrBinOp::BitOr | IrBinOp::BitXor => lb | rb,
                    IrBinOp::Shl => match get_const(*rhs) {
                        Some(k) if k >= 8 => 0,
                        Some(k) if k >= 0 => (lb << (k as u32)) & 0x00FF,
                        _ => 0x00FF,
                    },
                    IrBinOp::Shr if !signed || (lb & 0x0080) == 0 => match get_const(*rhs) {
                        Some(k) if k >= 8 => 0,
                        Some(k) if k >= 0 => lb >> (k as u32),
                        _ => 0x00FF,
                    },
                    IrBinOp::Rem if !signed => match get_const(*rhs) {
                        Some(m) if m > 0 => mask_up_to(((m as u64 - 1).min(255)) as u16),
                        _ => 0x00FF,
                    },
                    IrBinOp::Div if !signed => match get_const(*rhs) {
                        Some(d) if d > 0 => mask_up_to(((lb as u64) / (d as u64)).min(255) as u16),
                        _ => 0x00FF,
                    },
                    IrBinOp::Add if !signed => {
                        let sum = (lb as u32) + (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(sum.min(255) as u16)
                        } else if sum <= 255 {
                            mask_up_to(sum as u16)
                        } else {
                            0x00FF
                        }
                    }
                    IrBinOp::Mul if !signed => {
                        let prod = (lb as u32) * (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(prod.min(255) as u16)
                        } else if prod <= 255 {
                            mask_up_to(prod as u16)
                        } else {
                            0x00FF
                        }
                    }
                    _ => 0x00FF,
                };
                Some(b)
            } else if sz == 2 {
                let signed = is_signed_ty(ty);
                let lb = get_bits(*lhs);
                let rb = get_bits(*rhs);
                let b = match op {
                    IrBinOp::BitAnd => lb & rb,
                    IrBinOp::BitOr | IrBinOp::BitXor => lb | rb,
                    IrBinOp::Shl => match get_const(*rhs) {
                        Some(k) if k >= 16 => 0,
                        Some(k) if k >= 0 => lb.wrapping_shl(k as u32),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Shr if !signed || (lb & 0x8000) == 0 => match get_const(*rhs) {
                        Some(k) if k >= 16 => 0,
                        Some(k) if k >= 0 => lb >> (k as u32),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Rem if !signed => match get_const(*rhs) {
                        Some(m) if m > 0 => mask_up_to(((m as u64 - 1).min(0xFFFF)) as u16),
                        _ => 0xFFFF,
                    },
                    IrBinOp::Div if !signed => match get_const(*rhs) {
                        Some(d) if d > 0 => {
                            mask_up_to(((lb as u64) / (d as u64)).min(0xFFFF) as u16)
                        }
                        _ => 0xFFFF,
                    },
                    IrBinOp::Add if !signed => {
                        let sum = (lb as u32) + (rb as u32);
                        if *mode == ArithMode::Saturating {
                            mask_up_to(sum.min(0xFFFF) as u16)
                        } else if sum <= 0xFFFF {
                            mask_up_to(sum as u16)
                        } else {
                            0xFFFF
                        }
                    }
                    _ => 0xFFFF,
                };
                Some(b)
            } else {
                None
            }
        }
        IrInst::LoadLocal { slot, ty, .. } => get_slot_bits(*slot, ty),
        IrInst::Phi { ty, incoming, .. } => {
            if *ty == IrType::Bool {
                Some(1)
            } else {
                let mask = type_possible_mask(program, ty)?;
                let mut acc = 0u16;
                for &(_, v) in incoming {
                    acc |= get_bits(v);
                }
                Some(acc & mask)
            }
        }
        IrInst::Select {
            ty,
            true_val,
            false_val,
            ..
        } => {
            if *ty == IrType::Bool {
                Some(1)
            } else {
                let mask = type_possible_mask(program, ty)?;
                Some((get_bits(*true_val) | get_bits(*false_val)) & mask)
            }
        }
        IrInst::LoadPtr { ty, .. } | IrInst::UnOp { ty, .. } => type_possible_mask(program, ty),
        IrInst::FixedInt {
            base, frac_bits, ..
        } => {
            if base.byte_size() == 1 {
                Some(0x00FF)
            } else if base.byte_size() == 2
                && !base.is_signed()
                && *frac_bits > 0
                && *frac_bits < 16
            {
                Some(0xFFFFu16 >> (*frac_bits as u32))
            } else {
                None
            }
        }
        IrInst::Call { func: cid, .. } => {
            type_possible_mask(program, &program.functions[*cid as usize].ret_ty)
        }
        IrInst::ExternCall { extern_fn: eid, .. } => program.externs[*eid as usize]
            .ret
            .as_ref()
            .and_then(|(rty, _)| type_possible_mask(program, rty)),
        IrInst::PortIn { .. } | IrInst::StateTag { .. } => Some(0x00FF),
        IrInst::QueueIsEmpty { .. } => Some(1),
        _ => None,
    }
}

/// Computes fixed-point per-value and per-non-escaped-local 16-bit possible-1s masks across
/// a function, returning `(val_bits, slot_bits, addr_taken_locals)`.
pub fn compute_fn_possible_bits(
    program: &IrProgram,
    func: &IrFunction,
    visit_order: &[usize],
    fn_consts: &HashMap<ValueId, i64>,
    u8_bound_vals: &HashSet<ValueId>,
) -> (HashMap<ValueId, u16>, HashMap<SlotId, u16>, HashSet<SlotId>) {
    let mut addr_taken_locals: HashSet<SlotId> = HashSet::new();
    let mut slot_has_store: HashSet<SlotId> = HashSet::new();
    let mut defined_vals: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                defined_vals.insert(d);
            }
            match inst {
                IrInst::AddrLocal { slot, .. } => {
                    addr_taken_locals.insert(*slot);
                }
                IrInst::StoreLocal { slot, .. } => {
                    slot_has_store.insert(*slot);
                }
                _ => {}
            }
        }
    }

    let mut val_bits: HashMap<ValueId, u16> = HashMap::new();
    let mut slot_bits: HashMap<SlotId, u16> = HashMap::new();

    for _ in 0..16 {
        let mut changed = false;
        for &bi in visit_order {
            let bb = &func.blocks[bi];
            for inst in &bb.insts {
                if let IrInst::StoreLocal { slot, val, ty } = inst {
                    if !addr_taken_locals.contains(slot)
                        && (*slot as usize) >= func.param_count
                        && let Some(mask) = type_possible_mask(program, ty)
                    {
                        let vb = val_bits.get(val).copied().unwrap_or_else(|| {
                            if defined_vals.contains(val) {
                                0
                            } else {
                                0xFFFF
                            }
                        }) & mask;
                        let entry = slot_bits.entry(*slot).or_insert(0);
                        let merged = *entry | vb;
                        if merged != *entry {
                            *entry = merged;
                            changed = true;
                        }
                    }
                    continue;
                }
                let Some(dst) = inst.dst() else {
                    continue;
                };
                let b = eval_inst_possible_bits(
                    program,
                    inst,
                    u8_bound_vals,
                    |v| fn_consts.get(&v).copied(),
                    |v| {
                        val_bits
                            .get(&v)
                            .copied()
                            .unwrap_or_else(|| if defined_vals.contains(&v) { 0 } else { 0xFFFF })
                    },
                    |slot, ty| {
                        let mut mask = type_possible_mask(program, ty)?;
                        if let Some(&(lo, hi)) = program.local_ranges.get(&(func.id, slot))
                            && lo >= 0
                            && hi <= 0xFFFF
                        {
                            mask &= mask_up_to(hi as u16);
                        }
                        if !addr_taken_locals.contains(&slot)
                            && (slot as usize) >= func.param_count
                            && slot_has_store.contains(&slot)
                        {
                            Some(slot_bits.get(&slot).copied().unwrap_or(0) & mask)
                        } else {
                            Some(mask)
                        }
                    },
                )
                .unwrap_or(0xFFFF);
                let prev = val_bits.get(&dst).copied();
                if prev != Some(b) {
                    val_bits.insert(dst, b);
                    changed = true;
                }
            }
        }
        if !changed {
            return (val_bits, slot_bits, addr_taken_locals);
        }
    }

    // Partial masks can underestimate loop-carried bits. Missing facts are unknown.
    (HashMap::new(), HashMap::new(), addr_taken_locals)
}
