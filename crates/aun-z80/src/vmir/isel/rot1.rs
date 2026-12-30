//! Fused `u8` 1-bit rotate (`rrca`/`rlca`) and carry-wrap branch detection (#827).

use crate::analysis::{FnAnalysis, count_val_uses};
use aun_ir::*;
use std::collections::{BTreeSet, HashMap, HashSet};

pub(crate) struct Rot1Fusions {
    pub rot1_u8: HashMap<ValueId, (ValueId, bool)>,
    pub carry_branch: HashMap<ValueId, bool>,
}

pub(crate) fn detect_rot1_fusions(
    func: &IrFunction,
    fa: &FnAnalysis,
    fn_consts: &HashMap<ValueId, i64>,
    fused_cmp_dsts: &BTreeSet<ValueId>,
    fused_skip_insts: &mut HashSet<(usize, usize)>,
) -> Rot1Fusions {
    let mut rot1_u8: HashMap<ValueId, (ValueId, bool)> = HashMap::new();
    let mut carry_branch: HashMap<ValueId, bool> = HashMap::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut blk_u8_shift: HashMap<ValueId, (usize, ValueId, bool, u8)> = HashMap::new();
        let mut blk_load_slot: HashMap<ValueId, (usize, SlotId)> = HashMap::new();
        let mut blk_slot_gen: HashMap<SlotId, usize> = HashMap::new();
        let mut blk_load_gen: HashMap<ValueId, usize> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            if fused_skip_insts.contains(&(bi, ii)) {
                continue;
            }
            match inst {
                IrInst::LoadLocal { dst, slot, .. } => {
                    blk_load_slot.insert(*dst, (ii, *slot));
                    let g = blk_slot_gen.get(slot).copied().unwrap_or(0);
                    blk_load_gen.insert(*dst, g);
                }
                IrInst::StoreLocal { slot, .. } => {
                    *blk_slot_gen.entry(*slot).or_insert(0) += 1;
                }
                IrInst::BinOp {
                    dst,
                    op: op @ (IrBinOp::Shr | IrBinOp::Shl),
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } if count_val_uses(func, *dst) == 1 => {
                    if let Some(&k) = fn_consts.get(rhs)
                        && (k == 1 || k == 7)
                    {
                        blk_u8_shift.insert(*dst, (ii, *lhs, *op == IrBinOp::Shr, k as u8));
                    }
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::BitOr,
                    ty: IrType::Int(IntType::U8),
                    lhs,
                    rhs,
                    ..
                } => {
                    if let (Some(&(li, lsrc, lshr, lk)), Some(&(ri, rsrc, rshr, rk))) =
                        (blk_u8_shift.get(lhs), blk_u8_shift.get(rhs))
                        && lshr != rshr
                        && ((lk == 1 && rk == 7) || (lk == 7 && rk == 1))
                    {
                        let same_src = lsrc == rsrc
                            || (blk_load_slot.get(&lsrc).map(|&(_, s)| s)
                                == blk_load_slot.get(&rsrc).map(|&(_, s)| s)
                                && blk_load_slot.contains_key(&lsrc)
                                && blk_load_gen.get(&lsrc) == blk_load_gen.get(&rsrc));
                        if same_src {
                            let is_right = (lshr && lk == 1) || (rshr && rk == 1);
                            fused_skip_insts.insert((bi, li));
                            fused_skip_insts.insert((bi, ri));
                            let chosen_src = if lsrc == rsrc {
                                lsrc
                            } else {
                                let (l_load_i, _) = blk_load_slot[&lsrc];
                                let (r_load_i, _) = blk_load_slot[&rsrc];
                                let (keep, drop_v, drop_i) = if l_load_i <= r_load_i {
                                    (lsrc, rsrc, r_load_i)
                                } else {
                                    (rsrc, lsrc, l_load_i)
                                };
                                if count_val_uses(func, drop_v) == 1 {
                                    fused_skip_insts.insert((bi, drop_i));
                                }
                                keep
                            };
                            rot1_u8.insert(*dst, (chosen_src, is_right));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    if rot1_u8.is_empty() {
        return Rot1Fusions {
            rot1_u8,
            carry_branch,
        };
    }

    // Identify non-param, non-escaped `u8` slots whose every write is either a single-bit
    // power-of-two value (`1,2,4,8,16,32,64,128`, `1 << k`, `0x80 >> k`) or a 1-bit rotate
    // of that same slot. For such slots, `rrca` + `(slot == 0x80)` and `rlca` + `(slot == 0x01)`
    // are strictly equivalent to testing the Carry flag set by `rrca`/`rlca`.
    let mut all_defs: HashMap<ValueId, &IrInst> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                all_defs.insert(d, inst);
            }
        }
    }
    let is_one_bit_const = |v: ValueId| -> bool {
        fn_consts
            .get(&v)
            .is_some_and(|&c| (1..=255).contains(&c) && (c as u8).is_power_of_two())
    };
    let is_shift_lt8 = |v: ValueId| -> bool {
        if fn_consts.get(&v).is_some_and(|&c| (0..=7).contains(&c)) {
            return true;
        }
        matches!(
            all_defs.get(&v),
            Some(IrInst::BinOp {
                op: IrBinOp::BitAnd,
                lhs,
                rhs,
                ..
            }) if fn_consts.get(lhs).is_some_and(|&c| (0..=7).contains(&c))
                || fn_consts.get(rhs).is_some_and(|&c| (0..=7).contains(&c))
        )
    };
    // Compute the greatest fixed point of `one_bit_slots`: non-escaped `u8` slots whose every
    // write is a 1-bit constant, a `1 << k` / `0x80 >> k` (`k <= 7`), a copy from another
    // `one_bit_slot`, or a 1-bit rotate of a `one_bit_slot`. This handles both single-slot
    // loops and multi-slot SSA/copy-ping-pong loops (`slot 3 -> rot1 -> slot 5 -> slot 3`).
    let mut one_bit_slots: HashSet<SlotId> = HashSet::new();
    let mut one_bit_param_slots: HashSet<SlotId> = HashSet::new();
    let mut slot_stores: HashMap<SlotId, Vec<(usize, ValueId)>> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot, val, .. } = inst {
                slot_stores.entry(*slot).or_default().push((bi, *val));
            }
        }
    }
    for (si, loc) in func.locals.iter().enumerate() {
        let slot = si as SlotId;
        if fa.escaped_locals[si] || loc.ty != IrType::Int(IntType::U8) {
            continue;
        }
        let Some(stores) = slot_stores.get(&slot) else {
            continue;
        };
        if si < func.param_count {
            if stores.iter().any(|&(bi, _)| bi == 0) {
                one_bit_param_slots.insert(slot);
            }
        } else {
            one_bit_slots.insert(slot);
        }
    }
    loop {
        let mut changed = false;
        let in_set = |s: SlotId, bi: usize, ob: &HashSet<SlotId>, obp: &HashSet<SlotId>| {
            ob.contains(&s) || (bi != 0 && obp.contains(&s))
        };
        let mut to_remove_local = Vec::new();
        let mut to_remove_param = Vec::new();
        for (&slot, stores) in &slot_stores {
            let is_local = one_bit_slots.contains(&slot);
            let is_param = one_bit_param_slots.contains(&slot);
            if !is_local && !is_param {
                continue;
            }
            let ok = stores.iter().all(|&(bi, v)| {
                if is_one_bit_const(v) {
                    return true;
                }
                if let Some(&(rot_src, _)) = rot1_u8.get(&v)
                    && let Some(IrInst::LoadLocal { slot: src_s, .. }) = all_defs.get(&rot_src)
                    && in_set(*src_s, bi, &one_bit_slots, &one_bit_param_slots)
                {
                    return true;
                }
                match all_defs.get(&v) {
                    Some(IrInst::LoadLocal { slot: src_s, .. })
                        if in_set(*src_s, bi, &one_bit_slots, &one_bit_param_slots) =>
                    {
                        true
                    }
                    Some(IrInst::BinOp {
                        op: IrBinOp::Shl,
                        ty: IrType::Int(IntType::U8),
                        lhs,
                        rhs,
                        ..
                    }) if fn_consts.get(lhs) == Some(&1) && is_shift_lt8(*rhs) => true,
                    Some(IrInst::BinOp {
                        op: IrBinOp::Shr,
                        ty: IrType::Int(IntType::U8),
                        lhs,
                        rhs,
                        ..
                    }) if fn_consts.get(lhs) == Some(&0x80) && is_shift_lt8(*rhs) => true,
                    _ => false,
                }
            });
            if !ok {
                if is_local {
                    to_remove_local.push(slot);
                }
                if is_param {
                    to_remove_param.push(slot);
                }
                changed = true;
            }
        }
        for s in to_remove_local {
            one_bit_slots.remove(&s);
        }
        for s in to_remove_param {
            one_bit_param_slots.remove(&s);
        }
        if !changed {
            break;
        }
    }

    // Match carry-wrap branches at the end of a block immediately after a fused `rrca`/`rlca`.
    for (bi, bb) in func.blocks.iter().enumerate() {
        let Terminator::Branch { cond, .. } = bb.term else {
            continue;
        };
        let Some((
            cmp_ii,
            IrInst::BinOp {
                dst,
                op,
                ty,
                lhs,
                rhs,
                ..
            },
        )) = bb.insts.iter().enumerate().next_back()
        else {
            continue;
        };
        if *dst != cond || !fused_cmp_dsts.contains(dst) || *ty != IrType::Int(IntType::U8) {
            continue;
        }
        let mut rot_match: Option<(bool, Option<usize>, Option<usize>)> = None;
        for rot_ii in (0..cmp_ii).rev() {
            if let Some(rot_dst) = bb.insts[rot_ii].dst()
                && let Some(&(_, is_right)) = rot1_u8.get(&rot_dst)
            {
                let mut stored_slot: Option<SlotId> = None;
                let mut reload_ii: Option<usize> = None;
                let mut reload_val: Option<ValueId> = None;
                let mut mask_and_ii: Option<usize> = None;
                let mut mask_and_val: Option<(ValueId, u8)> = None;
                let mut clean = true;
                for (mid_ii, mid) in bb.insts.iter().enumerate().take(cmp_ii).skip(rot_ii + 1) {
                    if fused_skip_insts.contains(&(bi, mid_ii)) {
                        continue;
                    }
                    match mid {
                        IrInst::ConstInt { .. } | IrInst::ConstBool { .. } => {}
                        IrInst::StoreLocal { slot, val, .. }
                            if *val == rot_dst && stored_slot.is_none() =>
                        {
                            stored_slot = Some(*slot);
                        }
                        IrInst::LoadLocal {
                            dst: ld_d, slot, ..
                        } if stored_slot == Some(*slot) => {
                            reload_ii = Some(mid_ii);
                            reload_val = Some(*ld_d);
                        }
                        IrInst::AddrGlobal { .. } => {}
                        IrInst::StorePtr {
                            addr,
                            val,
                            ty: IrType::Int(IntType::U8),
                            ..
                        } if (*val == rot_dst || reload_val == Some(*val))
                            && matches!(all_defs.get(addr), Some(IrInst::AddrGlobal { .. })) => {}
                        IrInst::BinOp {
                            dst: and_d,
                            op: IrBinOp::BitAnd,
                            ty: IrType::Int(IntType::U8),
                            lhs: al,
                            rhs: ar,
                            ..
                        } if mask_and_val.is_none() && count_val_uses(func, *and_d) == 1 => {
                            let is_rot_v = |v: ValueId| v == rot_dst || reload_val == Some(v);
                            let bit_mask = if is_rot_v(*al)
                                && let Some(&m) = fn_consts.get(ar)
                            {
                                Some(m as u8)
                            } else if is_rot_v(*ar)
                                && let Some(&m) = fn_consts.get(al)
                            {
                                Some(m as u8)
                            } else {
                                None
                            };
                            let want_mask = if is_right { 0x80u8 } else { 0x01u8 };
                            if bit_mask == Some(want_mask) {
                                mask_and_ii = Some(mid_ii);
                                mask_and_val = Some((*and_d, want_mask));
                            } else {
                                clean = false;
                                break;
                            }
                        }
                        _ => {
                            clean = false;
                            break;
                        }
                    }
                }
                if clean {
                    if let Some((and_d, _)) = mask_and_val {
                        let cmp_vs_zero = (*lhs == and_d && fn_consts.get(rhs) == Some(&0))
                            || (*rhs == and_d && fn_consts.get(lhs) == Some(&0));
                        if cmp_vs_zero {
                            let wc = match *op {
                                IrBinOp::Ne => Some(true),
                                IrBinOp::Eq => Some(false),
                                _ => None,
                            };
                            if let Some(wc) = wc {
                                rot_match = Some((wc, reload_ii, mask_and_ii));
                            }
                        }
                        break;
                    }
                    let is_cmp_var = |v: ValueId| v == rot_dst || reload_val == Some(v);
                    let (c_val, eff_op) = if is_cmp_var(*lhs)
                        && let Some(&c) = fn_consts.get(rhs)
                    {
                        (c, *op)
                    } else if is_cmp_var(*rhs)
                        && let Some(&c) = fn_consts.get(lhs)
                    {
                        let flipped = match *op {
                            IrBinOp::Lt => IrBinOp::Gt,
                            IrBinOp::Le => IrBinOp::Ge,
                            IrBinOp::Gt => IrBinOp::Lt,
                            IrBinOp::Ge => IrBinOp::Le,
                            other => other,
                        };
                        (c, flipped)
                    } else {
                        break;
                    };
                    let src_slot =
                        rot1_u8
                            .get(&rot_dst)
                            .and_then(|&(s, _)| match all_defs.get(&s) {
                                Some(IrInst::LoadLocal { slot, .. }) => Some(*slot),
                                _ => None,
                            });
                    let slot_is_one_bit = |s: SlotId| {
                        one_bit_slots.contains(&s) || (bi != 0 && one_bit_param_slots.contains(&s))
                    };
                    let is_one_bit = stored_slot.is_some_and(slot_is_one_bit)
                        || src_slot.is_some_and(slot_is_one_bit);
                    let want_carry = if is_right {
                        match (eff_op, c_val) {
                            (IrBinOp::Ge, 0x80) | (IrBinOp::Gt, 0x7F) => Some(true),
                            (IrBinOp::Lt, 0x80) | (IrBinOp::Le, 0x7F) => Some(false),
                            (IrBinOp::Eq, 0x80) if is_one_bit => Some(true),
                            (IrBinOp::Ne, 0x80) if is_one_bit => Some(false),
                            _ => None,
                        }
                    } else {
                        match (eff_op, c_val) {
                            (IrBinOp::Eq, 0x01) if is_one_bit => Some(true),
                            (IrBinOp::Ne, 0x01) if is_one_bit => Some(false),
                            _ => None,
                        }
                    };
                    if let Some(wc) = want_carry {
                        rot_match = Some((wc, reload_ii, None));
                    }
                }
                break;
            }
        }
        if let Some((wc, reload_ii, mask_and_ii)) = rot_match {
            carry_branch.insert(*dst, wc);
            if let Some(aii) = mask_and_ii {
                fused_skip_insts.insert((bi, aii));
            }
            if let Some(rii) = reload_ii
                && let Some(rd) = bb.insts[rii].dst()
                && count_val_uses(func, rd) == 1
            {
                fused_skip_insts.insert((bi, rii));
            }
        }
    }

    Rot1Fusions {
        rot1_u8,
        carry_branch,
    }
}

#[cfg(test)]
mod tests {
    use crate::CompileOptions;

    #[test]
    fn issue827_rot1_carry_branch_on_1bit_mask() {
        let src = r#"
volatile static mut GVRAM: [u8; 16000] @ 0xC000;

#[inline(never)]
pub fn step_const_init(addr0: u16, steps: u8) {
    let mut addr: u16 = addr0;
    let mut mask: u8 = 0x80u8;
    for _i in 0u8..steps {
        GVRAM[addr] = GVRAM[addr] ^ mask;
        mask = (mask >> 1u8) | (mask << 7u8);
        if mask == 0x80u8 {
            addr = addr +% 1u16;
        }
    }
}

pub fn main() {
    step_const_init(0u16, 10u8);
}
"#;
        let mut prog = aun_front::compile_str(0, src).unwrap();
        prog.opt_goal = aun_ir::OptGoal::Size;
        let out = crate::compile_z80_with_options(&prog, &[], CompileOptions::release()).unwrap();
        assert!(
            out.asm_listing.contains("rrca") && out.asm_listing.contains("jr nc,"),
            "expected rrca + jr nc:\n{}",
            out.asm_listing
        );
    }
}
