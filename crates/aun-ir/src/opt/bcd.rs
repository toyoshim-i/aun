use crate::*;
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum BcdBase {
    Local(SlotId),
    Global(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct BcdAddr {
    base: BcdBase,
    off: u16,
}

pub(super) fn bcd_addrs_disjoint(a: BcdAddr, a_len: u16, b: BcdAddr, b_len: u16) -> bool {
    a.base != b.base || a.off.saturating_add(a_len) <= b.off || b.off.saturating_add(b_len) <= a.off
}

pub(super) fn bcd_addrs_disjoint_or_identical(a: BcdAddr, b: BcdAddr, len: u16) -> bool {
    a == b || bcd_addrs_disjoint(a, len, b, len)
}

fn is_readonly_ptr_tree(
    blocks: &[BasicBlock],
    fn_names: &[String],
    root_v: ValueId,
    ignore_memcopy: Option<(usize, usize)>,
) -> bool {
    let mut tainted_vals: HashSet<ValueId> = HashSet::from([root_v]);
    let mut tainted_slots: HashSet<SlotId> = HashSet::new();
    loop {
        let mut grew = false;
        for bb in blocks {
            for inst in &bb.insts {
                match inst {
                    IrInst::Cast { dst, val, .. }
                    | IrInst::FieldAddr { dst, base: val, .. }
                    | IrInst::IndexAddr { dst, base: val, .. } => {
                        if tainted_vals.contains(val) && tainted_vals.insert(*dst) {
                            grew = true;
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add | IrBinOp::Sub,
                        lhs,
                        rhs,
                        ..
                    } => {
                        if (tainted_vals.contains(lhs) || tainted_vals.contains(rhs))
                            && tainted_vals.insert(*dst)
                        {
                            grew = true;
                        }
                    }
                    IrInst::StoreLocal { slot, val, .. } => {
                        if tainted_vals.contains(val) && tainted_slots.insert(*slot) {
                            grew = true;
                        }
                    }
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if tainted_slots.contains(slot) && tainted_vals.insert(*dst) {
                            grew = true;
                        }
                    }
                    _ => {}
                }
            }
        }
        if !grew {
            break;
        }
    }

    for (bi, bb) in blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if ignore_memcopy == Some((bi, ii)) {
                continue;
            }
            if let IrInst::AddrLocal { slot, .. } = inst
                && tainted_slots.contains(slot)
            {
                return false;
            }
            let mut uses_tainted = false;
            inst.for_each_use(|v| {
                if tainted_vals.contains(&v) {
                    uses_tainted = true;
                }
            });
            if !uses_tainted {
                continue;
            }
            let ok = match inst {
                IrInst::LoadPtr { .. }
                | IrInst::Cast { .. }
                | IrInst::FieldAddr { .. }
                | IrInst::IndexAddr { .. }
                | IrInst::StoreLocal { .. }
                | IrInst::BcdCompare { .. } => true,
                IrInst::BinOp {
                    op:
                        IrBinOp::Add
                        | IrBinOp::Sub
                        | IrBinOp::Eq
                        | IrBinOp::Ne
                        | IrBinOp::Lt
                        | IrBinOp::Le
                        | IrBinOp::Gt
                        | IrBinOp::Ge,
                    ..
                } => true,
                IrInst::MemCopy { dst_addr, .. } => !tainted_vals.contains(dst_addr),
                IrInst::Call { func: cid, .. } => {
                    let cname = fn_names
                        .get(*cid as usize)
                        .map(String::as_str)
                        .unwrap_or("");
                    cname.starts_with("__aun_bcd_digit_")
                        || (cname.starts_with("__aun_bcd_to_")
                            && !cname.starts_with("__aun_bcd_to_ascii_"))
                }
                _ => false,
            };
            if !ok {
                return false;
            }
        }
        if let Terminator::Return(Some(v)) = bb.term
            && tainted_vals.contains(&v)
        {
            return false;
        }
    }
    true
}

/// Elides single-use `MemCopy` operand snapshots into temporary local slots (`__bcd_result`)
/// when the source address cannot be modified before the consuming BCD operation and the
/// operation's destination is proven either disjoint from or identical to the source (#126).
pub fn elide_bcd_operand_snapshots(program: &mut IrProgram) -> bool {
    let fn_names: Vec<String> = program.functions.iter().map(|f| f.name.clone()).collect();
    let mut any_changed = false;

    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }
        loop {
            let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
            let mut slot_addr_cnt: HashMap<SlotId, usize> = HashMap::new();
            let mut slot_scalar_access: HashSet<SlotId> = HashSet::new();
            let mut val_addr: HashMap<ValueId, BcdAddr> = HashMap::new();
            let mut val_base: HashMap<ValueId, BcdBase> = HashMap::new();

            for bb in &func.blocks {
                for inst in &bb.insts {
                    inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
                    match inst {
                        IrInst::AddrLocal { dst, slot } => {
                            *slot_addr_cnt.entry(*slot).or_insert(0) += 1;
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Local(*slot),
                                    off: 0,
                                },
                            );
                            val_base.insert(*dst, BcdBase::Local(*slot));
                        }
                        IrInst::AddrGlobal { dst, global } => {
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Global(*global),
                                    off: 0,
                                },
                            );
                            val_base.insert(*dst, BcdBase::Global(*global));
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&ba) = val_addr.get(base) {
                                val_addr.insert(
                                    *dst,
                                    BcdAddr {
                                        base: ba.base,
                                        off: ba.off.saturating_add(*byte_offset),
                                    },
                                );
                            }
                            if let Some(&b) = val_base.get(base) {
                                val_base.insert(*dst, b);
                            }
                        }
                        IrInst::IndexAddr { dst, base, .. } => {
                            if let Some(&b) = val_base.get(base) {
                                val_base.insert(*dst, b);
                            }
                        }
                        IrInst::Cast { dst, val, .. } => {
                            if let Some(&ba) = val_addr.get(val) {
                                val_addr.insert(*dst, ba);
                            }
                            if let Some(&b) = val_base.get(val) {
                                val_base.insert(*dst, b);
                            }
                        }
                        IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } => {
                            slot_scalar_access.insert(*slot);
                        }
                        _ => {}
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        *val_uses.entry(v).or_insert(0) += 1;
                    }
                    _ => {}
                }
            }

            // Precompute whether any instruction in `func` might write to a given BcdBase
            // (used to elide read-only multi-use BCD snapshots such as `digits_lsd()`).
            let mut has_unknown_write = false;
            let mut written_bases: HashSet<BcdBase> = HashSet::new();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    match inst {
                        IrInst::StoreLocal { slot, .. } => {
                            written_bases.insert(BcdBase::Local(*slot));
                        }
                        IrInst::StorePtr { addr, .. }
                        | IrInst::MemSet { dst_addr: addr, .. }
                        | IrInst::MemFill { dst_addr: addr, .. }
                        | IrInst::BcdFromInt { out: addr, .. }
                        | IrInst::BcdRight { out: addr, .. }
                        | IrInst::BcdChain { out: addr, .. }
                        | IrInst::BcdChainConst { out: addr, .. } => {
                            if let Some(&b) = val_base.get(addr) {
                                written_bases.insert(b);
                            } else {
                                has_unknown_write = true;
                            }
                        }
                        IrInst::MemCopy { dst_addr, .. } => {
                            if let Some(&b) = val_base.get(dst_addr) {
                                written_bases.insert(b);
                            } else {
                                has_unknown_write = true;
                            }
                        }
                        IrInst::Call { func: cid, .. } => {
                            let cname = fn_names
                                .get(*cid as usize)
                                .map(String::as_str)
                                .unwrap_or("");
                            let read_only_bcd = cname.starts_with("__aun_bcd_digit_")
                                || (cname.starts_with("__aun_bcd_to_")
                                    && !cname.starts_with("__aun_bcd_to_ascii_"));
                            if !read_only_bcd {
                                has_unknown_write = true;
                            }
                        }
                        IrInst::ExternCall { .. }
                        | IrInst::CallIndirect { .. }
                        | IrInst::StateDispatch { .. }
                        | IrInst::StateTransition { .. }
                        | IrInst::InlineAsm { .. } => {
                            has_unknown_write = true;
                        }
                        _ => {}
                    }
                }
            }

            let mut changed_round = false;
            for bi in 0..func.blocks.len() {
                let mut rewrite_all: Option<(usize, ValueId, ValueId)> = None;
                let mut rewrite: Option<(usize, usize, ValueId, ValueId)> = None;
                {
                    let bb = &func.blocks[bi];
                    for i in 0..bb.insts.len() {
                        let IrInst::MemCopy {
                            dst_addr,
                            src_addr,
                            len,
                        } = bb.insts[i]
                        else {
                            continue;
                        };
                        let Some(&BcdAddr {
                            base: BcdBase::Local(tmp_slot),
                            off: 0,
                        }) = val_addr.get(&dst_addr)
                        else {
                            continue;
                        };
                        let dst_use_cnt = val_uses.get(&dst_addr).copied().unwrap_or(0);
                        if (tmp_slot as usize) < func.param_count
                            || slot_scalar_access.contains(&tmp_slot)
                            || slot_addr_cnt.get(&tmp_slot).copied().unwrap_or(0) != 1
                            || dst_use_cnt < 2
                        {
                            continue;
                        }
                        let Some(&src_ba) = val_addr.get(&src_addr) else {
                            continue;
                        };
                        // Read-only snapshot elision (e.g. `digits_msd_padded()`, `digits_lsd()`,
                        // `digits_msd()`): if `src_ba.base` cannot be modified anywhere in `func`
                        // and every other use of `dst_addr` is provably read-only, read `src_addr`
                        // directly in place (#247).
                        let src_immutable = !written_bases.contains(&src_ba.base)
                            && match src_ba.base {
                                BcdBase::Global(_) => !has_unknown_write,
                                BcdBase::Local(src_slot) => {
                                    !has_unknown_write
                                        || (slot_addr_cnt.get(&src_slot).copied().unwrap_or(0) == 1
                                            && val_uses.get(&src_addr).copied().unwrap_or(0) == 1)
                                }
                            };
                        let used_before_copy = bb.insts[..i].iter().any(|inst| {
                            let mut found = false;
                            inst.for_each_use(|v| {
                                if v == dst_addr {
                                    found = true;
                                }
                            });
                            found
                        });
                        if src_immutable
                            && !used_before_copy
                            && is_readonly_ptr_tree(
                                &func.blocks,
                                &fn_names,
                                dst_addr,
                                Some((bi, i)),
                            )
                        {
                            rewrite_all = Some((i, dst_addr, src_addr));
                            break;
                        }
                        if dst_use_cnt != 2 {
                            continue;
                        }
                        // Find the single remaining use of `dst_addr` in this block (directly or via 1 Cast).
                        let mut direct_use: Option<usize> = None;
                        for j in (i + 1)..bb.insts.len() {
                            let mut uses_dst = false;
                            bb.insts[j].for_each_use(|v| {
                                if v == dst_addr {
                                    uses_dst = true;
                                }
                            });
                            if uses_dst {
                                direct_use = Some(j);
                                break;
                            }
                        }
                        let Some(use_idx) = direct_use else {
                            continue;
                        };
                        let (rewrite_idx, consumer_idx, consumer_v) =
                            if let IrInst::Cast {
                                dst: ptr_v, val, ..
                            } = bb.insts[use_idx]
                                && val == dst_addr
                                && val_uses.get(&ptr_v).copied().unwrap_or(0) == 1
                            {
                                let mut ptr_use: Option<usize> = None;
                                for j in (use_idx + 1)..bb.insts.len() {
                                    let mut uses_ptr = false;
                                    bb.insts[j].for_each_use(|v| {
                                        if v == ptr_v {
                                            uses_ptr = true;
                                        }
                                    });
                                    if uses_ptr {
                                        ptr_use = Some(j);
                                        break;
                                    }
                                }
                                let Some(ci) = ptr_use else {
                                    continue;
                                };
                                (use_idx, ci, ptr_v)
                            } else {
                                (use_idx, use_idx, dst_addr)
                            };

                        // Ensure nothing in `(i + 1)..consumer_idx` can modify `src_ba`.
                        let mut clobbered = false;
                        for inst in &bb.insts[(i + 1)..consumer_idx] {
                            match inst {
                                IrInst::ConstInt { .. }
                                | IrInst::ConstBool { .. }
                                | IrInst::AddrLocal { .. }
                                | IrInst::AddrGlobal { .. }
                                | IrInst::FieldAddr { .. }
                                | IrInst::IndexAddr { .. }
                                | IrInst::Cast { .. }
                                | IrInst::FixedInt { .. }
                                | IrInst::LoadLocal { .. }
                                | IrInst::LoadPtr { .. }
                                | IrInst::BinOp { .. }
                                | IrInst::UnOp { .. }
                                | IrInst::BcdCompare { .. }
                                | IrInst::Assert { .. }
                                | IrInst::Check { .. } => {}
                                IrInst::StoreLocal { slot, .. } => {
                                    if src_ba.base == BcdBase::Local(*slot) {
                                        clobbered = true;
                                        break;
                                    }
                                }
                                IrInst::StorePtr { addr, ty, .. } => {
                                    let wlen = match ty {
                                        IrType::Bool | IrType::Int(IntType::U8 | IntType::I8) => 1,
                                        IrType::Int(IntType::U16 | IntType::I16) => 2,
                                        IrType::Int(IntType::U32 | IntType::I32) => 4,
                                        _ => u16::MAX,
                                    };
                                    if wlen == u16::MAX
                                        || !val_addr.get(addr).is_some_and(|&d2_ba| {
                                            bcd_addrs_disjoint(d2_ba, wlen, src_ba, len)
                                        })
                                    {
                                        clobbered = true;
                                        break;
                                    }
                                }
                                IrInst::MemCopy {
                                    dst_addr: d2,
                                    len: len2,
                                    ..
                                } => {
                                    if !val_addr.get(d2).is_some_and(|&d2_ba| {
                                        bcd_addrs_disjoint(d2_ba, *len2, src_ba, len)
                                    }) {
                                        clobbered = true;
                                        break;
                                    }
                                }
                                IrInst::BcdFromInt { out, digits, .. }
                                | IrInst::BcdRight { out, digits, .. }
                                | IrInst::BcdChain { out, digits, .. }
                                | IrInst::BcdChainConst { out, digits, .. } => {
                                    let dlen = u16::from(digits.div_ceil(2));
                                    if !val_addr.get(out).is_some_and(|&d2_ba| {
                                        bcd_addrs_disjoint(d2_ba, dlen, src_ba, len)
                                    }) {
                                        clobbered = true;
                                        break;
                                    }
                                }
                                _ => {
                                    clobbered = true;
                                    break;
                                }
                            }
                        }
                        if clobbered {
                            continue;
                        }

                        // Verify the consuming operation can safely read `src_ba` in place.
                        let safe_consumer = match &bb.insts[consumer_idx] {
                            IrInst::MemCopy {
                                dst_addr: c_dst,
                                src_addr: c_src,
                                len: c_len,
                            } => {
                                *c_src == consumer_v
                                    && *c_dst != consumer_v
                                    && *c_len == len
                                    && val_addr.get(c_dst).is_some_and(|&out_ba| {
                                        bcd_addrs_disjoint(out_ba, *c_len, src_ba, len)
                                    })
                            }
                            IrInst::BcdCompare { lhs, rhs, .. } => {
                                *lhs == consumer_v || *rhs == consumer_v
                            }
                            IrInst::BcdRight { out, val, .. } => {
                                *val == consumer_v
                                    && *out != consumer_v
                                    && val_addr.get(out).is_some_and(|&out_ba| {
                                        bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                    })
                            }
                            IrInst::BcdChain { out, lhs, rhs, .. } => {
                                (*lhs == consumer_v || *rhs == consumer_v)
                                    && *out != consumer_v
                                    && val_addr.get(out).is_some_and(|&out_ba| {
                                        bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                    })
                            }
                            IrInst::BcdChainConst { out, lhs, .. } => {
                                *lhs == consumer_v
                                    && *out != consumer_v
                                    && val_addr.get(out).is_some_and(|&out_ba| {
                                        bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                    })
                            }
                            IrInst::Call {
                                func: cid, args, ..
                            } => {
                                let cname = fn_names
                                    .get(*cid as usize)
                                    .map(String::as_str)
                                    .unwrap_or("");
                                let is_bcd_add_sub = cname.starts_with("__aun_bcd_add_")
                                    || cname.starts_with("__aun_bcd_sub_");
                                let is_bcd_to_int = cname.starts_with("__aun_bcd_to_")
                                    && !cname.starts_with("__aun_bcd_to_ascii_");
                                let is_bcd_to_ascii = cname.starts_with("__aun_bcd_to_ascii_");
                                let is_bcd_read_only =
                                    is_bcd_to_int || cname.starts_with("__aun_bcd_digit_");
                                (is_bcd_read_only && !args.is_empty() && args[0] == consumer_v)
                                    || (is_bcd_to_ascii
                                        && args.len() >= 2
                                        && args[0] == consumer_v
                                        && args[1] != consumer_v
                                        && val_addr.get(&args[1]).is_some_and(|&out_ba| {
                                            bcd_addrs_disjoint(
                                                out_ba,
                                                len.saturating_mul(2),
                                                src_ba,
                                                len,
                                            )
                                        }))
                                    || (is_bcd_add_sub
                                        && args.len() >= 3
                                        && args[0] != consumer_v
                                        && args[1..].contains(&consumer_v)
                                        && val_addr.get(&args[0]).is_some_and(|&out_ba| {
                                            bcd_addrs_disjoint_or_identical(out_ba, src_ba, len)
                                        }))
                            }
                            _ => false,
                        };
                        if safe_consumer {
                            rewrite = Some((i, rewrite_idx, dst_addr, src_addr));
                            break;
                        }
                    }
                }
                if let Some((mc_idx, old_v, new_v)) = rewrite_all {
                    func.blocks[bi].insts.remove(mc_idx);
                    for blk in &mut func.blocks {
                        for inst in &mut blk.insts {
                            inst.for_each_use_mut(|v| {
                                if *v == old_v {
                                    *v = new_v;
                                }
                            });
                        }
                    }
                    changed_round = true;
                    any_changed = true;
                } else if let Some((mc_idx, rw_idx, old_v, new_v)) = rewrite {
                    func.blocks[bi].insts[rw_idx].for_each_use_mut(|v| {
                        if *v == old_v {
                            *v = new_v;
                        }
                    });
                    func.blocks[bi].insts.remove(mc_idx);
                    changed_round = true;
                    any_changed = true;
                }
            }
            if !changed_round {
                break;
            }
        }
    }
    any_changed
}

/// Shared-IR follow-up optimizations for BCD add/sub chains (#120):
/// 1. Proven direct destinations for checked-syntax `a + b`, `a - b`, `+=`, `-=` once
///    `retain_checks` has stripped overflow checks (preserving staging whenever a check
///    remains so trapped writes never clobber the destination).
/// 2. Proven small constant updates (`1..=99`, especially `+% 1` / `-% 1`) lowered to
///    `IrInst::BcdChainConst` with proven `in_place` flag, eliminating literal RAM setup.
pub fn optimize_bcd_chains(program: &mut IrProgram) -> bool {
    let mut bcd_helpers: HashMap<u32, (bool, u8, bool, bool)> = HashMap::new();
    for (fid, f) in program.functions.iter().enumerate() {
        let rest = if let Some(r) = f.name.strip_prefix("__aun_bcd_add_") {
            (false, r)
        } else if let Some(r) = f.name.strip_prefix("__aun_bcd_sub_") {
            (true, r)
        } else {
            continue;
        };
        let Some((d_str, mode_str)) = rest.1.split_once('_') else {
            continue;
        };
        let Ok(digits) = d_str.parse::<u8>() else {
            continue;
        };
        if !(1..=16).contains(&digits) {
            continue;
        }
        let is_trap_free = !f.blocks.iter().any(|bb| {
            bb.insts
                .iter()
                .any(|i| matches!(i, IrInst::Check { .. } | IrInst::Panic { .. }))
        });
        let can_const_chain = mode_str == "wrap" || (mode_str == "checked" && is_trap_free);
        bcd_helpers.insert(fid as u32, (rest.0, digits, is_trap_free, can_const_chain));
    }
    if bcd_helpers.is_empty() {
        return false;
    }

    let rom_const_globals: HashMap<u32, Vec<u8>> = program
        .globals
        .iter()
        .enumerate()
        .filter(|(_, g)| g.in_rom && !g.mutable && !g.init.is_empty())
        .map(|(gid, g)| (gid as u32, g.init.clone()))
        .collect();

    let mut any_changed = false;

    for func in &mut program.functions {
        if func.blocks.is_empty() {
            continue;
        }

        // Subpass 1: Elide staging temporary (`__bcd_result`) on trap-free BCD add/sub calls.
        loop {
            let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
            let mut slot_addr_cnt: HashMap<SlotId, usize> = HashMap::new();
            let mut slot_scalar_access: HashSet<SlotId> = HashSet::new();
            let mut val_addr: HashMap<ValueId, BcdAddr> = HashMap::new();
            let mut cast_src: HashMap<ValueId, ValueId> = HashMap::new();
            let mut def_bb: HashMap<ValueId, (usize, usize)> = HashMap::new();

            for (bi, bb) in func.blocks.iter().enumerate() {
                for (ii, inst) in bb.insts.iter().enumerate() {
                    if let Some(d) = inst.dst() {
                        def_bb.insert(d, (bi, ii));
                    }
                    inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
                    match inst {
                        IrInst::AddrLocal { dst, slot } => {
                            *slot_addr_cnt.entry(*slot).or_insert(0) += 1;
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Local(*slot),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::AddrGlobal { dst, global } => {
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Global(*global),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&ba) = val_addr.get(base) {
                                val_addr.insert(
                                    *dst,
                                    BcdAddr {
                                        base: ba.base,
                                        off: ba.off.wrapping_add(*byte_offset),
                                    },
                                );
                            }
                        }
                        IrInst::Cast { dst, val, .. } => {
                            cast_src.insert(*dst, *val);
                            if let Some(&ba) = val_addr.get(val) {
                                val_addr.insert(*dst, ba);
                            }
                        }
                        IrInst::LoadLocal { slot, .. } | IrInst::StoreLocal { slot, .. } => {
                            slot_scalar_access.insert(*slot);
                        }
                        _ => {}
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        *val_uses.entry(v).or_insert(0) += 1;
                    }
                    _ => {}
                }
            }

            let mut changed_round = false;
            for (bi, bb) in func.blocks.iter_mut().enumerate() {
                let mut plan: Option<(usize, usize, ValueId, u8)> = None;
                for ci in 0..bb.insts.len() {
                    let IrInst::Call {
                        dst: None,
                        func: cid,
                        ref args,
                    } = bb.insts[ci]
                    else {
                        continue;
                    };
                    let Some(&(_, digits, is_trap_free, _)) = bcd_helpers.get(&cid) else {
                        continue;
                    };
                    if !is_trap_free || args.len() < 3 {
                        continue;
                    }
                    let (out_ptr, lhs_ptr, rhs_ptr) = (args[0], args[1], args[2]);
                    let bytes = u16::from(digits.div_ceil(2));
                    if val_uses.get(&out_ptr).copied().unwrap_or(0) != 1 {
                        continue;
                    }
                    let Some(&tmp_addr) = cast_src.get(&out_ptr) else {
                        continue;
                    };
                    let Some(&BcdAddr {
                        base: BcdBase::Local(tmp_slot),
                        off: 0,
                    }) = val_addr.get(&tmp_addr)
                    else {
                        continue;
                    };
                    if (tmp_slot as usize) < func.param_count
                        || slot_scalar_access.contains(&tmp_slot)
                        || slot_addr_cnt.get(&tmp_slot).copied().unwrap_or(0) != 1
                        || val_uses.get(&tmp_addr).copied().unwrap_or(0) != 2
                    {
                        continue;
                    }
                    // Find the following MemCopy { dst_addr: final_dst, src_addr: tmp_addr, len: bytes }.
                    let mut found_mc: Option<(usize, ValueId)> = None;
                    let mut blocked = false;
                    for j in (ci + 1)..bb.insts.len() {
                        match bb.insts[j] {
                            IrInst::MemCopy {
                                dst_addr,
                                src_addr,
                                len,
                            } if src_addr == tmp_addr && len == bytes => {
                                found_mc = Some((j, dst_addr));
                                break;
                            }
                            IrInst::ConstInt { .. }
                            | IrInst::ConstBool { .. }
                            | IrInst::AddrLocal { .. }
                            | IrInst::AddrGlobal { .. }
                            | IrInst::FieldAddr { .. }
                            | IrInst::Cast { .. }
                            | IrInst::LoadLocal { .. } => {}
                            _ => {
                                blocked = true;
                                break;
                            }
                        }
                    }
                    let Some((mc_idx, final_dst)) = found_mc else {
                        continue;
                    };
                    if blocked || final_dst == tmp_addr {
                        continue;
                    }
                    // Ensure `final_dst` is already available before `ci`.
                    if let Some(&(dbi, dii)) = def_bb.get(&final_dst)
                        && dbi == bi
                        && dii > ci
                    {
                        continue;
                    }
                    let lhs_raw = cast_src.get(&lhs_ptr).copied().unwrap_or(lhs_ptr);
                    let rhs_raw = cast_src.get(&rhs_ptr).copied().unwrap_or(rhs_ptr);
                    let safe_against = |op_raw: ValueId| -> bool {
                        if final_dst == op_raw {
                            return true;
                        }
                        matches!(
                            (val_addr.get(&final_dst), val_addr.get(&op_raw)),
                            (Some(&dba), Some(&oba))
                                if bcd_addrs_disjoint_or_identical(dba, oba, bytes)
                        )
                    };
                    if safe_against(lhs_raw) && safe_against(rhs_raw) {
                        plan = Some((ci, mc_idx, final_dst, digits));
                        break;
                    }
                }
                if let Some((ci, mc_idx, final_dst, digits)) = plan {
                    let new_out_ptr = func.next_val;
                    func.next_val += 1;
                    bb.insts.remove(mc_idx);
                    if let IrInst::Call { ref mut args, .. } = bb.insts[ci] {
                        args[0] = new_out_ptr;
                    }
                    bb.insts.insert(
                        ci,
                        IrInst::Cast {
                            dst: new_out_ptr,
                            val: final_dst,
                            from_ty: IrType::Ref {
                                mutable: false,
                                inner: Box::new(IrType::Bcd { digits }),
                            },
                            to_ty: IrType::Int(IntType::U16),
                        },
                    );
                    changed_round = true;
                    any_changed = true;
                }
            }
            if !changed_round {
                break;
            }
        }

        // Subpass 2: Lower small constant updates (`1..=99`) on wrap / trap-free checked
        // BCD add/sub calls into `IrInst::BcdChainConst` and delete dead literal stores.
        loop {
            let mut val_uses: HashMap<ValueId, usize> = HashMap::new();
            let mut slot_addr_cnt: HashMap<SlotId, usize> = HashMap::new();
            let mut val_addr: HashMap<ValueId, BcdAddr> = HashMap::new();
            let mut cast_src: HashMap<ValueId, ValueId> = HashMap::new();
            let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
            for bb in &func.blocks {
                for inst in &bb.insts {
                    inst.for_each_use(|v| *val_uses.entry(v).or_insert(0) += 1);
                    match inst {
                        IrInst::ConstInt { dst, val, .. } => {
                            const_ints.insert(*dst, *val);
                        }
                        IrInst::AddrLocal { dst, slot } => {
                            *slot_addr_cnt.entry(*slot).or_insert(0) += 1;
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Local(*slot),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::AddrGlobal { dst, global } => {
                            val_addr.insert(
                                *dst,
                                BcdAddr {
                                    base: BcdBase::Global(*global),
                                    off: 0,
                                },
                            );
                        }
                        IrInst::FieldAddr {
                            dst,
                            base,
                            byte_offset,
                        } => {
                            if let Some(&ba) = val_addr.get(base) {
                                val_addr.insert(
                                    *dst,
                                    BcdAddr {
                                        base: ba.base,
                                        off: ba.off.wrapping_add(*byte_offset),
                                    },
                                );
                            }
                        }
                        IrInst::Cast { dst, val, .. } => {
                            cast_src.insert(*dst, *val);
                            if let Some(&ba) = val_addr.get(val) {
                                val_addr.insert(*dst, ba);
                            }
                        }
                        _ => {}
                    }
                }
                match bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        *val_uses.entry(v).or_insert(0) += 1;
                    }
                    _ => {}
                }
            }

            let mut changed_round = false;
            for bb in &mut func.blocks {
                // Track constant byte stores into single-address local literals within this block.
                let mut local_const_bytes: HashMap<SlotId, HashMap<u16, (u8, usize)>> =
                    HashMap::new();
                let mut local_tainted: HashSet<SlotId> = HashSet::new();
                let mut plan: Option<(usize, IrInst, Vec<usize>)> = None;

                for (ci, inst) in bb.insts.iter().enumerate() {
                    match inst {
                        IrInst::StorePtr {
                            addr,
                            val,
                            ty: IrType::Int(IntType::U8),
                            volatile: false,
                        } => {
                            if let Some(&BcdAddr {
                                base: BcdBase::Local(slot),
                                off,
                            }) = val_addr.get(addr)
                            {
                                if let Some(&c) = const_ints.get(val) {
                                    local_const_bytes
                                        .entry(slot)
                                        .or_default()
                                        .insert(off, ((c & 0xFF) as u8, ci));
                                } else {
                                    local_tainted.insert(slot);
                                }
                            }
                        }
                        IrInst::StorePtr { addr, .. }
                        | IrInst::MemSet { dst_addr: addr, .. }
                        | IrInst::MemFill { dst_addr: addr, .. }
                        | IrInst::MemCopy { dst_addr: addr, .. }
                        | IrInst::BcdFromInt { out: addr, .. }
                        | IrInst::BcdRight { out: addr, .. }
                        | IrInst::BcdChain { out: addr, .. }
                        | IrInst::BcdChainConst { out: addr, .. } => {
                            if let Some(&BcdAddr {
                                base: BcdBase::Local(slot),
                                ..
                            }) = val_addr.get(addr)
                            {
                                local_tainted.insert(slot);
                            }
                        }
                        IrInst::Call {
                            dst: None,
                            func: cid,
                            args,
                        } => {
                            let Some(&(is_sub, digits, _, can_const_chain)) = bcd_helpers.get(cid)
                            else {
                                // Unknown call could write through escaped pointers, though
                                // single-use local literals are not escaped.
                                continue;
                            };
                            if !can_const_chain || args.len() < 3 {
                                continue;
                            }
                            let (out_ptr, lhs_ptr, rhs_ptr) = (args[0], args[1], args[2]);
                            let bytes = usize::from(digits.div_ceil(2));
                            let out_raw = cast_src.get(&out_ptr).copied().unwrap_or(out_ptr);
                            let lhs_raw = cast_src.get(&lhs_ptr).copied().unwrap_or(lhs_ptr);
                            let rhs_raw = cast_src.get(&rhs_ptr).copied().unwrap_or(rhs_ptr);

                            let mut proven_bytes: Option<(Vec<u8>, Option<SlotId>)> = None;
                            if let Some(&BcdAddr {
                                base: BcdBase::Global(gid),
                                off: 0,
                            }) = val_addr.get(&rhs_raw)
                                && let Some(init) = rom_const_globals.get(&gid)
                                && init.len() == bytes
                            {
                                proven_bytes = Some((init.clone(), None));
                            } else if let Some(&BcdAddr {
                                base: BcdBase::Local(lslot),
                                off: 0,
                            }) = val_addr.get(&rhs_raw)
                                && (lslot as usize) >= func.param_count
                                && slot_addr_cnt.get(&lslot).copied().unwrap_or(0) == 1
                                && !local_tainted.contains(&lslot)
                                && let Some(bmap) = local_const_bytes.get(&lslot)
                                && bmap.len() == bytes
                                && (0..bytes).all(|k| bmap.contains_key(&(k as u16)))
                            {
                                let bv: Vec<u8> = (0..bytes).map(|k| bmap[&(k as u16)].0).collect();
                                proven_bytes = Some((bv, Some(lslot)));
                            }

                            let Some((rhs_bytes, dead_lit_slot)) = proven_bytes else {
                                continue;
                            };
                            if rhs_bytes[0] == 0 || !rhs_bytes[1..].iter().all(|&b| b == 0) {
                                continue;
                            }
                            let in_place = out_raw == lhs_raw
                                || (val_addr.contains_key(&out_raw)
                                    && val_addr.get(&out_raw) == val_addr.get(&lhs_raw));
                            let mut dead_stores = Vec::new();
                            if let Some(lslot) = dead_lit_slot
                                && val_uses.get(&rhs_ptr).copied().unwrap_or(0) == 1
                            {
                                // Only delete literal stores if no other instruction in `func`
                                // reads `lslot` (i.e. `rhs_raw` is only used by its own
                                // FieldAddr/StorePtrs and the single Cast `rhs_ptr`).
                                let bmap = &local_const_bytes[&lslot];
                                let expected_uses = bytes + 1; // 1 StorePtr at off=0 + (bytes-1) FieldAddrs + 1 Cast
                                if val_uses.get(&rhs_raw).copied().unwrap_or(0) == expected_uses {
                                    dead_stores.extend(bmap.values().map(|&(_, si)| si));
                                    dead_stores.sort_unstable();
                                }
                            }
                            plan = Some((
                                ci,
                                IrInst::BcdChainConst {
                                    dst: None,
                                    out: out_ptr,
                                    lhs: lhs_ptr,
                                    imm0: rhs_bytes[0],
                                    digits,
                                    subtract: is_sub,
                                    in_place,
                                },
                                dead_stores,
                            ));
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some((ci, new_inst, dead_stores)) = plan {
                    bb.insts[ci] = new_inst;
                    for si in dead_stores.into_iter().rev() {
                        bb.insts.remove(si);
                    }
                    changed_round = true;
                    any_changed = true;
                }
            }
            if !changed_round {
                break;
            }
        }
    }
    any_changed
}
