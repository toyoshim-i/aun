//! Target-parameterizable MIR pre-codegen passes (sibling indexed-address
//! displacement coalescing, div/rem colocation, multi-use SSA slot promotion,
//! and cross-block local-load rematerialization).

use super::remove_dead_pure_insts;
use crate::cfg::Cfg;
use crate::*;
use std::collections::{HashMap, HashSet};

/// Coalesces non-loop `IndexAddr`s over sibling array fields of the same static global
/// sharing an immutable index slot and element size whose field offsets fit within
/// `max_disp_limit` into a single base pointer local.
///
/// When `preserve_distinct_lens` is `true` (debug/bounds-checked builds), sites are only
/// coalesced when they share the exact same array `len`, preserving per-array bounds checks.
pub fn coalesce_sibling_static_index_addrs(func: &mut IrFunction) -> bool {
    coalesce_sibling_static_index_addrs_with_policy(func, 127, false)
}

pub fn coalesce_sibling_static_index_addrs_with_policy(
    func: &mut IrFunction,
    max_disp_limit: u16,
    preserve_distinct_lens: bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let mut in_loop: HashSet<BlockId> = HashSet::new();
    for lp in cfg.natural_loops() {
        in_loop.extend(lp.body.iter().copied());
    }
    let escaped = func.escaped_locals();
    let mut store_counts = vec![0usize; func.locals.len()];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::StoreLocal { slot, .. } = inst
                && (*slot as usize) < store_counts.len()
            {
                store_counts[*slot as usize] += 1;
            }
        }
    }

    let mut addr_global_of: HashMap<ValueId, u32> = HashMap::new();
    let mut field_addr_of: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    let mut val_idx_slot: HashMap<ValueId, SlotId> = HashMap::new();
    for &bi in cfg.rpo_indices() {
        for inst in &func.blocks[bi].insts {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    addr_global_of.insert(*dst, *global);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    field_addr_of.insert(*dst, (*base, *byte_offset));
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if (*slot as usize) < store_counts.len()
                        && store_counts[*slot as usize] == 0
                        && ((*slot as usize) >= escaped.len() || !escaped[*slot as usize])
                        && matches!(ty, IrType::Int(IntType::U8 | IntType::U16)) =>
                {
                    val_idx_slot.insert(*dst, *slot);
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                } => {
                    if let Some(&s) = val_idx_slot.get(val) {
                        val_idx_slot.insert(*dst, s);
                    }
                }
                _ => {}
            }
        }
    }

    let global_offset_of = |mut v: ValueId| -> Option<(u32, u16)> {
        let mut off = 0u16;
        loop {
            if let Some(&gid) = addr_global_of.get(&v) {
                return Some((gid, off));
            }
            if let Some(&(inner, foff)) = field_addr_of.get(&v) {
                off = off.checked_add(foff)?;
                v = inner;
            } else {
                return None;
            }
        }
    };

    #[derive(Clone)]
    struct SibSite {
        bid: BlockId,
        bi: usize,
        ii: usize,
        dst: ValueId,
        off: u16,
        len: u32,
        site_id: u16,
    }
    let mut buckets: std::collections::BTreeMap<(u32, SlotId, u16, u32), Vec<SibSite>> =
        std::collections::BTreeMap::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        if in_loop.contains(&bb.id) {
            continue;
        }
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                site_id,
            } = inst
                && *elem_size >= 1
                && let Some((gid, off)) = global_offset_of(*base)
                && let Some(&idx_slot) = val_idx_slot.get(index)
            {
                let len_key = if preserve_distinct_lens { *len } else { 0 };
                buckets
                    .entry((gid, idx_slot, *elem_size, len_key))
                    .or_default()
                    .push(SibSite {
                        bid: bb.id,
                        bi,
                        ii,
                        dst: *dst,
                        off,
                        len: *len,
                        site_id: *site_id,
                    });
            }
        }
    }

    let u16t = IrType::Int(IntType::U16);
    let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    // Planned per-block rewrites: (bi, ii, replacement_insts) and insertions before an anchor.
    let mut rewrites: HashMap<usize, Vec<(usize, Vec<IrInst>)>> = HashMap::new();
    let mut any_changed = false;

    for ((gid, idx_slot, elem_size, _len_key), sites) in buckets {
        // Distinct offsets in this bucket.
        let mut distinct_offs: Vec<u16> = sites.iter().map(|s| s.off).collect();
        distinct_offs.sort_unstable();
        distinct_offs.dedup();
        if distinct_offs.len() < 2 {
            continue;
        }
        let max_disp = max_disp_limit.saturating_sub(elem_size.saturating_sub(1));
        let mut clusters: Vec<(u16, Vec<u16>)> = Vec::new();
        for off in distinct_offs {
            if let Some((anchor_off, offs)) = clusters.last_mut()
                && off - *anchor_off <= max_disp
            {
                offs.push(off);
            } else {
                clusters.push((off, vec![off]));
            }
        }
        for (anchor_off, offs) in clusters {
            if offs.len() < 2 {
                continue;
            }
            let csites: Vec<&SibSite> = sites.iter().filter(|s| offs.contains(&s.off)).collect();
            // Pick the earliest site in RPO whose block dominates all sites in the cluster.
            let Some(dom_site) = csites
                .iter()
                .find(|cand| {
                    csites
                        .iter()
                        .all(|other| cfg.dominates(cand.bid, other.bid))
                })
                .copied()
            else {
                continue;
            };
            // Among sites in `dom_site.bid`, anchor at the earliest instruction index.
            let anchor_site = csites
                .iter()
                .filter(|s| s.bid == dom_site.bid)
                .min_by_key(|s| s.ii)
                .copied()
                .unwrap();

            let ptr_slot = next_slot;
            next_slot += 1;
            func.locals.push(LocalSlot {
                id: ptr_slot,
                name: format!("__sib_ptr_{ptr_slot}"),
                ty: u16t.clone(),
                mutable: true,
            });
            let idx_ty = func.locals[idx_slot as usize].ty.clone();

            for s in &csites {
                let mut repl = Vec::new();
                if s.bi == anchor_site.bi && s.ii == anchor_site.ii {
                    let ga = alloc_val();
                    repl.push(IrInst::AddrGlobal {
                        dst: ga,
                        global: gid,
                    });
                    let base_v = if anchor_off == 0 {
                        ga
                    } else {
                        let fa = alloc_val();
                        repl.push(IrInst::FieldAddr {
                            dst: fa,
                            base: ga,
                            byte_offset: anchor_off,
                        });
                        fa
                    };
                    let iv = alloc_val();
                    repl.push(IrInst::LoadLocal {
                        dst: iv,
                        slot: idx_slot,
                        ty: idx_ty.clone(),
                    });
                    let pv = alloc_val();
                    repl.push(IrInst::IndexAddr {
                        dst: pv,
                        base: base_v,
                        index: iv,
                        elem_size,
                        len: s.len,
                        site_id: s.site_id,
                    });
                    repl.push(IrInst::StoreLocal {
                        slot: ptr_slot,
                        val: pv,
                        ty: u16t.clone(),
                    });
                }
                let disp = s.off - anchor_off;
                if disp == 0 {
                    repl.push(IrInst::LoadLocal {
                        dst: s.dst,
                        slot: ptr_slot,
                        ty: u16t.clone(),
                    });
                } else {
                    let lv = alloc_val();
                    repl.push(IrInst::LoadLocal {
                        dst: lv,
                        slot: ptr_slot,
                        ty: u16t.clone(),
                    });
                    repl.push(IrInst::FieldAddr {
                        dst: s.dst,
                        base: lv,
                        byte_offset: disp,
                    });
                }
                rewrites.entry(s.bi).or_default().push((s.ii, repl));
            }
            any_changed = true;
        }
    }

    if !any_changed {
        return false;
    }
    for (bi, mut list) in rewrites {
        list.sort_by_key(|(ii, _)| std::cmp::Reverse(*ii));
        for (ii, repl) in list {
            func.blocks[bi].insts.splice(ii..=ii, repl);
        }
    }
    func.next_val = next_val;
    remove_dead_pure_insts(func);
    true
}

/// Coalesces multiple `IndexAddr` instructions accessing the same static/local array at small
/// constant element offsets from a shared base index (`ARR[base]`, `ARR[base +% 1]`,
/// `ARR[base +% 2]`) into a single base `IndexAddr` + `FieldAddr` displacement chain (#577).
///
/// Works both inside and outside loops (including computed `u8` base indices such as `idx << 2`),
/// while preserving `u8` wrap-freedom and debug bounds-check equivalence when `!is_release`.
pub fn coalesce_offset_index_addrs_with_policy(
    func: &mut IrFunction,
    max_disp_limit: u16,
    is_release: bool,
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let cfg = Cfg::build(func);
    let escaped = func.escaped_locals();
    let mut store_counts = vec![0usize; func.locals.len()];
    let mut single_store_loc: HashMap<SlotId, (usize, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::StoreLocal { slot, .. } = inst
                && (*slot as usize) < store_counts.len()
            {
                store_counts[*slot as usize] += 1;
                single_store_loc.insert(*slot, (bi, ii));
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum BaseKey {
        Global(u32, u16),
        Local(SlotId, u16),
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
    enum IdxKey {
        ImmSlot(SlotId),
        SingleStoreSlot(SlotId, usize),
        BlockSlot(usize, SlotId, usize),
        SsaVal(ValueId),
    }

    let mut addr_global_of: HashMap<ValueId, u32> = HashMap::new();
    let mut addr_local_of: HashMap<ValueId, SlotId> = HashMap::new();
    let mut field_addr_of: HashMap<ValueId, (ValueId, u16)> = HashMap::new();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    // Map `ValueId -> (IdxKey, elem_off, is_u8_wrap, idx_ty_is_u16)`
    let mut idx_decomp: HashMap<ValueId, (IdxKey, u16, bool, bool)> = HashMap::new();

    for &bi in cfg.rpo_indices() {
        let mut block_ver: HashMap<SlotId, usize> = HashMap::new();
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            match inst {
                IrInst::AddrGlobal { dst, global } => {
                    addr_global_of.insert(*dst, *global);
                }
                IrInst::AddrLocal { dst, slot } => {
                    addr_local_of.insert(*dst, *slot);
                }
                IrInst::FieldAddr {
                    dst,
                    base,
                    byte_offset,
                } => {
                    field_addr_of.insert(*dst, (*base, *byte_offset));
                }
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::StoreLocal { slot, .. } => {
                    *block_ver.entry(*slot).or_insert(0) += 1;
                }
                IrInst::LoadLocal { dst, slot, ty }
                    if matches!(ty, IrType::Int(IntType::U8 | IntType::U16)) =>
                {
                    let s = *slot as usize;
                    let is_u16 = matches!(ty, IrType::Int(IntType::U16));
                    let unescaped = s < store_counts.len() && (s >= escaped.len() || !escaped[s]);
                    let key = if unescaped && store_counts[s] == 0 {
                        IdxKey::ImmSlot(*slot)
                    } else if unescaped
                        && store_counts[s] == 1
                        && let Some(&(sbi, sii)) = single_store_loc.get(slot)
                        && ((sbi == bi && ii > sii)
                            || (sbi != bi
                                && cfg.dominates(func.blocks[sbi].id, func.blocks[bi].id)))
                    {
                        IdxKey::SingleStoreSlot(*slot, sbi)
                    } else {
                        let ver = block_ver.get(slot).copied().unwrap_or(0);
                        IdxKey::BlockSlot(bi, *slot, ver)
                    };
                    idx_decomp.insert(*dst, (key, 0, false, is_u16));
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty: IrType::Int(IntType::U8),
                    to_ty: IrType::Int(IntType::U16),
                } => {
                    if let Some(&(k, off, wrap, _)) = idx_decomp.get(val) {
                        idx_decomp.insert(*dst, (k, off, wrap, false));
                    } else {
                        idx_decomp.insert(*dst, (IdxKey::SsaVal(*val), 0, false, false));
                    }
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Add,
                    mode,
                    ty: IrType::Int(it @ (IntType::U8 | IntType::U16)),
                    lhs,
                    rhs,
                    ..
                } if matches!(mode, ArithMode::Wrapping | ArithMode::Checked) => {
                    let pair = const_ints
                        .get(rhs)
                        .copied()
                        .filter(|&c| (0..=max_disp_limit as i64).contains(&c))
                        .map(|c| (*lhs, c as u16))
                        .or_else(|| {
                            const_ints
                                .get(lhs)
                                .copied()
                                .filter(|&c| (0..=max_disp_limit as i64).contains(&c))
                                .map(|c| (*rhs, c as u16))
                        });
                    if let Some((base_v, k)) = pair {
                        let is_u8_ty = *it == IntType::U8;
                        let step_wrap = is_u8_ty && *mode == ArithMode::Wrapping && k > 0;
                        let (bk, boff, bwrap, bu16) = idx_decomp.get(&base_v).copied().unwrap_or((
                            IdxKey::SsaVal(base_v),
                            0,
                            false,
                            !is_u8_ty,
                        ));
                        if let Some(new_off) = boff.checked_add(k)
                            && new_off <= max_disp_limit
                        {
                            idx_decomp.insert(*dst, (bk, new_off, bwrap || step_wrap, bu16));
                        }
                    }
                }
                _ => {}
            }
        }
    }

    let base_key_of = |mut v: ValueId| -> Option<BaseKey> {
        let mut off = 0u16;
        loop {
            if let Some(&gid) = addr_global_of.get(&v) {
                return Some(BaseKey::Global(gid, off));
            }
            if let Some(&slot) = addr_local_of.get(&v) {
                return Some(BaseKey::Local(slot, off));
            }
            if let Some(&(inner, foff)) = field_addr_of.get(&v) {
                off = off.checked_add(foff)?;
                v = inner;
            } else {
                return None;
            }
        }
    };

    #[derive(Clone)]
    struct OffSite {
        bid: BlockId,
        bi: usize,
        ii: usize,
        dst: ValueId,
        elem_off: u16,
        is_u8_wrap: bool,
        idx_is_u16: bool,
        site_id: u16,
    }

    let mut buckets: std::collections::BTreeMap<(BaseKey, IdxKey, u16, u32), Vec<OffSite>> =
        std::collections::BTreeMap::new();
    for &bi in cfg.rpo_indices() {
        let bb = &func.blocks[bi];
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::IndexAddr {
                dst,
                base,
                index,
                elem_size,
                len,
                site_id,
            } = inst
                && (1..=4).contains(elem_size)
                && let Some(bkey) = base_key_of(*base)
            {
                let (ikey, elem_off, is_u8_wrap, idx_is_u16) = idx_decomp
                    .get(index)
                    .copied()
                    .unwrap_or((IdxKey::SsaVal(*index), 0, false, false));
                buckets
                    .entry((bkey, ikey, *elem_size, *len))
                    .or_default()
                    .push(OffSite {
                        bid: bb.id,
                        bi,
                        ii,
                        dst: *dst,
                        elem_off,
                        is_u8_wrap,
                        idx_is_u16,
                        site_id: *site_id,
                    });
            }
        }
    }

    let is_side_effect_inst = |inst: &IrInst| {
        matches!(
            inst,
            IrInst::StorePtr { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemFill { .. }
                | IrInst::Call { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::ExternCall { .. }
                | IrInst::InlineAsm { .. }
                | IrInst::Panic { .. }
                | IrInst::LoadPtr { volatile: true, .. }
                | IrInst::PortIn { .. }
                | IrInst::PortOut { .. }
                | IrInst::PoolAlloc { .. }
                | IrInst::PoolFree { .. }
                | IrInst::QueuePush { .. }
                | IrInst::QueuePop { .. }
                | IrInst::StateTransition { .. }
                | IrInst::StateDispatch { .. }
        )
    };

    let u16t = IrType::Int(IntType::U16);
    let u8t = IrType::Int(IntType::U8);
    let mut next_slot: SlotId = func.locals.iter().map(|l| l.id + 1).max().unwrap_or(0);
    let mut next_val = func.next_val;
    let mut alloc_val = || {
        let v = next_val;
        next_val += 1;
        v
    };

    let mut rewrites: HashMap<usize, Vec<(usize, Vec<IrInst>)>> = HashMap::new();
    let mut val_remap: HashMap<ValueId, ValueId> = HashMap::new();
    let mut any_changed = false;

    for ((bkey, ikey, elem_size, len), sites) in buckets {
        let mut distinct_offs: Vec<u16> = sites.iter().map(|s| s.elem_off).collect();
        distinct_offs.sort_unstable();
        distinct_offs.dedup();
        if distinct_offs.len() < 2 {
            continue;
        }
        let max_elem_span = max_disp_limit / elem_size;
        if max_elem_span == 0 {
            continue;
        }
        let mut clusters: Vec<(u16, Vec<u16>)> = Vec::new();
        for off in distinct_offs {
            if let Some((anchor_off, offs)) = clusters.last_mut()
                && off - *anchor_off <= max_elem_span
            {
                offs.push(off);
            } else {
                clusters.push((off, vec![off]));
            }
        }

        for (anchor_off, offs) in clusters {
            if offs.len() < 2 {
                continue;
            }
            let max_off = *offs.last().unwrap();
            let elem_span = max_off - anchor_off;
            let csites: Vec<&OffSite> = sites
                .iter()
                .filter(|s| offs.contains(&s.elem_off))
                .collect();

            // Wrap-freedom check for wrapping u8 offset arithmetic (`base +% k`).
            let has_u8_wrap = csites.iter().any(|s| s.is_u8_wrap);
            if has_u8_wrap && (len == 0 || len + elem_span as u32 > 256) {
                continue;
            }
            // Prevent byte displacement overflow on `(max_off - anchor_off) * elem_size`.
            let Some(max_byte_disp) = elem_span.checked_mul(elem_size) else {
                continue;
            };
            if max_byte_disp > max_disp_limit {
                continue;
            }

            // Pick earliest dominating site in RPO, and earliest instruction inside that block.
            let Some(dom_site) = csites
                .iter()
                .find(|cand| {
                    csites
                        .iter()
                        .all(|other| cfg.dominates(cand.bid, other.bid))
                })
                .copied()
            else {
                continue;
            };
            let anchor_site = csites
                .iter()
                .filter(|s| s.bid == dom_site.bid)
                .min_by_key(|s| s.ii)
                .copied()
                .unwrap();

            let same_block = csites.iter().all(|s| s.bi == anchor_site.bi);

            // In debug/bounds-checked builds (`!is_release`), preserve exact panic behavior:
            // require all sites in the same block with no intervening side effects so tightening
            // the anchor check to `len - elem_span` traps identically to the original sequence.
            let anchor_len = if is_release {
                len
            } else {
                if !same_block || len <= elem_span as u32 {
                    continue;
                }
                let min_ii = csites.iter().map(|s| s.ii).min().unwrap();
                let max_ii = csites.iter().map(|s| s.ii).max().unwrap();
                let has_intervening_effect = func.blocks[anchor_site.bi].insts[min_ii..=max_ii]
                    .iter()
                    .any(is_side_effect_inst);
                if has_intervening_effect {
                    continue;
                }
                len - elem_span as u32
            };

            let ptr_slot_opt = if same_block {
                None
            } else {
                let ps = next_slot;
                next_slot += 1;
                func.locals.push(LocalSlot {
                    id: ps,
                    name: format!("__off_ptr_{ps}"),
                    ty: u16t.clone(),
                    mutable: true,
                });
                Some(ps)
            };

            // Pre-allocate the single-block SSA base pointer value when `same_block`.
            let ssa_base_ptr = if same_block {
                if anchor_site.elem_off == anchor_off {
                    Some(anchor_site.dst)
                } else {
                    Some(alloc_val())
                }
            } else {
                None
            };

            let idx_is_u16 = anchor_site.idx_is_u16;
            let idx_ty = if idx_is_u16 {
                u16t.clone()
            } else {
                u8t.clone()
            };

            for s in &csites {
                let mut repl = Vec::new();
                let byte_disp = (s.elem_off - anchor_off) * elem_size;
                if s.bi == anchor_site.bi && s.ii == anchor_site.ii {
                    let base_v = match bkey {
                        BaseKey::Global(gid, foff) => {
                            let ga = alloc_val();
                            repl.push(IrInst::AddrGlobal {
                                dst: ga,
                                global: gid,
                            });
                            if foff == 0 {
                                ga
                            } else {
                                let fa = alloc_val();
                                repl.push(IrInst::FieldAddr {
                                    dst: fa,
                                    base: ga,
                                    byte_offset: foff,
                                });
                                fa
                            }
                        }
                        BaseKey::Local(slot, foff) => {
                            let la = alloc_val();
                            repl.push(IrInst::AddrLocal { dst: la, slot });
                            if foff == 0 {
                                la
                            } else {
                                let fa = alloc_val();
                                repl.push(IrInst::FieldAddr {
                                    dst: fa,
                                    base: la,
                                    byte_offset: foff,
                                });
                                fa
                            }
                        }
                    };
                    let raw_idx = match ikey {
                        IdxKey::ImmSlot(slot)
                        | IdxKey::SingleStoreSlot(slot, _)
                        | IdxKey::BlockSlot(_, slot, _) => {
                            let iv = alloc_val();
                            repl.push(IrInst::LoadLocal {
                                dst: iv,
                                slot,
                                ty: func.locals[slot as usize].ty.clone(),
                            });
                            iv
                        }
                        IdxKey::SsaVal(v) => v,
                    };
                    let anchor_idx = if anchor_off == 0 {
                        raw_idx
                    } else {
                        let cv = alloc_val();
                        repl.push(IrInst::ConstInt {
                            dst: cv,
                            ty: idx_ty.clone(),
                            val: anchor_off as i64,
                        });
                        let av = alloc_val();
                        repl.push(IrInst::BinOp {
                            dst: av,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: idx_ty.clone(),
                            lhs: raw_idx,
                            rhs: cv,
                            site_id: s.site_id,
                        });
                        av
                    };

                    if let Some(ps) = ptr_slot_opt {
                        let pv = alloc_val();
                        repl.push(IrInst::IndexAddr {
                            dst: pv,
                            base: base_v,
                            index: anchor_idx,
                            elem_size,
                            len: anchor_len,
                            site_id: s.site_id,
                        });
                        repl.push(IrInst::StoreLocal {
                            slot: ps,
                            val: pv,
                            ty: u16t.clone(),
                        });
                        if byte_disp == 0 {
                            repl.push(IrInst::LoadLocal {
                                dst: s.dst,
                                slot: ps,
                                ty: u16t.clone(),
                            });
                        } else {
                            let lv = alloc_val();
                            repl.push(IrInst::LoadLocal {
                                dst: lv,
                                slot: ps,
                                ty: u16t.clone(),
                            });
                            repl.push(IrInst::FieldAddr {
                                dst: s.dst,
                                base: lv,
                                byte_offset: byte_disp,
                            });
                        }
                    } else {
                        let pv = ssa_base_ptr.unwrap();
                        repl.push(IrInst::IndexAddr {
                            dst: pv,
                            base: base_v,
                            index: anchor_idx,
                            elem_size,
                            len: anchor_len,
                            site_id: s.site_id,
                        });
                        if byte_disp > 0 {
                            repl.push(IrInst::FieldAddr {
                                dst: s.dst,
                                base: pv,
                                byte_offset: byte_disp,
                            });
                        }
                    }
                } else if let Some(ps) = ptr_slot_opt {
                    if byte_disp == 0 {
                        repl.push(IrInst::LoadLocal {
                            dst: s.dst,
                            slot: ps,
                            ty: u16t.clone(),
                        });
                    } else {
                        let lv = alloc_val();
                        repl.push(IrInst::LoadLocal {
                            dst: lv,
                            slot: ps,
                            ty: u16t.clone(),
                        });
                        repl.push(IrInst::FieldAddr {
                            dst: s.dst,
                            base: lv,
                            byte_offset: byte_disp,
                        });
                    }
                } else {
                    let pv = ssa_base_ptr.unwrap();
                    if byte_disp == 0 {
                        val_remap.insert(s.dst, pv);
                    } else {
                        repl.push(IrInst::FieldAddr {
                            dst: s.dst,
                            base: pv,
                            byte_offset: byte_disp,
                        });
                    }
                }
                rewrites.entry(s.bi).or_default().push((s.ii, repl));
            }
            any_changed = true;
        }
    }

    if !any_changed {
        return false;
    }
    for (bi, mut list) in rewrites {
        list.sort_by_key(|(ii, _)| std::cmp::Reverse(*ii));
        for (ii, repl) in list {
            func.blocks[bi].insts.splice(ii..=ii, repl);
        }
    }
    if !val_remap.is_empty() {
        for bb in &mut func.blocks {
            for inst in &mut bb.insts {
                inst.for_each_use_mut(|u| {
                    if let Some(&nv) = val_remap.get(u) {
                        *u = nv;
                    }
                });
            }
            match &mut bb.term {
                Terminator::Branch { cond, .. } => {
                    if let Some(&nv) = val_remap.get(cond) {
                        *cond = nv;
                    }
                }
                Terminator::Return(Some(v)) => {
                    if let Some(&nv) = val_remap.get(v) {
                        *v = nv;
                    }
                }
                _ => {}
            }
        }
    }
    func.next_val = next_val;
    remove_dead_pure_insts(func);
    true
}

/// Re-reads a local in each block that uses an earlier block's `LoadLocal` of it, or a field
/// address derived from one, when no path from that load to the use writes the local. A value
/// crossing blocks otherwise goes through a scratch slot (a store and a reload), and per-block
/// passes such as `IX` local promotion only follow loads made in the same block.
pub fn rematerialize_cross_block_local_loads(func: &mut IrFunction) -> bool {
    if func.blocks.len() < 2 {
        return false;
    }
    let escaped = func.escaped_locals();
    let cfg = Cfg::build(func);
    let idx_of: HashMap<BlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let block_stores: Vec<HashSet<SlotId>> = func
        .blocks
        .iter()
        .map(|b| {
            b.insts
                .iter()
                .filter_map(|i| match i {
                    IrInst::StoreLocal { slot, .. } => Some(*slot),
                    _ => None,
                })
                .collect()
        })
        .collect();
    // (value, slot, type, def block) for loads of non-escaped locals with no later store
    // to the same slot in their own block.
    let mut loads: HashMap<ValueId, (SlotId, IrType, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let IrInst::LoadLocal { dst, slot, ty } = inst
                && !escaped.get(*slot as usize).copied().unwrap_or(true)
                && !bb.insts[ii + 1..]
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if s == slot))
            {
                loads.insert(*dst, (*slot, ty.clone(), bi));
            }
        }
    }
    // Field addresses off such a load: value -> (root load, summed offset, defining block).
    let mut fields: HashMap<ValueId, (ValueId, u16, usize)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let IrInst::FieldAddr {
                dst,
                base,
                byte_offset,
            } = inst
            {
                let root = if loads.contains_key(base) {
                    Some((*base, 0u16))
                } else {
                    fields.get(base).map(|&(r, o, _)| (r, o))
                };
                if let Some((r, o)) = root
                    && let Some(off) = o.checked_add(*byte_offset)
                {
                    fields.insert(*dst, (r, off, bi));
                }
            }
        }
    }
    let def_block = |v: ValueId| {
        loads
            .get(&v)
            .map(|&(_, _, d)| d)
            .or_else(|| fields.get(&v).map(|&(_, _, d)| d))
    };
    // Uses in other blocks than the value's own: (use block, value).
    let mut cross: Vec<(usize, ValueId)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut seen: HashSet<ValueId> = HashSet::new();
        let mut note = |v: ValueId| {
            if def_block(v).is_some_and(|d| d != bi) && seen.insert(v) {
                cross.push((bi, v));
            }
        };
        for inst in &bb.insts {
            inst.for_each_use(&mut note);
        }
        if let Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } = bb.term {
            note(v);
        }
    }
    let mut next_val = func.next_val;
    let mut changed = false;
    for (ui, v) in cross {
        let (root, field_off) = match fields.get(&v) {
            Some(&(r, o, _)) => (r, Some(o)),
            None => (v, None),
        };
        let (slot, ty, di) = loads[&root].clone();
        let (def_id, use_id) = (func.blocks[di].id, func.blocks[ui].id);
        if di == ui || !cfg.dominates(def_id, use_id) {
            continue;
        }
        // The use block must not write the slot before its first use of `v`.
        let first_use = func.blocks[ui].insts.iter().position(|i| i.uses_val(v));
        let upto = first_use.unwrap_or(func.blocks[ui].insts.len());
        if func.blocks[ui].insts[..upto]
            .iter()
            .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
        {
            continue;
        }
        // Every block on a path from the load to the use, not passing the load's block again,
        // must leave the slot alone. Also check any cycle returning to `use_id` without passing
        // `def_id` (including stores in `use_id` after `upto` when `use_id` can loop back to
        // itself without passing `def_id`).
        let mut stack: Vec<BlockId> = cfg.succs(def_id).to_vec();
        let mut visited: HashSet<BlockId> = HashSet::new();
        let mut ok = true;
        while let Some(b) = stack.pop() {
            if b == def_id || b == use_id || !visited.insert(b) {
                continue;
            }
            let Some(&bi) = idx_of.get(&b) else {
                continue;
            };
            // Only blocks that can still reach the use matter.
            if !cfg.reaches_avoiding(b, use_id, def_id) {
                continue;
            }
            if block_stores[bi].contains(&slot) {
                ok = false;
                break;
            }
            stack.extend(cfg.succs(b).iter().copied());
        }
        if ok {
            let mut loop_stack: Vec<BlockId> = cfg.succs(use_id).to_vec();
            let mut loop_visited: HashSet<BlockId> = HashSet::new();
            let mut use_in_cycle = false;
            while let Some(b) = loop_stack.pop() {
                if b == def_id {
                    continue;
                }
                if b == use_id {
                    use_in_cycle = true;
                    continue;
                }
                if !loop_visited.insert(b) {
                    continue;
                }
                let Some(&bi) = idx_of.get(&b) else {
                    continue;
                };
                if !cfg.reaches_avoiding(b, use_id, def_id) {
                    continue;
                }
                use_in_cycle = true;
                if block_stores[bi].contains(&slot) {
                    ok = false;
                    break;
                }
                loop_stack.extend(cfg.succs(b).iter().copied());
            }
            if ok
                && use_in_cycle
                && func.blocks[ui].insts[upto..]
                    .iter()
                    .any(|i| matches!(i, IrInst::StoreLocal { slot: s, .. } if *s == slot))
            {
                ok = false;
            }
        }
        if !ok {
            continue;
        }
        let nv = next_val;
        next_val += 1;
        let block = &mut func.blocks[ui];
        for inst in &mut block.insts {
            inst.for_each_use_mut(|u| {
                if *u == v {
                    *u = nv;
                }
            });
        }
        if let Terminator::Return(Some(t)) | Terminator::Branch { cond: t, .. } = &mut block.term
            && *t == v
        {
            *t = nv;
        }
        match field_off {
            None => block
                .insts
                .insert(upto, IrInst::LoadLocal { dst: nv, slot, ty }),
            Some(off) => {
                let base = next_val;
                next_val += 1;
                block.insts.insert(
                    upto,
                    IrInst::FieldAddr {
                        dst: nv,
                        base,
                        byte_offset: off,
                    },
                );
                block.insts.insert(
                    upto,
                    IrInst::LoadLocal {
                        dst: base,
                        slot,
                        ty,
                    },
                );
            }
        }
        changed = true;
    }
    func.next_val = next_val;
    if changed {
        remove_dead_pure_insts(func);
    }
    changed
}

/// Materializes multi-use cross-block or cross-call 1-2 byte SSA values into `LocalSlot`s
/// (and re-emits `LoadLocal` at each use for immutable single-load param slots) so `regalloc`
/// can allocate them to `B`/`C`/`BC`/`E`/`D` with full IPRA instead of spilling them to
/// Uchiguri scratch RAM.
pub fn promote_multi_use_ssa_to_slots(
    func: &mut IrFunction,
    fn_ret_tys: &[IrType],
    ext_ret_tys: &[Option<IrType>],
) -> bool {
    if func.blocks.is_empty() {
        return false;
    }
    let is_promotable_scalar = |ty: &IrType| -> bool {
        match ty {
            IrType::Bool => true,
            IrType::Int(it) | IrType::Fixed { base: it, .. } => it.byte_size() <= 2,
            _ => false,
        }
    };
    let n_slots = func.locals.len();
    let mut store_counts = vec![0usize; n_slots];
    let mut addr_taken = vec![false; n_slots];
    let mut slot_loads: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_slots];

    enum DefKind {
        ImmutableLoad(SlotId, IrType),
        Computed(IrType),
    }
    let mut defs: HashMap<ValueId, (usize, usize, DefKind)> = HashMap::new();
    let mut uses: HashMap<ValueId, Vec<(usize, Option<usize>)>> = HashMap::new();
    // Compile-time constant addresses (`AddrGlobal`/`AddrLocal` + `FieldAddr`/`Cast` chains)
    // should never be promoted into local slots/registers across calls (#566): re-loading an
    // immediate address (`ld hl, 0xF050`) is cheaper than saving/restoring `BC` and enables
    // downstream constant offset folding (e.g., static BCD MSB addresses `0xF054`).
    let mut const_addr_vals: HashSet<ValueId> = HashSet::new();

    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::LoadLocal { slot, .. } => {
                    if let Some(loads) = slot_loads.get_mut(*slot as usize) {
                        loads.push((bi, ii));
                    }
                }
                IrInst::StoreLocal { slot, .. } => {
                    if let Some(c) = store_counts.get_mut(*slot as usize) {
                        *c += 1;
                    }
                }
                IrInst::AddrLocal { dst, slot } => {
                    if let Some(f) = addr_taken.get_mut(*slot as usize) {
                        *f = true;
                    }
                    const_addr_vals.insert(*dst);
                }
                IrInst::AddrGlobal { dst, .. } => {
                    const_addr_vals.insert(*dst);
                }
                IrInst::FieldAddr { dst, base, .. } if const_addr_vals.contains(base) => {
                    const_addr_vals.insert(*dst);
                }
                _ => {}
            }
            let mut seen_in_inst: Vec<ValueId> = Vec::new();
            inst.for_each_use(|v| {
                if !seen_in_inst.contains(&v) {
                    seen_in_inst.push(v);
                    uses.entry(v).or_default().push((bi, Some(ii)));
                }
            });
            match inst {
                IrInst::LoadLocal { dst, slot, ty } if is_promotable_scalar(ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::ImmutableLoad(*slot, ty.clone())));
                }
                IrInst::BinOp { dst, ty, op, .. } => {
                    let res_ty = if matches!(
                        op,
                        IrBinOp::Eq
                            | IrBinOp::Ne
                            | IrBinOp::Lt
                            | IrBinOp::Le
                            | IrBinOp::Gt
                            | IrBinOp::Ge
                    ) {
                        IrType::Bool
                    } else {
                        ty.clone()
                    };
                    if is_promotable_scalar(&res_ty) {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(res_ty)));
                    }
                }
                IrInst::UnOp { dst, ty, .. } if is_promotable_scalar(ty) => {
                    defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                }
                IrInst::Cast {
                    dst, val, to_ty, ..
                } => {
                    if const_addr_vals.contains(val) {
                        const_addr_vals.insert(*dst);
                    } else if is_promotable_scalar(to_ty) {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(to_ty.clone())));
                    }
                }
                IrInst::LoadPtr {
                    dst,
                    ty,
                    volatile: false,
                    ..
                } if is_promotable_scalar(ty) => {
                    // Do not materialize 1-byte `LoadPtr` values that feed a `StorePtr` (preserves
                    // `ByteCopyLoop` pattern recognition in `analysis::detect_byte_copy_loops`).
                    let feeds_store_ptr = func.blocks.iter().any(|b| {
                        b.insts
                            .iter()
                            .any(|u| matches!(u, IrInst::StorePtr { val, .. } if *val == *dst))
                    });
                    if !feeds_store_ptr {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                IrInst::Call {
                    dst: Some(dst),
                    func: cid,
                    ..
                } => {
                    if let Some(ty) = fn_ret_tys.get(*cid as usize)
                        && is_promotable_scalar(ty)
                    {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                IrInst::ExternCall {
                    dst: Some(dst),
                    extern_fn,
                    ..
                } => {
                    if let Some(Some(ty)) = ext_ret_tys.get(*extern_fn as usize)
                        && is_promotable_scalar(ty)
                    {
                        defs.insert(*dst, (bi, ii, DefKind::Computed(ty.clone())));
                    }
                }
                _ => {}
            }
        }
        match bb.term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                uses.entry(v).or_default().push((bi, None));
            }
            _ => {}
        }
    }

    // Decide which SSA values to promote, and identify cheap 16-bit `u8 -> u16` /
    // `(u8 -> u16) << 8` byte-pack halves backed by an unmodified 1-byte `LocalSlot` so we
    // rematerialize them at each `BitOr`/`Add` instead of spilling 2-byte zero-padded slots (#556).
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut u8_cast_from_slot: HashMap<ValueId, (usize, usize, SlotId, IrType, IrType)> =
        HashMap::new();
    let mut u8_shl8_from_slot: HashMap<ValueId, (usize, usize, ValueId, SlotId, IrType, IrType)> =
        HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::Cast {
                    dst,
                    val,
                    from_ty,
                    to_ty,
                } if matches!(from_ty, IrType::Int(IntType::U8))
                    && matches!(to_ty, IrType::Int(IntType::U16 | IntType::I16)) =>
                {
                    if let Some(&(lbi, lii, DefKind::ImmutableLoad(slot, ref lty))) = defs.get(val)
                        && lbi == bi
                    {
                        u8_cast_from_slot.insert(*dst, (bi, lii, slot, lty.clone(), to_ty.clone()));
                    } else if let Some(IrInst::LoadLocal { slot, ty, .. }) =
                        bb.insts[..ii].iter().find(|i| i.dst() == Some(*val))
                    {
                        let lii = bb.insts[..ii]
                            .iter()
                            .position(|i| i.dst() == Some(*val))
                            .unwrap();
                        u8_cast_from_slot.insert(*dst, (bi, lii, *slot, ty.clone(), to_ty.clone()));
                    }
                }
                IrInst::BinOp {
                    dst,
                    op: IrBinOp::Shl,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if matches!(ty, IrType::Int(IntType::U16 | IntType::I16))
                    && const_ints.get(rhs) == Some(&8) =>
                {
                    if let Some(&(cbi, lii, slot, ref lty, ref uty)) = u8_cast_from_slot.get(lhs)
                        && cbi == bi
                    {
                        u8_shl8_from_slot
                            .insert(*dst, (bi, lii, *lhs, slot, lty.clone(), uty.clone()));
                    }
                }
                _ => {}
            }
        }
    }

    let cfg = Cfg::build(func);
    let mut to_promote: HashMap<ValueId, (SlotId, IrType, bool)> = HashMap::new(); // (slot, ty, drop_def)
    let mut remat_byte_half: HashMap<ValueId, (SlotId, IrType, IrType, bool)> = HashMap::new();
    let mut drop_dead_vals: HashSet<ValueId> = HashSet::new();
    let mut drop_store_insts: HashSet<(usize, usize)> = HashSet::new();
    let mut reused_existing_slots: HashSet<SlotId> = HashSet::new();
    let mut def_order: Vec<ValueId> = defs.keys().copied().collect();
    def_order.sort_unstable();

    for v in def_order {
        let Some(u_list) = uses.get(&v) else {
            continue;
        };
        let (def_bi, def_ii, ref kind) = defs[&v];
        let cross_bb = u_list.iter().any(|&(ubi, _)| ubi != def_bi);
        if u_list.len() < 2 {
            // Also coalesce a single cross-block `StoreLocal(slot, v)` back to `def_bi` so `v`
            // does not allocate a dedicated cross-block scratch slot + RAM-to-RAM copy (#637).
            if !(u_list.len() == 1 && cross_bb && matches!(kind, DefKind::Computed(_))) {
                continue;
            }
        }
        let same_bb_across_call = !cross_bb && {
            let last_ii = u_list
                .iter()
                .map(|&(_, oii)| oii.unwrap_or(func.blocks[def_bi].insts.len()))
                .max()
                .unwrap_or(def_ii);
            func.blocks[def_bi].insts[def_ii + 1..last_ii]
                .iter()
                .any(|i| {
                    matches!(
                        i,
                        IrInst::Call { .. }
                            | IrInst::CallIndirect { .. }
                            | IrInst::ExternCall { .. }
                    )
                })
        };
        if !cross_bb && !same_bb_across_call {
            continue;
        }
        match kind {
            DefKind::ImmutableLoad(slot, ty) => {
                let s = *slot as usize;
                if s < n_slots && store_counts[s] == 0 && !addr_taken[s] {
                    to_promote.insert(v, (*slot, ty.clone(), true));
                }
            }
            DefKind::Computed(ty) => {
                // Rematerialize cheap `u8 -> u16` / `(u8 -> u16) << 8` byte-pack halves from their
                // 1-byte `LocalSlot` when every use is a 16-bit `BitOr`/`Add` and the source slot
                // is unmodified across all uses (#556).
                let all_bytepack_uses = u_list.iter().all(|&(ubi, oii)| {
                    oii.is_some_and(|uii| {
                        matches!(
                            &func.blocks[ubi].insts[uii],
                            IrInst::BinOp {
                                op: IrBinOp::BitOr | IrBinOp::Add,
                                ty: bty,
                                ..
                            } if matches!(bty, IrType::Int(IntType::U16 | IntType::I16))
                        )
                    })
                });
                let slot_unmodified = |slot: SlotId, load_bi: usize, load_ii: usize| -> bool {
                    let s = slot as usize;
                    if s >= n_slots || addr_taken[s] {
                        return false;
                    }
                    if store_counts[s] == 0 {
                        return true;
                    }
                    if cross_bb || load_bi != def_bi {
                        return false;
                    }
                    let last_ii = u_list
                        .iter()
                        .map(|&(_, oii)| oii.unwrap_or(func.blocks[def_bi].insts.len()))
                        .max()
                        .unwrap_or(def_ii);
                    !func.blocks[def_bi].insts[load_ii + 1..last_ii]
                        .iter()
                        .any(|i| matches!(i, IrInst::StoreLocal { slot: st, .. } if *st == slot))
                };
                if all_bytepack_uses {
                    if let Some(&(lbi, lii, cast_v, slot, ref u8_ty, ref u16_ty)) =
                        u8_shl8_from_slot.get(&v)
                        && slot_unmodified(slot, lbi, lii)
                    {
                        remat_byte_half.insert(v, (slot, u8_ty.clone(), u16_ty.clone(), true));
                        drop_dead_vals.insert(v);
                        if uses.get(&cast_v).is_some_and(|cu| cu.len() == 1) {
                            drop_dead_vals.insert(cast_v);
                        }
                        continue;
                    }
                    if let Some(&(lbi, lii, slot, ref u8_ty, ref u16_ty)) =
                        u8_cast_from_slot.get(&v)
                        && slot_unmodified(slot, lbi, lii)
                    {
                        remat_byte_half.insert(v, (slot, u8_ty.clone(), u16_ty.clone(), false));
                        drop_dead_vals.insert(v);
                        continue;
                    }
                }
                // Leave single-block 16-bit pointer bases (`v + const` -> `LoadPtr`/`StorePtr`)
                // intact so `analysis::detect_iy_bb_ptrs` can promote them to `IY` displacement addressing.
                let is_u16 = matches!(ty, IrType::Int(it) if it.byte_size() == 2);
                if !cross_bb && is_u16 {
                    let ptr_like_uses = u_list
                        .iter()
                        .filter(|&&(ubi, oii)| {
                            oii.is_some_and(|uii| {
                                matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::LoadPtr { addr, .. }
                                        | IrInst::StorePtr { addr, .. }
                                        if addr == v
                                ) || matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::FieldAddr { base, .. } if base == v
                                ) || matches!(
                                    func.blocks[ubi].insts[uii],
                                    IrInst::BinOp {
                                        op: IrBinOp::Add,
                                        lhs,
                                        rhs,
                                        ..
                                    } if lhs == v || rhs == v
                                )
                            })
                        })
                        .count();
                    if ptr_like_uses >= 3 {
                        continue;
                    }
                }
                // If `v` is already stored to an unescaped local slot of matching type (either in
                // `def_bi` or in a dominated block `st_bi`, e.g. after `sink_cold_guard_spills`),
                // and every read of that slot is dominated by that sole store, reuse that slot
                // directly instead of allocating a duplicate `__ssa_r` slot and emitting a
                // RAM-to-RAM copy across blocks (#637).
                let last_same_bb_use = u_list
                    .iter()
                    .filter(|&&(ubi, _)| ubi == def_bi)
                    .map(|&(_, oii)| oii.unwrap_or(func.blocks[def_bi].insts.len()))
                    .max()
                    .unwrap_or(def_ii);
                let def_id = func.blocks[def_bi].id;
                let existing_store = u_list.iter().find_map(|&(st_bi, oii)| {
                    let st_ii = oii?;
                    let IrInst::StoreLocal {
                        slot,
                        val,
                        ty: st_ty,
                    } = &func.blocks[st_bi].insts[st_ii]
                    else {
                        return None;
                    };
                    if *val != v || st_ty != ty {
                        return None;
                    }
                    let s = *slot as usize;
                    if s >= n_slots
                        || addr_taken[s]
                        || reused_existing_slots.contains(slot)
                        || func.locals[s].ty != *ty
                    {
                        return None;
                    }
                    let st_id = func.blocks[st_bi].id;
                    let all_loads_dominated_by_store = || -> bool {
                        s >= func.param_count
                            && store_counts[s] == 1
                            && cfg.is_reachable(st_id)
                            && cfg.dominates(def_id, st_id)
                            && slot_loads[s].iter().all(|&(l_bi, l_ii)| {
                                let l_id = func.blocks[l_bi].id;
                                !cfg.is_reachable(l_id)
                                    || (l_bi == st_bi && l_ii > st_ii)
                                    || (l_bi != st_bi && cfg.dominates(st_id, l_id))
                            })
                    };
                    if st_bi == def_bi {
                        if st_ii <= def_ii {
                            return None;
                        }
                        // Moving the store up to `def_ii + 1` requires no intervening access to `slot`.
                        let touched_before_store = func.blocks[def_bi].insts[def_ii + 1..st_ii]
                            .iter()
                            .any(|i| {
                                matches!(
                                    i,
                                    IrInst::LoadLocal { slot: s2, .. }
                                        | IrInst::StoreLocal { slot: s2, .. }
                                        if s2 == slot
                                )
                            });
                        if touched_before_store {
                            return None;
                        }
                        if cross_bb {
                            if !all_loads_dominated_by_store() {
                                return None;
                            }
                        } else if store_counts[s] > 1 && st_ii + 1 < last_same_bb_use {
                            let overwritten_in_bb = func.blocks[def_bi].insts
                                [st_ii + 1..last_same_bb_use]
                                .iter()
                                .any(|i| {
                                    matches!(i, IrInst::StoreLocal { slot: s2, .. } if s2 == slot)
                                });
                            if overwritten_in_bb {
                                return None;
                            }
                        }
                    } else if !all_loads_dominated_by_store() {
                        return None;
                    }
                    Some((*slot, st_bi, st_ii))
                });
                if let Some((existing_slot, st_bi, st_ii)) = existing_store {
                    reused_existing_slots.insert(existing_slot);
                    drop_store_insts.insert((st_bi, st_ii));
                    to_promote.insert(v, (existing_slot, ty.clone(), false));
                } else if u_list.len() >= 2 {
                    let new_slot = func.locals.len() as SlotId;
                    func.locals.push(LocalSlot {
                        id: new_slot,
                        name: format!("__ssa_r{v}"),
                        ty: ty.clone(),
                        mutable: false,
                    });
                    to_promote.insert(v, (new_slot, ty.clone(), false));
                }
            }
        }
    }

    if to_promote.is_empty() && remat_byte_half.is_empty() {
        return false;
    }

    // Rewrite blocks: insert StoreLocal after promoted computed defs, drop promoted ImmutableLoads
    // and rematerialized byte-pack halves, and insert fresh loads/packs before every use.
    for bi in 0..func.blocks.len() {
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 8);
        for (ii, mut inst) in old_insts.into_iter().enumerate() {
            // Check if this instruction itself is a dropped ImmutableLoad or rematerialized half.
            if let IrInst::LoadLocal { dst, .. } = &inst
                && let Some(&(_, _, true)) = to_promote.get(dst)
            {
                continue;
            }
            if inst.dst().is_some_and(|d| drop_dead_vals.contains(&d)) {
                continue;
            }
            if drop_store_insts.contains(&(bi, ii)) {
                continue;
            }
            // Collect promoted / rematerialized operands used by this instruction.
            let mut remap: Vec<(ValueId, ValueId)> = Vec::new();
            let mut remat_ops: Vec<(ValueId, ValueId)> = Vec::new();
            inst.for_each_use(|v| {
                if to_promote.contains_key(&v) && !remap.iter().any(|&(old, _)| old == v) {
                    let fresh = func.next_val;
                    func.next_val += 1;
                    remap.push((v, fresh));
                } else if remat_byte_half.contains_key(&v)
                    && !remat_ops.iter().any(|&(old, _)| old == v)
                {
                    let (slot, ref u8_ty, ref u16_ty, shift8) = remat_byte_half[&v];
                    let v_u8 = func.next_val;
                    func.next_val += 1;
                    let v_u16 = func.next_val;
                    func.next_val += 1;
                    new_insts.push(IrInst::LoadLocal {
                        dst: v_u8,
                        slot,
                        ty: u8_ty.clone(),
                    });
                    new_insts.push(IrInst::Cast {
                        dst: v_u16,
                        val: v_u8,
                        from_ty: u8_ty.clone(),
                        to_ty: u16_ty.clone(),
                    });
                    let final_v = if shift8 {
                        let v_k = func.next_val;
                        func.next_val += 1;
                        let v_shl = func.next_val;
                        func.next_val += 1;
                        new_insts.push(IrInst::ConstInt {
                            dst: v_k,
                            ty: u16_ty.clone(),
                            val: 8,
                        });
                        new_insts.push(IrInst::BinOp {
                            dst: v_shl,
                            op: IrBinOp::Shl,
                            mode: ArithMode::Wrapping,
                            ty: u16_ty.clone(),
                            lhs: v_u16,
                            rhs: v_k,
                            site_id: 0,
                        });
                        v_shl
                    } else {
                        v_u16
                    };
                    remat_ops.push((v, final_v));
                }
            });
            for &(old_v, fresh_v) in &remap {
                let (slot, ref ty, _) = to_promote[&old_v];
                new_insts.push(IrInst::LoadLocal {
                    dst: fresh_v,
                    slot,
                    ty: ty.clone(),
                });
            }
            if !remap.is_empty() || !remat_ops.is_empty() {
                inst.for_each_use_mut(|v| {
                    if let Some(&(_, fresh_v)) = remap.iter().find(|&&(old_v, _)| old_v == *v) {
                        *v = fresh_v;
                    } else if let Some(&(_, fresh_v)) =
                        remat_ops.iter().find(|&&(old_v, _)| old_v == *v)
                    {
                        *v = fresh_v;
                    }
                });
            }
            let computed_store = inst.dst().and_then(|d| {
                to_promote
                    .get(&d)
                    .filter(|&&(_, _, drop_def)| !drop_def)
                    .map(|&(slot, ref ty, _)| (d, slot, ty.clone()))
            });
            let _ = ii;
            new_insts.push(inst);
            if let Some((d, slot, ty)) = computed_store {
                new_insts.push(IrInst::StoreLocal { slot, val: d, ty });
            }
        }
        // Rewrite terminator if it uses a promoted ValueId.
        match &mut func.blocks[bi].term {
            Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                if let Some(&(slot, ref ty, _)) = to_promote.get(v) {
                    let fresh = func.next_val;
                    func.next_val += 1;
                    new_insts.push(IrInst::LoadLocal {
                        dst: fresh,
                        slot,
                        ty: ty.clone(),
                    });
                    *v = fresh;
                }
            }
            _ => {}
        }
        func.blocks[bi].insts = new_insts;
    }
    true
}

/// Moves matching 16-bit or 32-bit unsigned `(Div, Rem)` / `(Rem, Div)` instructions in the same
/// basic block adjacent to each other so codegen can fuse both into a single `__aun_udivmod16` /
/// `__aun_udivrem32` call.
/// Also rewrites `x -% (x / c) *% c` (both full-width and `u8`-narrowed `(x as u8) -% ((x / C) as u8 *% C)`
/// for `1 <= C <= 255`) into `Rem(x, c)` colocated with `Div(x, c)` (#417).
pub fn colocate_div_rem(func: &mut IrFunction) {
    let escaped = func.escaped_locals();
    // Collect function-wide constants first so LICM-hoisted constants remain visible across blocks.
    let mut fn_consts: HashMap<ValueId, (IrType, i64)> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, ty, val } = inst {
                fn_consts.insert(*dst, (ty.clone(), *val));
            }
        }
    }
    let mut next_val = func.next_val;
    for bb in &mut func.blocks {
        // Pre-pass (#417): rewrite `x -% (x / c) *% c` and `(x as u8) -% ((x / C) as u8 *% C)`
        // into `Rem(x, c)` so the colocation loop below fuses both into one divrem call.
        rewrite_sub_mul_div_to_rem(bb, &escaped, &fn_consts, &mut next_val);

        let mut i = 0;
        while i < bb.insts.len() {
            let Some((op1, ty1, lhs1, rhs1)) = (match &bb.insts[i] {
                IrInst::BinOp {
                    op: op @ (IrBinOp::Div | IrBinOp::Rem),
                    ty: ty @ (IrType::Int(IntType::U32) | IrType::Int(IntType::U16)),
                    lhs,
                    rhs,
                    ..
                } => Some((*op, ty.clone(), *lhs, *rhs)),
                _ => None,
            }) else {
                i += 1;
                continue;
            };

            // Track unmodified non-escaped local loads up to `i`,
            // then scan forward for a matching partner op whose operands are equivalent.
            let mut val_from_slot: HashMap<ValueId, SlotId> = HashMap::new();
            for inst in &bb.insts[..i] {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            val_from_slot.insert(*dst, *slot);
                        }
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        val_from_slot.retain(|_, s| s != slot);
                    }
                    _ => {}
                }
            }

            let mut partner_idx: Option<usize> = None;
            let mut cur_val_slot = val_from_slot;
            let lhs1_const = fn_consts.get(&lhs1).cloned();
            let rhs1_const = fn_consts.get(&rhs1).cloned();
            let lhs1_slot = cur_val_slot.get(&lhs1).copied();
            let rhs1_slot = cur_val_slot.get(&rhs1).copied();
            let mut lhs1_slot_clobbered = false;
            let mut rhs1_slot_clobbered = false;

            for (j, inst) in bb.insts.iter().enumerate().skip(i + 1) {
                match inst {
                    IrInst::LoadLocal { dst, slot, .. } => {
                        if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                            cur_val_slot.insert(*dst, *slot);
                        }
                    }
                    IrInst::StoreLocal { slot, .. } => {
                        if lhs1_slot == Some(*slot) {
                            lhs1_slot_clobbered = true;
                        }
                        if rhs1_slot == Some(*slot) {
                            rhs1_slot_clobbered = true;
                        }
                        cur_val_slot.retain(|_, s| s != slot);
                    }
                    IrInst::BinOp {
                        op: op2 @ (IrBinOp::Div | IrBinOp::Rem),
                        ty: ty2,
                        lhs: lhs2,
                        rhs: rhs2,
                        ..
                    } if *op2 != op1 && *ty2 == ty1 => {
                        let lhs_eq = *lhs2 == lhs1
                            || (lhs1_const.is_some() && fn_consts.get(lhs2).cloned() == lhs1_const)
                            || (!lhs1_slot_clobbered
                                && lhs1_slot.is_some()
                                && cur_val_slot.get(lhs2).copied() == lhs1_slot);
                        let rhs_eq = *rhs2 == rhs1
                            || (rhs1_const.is_some() && fn_consts.get(rhs2).cloned() == rhs1_const)
                            || (!rhs1_slot_clobbered
                                && rhs1_slot.is_some()
                                && cur_val_slot.get(rhs2).copied() == rhs1_slot);
                        if lhs_eq && rhs_eq {
                            partner_idx = Some(j);
                            break;
                        }
                    }
                    _ => {}
                }
            }

            if let Some(j) = partner_idx {
                if j > i + 1 {
                    let mut moved = bb.insts.remove(j);
                    if let IrInst::BinOp { lhs, rhs, .. } = &mut moved {
                        *lhs = lhs1;
                        *rhs = rhs1;
                    }
                    bb.insts.insert(i + 1, moved);
                } else if let IrInst::BinOp { lhs, rhs, .. } = &mut bb.insts[j] {
                    *lhs = lhs1;
                    *rhs = rhs1;
                }
                i += 2;
                continue;
            }
            i += 1;
        }
    }
    func.next_val = next_val;
}

/// Rewrites `x -% (x / c) *% c` (full-width `u16`/`u32`) and
/// `(x as u8) -% (((x / C) as u8) *% (C as u8))` (`u16` with `1 <= C <= 255`) into `Rem(x, c)` (#417).
#[allow(clippy::type_complexity)]
fn rewrite_sub_mul_div_to_rem(
    bb: &mut crate::BasicBlock,
    escaped: &[bool],
    fn_consts: &HashMap<ValueId, (IrType, i64)>,
    next_val: &mut ValueId,
) {
    // Track unmodified non-escaped local loads, divs, casts, and muls in `bb`.
    let mut val_slot: HashMap<ValueId, SlotId> = HashMap::new();
    // div_dst -> (lhs, rhs, ty, mode, lhs_slot_opt, rhs_const_opt)
    let mut divs: HashMap<
        ValueId,
        (
            ValueId,
            ValueId,
            IrType,
            ArithMode,
            Option<SlotId>,
            Option<i64>,
        ),
    > = HashMap::new();
    // cast_u16_to_u8_dst -> src_u16
    let mut trunc_u8: HashMap<ValueId, ValueId> = HashMap::new();
    // mul_dst -> (div_dst, is_u8_narrow)
    let mut mul_of_div: HashMap<ValueId, (ValueId, bool)> = HashMap::new();
    let mut clobbered_slots: HashSet<SlotId> = HashSet::new();

    // First scan to identify replacement sites: `(sub_idx, div_dst, is_u8_narrow)`.
    let mut replacements: Vec<(usize, ValueId, bool)> = Vec::new();
    for (idx, inst) in bb.insts.iter().enumerate() {
        match inst {
            IrInst::LoadLocal { dst, slot, .. } => {
                if (*slot as usize) >= escaped.len() || !escaped[*slot as usize] {
                    val_slot.insert(*dst, *slot);
                }
            }
            IrInst::StoreLocal { slot, .. } => {
                clobbered_slots.insert(*slot);
                val_slot.retain(|_, s| s != slot);
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::Div,
                mode,
                ty: ty @ (IrType::Int(IntType::U16) | IrType::Int(IntType::U32)),
                lhs,
                rhs,
                ..
            } => {
                let lhs_s = val_slot.get(lhs).copied();
                let rhs_c = fn_consts.get(rhs).map(|(_, v)| *v);
                divs.insert(*dst, (*lhs, *rhs, ty.clone(), *mode, lhs_s, rhs_c));
            }
            IrInst::Cast {
                dst,
                val,
                from_ty: IrType::Int(IntType::U16),
                to_ty: IrType::Int(IntType::U8),
            } => {
                trunc_u8.insert(*dst, *val);
            }
            IrInst::BinOp {
                dst,
                op: IrBinOp::Mul,
                ty,
                lhs,
                rhs,
                ..
            } => {
                // Full-width `q * c` or `c * q`
                for &(a, b) in &[(*lhs, *rhs), (*rhs, *lhs)] {
                    if let Some((_, div_rhs, div_ty, _, _, rhs_c)) = divs.get(&a)
                        && ty == div_ty
                        && (b == *div_rhs
                            || (rhs_c.is_some() && fn_consts.get(&b).map(|(_, v)| *v) == *rhs_c))
                    {
                        mul_of_div.insert(*dst, (a, false));
                        break;
                    }
                    // Narrowed `u8`: `(q as u8) * (C as u8)` for `1 <= C <= 255`
                    if *ty == IrType::Int(IntType::U8)
                        && let Some(&q_u16) = trunc_u8.get(&a)
                        && let Some((_, _, IrType::Int(IntType::U16), _, _, Some(c_val))) =
                            divs.get(&q_u16)
                        && (1..=255).contains(c_val)
                        && fn_consts.get(&b).is_some_and(|(_, v)| *v == *c_val)
                    {
                        mul_of_div.insert(*dst, (q_u16, true));
                        break;
                    }
                }
            }
            IrInst::BinOp {
                op: IrBinOp::Sub,
                ty,
                lhs,
                rhs,
                ..
            } => {
                if let Some(&(div_dst, is_u8)) = mul_of_div.get(rhs)
                    && let Some((div_lhs, _, div_ty, _, lhs_s, _)) = divs.get(&div_dst)
                {
                    let same_x = |cand_x: ValueId| -> bool {
                        cand_x == *div_lhs
                            || (lhs_s.is_some_and(|s| !clobbered_slots.contains(&s))
                                && val_slot.get(&cand_x).copied() == *lhs_s)
                    };
                    if !is_u8 && ty == div_ty && same_x(*lhs) {
                        replacements.push((idx, div_dst, false));
                    } else if is_u8
                        && *ty == IrType::Int(IntType::U8)
                        && let Some(&x_u16) = trunc_u8.get(lhs)
                        && same_x(x_u16)
                    {
                        replacements.push((idx, div_dst, true));
                    }
                }
            }
            _ => {}
        }
    }

    // Apply in reverse order so instruction indices stay valid when inserting `Rem` for u8-narrowed sites.
    for (sub_idx, div_dst, is_u8) in replacements.into_iter().rev() {
        let Some((div_lhs, div_rhs, div_ty, div_mode, _, _)) = divs.get(&div_dst).cloned() else {
            continue;
        };
        let Some(sub_dst) = bb.insts[sub_idx].dst() else {
            continue;
        };
        if !is_u8 {
            bb.insts[sub_idx] = IrInst::BinOp {
                dst: sub_dst,
                op: IrBinOp::Rem,
                mode: div_mode,
                ty: div_ty,
                lhs: div_lhs,
                rhs: div_rhs,
                site_id: 0,
            };
        } else {
            let rem_v = *next_val;
            *next_val += 1;
            bb.insts[sub_idx] = IrInst::Cast {
                dst: sub_dst,
                val: rem_v,
                from_ty: IrType::Int(IntType::U16),
                to_ty: IrType::Int(IntType::U8),
            };
            bb.insts.insert(
                sub_idx,
                IrInst::BinOp {
                    dst: rem_v,
                    op: IrBinOp::Rem,
                    mode: div_mode,
                    ty: IrType::Int(IntType::U16),
                    lhs: div_lhs,
                    rhs: div_rhs,
                    site_id: 0,
                },
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_fn(
        locals: Vec<LocalSlot>,
        ret_ty: IrType,
        blocks: Vec<BasicBlock>,
        next_val: ValueId,
    ) -> IrFunction {
        IrFunction {
            id: 0,
            name: "f".into(),
            is_pub: false,
            inline_hint: InlineHint::Auto,
            is_hot: false,
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            param_count: 0,
            locals,
            ret_ty,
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
            blocks,
            next_val,
        }
    }

    #[test]
    fn colocate_div_rem_invalidates_slot_across_store_local() {
        let u8t = IrType::Int(IntType::U8);
        let mut func = make_fn(
            vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: u8t.clone(),
                mutable: true,
            }],
            u8t.clone(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::ConstInt {
                        dst: 0,
                        ty: u8t.clone(),
                        val: 10,
                    },
                    IrInst::ConstInt {
                        dst: 1,
                        ty: u8t.clone(),
                        val: 7,
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 3,
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::LoadLocal {
                        dst: 3,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::StoreLocal {
                        slot: 0,
                        val: 1,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 4,
                        op: IrBinOp::Div,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 3,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::LoadLocal {
                        dst: 5,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::BinOp {
                        dst: 6,
                        op: IrBinOp::Rem,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 5,
                        rhs: 2,
                        site_id: 0,
                    },
                ],
                term: Terminator::Return(Some(6)),
            }],
            7,
        );

        colocate_div_rem(&mut func);
        let rem = func.blocks[0]
            .insts
            .iter()
            .find(|i| {
                matches!(
                    i,
                    IrInst::BinOp {
                        op: IrBinOp::Rem,
                        ..
                    }
                )
            })
            .unwrap();
        match rem {
            IrInst::BinOp { lhs, .. } => assert_eq!(
                *lhs, 5,
                "Rem must keep post-store LoadLocal `v5` instead of stale `v3`"
            ),
            _ => unreachable!(),
        }
    }

    #[test]
    fn rematerialize_cross_block_local_loads_respects_loop_backedge_store() {
        let u8t = IrType::Int(IntType::U8);
        let mut func = make_fn(
            vec![LocalSlot {
                id: 0,
                name: "x".into(),
                ty: u8t.clone(),
                mutable: true,
            }],
            u8t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 0,
                            ty: u8t.clone(),
                            val: 5,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 0,
                            ty: u8t.clone(),
                        },
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 0,
                            ty: u8t.clone(),
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u8t.clone(),
                            val: 1,
                        },
                        IrInst::BinOp {
                            dst: 3,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u8t.clone(),
                            lhs: 1,
                            rhs: 2,
                            site_id: 0,
                        },
                        IrInst::StoreLocal {
                            slot: 0,
                            val: 3,
                            ty: u8t.clone(),
                        },
                        IrInst::ConstBool { dst: 4, val: false },
                    ],
                    term: Terminator::Branch {
                        cond: 4,
                        then_bb: 1,
                        else_bb: 2,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![],
                    term: Terminator::Return(Some(3)),
                },
            ],
            5,
        );

        assert!(
            !rematerialize_cross_block_local_loads(&mut func),
            "must not rematerialize preheader LoadLocal into loop header that mutates the slot on its backedge"
        );
    }

    #[test]
    fn issue577_coalesces_adjacent_const_offset_index_addrs_into_field_addrs() {
        let u8t = IrType::Int(IntType::U8);
        let mut func = make_fn(
            vec![LocalSlot {
                id: 0,
                name: "base".into(),
                ty: u8t.clone(),
                mutable: false,
            }],
            u8t.clone(),
            vec![BasicBlock {
                id: 0,
                insts: vec![
                    IrInst::AddrGlobal { dst: 0, global: 0 },
                    IrInst::LoadLocal {
                        dst: 1,
                        slot: 0,
                        ty: u8t.clone(),
                    },
                    IrInst::ConstInt {
                        dst: 2,
                        ty: u8t.clone(),
                        val: 2,
                    },
                    IrInst::BinOp {
                        dst: 3,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 2,
                        site_id: 0,
                    },
                    IrInst::IndexAddr {
                        dst: 4,
                        base: 0,
                        index: 3,
                        elem_size: 1,
                        len: 32,
                        site_id: 0,
                    },
                    IrInst::LoadPtr {
                        dst: 5,
                        addr: 4,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::IndexAddr {
                        dst: 6,
                        base: 0,
                        index: 1,
                        elem_size: 1,
                        len: 32,
                        site_id: 1,
                    },
                    IrInst::LoadPtr {
                        dst: 7,
                        addr: 6,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::ConstInt {
                        dst: 8,
                        ty: u8t.clone(),
                        val: 1,
                    },
                    IrInst::BinOp {
                        dst: 9,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 1,
                        rhs: 8,
                        site_id: 2,
                    },
                    IrInst::IndexAddr {
                        dst: 10,
                        base: 0,
                        index: 9,
                        elem_size: 1,
                        len: 32,
                        site_id: 2,
                    },
                    IrInst::LoadPtr {
                        dst: 11,
                        addr: 10,
                        ty: u8t.clone(),
                        volatile: false,
                    },
                    IrInst::BinOp {
                        dst: 12,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t.clone(),
                        lhs: 5,
                        rhs: 7,
                        site_id: 3,
                    },
                    IrInst::BinOp {
                        dst: 13,
                        op: IrBinOp::Add,
                        mode: ArithMode::Wrapping,
                        ty: u8t,
                        lhs: 12,
                        rhs: 11,
                        site_id: 4,
                    },
                ],
                term: Terminator::Return(Some(13)),
            }],
            14,
        );

        assert!(coalesce_offset_index_addrs_with_policy(
            &mut func, 127, true
        ));
        let idx_count = func.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::IndexAddr { .. }))
            .count();
        let field_count = func.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, IrInst::FieldAddr { .. }))
            .count();
        assert_eq!(
            idx_count, 1,
            "3 offset IndexAddrs must coalesce to 1 base IndexAddr"
        );
        assert_eq!(field_count, 2, "offsets +1 and +2 must become FieldAddrs");
    }

    #[test]
    fn issue637_promote_reuses_dominated_sole_store_slot_and_rejects_loop_carried() {
        let i16t = IrType::Int(IntType::I16);
        // 1. Positive: `v` computed in bb0, used in bb0 (Call) and stored to sole-store slot `s`
        //    in dominated bb1, with all loads of `s` dominated by bb1 (in bb2). Must reuse `s`
        //    directly without allocating `__ssa_r` or leaving a StoreLocal copy in bb1.
        let mut f_pos = make_fn(
            vec![
                LocalSlot {
                    id: 0,
                    name: "p".into(),
                    ty: i16t.clone(),
                    mutable: false,
                },
                LocalSlot {
                    id: 1,
                    name: "saved".into(),
                    ty: i16t.clone(),
                    mutable: false,
                },
            ],
            i16t.clone(),
            vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 0,
                            slot: 0,
                            ty: i16t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 1,
                            ty: i16t.clone(),
                            val: 7,
                        },
                        IrInst::BinOp {
                            dst: 2,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: i16t.clone(),
                            lhs: 0,
                            rhs: 1,
                            site_id: 0,
                        },
                        IrInst::Call {
                            dst: Some(3),
                            func: 0,
                            args: vec![2],
                        },
                        IrInst::ConstInt {
                            dst: 4,
                            ty: i16t.clone(),
                            val: 0,
                        },
                        IrInst::BinOp {
                            dst: 5,
                            op: IrBinOp::Ne,
                            mode: ArithMode::Wrapping,
                            ty: i16t.clone(),
                            lhs: 3,
                            rhs: 4,
                            site_id: 1,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 5,
                        then_bb: 1,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 1,
                    insts: vec![IrInst::StoreLocal {
                        slot: 1,
                        val: 2,
                        ty: i16t.clone(),
                    }],
                    term: Terminator::Goto(2),
                },
                BasicBlock {
                    id: 2,
                    insts: vec![IrInst::LoadLocal {
                        dst: 6,
                        slot: 1,
                        ty: i16t.clone(),
                    }],
                    term: Terminator::Return(Some(6)),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![IrInst::ConstInt {
                        dst: 7,
                        ty: i16t.clone(),
                        val: 0,
                    }],
                    term: Terminator::Return(Some(7)),
                },
            ],
            8,
        );
        f_pos.param_count = 1;
        let orig_locals = f_pos.locals.len();
        assert!(promote_multi_use_ssa_to_slots(
            &mut f_pos,
            std::slice::from_ref(&i16t),
            &[]
        ));
        assert_eq!(
            f_pos.locals.len(),
            orig_locals,
            "must reuse existing slot 1 instead of allocating a duplicate __ssa_r slot: {:?}",
            f_pos.locals
        );
        assert!(
            f_pos.blocks[1].insts.is_empty(),
            "bb1 must not retain a RAM-to-RAM StoreLocal copy: {:?}",
            f_pos.blocks[1].insts
        );
        assert!(
            f_pos.blocks[0].insts.iter().any(|i| matches!(
                i,
                IrInst::StoreLocal {
                    slot: 1,
                    val: 2,
                    ..
                }
            )),
            "bb0 must store v2 directly into slot 1: {:?}",
            f_pos.blocks[0].insts
        );

        // 2. Negative soundness: if slot 1 is read in bb2 AFTER a branch that can bypass bb1
        //    (e.g. a loop-carried conditional update), bb1 does NOT dominate bb2, so slot 1
        //    must NOT be overwritten unconditionally in bb0.
        let mut f_neg = f_pos.clone();
        // Rebuild f_neg with bb0 -> (bb1 | bb2), bb1 -> bb2 so bb1 does not dominate bb2.
        f_neg.locals.truncate(2);
        f_neg.blocks[0]
            .insts
            .retain(|i| !matches!(i, IrInst::StoreLocal { slot: 1, .. }));
        f_neg.blocks[0].term = Terminator::Branch {
            cond: 5,
            then_bb: 1,
            else_bb: 2,
        };
        f_neg.blocks[1].insts = vec![IrInst::StoreLocal {
            slot: 1,
            val: 2,
            ty: i16t.clone(),
        }];
        f_neg.blocks[0]
            .insts
            .retain(|i| !matches!(i, IrInst::LoadLocal { slot: 1, .. }));
        if let IrInst::Call { args, .. } = &mut f_neg.blocks[0].insts[3] {
            args[0] = 2;
        }
        assert!(promote_multi_use_ssa_to_slots(
            &mut f_neg,
            std::slice::from_ref(&i16t),
            &[]
        ));
        assert!(
            f_neg.blocks[1]
                .insts
                .iter()
                .any(|i| matches!(i, IrInst::StoreLocal { slot: 1, .. })),
            "conditional store in non-dominating bb1 must stay in bb1: {:?}",
            f_neg.blocks[1].insts
        );
    }
}
