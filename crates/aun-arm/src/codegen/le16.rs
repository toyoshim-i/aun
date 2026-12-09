use super::*;
use std::collections::{HashMap, HashSet};

/// Coalesced little-endian 16-bit load `(buf[i] as u16) | ((buf[i + 1] as u16) << 8)`
/// (optionally sign-extended to `i32` via `as i16 as i32`) emitted as a single
/// `ldrh`/`ldrsh` on Cortex-M33 (#289).
#[derive(Clone, Copy)]
pub(super) struct CoalescedLe16 {
    pub(super) dst: ValueId,
    pub(super) base: ValueId,
    pub(super) index: ValueId,
    /// When `Some(off)`, `base` is already the byte address pointer and the load is
    /// `ldrh`/`ldrsh rD, [rBase, #off]` (`FieldAddr`-based LE16 pair, #343).
    pub(super) byte_offset: Option<u16>,
    pub(super) dst_sz: u16,
    pub(super) signed: bool,
}

pub(super) fn detect_le16_loads(
    program: &IrProgram,
    layout: &LayoutArm,
    fid: u32,
    insts: &[IrInst],
    total_uses: &HashMap<ValueId, usize>,
    fn_consts: &HashMap<ValueId, (u32, u16)>,
    fn_val_regs: &HashMap<ValueId, &'static str>,
) -> (HashSet<usize>, HashMap<usize, CoalescedLe16>) {
    let mut skip = HashSet::new();
    let mut emit_at = HashMap::new();

    // Map ValueId -> instruction index in this BB.
    let mut def_idx: HashMap<ValueId, usize> = HashMap::new();
    for (i, inst) in insts.iter().enumerate() {
        if let Some(d) = inst.dst() {
            def_idx.insert(d, i);
        }
    }

    let is_mem_barrier = |inst: &IrInst| {
        matches!(
            inst,
            IrInst::StorePtr { .. }
                | IrInst::MemCopy { .. }
                | IrInst::MemSet { .. }
                | IrInst::MemFill { .. }
                | IrInst::Call { .. }
                | IrInst::StateTransition { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::InlineAsm { .. }
        )
    };

    for (or_i, inst) in insts.iter().enumerate() {
        let IrInst::BinOp {
            dst: or_dst,
            op: IrBinOp::BitOr,
            ty: or_ty,
            lhs,
            rhs,
            ..
        } = inst
        else {
            continue;
        };
        if type_size(program, or_ty) != 2 {
            continue;
        }
        // Match either `(lo16 | (hi16 << 8))` or `((hi16 << 8) | lo16)`.
        let mut matched = None;
        for (lo_cand, hi_sh_cand) in [(*lhs, *rhs), (*rhs, *lhs)] {
            let Some(&hi_sh_i) = def_idx.get(&hi_sh_cand) else {
                continue;
            };
            if total_uses.get(&hi_sh_cand).copied().unwrap_or(0) != 1 {
                continue;
            }
            let IrInst::BinOp {
                op: IrBinOp::Shl,
                lhs: hi16_v,
                rhs: sh_amt,
                ..
            } = &insts[hi_sh_i]
            else {
                continue;
            };
            if fn_consts.get(sh_amt).map(|&(c, _)| c) != Some(8) {
                continue;
            }
            let (Some(&lo16_i), Some(&hi16_i)) = (def_idx.get(&lo_cand), def_idx.get(hi16_v))
            else {
                continue;
            };
            if total_uses.get(&lo_cand).copied().unwrap_or(0) != 1
                || total_uses.get(hi16_v).copied().unwrap_or(0) != 1
            {
                continue;
            }
            let (
                IrInst::Cast {
                    val: b_lo_v,
                    from_ty: lo_from,
                    to_ty: lo_to,
                    ..
                },
                IrInst::Cast {
                    val: b_hi_v,
                    from_ty: hi_from,
                    to_ty: hi_to,
                    ..
                },
            ) = (&insts[lo16_i], &insts[hi16_i])
            else {
                continue;
            };
            if type_size(program, lo_from) != 1
                || is_signed_ty(lo_from)
                || type_size(program, lo_to) != 2
                || type_size(program, hi_from) != 1
                || is_signed_ty(hi_from)
                || type_size(program, hi_to) != 2
            {
                continue;
            }
            let (Some(&b_lo_i), Some(&b_hi_i)) = (def_idx.get(b_lo_v), def_idx.get(b_hi_v)) else {
                continue;
            };
            if total_uses.get(b_lo_v).copied().unwrap_or(0) != 1
                || total_uses.get(b_hi_v).copied().unwrap_or(0) != 1
            {
                continue;
            }
            let (
                IrInst::LoadPtr {
                    addr: addr_lo_v,
                    ty: ld_lo_ty,
                    volatile: false,
                    ..
                },
                IrInst::LoadPtr {
                    addr: addr_hi_v,
                    ty: ld_hi_ty,
                    volatile: false,
                    ..
                },
            ) = (&insts[b_lo_i], &insts[b_hi_i])
            else {
                continue;
            };
            if type_size(program, ld_lo_ty) != 1 || type_size(program, ld_hi_ty) != 1 {
                continue;
            }
            let addr_lo_i_opt = def_idx.get(addr_lo_v).copied();
            let Some(&addr_hi_i) = def_idx.get(addr_hi_v) else {
                continue;
            };
            let first_load = b_lo_i.min(b_hi_i);
            if insts[first_load..=or_i].iter().any(is_mem_barrier) {
                continue;
            }
            if let Some(addr_lo_i) = addr_lo_i_opt
                && let (
                    IrInst::IndexAddr {
                        base: base_lo,
                        index: idx_lo,
                        elem_size: 1,
                        ..
                    },
                    IrInst::IndexAddr {
                        base: base_hi,
                        index: idx_hi_v,
                        elem_size: 1,
                        ..
                    },
                ) = (&insts[addr_lo_i], &insts[addr_hi_i])
                && base_lo == base_hi
                && let Some(&idx_hi_i) = def_idx.get(idx_hi_v)
            {
                let resolve_add = |v: ValueId| -> (ValueId, u32) {
                    if let Some(&di) = def_idx.get(&v)
                        && let IrInst::BinOp {
                            op: IrBinOp::Add,
                            lhs: al,
                            rhs: ar,
                            ..
                        } = &insts[di]
                    {
                        if let Some(&(c, _)) = fn_consts.get(ar) {
                            return (*al, c);
                        }
                        if let Some(&(c, _)) = fn_consts.get(al) {
                            return (*ar, c);
                        }
                    }
                    (v, 0)
                };
                let (lo_root, lo_off) = resolve_add(*idx_lo);
                let (hi_root, hi_off) = resolve_add(*idx_hi_v);
                let is_plus_one = (hi_root == *idx_lo && hi_off == 1)
                    || (hi_root == lo_root && hi_off == lo_off.wrapping_add(1));
                if is_plus_one {
                    matched = Some((
                        *base_lo,
                        *idx_lo,
                        None,
                        Some(addr_lo_i),
                        addr_hi_i,
                        Some(idx_hi_i),
                        b_lo_i,
                        b_hi_i,
                        lo16_i,
                        hi16_i,
                        hi_sh_i,
                        *addr_lo_v,
                        *addr_hi_v,
                        Some(*idx_hi_v),
                    ));
                    break;
                }
            } else if let IrInst::FieldAddr {
                base: base_hi,
                byte_offset: off_hi,
                ..
            } = &insts[addr_hi_i]
            {
                let field_lo: Option<(ValueId, u16, Option<usize>)> = if let Some(addr_lo_i) =
                    addr_lo_i_opt
                    && let IrInst::FieldAddr {
                        base: base_lo,
                        byte_offset: off_lo,
                        ..
                    } = &insts[addr_lo_i]
                    && base_lo == base_hi
                    && *off_hi == off_lo.wrapping_add(1)
                    && *off_lo <= 4095
                {
                    Some((*base_lo, *off_lo, Some(addr_lo_i)))
                } else if *addr_lo_v == *base_hi && *off_hi == 1 {
                    Some((*base_hi, 0, None))
                } else {
                    None
                };
                if let Some((base_ptr, off_lo, lo_def_opt)) = field_lo {
                    matched = Some((
                        base_ptr,
                        base_ptr,
                        Some(off_lo),
                        lo_def_opt,
                        addr_hi_i,
                        None,
                        b_lo_i,
                        b_hi_i,
                        lo16_i,
                        hi16_i,
                        hi_sh_i,
                        *addr_lo_v,
                        *addr_hi_v,
                        None,
                    ));
                    break;
                }
            }
        }
        let Some((
            base,
            index,
            byte_offset,
            addr_lo_i_opt,
            addr_hi_i,
            idx_hi_i_opt,
            b_lo_i,
            b_hi_i,
            lo16_i,
            hi16_i,
            hi_sh_i,
            addr_lo_v,
            addr_hi_v,
            idx_hi_v_opt,
        )) = matched
        else {
            continue;
        };

        // Optionally absorb trailing `(or_dst as i16) as i32` into a single `ldrsh`.
        let mut emit_idx = or_i;
        let mut final_dst = *or_dst;
        let mut final_sz = 2u16;
        let mut signed = false;
        let mut extra_skips: Vec<usize> = Vec::new();
        if total_uses.get(or_dst).copied().unwrap_or(0) == 1
            && let Some(s16_i) = (or_i + 1..insts.len()).find(|&k| {
                matches!(
                    &insts[k],
                    IrInst::Cast { val, from_ty, to_ty, .. }
                        if val == or_dst
                            && type_size(program, from_ty) == 2
                            && type_size(program, to_ty) == 2
                            && is_signed_ty(to_ty)
                )
            })
            && !insts[or_i..=s16_i].iter().any(is_mem_barrier)
            && let Some(s16_dst) = insts[s16_i].dst()
            && total_uses.get(&s16_dst).copied().unwrap_or(0) == 1
            && let Some(s32_i) = (s16_i + 1..insts.len()).find(|&k| {
                matches!(
                    &insts[k],
                    IrInst::Cast { val, from_ty, to_ty, .. }
                        if *val == s16_dst
                            && type_size(program, from_ty) == 2
                            && is_signed_ty(from_ty)
                            && type_size(program, to_ty) == 4
                            && is_signed_ty(to_ty)
                )
            })
            && !insts[s16_i..=s32_i].iter().any(is_mem_barrier)
            && let Some(s32_dst) = insts[s32_i].dst()
        {
            extra_skips.push(or_i);
            extra_skips.push(s16_i);
            emit_idx = s32_i;
            final_dst = s32_dst;
            final_sz = 4;
            signed = true;
        }

        // Verify `base` and `index` storage are not clobbered before `emit_idx`.
        let base_reg = fn_val_regs.get(&base).copied();
        let idx_reg = fn_val_regs.get(&index).copied();
        let base_addr = layout.val_addrs.get(&(fid, base)).copied();
        let idx_addr = layout.val_addrs.get(&(fid, index)).copied();
        let base_sz = u32::from(layout.val_sizes.get(&(fid, base)).copied().unwrap_or(4));
        let idx_sz = u32::from(layout.val_sizes.get(&(fid, index)).copied().unwrap_or(4));
        let scan_start = addr_lo_i_opt.unwrap_or(b_lo_i).min(b_lo_i);
        let mut clobbered = false;
        for (mid_i, mid) in insts[scan_start + 1..emit_idx].iter().enumerate() {
            let abs_mid = scan_start + 1 + mid_i;
            if matches!(mid, IrInst::ConstInt { .. } | IrInst::ConstBool { .. })
                || [b_lo_i, b_hi_i, lo16_i, hi16_i, hi_sh_i, addr_hi_i].contains(&abs_mid)
                || addr_lo_i_opt == Some(abs_mid)
                || idx_hi_i_opt == Some(abs_mid)
                || extra_skips.contains(&abs_mid)
            {
                continue;
            }
            if let Some(d) = mid.dst() {
                let d_reg = fn_val_regs.get(&d).copied();
                if d_reg.is_some()
                    && (d_reg == base_reg || (byte_offset.is_none() && d_reg == idx_reg))
                {
                    clobbered = true;
                    break;
                }
                if let Some(da) = layout.val_addrs.get(&(fid, d)).copied() {
                    let dsz = u32::from(layout.val_sizes.get(&(fid, d)).copied().unwrap_or(4));
                    if base_reg.is_none()
                        && let Some(ba) = base_addr
                        && da < ba + base_sz
                        && ba < da + dsz
                    {
                        clobbered = true;
                        break;
                    }
                    if byte_offset.is_none()
                        && idx_reg.is_none()
                        && let Some(ia) = idx_addr
                        && da < ia + idx_sz
                        && ia < da + dsz
                    {
                        clobbered = true;
                        break;
                    }
                }
            }
        }
        if clobbered {
            continue;
        }

        skip.insert(b_lo_i);
        skip.insert(b_hi_i);
        skip.insert(lo16_i);
        skip.insert(hi16_i);
        skip.insert(hi_sh_i);
        if let Some(addr_lo_i) = addr_lo_i_opt
            && total_uses.get(&addr_lo_v).copied().unwrap_or(0) == 1
        {
            skip.insert(addr_lo_i);
        }
        if total_uses.get(&addr_hi_v).copied().unwrap_or(0) == 1 {
            skip.insert(addr_hi_i);
            if let (Some(idx_hi_i), Some(idx_hi_v)) = (idx_hi_i_opt, idx_hi_v_opt)
                && total_uses.get(&idx_hi_v).copied().unwrap_or(0) == 1
            {
                skip.insert(idx_hi_i);
            }
        }
        for s in extra_skips {
            skip.insert(s);
        }
        emit_at.insert(
            emit_idx,
            CoalescedLe16 {
                dst: final_dst,
                base,
                index,
                byte_offset,
                dst_sz: final_sz,
                signed,
            },
        );
    }

    (skip, emit_at)
}
