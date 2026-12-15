//! Target-independent little-endian 16-bit byte-pair load coalescing detector (`aun-ir::le16`).
//!
//! Recognizes `(buf[i] as u16) | ((buf[i + 1] as u16) << 8)` (both `IndexAddr` and
//! `FieldAddr` forms, plus optional trailing `as i16 as i32` sign extension) so any
//! little-endian backend with unaligned 16-bit loads (ARM `ldrh`/`ldrsh`, AArch64
//! `ldrh`/`ldrsh`, WASM `i32.load16_u`/`i32.load16_s`, i8086, Z80, pi32v2) can emit
//! a single 16-bit load instead of two byte loads, a shift, and an OR.

use crate::{IrBinOp, IrInst, IrProgram, IrType, ValueId};
use std::collections::{HashMap, HashSet};

/// Coalesced little-endian 16-bit load `(buf[i] as u16) | ((buf[i + 1] as u16) << 8)`
/// (optionally sign-extended to `i32` via `as i16 as i32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CoalescedLe16 {
    pub dst: ValueId,
    pub base: ValueId,
    pub index: ValueId,
    /// When `Some(off)`, `base` is already the byte address pointer and the load is
    /// at `[base + off]` (`FieldAddr`-based LE16 pair, #343).
    pub byte_offset: Option<u16>,
    pub dst_sz: u16,
    pub signed: bool,
}

fn is_signed_ty(ty: &IrType) -> bool {
    match ty {
        IrType::Int(it) => it.is_signed(),
        IrType::Fixed { base, .. } => base.is_signed(),
        _ => false,
    }
}

/// Scans a single basic block's instruction list for coalescable little-endian 16-bit
/// byte-pair loads.
///
/// - `max_field_offset`: maximum allowed `FieldAddr` byte offset (e.g. `4095` for Thumb-2,
///   `u16::MAX` for WASM/i8086).
/// - `storage_conflicts(a, b)`: returns `true` if writing SSA value `a` could overwrite the
///   physical register or static RAM storage holding SSA value `b`.
///
/// Returns `(skip_indices, emit_at)` where `skip_indices` are instruction indices absorbed
/// into a coalesced load and `emit_at` maps the emission index to its [`CoalescedLe16`].
pub fn detect_le16_loads(
    program: &IrProgram,
    insts: &[IrInst],
    total_uses: &HashMap<ValueId, usize>,
    fn_consts: &HashMap<ValueId, (u32, u16)>,
    max_field_offset: u16,
    storage_conflicts: impl Fn(ValueId, ValueId) -> bool,
) -> (HashSet<usize>, HashMap<usize, CoalescedLe16>) {
    let mut skip = HashSet::new();
    let mut emit_at = HashMap::new();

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
        if program.type_size(or_ty) != 2 {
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
            if program.type_size(lo_from) != 1
                || is_signed_ty(lo_from)
                || program.type_size(lo_to) != 2
                || program.type_size(hi_from) != 1
                || is_signed_ty(hi_from)
                || program.type_size(hi_to) != 2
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
            if program.type_size(ld_lo_ty) != 1 || program.type_size(ld_hi_ty) != 1 {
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
            {
                let idx_hi_i_opt = def_idx.get(idx_hi_v).copied();
                let resolve_add_sub = |v: ValueId| -> (ValueId, u32) {
                    if let Some(&di) = def_idx.get(&v)
                        && let IrInst::BinOp {
                            op,
                            ty,
                            lhs: al,
                            rhs: ar,
                            ..
                        } = &insts[di]
                        // Narrow indices can wrap between the two bytes (#530).
                        && program.type_size(ty) == 4
                    {
                        match op {
                            IrBinOp::Add => {
                                if let Some(&(c, _)) = fn_consts.get(ar) {
                                    return (*al, c);
                                }
                                if let Some(&(c, _)) = fn_consts.get(al) {
                                    return (*ar, c);
                                }
                            }
                            IrBinOp::Sub => {
                                if let Some(&(c, _)) = fn_consts.get(ar) {
                                    return (*al, c.wrapping_neg());
                                }
                            }
                            _ => {}
                        }
                    }
                    (v, 0)
                };
                let (lo_root, lo_off) = resolve_add_sub(*idx_lo);
                let (hi_root, hi_off) = resolve_add_sub(*idx_hi_v);
                let is_plus_one = (hi_root == *idx_lo && hi_off == 1)
                    || (hi_root == lo_root && hi_off == lo_off.wrapping_add(1));
                if is_plus_one {
                    matched = Some((
                        *base_lo,
                        *idx_lo,
                        None,
                        Some(addr_lo_i),
                        addr_hi_i,
                        idx_hi_i_opt,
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
                    && *off_lo <= max_field_offset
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

        // Optionally absorb trailing `(or_dst as i16) as i32` into a single signed 16-bit load.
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
                            && program.type_size(from_ty) == 2
                            && program.type_size(to_ty) == 2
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
                            && program.type_size(from_ty) == 2
                            && is_signed_ty(from_ty)
                            && program.type_size(to_ty) == 4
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
            if let Some(d) = mid.dst()
                && (storage_conflicts(d, base)
                    || (byte_offset.is_none() && storage_conflicts(d, index)))
            {
                clobbered = true;
                break;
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
