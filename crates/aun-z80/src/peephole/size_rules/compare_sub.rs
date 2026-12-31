//! Reuse of a 16/32-bit compare difference by the subtraction that follows the branch.

use super::lir_query::{Ld16Src, is_or_a, is_sbc_hl_de, label_of, ld16_src};
use super::slot_buf::{SlotBuf, is_ex_de_hl, ld16_at, next_slot, st16_mem};
use crate::lir::{Cond, LirInst, LirLine, Op8, Reg8, Reg16, SymExpr};
use crate::peephole::size_peep::{cond_jump_lir, is_hl_dead_lir, is_reg8_dead_lir};
use std::collections::HashMap;

/// Reuses the difference of a `u16` compare in a single-predecessor successor that subtracts the
/// same operands (#407.2).
pub(super) fn reuse_u16_compare_difference(
    buf: &mut SlotBuf,
    preds: &HashMap<String, usize>,
    i: usize,
) -> Option<usize> {
    let SlotBuf {
        out,
        live,
        label_idx,
        changed,
        ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let Some(m1) = ld16_src(cur, Reg16::HL)
        && let Some(i_de) = next_slot(out, i + 1)
        && let Some(m2) = out[i_de].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
        && let Some(i_ora) = next_slot(out, i_de + 1)
        && out[i_ora].as_ref().is_some_and(is_or_a)
        && let Some(i_sbc) = next_slot(out, i_ora + 1)
        && out[i_sbc].as_ref().is_some_and(is_sbc_hl_de)
        && let Some(i_br) = next_slot(out, i_sbc + 1)
        && let Some((cc, tgt)) = out[i_br].as_ref().and_then(cond_jump_lir)
        && matches!(cc, Cond::C | Cond::NC)
    {
        let tgt_s = tgt.to_string();
        for b0 in single_pred_branch_starts(out, preds, label_idx, i_br, &tgt_s)
            .into_iter()
            .flatten()
        {
            if out[b0].as_ref().and_then(|l| ld16_src(l, Reg16::HL)) == Some(m1.clone())
                && let Some(b1) = next_slot(out, b0 + 1)
            {
                let (b_ora, b_sbc) =
                    if out[b1].as_ref().and_then(|l| ld16_src(l, Reg16::DE)) == Some(m2.clone()) {
                        let o = next_slot(out, b1 + 1);
                        (o, o.and_then(|x| next_slot(out, x + 1)))
                    } else {
                        (Some(b1), next_slot(out, b1 + 1))
                    };
                if let (Some(bo), Some(bs)) = (b_ora, b_sbc)
                    && out[bo].as_ref().is_some_and(is_or_a)
                    && out[bs].as_ref().is_some_and(is_sbc_hl_de)
                {
                    live.clear_range(out, b0..bs + 1);
                    *changed = true;
                }
            }
        }
        return Some(i_br + 1);
    }
    None
}

/// [`reuse_u16_compare_difference`] for `u32`: the low word is kept in `BC`, or on the stack for
/// `DE` (#407.3, #413).
pub(super) fn reuse_u32_compare_difference(
    buf: &mut SlotBuf,
    preds: &HashMap<String, usize>,
    i: usize,
) -> Option<usize> {
    let SlotBuf {
        out,
        live,
        label_idx,
        insertions,
        changed,
    } = buf;
    let cur = out[i].as_ref()?;
    if let Some(alo) = ld16_src(cur, Reg16::HL)
        && let Some(i1) = next_slot(out, i + 1)
        && let Some(blo) = out[i1].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
        && let Some(i2) = next_slot(out, i1 + 1)
        && out[i2].as_ref().is_some_and(is_or_a)
        && let Some(i3) = next_slot(out, i2 + 1)
        && out[i3].as_ref().is_some_and(is_sbc_hl_de)
        && let Some(i4) = next_slot(out, i3 + 1)
        && let Some(ahi) = out[i4].as_ref().and_then(|l| ld16_src(l, Reg16::HL))
        && let Some(i5) = next_slot(out, i4 + 1)
        && let Some(bhi) = out[i5].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
        && let Some(i6) = next_slot(out, i5 + 1)
        && out[i6].as_ref().is_some_and(is_sbc_hl_de)
        && let Some(i7) = next_slot(out, i6 + 1)
        && let Some((cc, tgt)) = out[i7].as_ref().and_then(cond_jump_lir)
        && matches!(cc, Cond::C | Cond::NC)
    {
        let bc_dead = is_reg8_dead_lir(live, out, i7, Reg8::B, true)
            && is_reg8_dead_lir(live, out, i7, Reg8::C, true);
        let de_dead = !bc_dead
            && is_reg8_dead_lir(live, out, i7, Reg8::D, true)
            && is_reg8_dead_lir(live, out, i7, Reg8::E, true);
        if !bc_dead && !de_dead {
            return Some(i7 + 1);
        }
        let lo_reg = if bc_dead { Reg16::BC } else { Reg16::DE };
        let tgt_s = tgt.to_string();
        let mut fused_here = false;
        for b0 in single_pred_branch_starts(out, preds, label_idx, i7, &tgt_s)
            .into_iter()
            .flatten()
        {
            if ld16_at(&out[b0], Reg16::HL).as_ref() == Some(&alo)
                && let Some(b1) = next_slot(out, b0 + 1)
                && ld16_at(&out[b1], Reg16::DE).as_ref() == Some(&blo)
                && let Some(b2) = next_slot(out, b1 + 1)
                && out[b2].as_ref().is_some_and(is_or_a)
                && let Some(b3) = next_slot(out, b2 + 1)
                && out[b3].as_ref().is_some_and(is_sbc_hl_de)
                && let Some(b4) = next_slot(out, b3 + 1)
                && let Some(dst_lo) = st16_mem(&out[b4], Reg16::HL)
                && !matches!(&ahi, Ld16Src::Mem(a) if a == dst_lo)
                && !matches!(&bhi, Ld16Src::Mem(a) if a == dst_lo)
                && let Some((dst_hi, b_end, swapped)) = match_u32_hi_sub(out, b4 + 1, &ahi, &bhi)
                && (!swapped || is_hl_dead_lir(live, out, b_end + 1))
                && ((bc_dead && !swapped)
                    || (is_reg8_dead_lir(live, out, b_end + 1, Reg8::D, true)
                        && is_reg8_dead_lir(live, out, b_end + 1, Reg8::E, true)))
            {
                let dst_lo_owned = dst_lo.clone();
                out[b0] = Some(LirLine::from(LirInst::St16Mem {
                    addr: dst_lo_owned,
                    src: lo_reg,
                }));
                out[b1] = Some(LirLine::from(LirInst::St16Mem {
                    addr: dst_hi,
                    src: Reg16::HL,
                }));
                live.refresh_indices(out, &[b0, b1]);
                live.clear_range(out, b2..b_end + 1);
                fused_here = true;
                *changed = true;
            }
        }
        if fused_here {
            if bc_dead {
                insertions.push((
                    i3,
                    vec![
                        LirLine::from(LirInst::Ld8 {
                            dst: Reg8::C,
                            src: Op8::Reg(Reg8::L),
                        }),
                        LirLine::from(LirInst::Ld8 {
                            dst: Reg8::B,
                            src: Op8::Reg(Reg8::H),
                        }),
                    ],
                ));
            } else {
                insertions.push((i3, vec![LirLine::from(LirInst::Push(Reg16::HL))]));
                insertions.push((i6, vec![LirLine::from(LirInst::Pop(Reg16::DE))]));
            }
        }
        return Some(i7 + 1);
    }
    None
}

/// First instruction of the taken and fall-through successors, where each has a single predecessor.
fn single_pred_branch_starts(
    out: &[Option<LirLine>],
    preds: &HashMap<String, usize>,
    label_idx: &HashMap<&str, usize>,
    br_idx: usize,
    tgt: &str,
) -> [Option<usize>; 2] {
    let taken = (preds.get(tgt).copied().unwrap_or(0) == 1)
        .then(|| label_idx.get(tgt).copied().filter(|&k| out[k].is_some()))
        .flatten()
        .and_then(|ti| next_slot(out, ti + 1));
    let fall =
        next_slot(out, br_idx + 1).and_then(|fi| match out[fi].as_ref().and_then(label_of) {
            Some(lbl) if preds.get(lbl).copied().unwrap_or(0) == 1 => next_slot(out, fi + 1),
            None => Some(fi),
            _ => None,
        });
    [taken, fall]
}

/// Matches the high-word half of a `u32` subtraction: destination, last slot, and whether the result
/// was swapped into `DE`.
fn match_u32_hi_sub(
    out: &[Option<LirLine>],
    start: usize,
    ahi: &Ld16Src,
    bhi: &Ld16Src,
) -> Option<(SymExpr, usize, bool)> {
    let b5 = next_slot(out, start)?;
    let b6 = next_slot(out, b5 + 1)?;
    let b7 = next_slot(out, b6 + 1)?;
    let (h5, d5) = (ld16_at(&out[b5], Reg16::HL), ld16_at(&out[b5], Reg16::DE));
    let (h6, d6) = (ld16_at(&out[b6], Reg16::HL), ld16_at(&out[b6], Reg16::DE));
    let b_sbc = if ((h5.as_ref() == Some(ahi) && d6.as_ref() == Some(bhi))
        || (d5.as_ref() == Some(bhi) && h6.as_ref() == Some(ahi)))
        && out[b7].as_ref().is_some_and(is_sbc_hl_de)
    {
        b7
    } else if h5.as_ref() == Some(bhi)
        && is_ex_de_hl(&out[b6])
        && ld16_at(&out[b7], Reg16::HL).as_ref() == Some(ahi)
    {
        next_slot(out, b7 + 1).filter(|&s| out[s].as_ref().is_some_and(is_sbc_hl_de))?
    } else {
        return None;
    };
    let s0 = next_slot(out, b_sbc + 1)?;
    if let Some(addr) = st16_mem(&out[s0], Reg16::HL) {
        return Some((addr.clone(), s0, false));
    }
    if is_ex_de_hl(&out[s0])
        && let Some(s1) = next_slot(out, s0 + 1)
        && let Some(addr) = st16_mem(&out[s1], Reg16::DE)
    {
        return Some((addr.clone(), s1, true));
    }
    None
}
