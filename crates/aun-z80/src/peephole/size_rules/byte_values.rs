//! 8-bit values: materialized constants, reloads of `A`, and byte stores.

use super::lir_query::{
    cond_jump_with_form, inst_of, is_add_hl_hl, is_xor_a, label_of, next_code, reg_dead_after,
    retain_non_deleted, uncond_jump,
};
use super::slot_buf::{SlotBuf, find_label, next_slot};
use crate::lir::{AluOp8, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};
use crate::peephole::size_peep::{cond_jump_lir, is_gpr8_reg, is_reg8_dead_lir, sym_expr_base_off};
use std::collections::HashMap;

/// Collapses short-circuit `0/1` materialization next to existing `ld r, 0x00; jr merge` /
/// `ld r, 0x01` blocks into `jr/jp <cc>, <true_lbl>` (-6 B, #410.3).
pub(super) fn branch_to_shared_bool_blocks(
    buf: &mut SlotBuf,
    label_refs: &HashMap<String, usize>,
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
    if matches!(
        cur.item,
        LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(1),
        })
    ) && let Some(i_jr) = next_slot(out, i + 1)
        && let Some((is_jr, cc, cmp_lbl)) = out[i_jr].as_ref().and_then(cond_jump_with_form)
        && label_refs.get(cmp_lbl).copied().unwrap_or(0) == 1
        && let Some(i_xor) = next_slot(out, i_jr + 1)
        && out[i_xor].as_ref().is_some_and(is_xor_a)
        && let Some(i_clbl) = next_slot(out, i_xor + 1)
        && out[i_clbl].as_ref().and_then(label_of) == Some(cmp_lbl)
        && let Some(i_ldr) = next_slot(out, i_clbl + 1)
        && let Some(LirItem::Inst(LirInst::Ld8 {
            dst: reg_r,
            src: Op8::Reg(Reg8::A),
        })) = out[i_ldr].as_ref().map(|l| &l.item)
        && is_gpr8_reg(*reg_r)
        && let Some(i_jm) = next_slot(out, i_ldr + 1)
        && let Some(merge_lbl) = out[i_jm].as_ref().and_then(uncond_jump)
        && let Some(i_flbl) = next_slot(out, i_jm + 1)
        && out[i_flbl].as_ref().and_then(label_of).is_some()
        && let Some(i_ld0) = next_slot(out, i_flbl + 1)
        && matches!(
            out[i_ld0].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 { dst, src: Op8::Imm(0) })) if dst == reg_r
        )
        && let Some(i_jf) = next_slot(out, i_ld0 + 1)
        && out[i_jf].as_ref().and_then(uncond_jump) == Some(merge_lbl)
        && let Some(i_tlbl) = next_slot(out, i_jf + 1)
        && let Some(true_lbl) = out[i_tlbl].as_ref().and_then(label_of)
        && let Some(i_ld1) = next_slot(out, i_tlbl + 1)
        && matches!(
            out[i_ld1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 { dst, src: Op8::Imm(1) })) if dst == reg_r
        )
        && let Some(merge_idx) = find_label(label_idx, out, merge_lbl)
        && is_reg8_dead_lir(live, out, merge_idx + 1, Reg8::A, true)
    {
        let true_reaches_merge = next_slot(out, i_ld1 + 1).is_some_and(|nx| {
            let l = out[nx].as_ref().unwrap();
            label_of(l) == Some(merge_lbl) || uncond_jump(l) == Some(merge_lbl)
        });
        if true_reaches_merge {
            let target = true_lbl.to_string();
            let jmp = if is_jr {
                LirInst::Jr {
                    cond: Some(cc),
                    target,
                }
            } else {
                LirInst::Jp {
                    cond: Some(cc),
                    target,
                }
            };
            live.set_slot(out, i, Some(LirLine::from(jmp)));
            live.clear_range(out, i + 1..i_jm + 1);
            *changed = true;
            return Some(i_flbl);
        }
    }
    None
}

/// `ld <r>, a; cp <imm>; jr|jp <cc>, <tgt>`: deletes `ld a, <r>` at the head of a
/// single-predecessor successor (-1 B per site, #414.3).
pub(super) fn drop_a_reload_after_cp_branch(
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
    if let LirItem::Inst(LirInst::Ld8 {
        dst: reg_r,
        src: Op8::Reg(Reg8::A),
    }) = cur.item
        && is_gpr8_reg(reg_r)
        && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Alu8 { op: AluOp8::Cp, .. }))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && let Some((_, tgt)) = out[i2].as_ref().and_then(cond_jump_lir)
    {
        let tgt_s = tgt.to_string();
        let mut cands = Vec::new();
        if preds.get(&tgt_s).copied().unwrap_or(0) == 1
            && let Some(ti) = find_label(label_idx, out, &tgt_s)
        {
            cands.push(ti);
        }
        if let Some(fi) = next_slot(out, i2 + 1)
            && let Some(flbl) = out[fi].as_ref().and_then(label_of)
            && preds.get(flbl).copied().unwrap_or(0) == 1
        {
            cands.push(fi);
        }
        for lbl_idx in cands {
            if let Some(b0) = next_slot(out, lbl_idx + 1)
                && matches!(
                    out[b0].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r2),
                    })) if *r2 == reg_r
                )
            {
                live.set_slot(out, b0, None);
                *changed = true;
            }
        }
        return Some(i2 + 1);
    }
    None
}

/// While `HL` holds `0xVVVV` and `A` holds `0xVV`, `ld (addr), a; ld (addr + 1), a` ->
/// `ld (addr), hl` (-3 B, #415.2).
pub(super) fn pair_constant_byte_stores(buf: &mut SlotBuf) {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let mut hl_rep_byte: Option<u8> = None;
    let mut a_const_byte: Option<u8> = None;
    let mut i = 0usize;
    while i < out.len() {
        let Some(cur) = &out[i] else {
            i += 1;
            continue;
        };
        if matches!(cur.item, LirItem::Blank | LirItem::Comment(_)) {
            i += 1;
            continue;
        }
        if let LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val,
        }) = &cur.item
        {
            hl_rep_byte = match val {
                SymExpr::Addr(v) if (v >> 8) == (v & 0xFF) => Some((v & 0xFF) as u8),
                _ => None,
            };
            i += 1;
            continue;
        }
        if matches!(
            cur.item,
            LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, .. })
        ) {
            hl_rep_byte = None;
            i += 1;
            continue;
        }
        if is_xor_a(cur) {
            a_const_byte = Some(0);
            i += 1;
            continue;
        }
        if let LirItem::Inst(LirInst::Ld8 { dst: Reg8::A, src }) = cur.item {
            a_const_byte = match src {
                Op8::Imm(v) => Some(v),
                _ => None,
            };
            i += 1;
            continue;
        }
        if matches!(
            cur.item,
            LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, .. } | LirInst::LdAInd16(_))
        ) {
            a_const_byte = None;
            i += 1;
            continue;
        }
        if let Some(hb) = hl_rep_byte
            && a_const_byte == Some(hb)
            && let LirItem::Inst(LirInst::StMem8 {
                addr: SymExpr::Addr(a1),
                src: Reg8::A,
            }) = cur.item
            && let Some(i1) = next_slot(out, i + 1)
            && let Some(LirItem::Inst(LirInst::StMem8 {
                addr: SymExpr::Addr(a2),
                src: Reg8::A,
            })) = out[i1].as_ref().map(|l| &l.item)
            && *a2 == a1.wrapping_add(1)
        {
            out[i] = Some(LirLine::from(LirInst::St16Mem {
                addr: SymExpr::Addr(a1),
                src: Reg16::HL,
            }));
            live.refresh_slot(i, out[i].as_ref());
            live.set_slot(out, i1, None);
            *changed = true;
            i = i1 + 1;
            continue;
        }
        if !matches!(
            cur.item,
            LirItem::Inst(
                LirInst::St16Mem { src: Reg16::HL, .. } | LirInst::StMem8 { src: Reg8::A, .. }
            )
        ) {
            hl_rep_byte = None;
            a_const_byte = None;
        }
        i += 1;
    }
}

/// Dead upper byte (`xor a` and four `rla`) of `(u16 >> 4) as u8` (#432.2).
pub(super) fn drop_dead_upper_shift_byte(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if is_xor_a(cur)
        && let Some(i1) = next_slot(out, i + 1)
        && out[i1].as_ref().is_some_and(is_add_hl_hl)
        && let Some(i2) = next_slot(out, i1 + 1)
        && matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Rla))
        )
        && let Some(i3) = next_slot(out, i2 + 1)
        && out[i3].as_ref().is_some_and(is_add_hl_hl)
        && let Some(i4) = next_slot(out, i3 + 1)
        && matches!(
            out[i4].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Rla))
        )
        && let Some(i5) = next_slot(out, i4 + 1)
        && out[i5].as_ref().is_some_and(is_add_hl_hl)
        && let Some(i6) = next_slot(out, i5 + 1)
        && matches!(
            out[i6].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Rla))
        )
        && let Some(i7) = next_slot(out, i6 + 1)
        && out[i7].as_ref().is_some_and(is_add_hl_hl)
        && let Some(i8) = next_slot(out, i7 + 1)
        && matches!(
            out[i8].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Rla))
        )
        && let Some(i9) = next_slot(out, i8 + 1)
    {
        if matches!(
            out[i9].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::H),
            }))
        ) {
            live.clear_slots(out, &[i, i2, i4, i6, i8]);
            *changed = true;
            return Some(i9 + 1);
        }
        if matches!(
            out[i9].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::H),
            }))
        ) && let Some(i10) = next_slot(out, i9 + 1)
            && matches!(
                out[i10].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::A),
                }))
            )
            && let Some(i11) = next_slot(out, i10 + 1)
            && let Some(LirItem::Inst(LirInst::Ld8 {
                dst: dst_r @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E),
                src: Op8::Reg(Reg8::L),
            })) = out[i11].as_ref().map(|l| &l.item)
            && (*dst_r == Reg8::A || is_reg8_dead_lir(live, out, i11 + 1, Reg8::A, true))
            && is_reg8_dead_lir(live, out, i11 + 1, Reg8::H, true)
            && is_reg8_dead_lir(live, out, i11 + 1, Reg8::L, true)
        {
            let dst_r = *dst_r;
            live.clear_slots(out, &[i, i2, i4, i6, i8, i9, i10]);
            out[i11] = Some(LirLine::from(LirInst::Ld8 {
                dst: dst_r,
                src: Op8::Reg(Reg8::H),
            }));
            live.refresh_slot(i11, out[i11].as_ref());
            *changed = true;
            return Some(i11 + 1);
        }
    }
    None
}

/// Six or more contiguous zero stores -> 10-byte `djnz` loop (#432.1).
pub(super) fn loop_long_zero_fill(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out,
        live,
        insertions,
        changed,
        ..
    } = buf;
    let cur = out[i].as_ref()?;
    if is_xor_a(cur)
        && let Some(i1) = next_slot(out, i + 1)
        && let Some(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: base_expr,
        })) = out[i1].as_ref().map(|l| &l.item)
        && let Some(mut cur_idx) = next_slot(out, i1 + 1)
        && matches!(
            out[cur_idx].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            }))
        )
    {
        let base_owned = base_expr.clone();
        let mut count: u16 = 1;
        let mut last_idx = cur_idx;
        loop {
            let Some(ni) = next_slot(out, cur_idx + 1) else {
                break;
            };
            if !matches!(
                out[ni].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Inc16(Reg16::HL)))
            ) {
                break;
            }
            let Some(ns) = next_slot(out, ni + 1) else {
                break;
            };
            if !matches!(
                out[ns].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::A),
                }))
            ) {
                break;
            }
            count += 1;
            cur_idx = ns;
            last_idx = ns;
        }
        // Check optional trailing `ld hl, 0x0000; ld (BASE + count), hl`!
        let mut merged_word = false;
        if let Some((bsym, boff)) = sym_expr_base_off(&base_owned)
            && let Some(w0) = next_slot(out, last_idx + 1)
            && matches!(
                out[w0].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: SymExpr::Addr(0),
                }))
            )
            && let Some(w1) = next_slot(out, w0 + 1)
            && let Some(LirItem::Inst(LirInst::St16Mem {
                addr: w_addr,
                src: Reg16::HL,
            })) = out[w1].as_ref().map(|l| &l.item)
            && let Some((wsym, woff)) = sym_expr_base_off(w_addr)
            && wsym == bsym
            && woff == boff + i32::from(count)
        {
            count += 2;
            last_idx = w1;
            merged_word = true;
        }
        if (6..=255).contains(&count)
            && is_reg8_dead_lir(live, out, last_idx + 1, Reg8::B, true)
            && (!merged_word
                || (is_reg8_dead_lir(live, out, last_idx + 1, Reg8::H, true)
                    && is_reg8_dead_lir(live, out, last_idx + 1, Reg8::L, true)))
        {
            let lbl = format!("__aun_zrun_{i}");
            live.clear_range(out, i1 + 1..last_idx + 1);
            insertions.push((
                i1,
                vec![
                    LirLine::from(LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Imm(count as u8),
                    }),
                    LirLine::label(lbl.clone()),
                    LirLine::from(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A),
                    }),
                    LirLine::from(LirInst::Inc16(Reg16::HL)),
                    LirLine::from(LirInst::Djnz(lbl)),
                ],
            ));
            *changed = true;
            return Some(last_idx + 1);
        }
    }
    None
}

/// `ld (hl), a; <up to 3 ops off A, HL and memory>; ld a, (hl)` -> drops the reload (#431.2).
pub(super) fn drop_a_reload_after_hl_store(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if matches!(
        cur.item,
        LirItem::Inst(LirInst::StHlInd8 {
            src: Op8::Reg(Reg8::A),
        })
    ) {
        let mut k = i + 1;
        let mut steps = 0usize;
        while steps < 4 {
            let Some(nk) = next_slot(out, k) else {
                break;
            };
            if matches!(
                out[nk].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd,
                }))
            ) {
                live.set_slot(out, nk, None);
                *changed = true;
                break;
            }
            let safe_mid = matches!(
                out[nk].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(
                    LirInst::Ld8 {
                        dst: Reg8::B | Reg8::C | Reg8::D | Reg8::E,
                        src: Op8::Reg(_) | Op8::Imm(_),
                    } | LirInst::Inc8(Op8::Reg(Reg8::B | Reg8::C | Reg8::D | Reg8::E))
                        | LirInst::Dec8(Op8::Reg(Reg8::B | Reg8::C | Reg8::D | Reg8::E))
                ))
            );
            if !safe_mid {
                break;
            }
            k = nk + 1;
            steps += 1;
        }
    }
    None
}

/// `add a, c1; add a, c2` -> `add a, (c1+c2)&0xFF` when the flags are dead (#459.1).
pub(super) fn fold_consecutive_add_a_imm(lines: &mut Vec<LirLine>) -> bool {
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        if let Some(LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Imm(c1),
        }) = inst_of(&lines[i])
            && let Some(n1) = next_code(lines, i + 1)
            && let Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Imm(c2),
            }) = inst_of(&lines[n1])
            && reg_dead_after(lines, n1 + 1, RegSet::NONE, FlagSet::ALL)
        {
            let sum = c1.wrapping_add(*c2);
            if sum == 0 {
                deleted[i] = true;
                deleted[n1] = true;
            } else {
                lines[i] = LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Imm(sum),
                });
                deleted[n1] = true;
            }
            changed = true;
            i = n1 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}
