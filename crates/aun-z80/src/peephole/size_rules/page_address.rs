//! Addresses inside a 256-byte page: build or step them through one byte register.

use super::lir_query::{
    inst_of, inst_writes_hl, is_add_hl_de, is_blank_or_comment, next_code, reg_dead_after,
    retain_non_deleted,
};
use super::slot_buf::{SlotBuf, is_ex_de_hl, next_slot};
use crate::lir::{AluOp8, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};
use crate::peephole::size_peep::is_reg8_dead_lir;

/// `ld l, a; ld h, <HI>; ld (hl), <r>; inc a; ld l, a; ld h, <HI>` -> `inc l` for the second
/// address when `A` is dead afterwards (-3 B, #414.3).
pub(super) fn step_page_address_with_inc_l(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    if matches!(
        out[i].as_ref().map(|l| &l.item),
        Some(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A),
        }))
    ) && let Some(i1) = next_slot(out, i + 1)
        && let Some(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Imm(h_val),
        })) = out[i1].as_ref().map(|l| &l.item)
        && *h_val != 0
        && let Some(i2) = next_slot(out, i1 + 1)
        && matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::StHlInd8 { .. }))
        )
        && let Some(i3) = next_slot(out, i2 + 1)
        && matches!(
            out[i3].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A))))
        )
        && let Some(i4) = next_slot(out, i3 + 1)
        && matches!(
            out[i4].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            }))
        )
        && let Some(i5) = next_slot(out, i4 + 1)
        && matches!(
            out[i5].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(h2),
            })) if h2 == h_val
        )
        && is_reg8_dead_lir(live, out, i5 + 1, Reg8::A, true)
    {
        out[i3] = Some(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L))));
        live.refresh_slot(i3, out[i3].as_ref());
        live.clear_slots(out, &[i4, i5]);
        *changed = true;
        return Some(i5 + 1);
    }
    None
}

/// Page-aligned `0xHH00 + r` through an `HL`/`DE` swap -> `ld d, 0xHH; ld e, r` (#422.2).
pub(super) fn fold_page_address_into_de(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let LirItem::Inst(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(r @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
    }) = cur.item
        && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(0),
            }))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && is_ex_de_hl(&out[i2])
        && let Some(i3) = next_slot(out, i2 + 1)
        && let Some(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::Addr(base_u16),
        })) = out[i3].as_ref().map(|l| &l.item)
        && (base_u16 & 0x00FF) == 0
        && let Some(i4) = next_slot(out, i3 + 1)
        && out[i4].as_ref().is_some_and(is_add_hl_de)
        && let Some(i5) = next_slot(out, i4 + 1)
        && is_ex_de_hl(&out[i5])
    {
        let hi = (base_u16 >> 8) as u8;
        out[i] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Imm(hi),
        }));
        out[i1] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::E,
            src: Op8::Reg(r),
        }));
        live.refresh_indices(out, &[i, i1]);
        live.clear_slots(out, &[i2, i3, i4, i5]);
        *changed = true;
        return Some(i5 + 1);
    }
    None
}

/// Page-aligned base `0xXX00 + u8` -> `ld l, r; ld h, 0xXX` when `DE` is dead (#432.3).
pub(super) fn fold_page_address_into_hl(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let LirItem::Inst(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E),
    }) = cur.item
        && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(0),
            }))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && let Some(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Addr(base_u16),
        })) = out[i2].as_ref().map(|l| &l.item)
        && (base_u16 & 0x00FF) == 0
        && let Some(i3) = next_slot(out, i2 + 1)
        && out[i3].as_ref().is_some_and(is_add_hl_de)
        && is_reg8_dead_lir(live, out, i3 + 1, Reg8::D, true)
        && is_reg8_dead_lir(live, out, i3 + 1, Reg8::E, true)
    {
        let hi = (base_u16 >> 8) as u8;
        out[i1] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Imm(hi),
        }));
        live.refresh_slot(i1, out[i1].as_ref());
        live.clear_slots(out, &[i2, i3]);
        *changed = true;
        return Some(i3 + 1);
    }
    None
}

/// Matches `ld a, r; [add a, k]; ld l, a; ld h, 0xHH` as `(last line, 0xHH, r, k)`.
fn match_hl_page_expr(lines: &[LirLine], i: usize) -> Option<(usize, u8, Reg8, u8)> {
    let LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Reg(reg @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
    } = inst_of(&lines[i])?
    else {
        return None;
    };
    let i1 = next_code(lines, i + 1)?;
    let (off, l_idx) = match inst_of(&lines[i1])? {
        LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Imm(off),
        } => (*off, next_code(lines, i1 + 1)?),
        LirInst::Inc8(Op8::Reg(Reg8::A)) => (1, next_code(lines, i1 + 1)?),
        LirInst::Dec8(Op8::Reg(Reg8::A)) => (0xFF, next_code(lines, i1 + 1)?),
        _ => (0, i1),
    };
    if !matches!(
        inst_of(&lines[l_idx]),
        Some(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A)
        })
    ) {
        return None;
    }
    let h_idx = next_code(lines, l_idx + 1)?;
    let LirInst::Ld8 {
        dst: Reg8::H,
        src: Op8::Imm(hi),
    } = inst_of(&lines[h_idx])?
    else {
        return None;
    };
    Some((h_idx, *hi, *reg, off))
}

/// `0xHH00 + r + k1` -> `0xHH00 + r + k2` through `inc l` / `dec l` while `HL` still holds the first
/// address (#459.3).
pub(super) fn fold_hl_page_offset_step(lines: &mut Vec<LirLine>) -> bool {
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut hl_state: Option<(u8, Reg8, u8)> = None;
    let mut i = 0;

    while i < lines.len() {
        if is_blank_or_comment(&lines[i]) {
            i += 1;
            continue;
        }
        if !matches!(lines[i].item, LirItem::Inst(_)) {
            hl_state = None;
            i += 1;
            continue;
        }

        if let Some((last_idx, hi, reg, off)) = match_hl_page_expr(lines, i) {
            if let Some((cur_hi, cur_reg, cur_off)) = hl_state
                && cur_hi == hi
                && cur_reg == reg
                && reg_dead_after(lines, last_idx + 1, RegSet::r8(Reg8::A), FlagSet::ALL)
            {
                let delta = off.wrapping_sub(cur_off) as i8;
                if (-2..=2).contains(&delta) {
                    for del in deleted.iter_mut().take(last_idx + 1).skip(i) {
                        *del = true;
                    }
                    match delta {
                        1 => {
                            deleted[i] = false;
                            lines[i] = LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L)));
                        }
                        -1 => {
                            deleted[i] = false;
                            lines[i] = LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::L)));
                        }
                        2 => {
                            deleted[i] = false;
                            deleted[i + 1] = false;
                            lines[i] = LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L)));
                            lines[i + 1] = LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L)));
                        }
                        -2 => {
                            deleted[i] = false;
                            deleted[i + 1] = false;
                            lines[i] = LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::L)));
                            lines[i + 1] = LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::L)));
                        }
                        _ => {}
                    }
                    hl_state = Some((hi, reg, off));
                    changed = true;
                    i = last_idx + 1;
                    continue;
                }
            }
            hl_state = Some((hi, reg, off));
            i = last_idx + 1;
            continue;
        }

        if let Some((hi, reg, off)) = hl_state {
            match inst_of(&lines[i]) {
                Some(LirInst::Inc8(Op8::Reg(Reg8::L))) => {
                    hl_state = Some((hi, reg, off.wrapping_add(1)));
                }
                Some(LirInst::Dec8(Op8::Reg(Reg8::L))) => {
                    hl_state = Some((hi, reg, off.wrapping_sub(1)));
                }
                Some(inst) => {
                    let eff = inst.effects();
                    if inst_writes_hl(&lines[i]) || eff.writes.intersects(RegSet::r8(reg)) {
                        hl_state = None;
                    }
                }
                None => hl_state = None,
            }
        }
        i += 1;
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}
