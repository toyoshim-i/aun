//! Addresses inside a 256-byte page: build or step them through one byte register.

use super::lir_query::is_add_hl_de;
use super::slot_buf::{SlotBuf, is_ex_de_hl, next_slot};
use crate::lir::{LirInst, LirItem, LirLine, Op8, Reg8, Reg16, SymExpr};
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
