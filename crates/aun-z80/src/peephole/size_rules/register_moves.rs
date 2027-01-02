//! 16-bit register shuffles: copies, round trips and loads whose result is not needed.

use super::lir_query::{inst_of, is_aun_ram_sym, next_code, reg_dead_after, retain_non_deleted};
use super::slot_buf::{SlotBuf, ld16_at, next_slot};
use crate::lir::{AluOp8, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};
use crate::peephole::size_peep::{is_hl_dead_lir, is_reg8_dead_lir};

/// `ld hl, <imm16>; [inc hl | dec hl]*; push hl; pop ix` -> `ld ix, 0xNNNN` when `HL` is dead
/// after `pop ix` (#409.2).
pub(super) fn fold_const_hl_into_ix(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let LirItem::Inst(LirInst::Ld16Imm {
        dst: Reg16::HL,
        val: SymExpr::Addr(base_val),
    }) = cur.item
    {
        let mut k = i + 1;
        let mut delta: i32 = 0;
        let mut steps = 0usize;
        while k < out.len() && steps < 8 {
            let Some(lk) = &out[k] else {
                k += 1;
                continue;
            };
            match lk.item {
                LirItem::Inst(LirInst::Inc16(Reg16::HL)) => {
                    delta += 1;
                    steps += 1;
                    k += 1;
                }
                LirItem::Inst(LirInst::Dec16(Reg16::HL)) => {
                    delta -= 1;
                    steps += 1;
                    k += 1;
                }
                _ => break,
            }
        }
        if let Some(p_idx) = next_slot(out, k)
            && matches!(
                out[p_idx].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
            )
            && let Some(pop_idx) = next_slot(out, p_idx + 1)
            && matches!(
                out[pop_idx].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Pop(Reg16::IX)))
            )
            && is_hl_dead_lir(live, out, pop_idx + 1)
        {
            let folded = (i32::from(base_val) + delta) as u16;
            out[i] = Some(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::IX,
                val: SymExpr::Addr(folded),
            }));
            live.refresh_slot(i, out[i].as_ref());
            live.clear_range(out, i + 1..pop_idx + 1);
            *changed = true;
            return Some(pop_idx + 1);
        }
    }
    None
}

/// Drops the second `ld hl, (<addr>)` of `ld hl, (<addr>); push hl; pop ix; ld hl, (<addr>)`
/// (#410.2).
pub(super) fn drop_hl_reload_after_pop_ix(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let LirItem::Inst(LirInst::Ld16Mem {
        dst: Reg16::HL,
        addr: mem1,
    }) = &cur.item
        && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Pop(Reg16::IX)))
        )
        && let Some(i3) = next_slot(out, i2 + 1)
        && let Some(LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: mem2,
        })) = out[i3].as_ref().map(|l| &l.item)
        && mem2 == mem1
    {
        live.set_slot(out, i3, None);
        *changed = true;
        return Some(i3 + 1);
    }
    None
}

/// `ld d, b; ld e, c; ld (hl), e; inc hl; ld (hl), d` -> `ld (hl), c; inc hl; ld (hl), b` when
/// `D` and `E` are dead afterwards (-2 B, #414.4).
pub(super) fn store_bc_without_de_copy(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    if matches!(
        out[i].as_ref().map(|l| &l.item),
        Some(LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Reg(Reg8::B),
        }))
    ) && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::C),
            }))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::E),
            }))
        )
        && let Some(i3) = next_slot(out, i2 + 1)
        && matches!(
            out[i3].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Inc16(Reg16::HL)))
        )
        && let Some(i4) = next_slot(out, i3 + 1)
        && matches!(
            out[i4].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::D),
            }))
        )
        && is_reg8_dead_lir(live, out, i4 + 1, Reg8::D, true)
        && is_reg8_dead_lir(live, out, i4 + 1, Reg8::E, true)
    {
        live.clear_slots(out, &[i, i1]);
        out[i2] = Some(LirLine::from(LirInst::StHlInd8 {
            src: Op8::Reg(Reg8::C),
        }));
        out[i4] = Some(LirLine::from(LirInst::StHlInd8 {
            src: Op8::Reg(Reg8::B),
        }));
        live.refresh_indices(out, &[i2, i4]);
        *changed = true;
        return Some(i4 + 1);
    }
    None
}

/// `ld l, c; ld h, 0x00; ld b, h; ld c, l` -> `ld b, 0x00` when `HL` is dead (#412).
pub(super) fn zero_extend_c_without_hl(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if matches!(
        cur.item,
        LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::C),
        })
    ) && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(0),
            }))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Reg(Reg8::H),
            }))
        )
        && let Some(i3) = next_slot(out, i2 + 1)
        && matches!(
            out[i3].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Reg(Reg8::L),
            }))
        )
        && is_hl_dead_lir(live, out, i3 + 1)
    {
        out[i] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::B,
            src: Op8::Imm(0),
        }));
        live.refresh_slot(i, out[i].as_ref());
        live.clear_slots(out, &[i1, i2, i3]);
        *changed = true;
        return Some(i3 + 1);
    }
    None
}

/// Deletes `ld hl, (__aun_ram...)` that is overwritten before any read of `H`, `L` or `HL`
/// (#422.1).
pub(super) fn drop_overwritten_hl_load(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let LirItem::Inst(LirInst::Ld16Mem {
        dst: Reg16::HL,
        addr: mem,
    }) = &cur.item
        && is_aun_ram_sym(mem)
        && let Some(i1) = next_slot(out, i + 1)
        && let Some(LirItem::Inst(inst1)) = out[i1].as_ref().map(|l| &l.item)
        && matches!(
            inst1,
            LirInst::Ld8 { dst: Reg8::A, .. }
                | LirInst::LdMem8 { dst: Reg8::A, .. }
                | LirInst::LdAInd16(_)
        )
        && !inst1.effects().reads.intersects(RegSet::r16(Reg16::HL))
        && let Some(i2) = next_slot(out, i1 + 1)
    {
        let dead_via_lh = matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            }))
        ) && next_slot(out, i2 + 1).is_some_and(|i3| {
            matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 { dst: Reg8::H, .. }))
            )
        });
        let dead_via_de_hl = matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 { dst: Reg8::D, .. }))
        ) && next_slot(out, i2 + 1).is_some_and(|i3| {
            matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Reg(Reg8::A),
                }))
            ) && next_slot(out, i3 + 1).is_some_and(|i4| ld16_at(&out[i4], Reg16::HL).is_some())
        });
        if dead_via_lh || dead_via_de_hl {
            live.set_slot(out, i, None);
            *changed = true;
            return Some(i1);
        }
    }
    None
}

/// Deletes a dead `xor a`, and turns `ld d, h; ld e, l; call F` into `ex de, hl; call F` (#460.4).
pub(super) fn fold_dead_xor_a_and_ex_de_hl_call(lines: &mut Vec<LirLine>) -> bool {
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;

    while i < lines.len() {
        // 8a: Dead `xor a` when both `A` and `flags` are dead immediately after it.
        if matches!(
            inst_of(&lines[i]),
            Some(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A)
            })
        ) && reg_dead_after(lines, i + 1, RegSet::r8(Reg8::A), FlagSet::ALL)
        {
            deleted[i] = true;
            changed = true;
            i += 1;
            continue;
        }

        // 8b: `ld d, h; ld e, l` (or `ld e, l; ld d, h`) -> `ex de, hl` when `HL` is dead after.
        // Leave `djnz`-tail `HL -> DE` copies to `pair_copy`/`loop_hl` (#823).
        if let Some(i1) = next_code(lines, i + 1) {
            let is_hl_to_de = matches!(
                (inst_of(&lines[i]), inst_of(&lines[i1])),
                (
                    Some(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::H)
                    }),
                    Some(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::L)
                    })
                ) | (
                    Some(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::L)
                    }),
                    Some(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::H)
                    })
                )
            );
            let before_djnz = next_code(lines, i1 + 1)
                .is_some_and(|n| matches!(inst_of(&lines[n]), Some(LirInst::Djnz(_))));
            if is_hl_to_de
                && !before_djnz
                && reg_dead_after(lines, i1 + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
            {
                lines[i] = LirLine::from(LirInst::ExDeHl);
                deleted[i1] = true;
                changed = true;
                i = i1 + 1;
                continue;
            }
        }
        i += 1;
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}
