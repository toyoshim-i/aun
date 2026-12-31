//! Argument setup of `ldir`: keep source, destination and count in registers.

use super::lir_query::{
    Ld16Src, inst_of, is_add_hl_de, is_aun_ram_sym, is_or_a, is_shared_ram_sym, ld16_from_src,
    ld16_src, next_code, reg_dead_after,
};
use super::slot_buf::{SlotBuf, is_ex_de_hl, ld16_at, next_slot, st16_mem};
use crate::lir::{
    AluOp8, Cond, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr,
};

/// Drops the redundant `push hl; push ix; pop hl; ...; pop hl` around an `ldir` destination
/// setup (#414.2).
pub(super) fn drop_ldir_dst_hl_save(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    if matches!(
        out[i].as_ref().map(|l| &l.item),
        Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
    ) && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Pop(Reg16::IX)))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && let Some(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: imm_val,
        })) = out[i2].as_ref().map(|l| &l.item)
        && let Some(i3) = next_slot(out, i2 + 1)
        && matches!(
            out[i3].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
        )
        && let Some(i4) = next_slot(out, i3 + 1)
        && matches!(
            out[i4].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Push(Reg16::IX)))
        )
        && let Some(i5) = next_slot(out, i4 + 1)
        && matches!(
            out[i5].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Pop(Reg16::HL)))
        )
        && let Some(i6) = next_slot(out, i5 + 1)
        && let Some(off_src) = out[i6].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
        && let Some(i7) = next_slot(out, i6 + 1)
        && out[i7].as_ref().is_some_and(is_add_hl_de)
        && let Some(i8) = next_slot(out, i7 + 1)
        && matches!(
            out[i8].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::ExDeHl))
        )
        && let Some(i9) = next_slot(out, i8 + 1)
        && matches!(
            out[i9].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Pop(Reg16::HL)))
        )
    {
        let imm_owned = imm_val.clone();
        out[i2] = Some(ld16_from_src(Reg16::DE, off_src));
        out[i3] = Some(LirLine::from(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::DE,
        }));
        out[i4] = Some(LirLine::from(LirInst::ExDeHl));
        out[i5] = Some(LirLine::from(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: imm_owned,
        }));
        live.refresh_indices(out, &[i2, i3, i4, i5]);
        live.clear_range(out, i6..i9 + 1);
        *changed = true;
        return Some(i9 + 1);
    }
    None
}

/// `ld h, b; ld l, c; ld (m1), hl; ld hl, m2; ld bc, (m1); ldir` -> `ld hl, m2; ldir` (#412).
pub(super) fn keep_ldir_count_in_bc(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if matches!(
        cur.item,
        LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Reg(Reg8::B),
        })
    ) && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::C),
            }))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && let Some(m1) = st16_mem(&out[i2], Reg16::HL)
        && is_aun_ram_sym(m1)
        && let Some(i3) = next_slot(out, i2 + 1)
        && let Some(m2) = ld16_at(&out[i3], Reg16::HL)
        && !matches!(&m2, Ld16Src::Mem(a) if a == m1)
        && let Some(i4) = next_slot(out, i3 + 1)
        && let Some(LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::BC,
            addr: m1_load,
        })) = out[i4].as_ref().map(|l| &l.item)
        && m1_load == m1
        && let Some(i5) = next_slot(out, i4 + 1)
        && matches!(
            out[i5].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ldir))
        )
    {
        live.clear_slots(out, &[i, i1, i2, i4]);
        *changed = true;
        return Some(i5 + 1);
    }
    None
}

/// Leaf `ldir` wrapper that spills `(A=pos, DE=src, C=len)` to RAM (#422.3, #426).
pub(super) fn keep_spilled_ldir_args_in_regs(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out, live, changed, ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let LirItem::Inst(LirInst::StMem8 {
        addr: m_pos,
        src: Reg8::A,
    }) = &cur.item
        && is_aun_ram_sym(m_pos)
        && let Some(i1) = next_slot(out, i + 1)
        && let Some(m_src) = st16_mem(&out[i1], Reg16::DE)
        && is_aun_ram_sym(m_src)
        && let Some(i2) = next_slot(out, i1 + 1)
        && matches!(
            out[i2].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::C),
            }))
        )
        && let Some(i3) = next_slot(out, i2 + 1)
        && matches!(
            out[i3].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(0),
            }))
        )
        && let Some(i4) = next_slot(out, i3 + 1)
        && let Some(m_len) = st16_mem(&out[i4], Reg16::HL)
        && is_aun_ram_sym(m_len)
        && let Some(i5) = next_slot(out, i4 + 1)
        && matches!(
            out[i5].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::H),
            }))
        )
        && let Some(i6) = next_slot(out, i5 + 1)
        && matches!(
            out[i6].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::L),
            }))
        )
        && let Some(i7) = next_slot(out, i6 + 1)
        && matches!(
            out[i7].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ret(Some(Cond::Z))))
        )
        && let Some(i8) = next_slot(out, i7 + 1)
        && let Some(i9) = next_slot(out, i8 + 1)
        && let Some(i10) = next_slot(out, i9 + 1)
        && let Some(i11) = next_slot(out, i10 + 1)
        && let Some(hi_imm) = (|| -> Option<u8> {
            let l8 = &out[i8].as_ref()?.item;
            let l9 = &out[i9].as_ref()?.item;
            let l10 = &out[i10].as_ref()?.item;
            let l11 = &out[i11].as_ref()?.item;
            // Order A: `ld a, (m_pos); ld d, 0xHH; ld e, a; ld hl, (m_src)`
            if matches!(l8, LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) if addr == m_pos)
                && let LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Imm(hi),
                }) = l9
                && matches!(
                    l10,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    })
                )
                && matches!(l11, LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr }) if addr == m_src)
            {
                return Some(*hi);
            }
            // Order B (#426): `ld hl, (m_src); ld a, (m_pos); ld d, 0xHH; ld e, a`
            if matches!(l8, LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr }) if addr == m_src)
                && matches!(l9, LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) if addr == m_pos)
                && let LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Imm(hi),
                }) = l10
                && matches!(
                    l11,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    })
                )
            {
                return Some(*hi);
            }
            None
        })()
        && let Some(i12) = next_slot(out, i11 + 1)
        && matches!(
            out[i12].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::BC, addr })) if addr == m_len
        )
        && let Some(i13) = next_slot(out, i12 + 1)
        && matches!(
            out[i13].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ldir))
        )
        && let Some(i14) = next_slot(out, i13 + 1)
        && matches!(
            out[i14].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ret(None)))
        )
    {
        out[i] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::B,
            src: Op8::Imm(0),
        }));
        out[i1] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A),
        }));
        out[i2] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(Reg8::C),
        }));
        out[i3] = Some(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Or,
            src: Op8::Reg(Reg8::A),
        }));
        // i7 stays `ret z`
        out[i8] = Some(LirLine::from(LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Imm(hi_imm),
        }));
        out[i9] = Some(LirLine::from(LirInst::ExDeHl));
        live.refresh_indices(out, &[i, i1, i2, i3, i8, i9]);
        live.clear_slots(out, &[i4, i5, i6, i10, i11, i12]);
        // i13 stays `ldir`, i14 stays `ret`
        *changed = true;
        return Some(i14 + 1);
    }
    None
}

/// [`keep_spilled_ldir_args_in_regs`] when the length is already in `C` (#422.3).
pub(super) fn keep_ldir_wrapper_args_in_regs(buf: &mut SlotBuf, i: usize) -> Option<usize> {
    let SlotBuf {
        out,
        live,
        insertions,
        changed,
        ..
    } = buf;
    let cur = out[i].as_ref()?;
    if let LirItem::Inst(LirInst::StMem8 {
        addr: m_pos,
        src: Reg8::A,
    }) = &cur.item
        && is_aun_ram_sym(m_pos)
        && let Some(i1) = next_slot(out, i + 1)
        && matches!(
            out[i1].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::C),
            }))
        )
        && let Some(i2) = next_slot(out, i1 + 1)
        && out[i2].as_ref().is_some_and(is_or_a)
        && let Some(i3) = next_slot(out, i2 + 1)
        && matches!(
            out[i3].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ret(Some(Cond::Z))))
        )
        && let Some(i4) = next_slot(out, i3 + 1)
        && let Some(m_src) = st16_mem(&out[i4], Reg16::DE)
        && is_aun_ram_sym(m_src)
        && let Some(i5) = next_slot(out, i4 + 1)
        && matches!(
            out[i5].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr })) if addr == m_pos
        )
        && let Some(i6) = next_slot(out, i5 + 1)
    {
        let addr_match: Option<(Option<u8>, Option<SymExpr>, usize)> =
            if let Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Imm(hi_imm),
            })) = out[i6].as_ref().map(|l| &l.item)
                && let Some(i7) = next_slot(out, i6 + 1)
                && matches!(
                    out[i7].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    }))
                )
            {
                Some((Some(*hi_imm), None, i7))
            } else if matches!(
                out[i6].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                }))
            ) && let Some(i7) = next_slot(out, i6 + 1)
                && matches!(
                    out[i7].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(0),
                    }))
                )
                && let Some(i8) = next_slot(out, i7 + 1)
                && is_ex_de_hl(&out[i8])
                && let Some(i9) = next_slot(out, i8 + 1)
                && let Some(LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: base_sym,
                })) = out[i9].as_ref().map(|l| &l.item)
                && let Some(i10) = next_slot(out, i9 + 1)
                && out[i10].as_ref().is_some_and(is_add_hl_de)
                && let Some(i11) = next_slot(out, i10 + 1)
                && is_ex_de_hl(&out[i11])
            {
                Some((None, Some(base_sym.clone()), i11))
            } else {
                None
            };
        if let Some((hi_opt, base_opt, addr_end)) = addr_match
            && let Some(mut next_i) = next_slot(out, addr_end + 1)
        {
            if matches!(
                out[next_i].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                }))
            ) && let Some(ni) = next_slot(out, next_i + 1)
            {
                next_i = ni;
            }
            if matches!(
                out[next_i].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr })) if addr == m_src
            ) && let Some(i_b0) = next_slot(out, next_i + 1)
                && matches!(
                    out[i_b0].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Imm(0),
                    }))
                )
                && let Some(i_ldir) = next_slot(out, i_b0 + 1)
                && matches!(
                    out[i_ldir].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ldir))
                )
                && let Some(i_ret) = next_slot(out, i_ldir + 1)
                && matches!(
                    out[i_ret].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ret(None)))
                )
            {
                let ret_z_line = out[i3]
                    .clone()
                    .unwrap_or_else(|| LirLine::from(LirInst::Ret(Some(Cond::Z))));
                out[i] = Some(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Imm(0),
                }));
                out[i1] = Some(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                }));
                out[i2] = Some(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                }));
                out[i3] = Some(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                }));
                out[i4] = Some(ret_z_line);
                live.refresh_indices(out, &[i, i1, i2, i3, i4]);
                live.clear_range(out, i5..i_ldir);
                if let Some(hi_imm) = hi_opt {
                    out[i5] = Some(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(hi_imm),
                    }));
                    out[i6] = Some(LirLine::from(LirInst::ExDeHl));
                    live.refresh_indices(out, &[i5, i6]);
                } else if let Some(base_sym) = base_opt {
                    insertions.push((
                        i4,
                        vec![
                            LirLine::from(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Imm(0),
                            }),
                            LirLine::from(LirInst::Push(Reg16::DE)),
                            LirLine::from(LirInst::Ld16Imm {
                                dst: Reg16::DE,
                                val: base_sym,
                            }),
                            LirLine::from(LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::DE,
                            }),
                            LirLine::from(LirInst::ExDeHl),
                            LirLine::from(LirInst::Pop(Reg16::HL)),
                        ],
                    ));
                }
                *changed = true;
                return Some(i_ret + 1);
            }
        }
    }
    None
}

/// `ldir` wrappers whose destination is built with `ld de, <base>; add hl, de` (#599).
pub(super) fn fold_de_imm_add_hl_ldir_wrappers(lines: &mut Vec<LirLine>) -> bool {
    let mut changed = false;
    let mut out = Vec::with_capacity(lines.len() + 8);
    let mut i = 0usize;
    let n = lines.len();

    while i < n {
        // 1. Page-aligned `0xHH00 + r` via `#599` `ld de, 0xHH00; add hl, de; ex de, hl` (-4 B).
        if let Some(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(r @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
        }) = inst_of(&lines[i])
            && let Some(i1) = next_code(lines, i + 1)
            && matches!(
                inst_of(&lines[i1]),
                Some(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(0)
                })
            )
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(base_u16),
            }) = inst_of(&lines[i2])
            && (*base_u16 & 0x00FF) == 0
            && let Some(i3) = next_code(lines, i2 + 1)
            && matches!(
                inst_of(&lines[i3]),
                Some(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE
                })
            )
            && let Some(i4) = next_code(lines, i3 + 1)
            && matches!(inst_of(&lines[i4]), Some(LirInst::ExDeHl))
            && !lines[i..=i4].iter().any(|l| l.annotations.region.is_some())
            && reg_dead_after(lines, i4 + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
        {
            let hi = (*base_u16 >> 8) as u8;
            if *r == Reg8::D {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Reg(Reg8::D),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Imm(hi),
                }));
            } else {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Imm(hi),
                }));
                if *r != Reg8::E {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(*r),
                    }));
                }
            }
            changed = true;
            i = i4 + 1;
            continue;
        }

        // 2. Leaf `ldir` wrapper (`#422.3`) after `#599` puts `BASE` in `DE` directly.
        if let Some(LirInst::StMem8 {
            addr: m_pos,
            src: Reg8::A,
        }) = inst_of(&lines[i])
            && is_shared_ram_sym(m_pos)
            && let Some(i1) = next_code(lines, i + 1)
            && matches!(
                inst_of(&lines[i1]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C)
                })
            )
            && let Some(i2) = next_code(lines, i1 + 1)
            && matches!(
                inst_of(&lines[i2]),
                Some(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A)
                })
            )
            && let Some(i3) = next_code(lines, i2 + 1)
            && matches!(inst_of(&lines[i3]), Some(LirInst::Ret(Some(Cond::Z))))
            && let Some(i4) = next_code(lines, i3 + 1)
        {
            let parsed: Option<(&SymExpr, &SymExpr, usize)> =
                if matches!(inst_of(&lines[i4]), Some(LirInst::ExDeHl))
                    && let Some(i5) = next_code(lines, i4 + 1)
                    && let Some(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: base_sym,
                    }) = inst_of(&lines[i5])
                    && let Some(i6) = next_code(lines, i5 + 1)
                    && let Some(LirInst::St16Mem {
                        addr: m_src,
                        src: Reg16::HL,
                    }) = inst_of(&lines[i6])
                    && is_shared_ram_sym(m_src)
                    && let Some(i7) = next_code(lines, i6 + 1)
                    && let Some(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: m_pos2,
                    }) = inst_of(&lines[i7])
                    && m_pos2 == m_pos
                    && let Some(i8) = next_code(lines, i7 + 1)
                    && matches!(
                        inst_of(&lines[i8]),
                        Some(LirInst::Ld8 {
                            dst: Reg8::L,
                            src: Op8::Reg(Reg8::A)
                        })
                    )
                    && let Some(i9) = next_code(lines, i8 + 1)
                    && matches!(
                        inst_of(&lines[i9]),
                        Some(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm(0)
                        })
                    )
                    && let Some(i10) = next_code(lines, i9 + 1)
                    && matches!(
                        inst_of(&lines[i10]),
                        Some(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::DE
                        })
                    )
                    && let Some(i11) = next_code(lines, i10 + 1)
                    && matches!(inst_of(&lines[i11]), Some(LirInst::ExDeHl))
                {
                    Some((m_src, base_sym, i11))
                } else {
                    let src_spill = if let Some(LirInst::St16Mem {
                        addr: m_src,
                        src: Reg16::DE,
                    }) = inst_of(&lines[i4])
                        && is_shared_ram_sym(m_src)
                    {
                        Some((m_src, i4))
                    } else if matches!(inst_of(&lines[i4]), Some(LirInst::ExDeHl))
                        && let Some(i5) = next_code(lines, i4 + 1)
                        && let Some(LirInst::St16Mem {
                            addr: m_src,
                            src: Reg16::HL,
                        }) = inst_of(&lines[i5])
                        && is_shared_ram_sym(m_src)
                    {
                        Some((m_src, i5))
                    } else {
                        None
                    };
                    if let Some((m_src, isrc)) = src_spill
                        && let Some(i5) = next_code(lines, isrc + 1)
                        && let Some(LirInst::LdMem8 {
                            dst: Reg8::A,
                            addr: m_pos2,
                        }) = inst_of(&lines[i5])
                        && m_pos2 == m_pos
                        && let Some(i6) = next_code(lines, i5 + 1)
                        && matches!(
                            inst_of(&lines[i6]),
                            Some(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(Reg8::A)
                            })
                        )
                        && let Some(i7) = next_code(lines, i6 + 1)
                        && matches!(
                            inst_of(&lines[i7]),
                            Some(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Imm(0)
                            })
                        )
                        && let Some(i8) = next_code(lines, i7 + 1)
                        && let Some(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: base_sym,
                        }) = inst_of(&lines[i8])
                        && let Some(i9) = next_code(lines, i8 + 1)
                        && matches!(
                            inst_of(&lines[i9]),
                            Some(LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::DE
                            })
                        )
                        && let Some(i10) = next_code(lines, i9 + 1)
                        && matches!(inst_of(&lines[i10]), Some(LirInst::ExDeHl))
                    {
                        Some((m_src, base_sym, i10))
                    } else {
                        None
                    }
                };
            if let Some((m_src, base_sym, i_end)) = parsed
                && let Some(mut nxt) = next_code(lines, i_end + 1)
            {
                if matches!(
                    inst_of(&lines[nxt]),
                    Some(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C)
                    })
                ) && let Some(nn) = next_code(lines, nxt + 1)
                {
                    nxt = nn;
                }
                if let Some(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr: m_src2,
                }) = inst_of(&lines[nxt])
                    && m_src2 == m_src
                    && let Some(i_b0) = next_code(lines, nxt + 1)
                    && matches!(
                        inst_of(&lines[i_b0]),
                        Some(LirInst::Ld8 {
                            dst: Reg8::B,
                            src: Op8::Imm(0)
                        })
                    )
                    && let Some(i_ldir) = next_code(lines, i_b0 + 1)
                    && matches!(inst_of(&lines[i_ldir]), Some(LirInst::Ldir))
                    && let Some(i_ret) = next_code(lines, i_ldir + 1)
                    && matches!(inst_of(&lines[i_ret]), Some(LirInst::Ret(None)))
                {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Imm(0),
                    }));
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    }));
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C),
                    }));
                    out.push(LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    }));
                    out.push(lines[i3].clone());
                    if let SymExpr::Addr(u) = base_sym
                        && (*u & 0x00FF) == 0
                    {
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm((*u >> 8) as u8),
                        }));
                        out.push(LirLine::from(LirInst::ExDeHl));
                    } else {
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm(0),
                        }));
                        out.push(LirLine::from(LirInst::Push(Reg16::DE)));
                        out.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: base_sym.clone(),
                        }));
                        out.push(LirLine::from(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::DE,
                        }));
                        out.push(LirLine::from(LirInst::ExDeHl));
                        out.push(LirLine::from(LirInst::Pop(Reg16::HL)));
                    }
                    out.push(LirLine::from(LirInst::Ldir));
                    out.push(lines[i_ret].clone());
                    changed = true;
                    i = i_ret + 1;
                    continue;
                }
            }
        }

        out.push(lines[i].clone());
        i += 1;
    }
    if changed {
        *lines = out;
    }
    changed
}
