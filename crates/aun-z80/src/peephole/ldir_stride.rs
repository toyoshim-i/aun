//! Row stride of `ldir` loops: proofs about the stride slot, and the code that adds it.

use crate::lir::{AluOp8, Cond, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};
use crate::peephole::{RuleKind, is_private_ram_span};

/// Returns `true` if `m_s` is a private `__aun_ram` word slot initialized once before `hdr_abs`
/// to the zero-extended value of `u8` slot `m_w` (e.g. `let ss: u16 = w as u16;` after
/// `#[specialize(is_restore)]`), and never modified inside/after the loop (#859).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_ldir_stride_slot_eq_u8_w(
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    hdr_abs: usize,
    be_abs: usize,
    m_s: &SymExpr,
    m_w: &SymExpr,
    m_src: &SymExpr,
    m_dst: &SymExpr,
    uchiguri_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
) -> bool {
    if !is_private_ram_span(m_s, 2, uchiguri_base, priv_ranges, None)
        || m_s == m_src
        || m_s == m_dst
    {
        return false;
    }
    let overlaps_word_addr = |addr: &SymExpr| -> bool {
        if addr == m_s {
            return true;
        }
        if let (SymExpr::SymOffset(s1, o1), SymExpr::SymOffset(s2, o2)) = (addr, m_s) {
            s1 == s2 && (*o1 == *o2 || *o1 == o2.wrapping_add(1))
        } else {
            false
        }
    };

    let mut store_pos: Option<usize> = None;
    for (idx, k) in kinds.iter().enumerate().take(end).skip(start) {
        if let RuleKind::Inst {
            inst: LirInst::St16Mem { addr, src },
            ..
        } = k
            && addr == m_s
        {
            if store_pos.is_some()
                || idx >= hdr_abs
                || !matches!(src, Reg16::HL | Reg16::DE | Reg16::BC)
            {
                return false;
            }
            store_pos = Some(idx);
        } else if idx >= hdr_abs
            && idx <= be_abs
            && let RuleKind::Inst {
                inst: LirInst::StMem8 { addr, .. },
                ..
            } = k
            && overlaps_word_addr(addr)
        {
            return false;
        }
    }
    let Some(st_idx) = store_pos else {
        return false;
    };
    let RuleKind::Inst {
        inst: LirInst::St16Mem { src: st_reg, .. },
        ..
    } = &kinds[st_idx]
    else {
        return false;
    };
    let (hi_r, lo_r) = match st_reg {
        Reg16::HL => (Reg8::H, Reg8::L),
        Reg16::DE => (Reg8::D, Reg8::E),
        Reg16::BC => (Reg8::B, Reg8::C),
        _ => return false,
    };

    // Helper: if `lbl` has a single incoming branch edge in `start..hdr_abs` and no fallthrough
    // from the immediately preceding instruction, return that branch instruction index.
    let single_branch_pred = |lbl_idx: usize, lbl: &str| -> Option<usize> {
        let mut p = lbl_idx;
        let mut has_fallthrough = true;
        while p > start {
            p -= 1;
            match &kinds[p] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Inst { inst, .. } => {
                    has_fallthrough = !matches!(
                        inst,
                        LirInst::Ret(None)
                            | LirInst::Jr { cond: None, .. }
                            | LirInst::Jp { cond: None, .. }
                    );
                    break;
                }
                _ => break,
            }
        }
        if has_fallthrough {
            return None;
        }
        let mut pred: Option<usize> = None;
        for (idx, k) in kinds.iter().enumerate().take(hdr_abs).skip(start) {
            if let RuleKind::Inst {
                inst:
                    LirInst::Jr { target, .. } | LirInst::Jp { target, .. } | LirInst::Djnz(target),
                ..
            } = k
                && target == lbl
            {
                if pred.is_some() {
                    return None;
                }
                pred = Some(idx);
            }
        }
        pred
    };

    // Scan backwards from `st_idx`, stepping across at most one single-predecessor branch label,
    // to verify `hi_r == 0` and `lo_r` came from `(m_w)` (either loaded from or stored to `m_w`).
    let mut hi_zero = false;
    let mut lo_from: Option<Reg8> = None;
    let mut q = st_idx;
    let mut steps = 0usize;
    while q > start && steps < 24 {
        q -= 1;
        steps += 1;
        match &kinds[q] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Directive => break,
            RuleKind::Label(lbl) => {
                if let Some(pred) = single_branch_pred(q, lbl) {
                    q = pred;
                    continue;
                }
                break;
            }
            RuleKind::Inst { inst, .. } => {
                if !hi_zero
                    && matches!(
                        inst,
                        LirInst::Ld8 {
                            dst,
                            src: Op8::Imm(0),
                        } if *dst == hi_r
                    )
                {
                    hi_zero = true;
                    continue;
                }
                if lo_from.is_none()
                    && let LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(r),
                    } = inst
                    && *dst == lo_r
                {
                    lo_from = Some(*r);
                    continue;
                }
                if let Some(lr) = lo_from {
                    if matches!(inst, LirInst::LdMem8 { dst, addr } if *dst == lr && addr == m_w)
                        || matches!(inst, LirInst::StMem8 { addr, src } if *src == lr && addr == m_w)
                    {
                        return hi_zero;
                    }
                    // `or a` / `and a` tests flags without changing `A`.
                    if lr == Reg8::A
                        && matches!(
                            inst,
                            LirInst::Alu8 {
                                op: AluOp8::Or | AluOp8::And,
                                src: Op8::Reg(Reg8::A),
                            }
                        )
                    {
                        continue;
                    }
                    if let LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(r2),
                    } = inst
                        && *dst == lr
                    {
                        lo_from = Some(*r2);
                        continue;
                    }
                }
                if (!hi_zero && inst.effects().writes.contains(RegSet::r8(hi_r)))
                    || lo_from.is_some_and(|r| inst.effects().writes.contains(RegSet::r8(r)))
                {
                    break;
                }
            }
        }
    }
    false
}

/// Emits the preheader calculation of `k - (m_w)` into `adj_slot`, plus initial `HL = (m_src)`
/// and `DE = (m_dst)` loads for `keep_2d_ldir_ptrs_in_hl_de` (#859).
pub(super) fn emit_ldir_hoisted_const_adj_preheader(
    pre: &mut Vec<LirLine>,
    k: u16,
    adj_slot: &SymExpr,
    m_w: &SymExpr,
    m_src: &SymExpr,
    m_dst: &SymExpr,
    save_m_src: bool,
) {
    let k_lo = (k & 0xFF) as u8;
    let k_hi = (k >> 8) as u8;
    if save_m_src {
        pre.push(LirLine::from(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: m_src.clone(),
        }));
        pre.push(LirLine::from(LirInst::Push(Reg16::HL)));
    }
    pre.push(LirLine::from(LirInst::LdMem8 {
        dst: Reg8::A,
        addr: m_w.clone(),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(Reg8::A),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Imm(k_lo),
    }));
    pre.push(LirLine::from(LirInst::Alu8 {
        op: AluOp8::Sub,
        src: Op8::Reg(Reg8::L),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(Reg8::A),
    }));
    if k_hi == 0 {
        pre.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Reg(Reg8::A),
        }));
    } else {
        pre.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(k_hi),
        }));
        pre.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Imm(0),
        }));
    }
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::H,
        src: Op8::Reg(Reg8::A),
    }));
    pre.push(LirLine::from(LirInst::St16Mem {
        addr: adj_slot.clone(),
        src: Reg16::HL,
    }));
    if save_m_src {
        pre.push(LirLine::from(LirInst::Pop(Reg16::HL)));
    } else {
        pre.push(LirLine::from(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: m_src.clone(),
        }));
    }
    pre.push(LirLine::from(LirInst::Ld16Mem {
        dst: Reg16::DE,
        addr: m_dst.clone(),
    }));
}

/// #873: Returns `true` when `k - (m_w)` is guaranteed to fit in unsigned `0..=255`
/// (so `B = 0` after `ldir` and `ld c, a; add hl, bc` is exact without a 16-bit RAM load).
pub(super) fn u8_adj_fits_in_byte(pre_lines: &[LirLine], m_w: &SymExpr, k: u16) -> bool {
    if k == 255 || k == 256 {
        return true;
    }
    if k == 0 || k > 256 {
        return false;
    }
    let is_nc_exit = |item: &LirItem| {
        matches!(
            item,
            LirItem::Inst(
                LirInst::Ret(Some(Cond::NC))
                    | LirInst::Jp {
                        cond: Some(Cond::NC),
                        ..
                    }
                    | LirInst::Jr {
                        cond: Some(Cond::NC),
                        ..
                    },
            )
        )
    };
    let has_cp_nc_within = |start: usize| -> bool {
        // Allow up to 3 non-clobbering instructions (e.g. `or a; ret z`) before `cp <lim>; ret/jp/jr nc`.
        let lim_idx = (start + 4).min(pre_lines.len());
        for j in start..lim_idx {
            if j + 1 < pre_lines.len()
                && let LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Imm(lim),
                }) = pre_lines[j].item
                && u16::from(lim) <= k + 1
                && is_nc_exit(&pre_lines[j + 1].item)
            {
                return true;
            }
            if !matches!(
                pre_lines[j].item,
                LirItem::Inst(
                    LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    } | LirInst::Ret(_)
                        | LirInst::Jp { .. }
                        | LirInst::Jr { .. }
                        | LirInst::StMem8 { .. }
                ) | LirItem::Label(_)
            ) {
                break;
            }
        }
        false
    };
    // Scan straight-line guards/masks on `m_w` in `pre_lines` and ensure `m_w` is not
    // overwritten afterwards. Also track a register `bounded_reg` proven `<= k` before
    // being stored to `m_w`.
    let mut proved = false;
    let mut bounded_regs: u8 = 0; // bitmask of Reg8 proven <= k
    let reg_bit = |r: Reg8| -> u8 {
        match r {
            Reg8::A => 1 << 0,
            Reg8::B => 1 << 1,
            Reg8::C => 1 << 2,
            Reg8::D => 1 << 3,
            Reg8::E => 1 << 4,
            Reg8::H => 1 << 5,
            Reg8::L => 1 << 6,
        }
    };
    for (i, line) in pre_lines.iter().enumerate() {
        match &line.item {
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(src_r),
            }) => {
                if has_cp_nc_within(i + 1) {
                    bounded_regs |= reg_bit(*src_r) | reg_bit(Reg8::A);
                } else if (bounded_regs & reg_bit(*src_r)) != 0 {
                    bounded_regs |= reg_bit(Reg8::A);
                } else {
                    bounded_regs &= !reg_bit(Reg8::A);
                }
            }
            LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::And,
                src: Op8::Imm(mask),
            }) => {
                if u16::from(*mask) <= k {
                    bounded_regs |= reg_bit(Reg8::A);
                } else {
                    bounded_regs &= !reg_bit(Reg8::A);
                }
            }
            LirItem::Inst(LirInst::StMem8 { addr, .. }) if addr == m_w => {
                proved = (bounded_regs & reg_bit(Reg8::A)) != 0 || has_cp_nc_within(i + 1);
            }
            LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) if addr == m_w => {
                if has_cp_nc_within(i + 1) {
                    proved = true;
                    bounded_regs |= reg_bit(Reg8::A);
                } else if proved {
                    bounded_regs |= reg_bit(Reg8::A);
                } else {
                    bounded_regs &= !reg_bit(Reg8::A);
                }
            }
            _ => {}
        }
    }
    proved
}

/// #873: Preheader setup when `k - (m_w)` fits in `u8` and `C` already holds `(m_w)`:
/// computes `A = (k & 0xFF) - C`, then loads `HL = (m_src)` and `DE = (m_dst)`.
pub(super) fn emit_ldir_hoisted_u8_adj_preheader(
    pre: &mut Vec<LirLine>,
    k: u16,
    m_src: &SymExpr,
    m_dst: &SymExpr,
) {
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Imm((k & 0xFF) as u8),
    }));
    pre.push(LirLine::from(LirInst::Alu8 {
        op: AluOp8::Sub,
        src: Op8::Reg(Reg8::C),
    }));
    pre.push(LirLine::from(LirInst::Ld16Mem {
        dst: Reg16::HL,
        addr: m_src.clone(),
    }));
    pre.push(LirLine::from(LirInst::Ld16Mem {
        dst: Reg16::DE,
        addr: m_dst.clone(),
    }));
}

/// Inline fallback for adding `k - (m_w)` to `HL` when no hoisted slot or `A` reg is used.
pub(super) fn emit_ldir_const_adj_inline(buf: &mut Vec<LirLine>, k: u16, m_w: &SymExpr) {
    let k_lo = (k & 0xFF) as u8;
    let k_hi = (k >> 8) as u8;
    buf.push(LirLine::from(LirInst::LdMem8 {
        dst: Reg8::A,
        addr: m_w.clone(),
    }));
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::C,
        src: Op8::Reg(Reg8::A),
    }));
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Imm(k_lo),
    }));
    buf.push(LirLine::from(LirInst::Alu8 {
        op: AluOp8::Sub,
        src: Op8::Reg(Reg8::C),
    }));
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::C,
        src: Op8::Reg(Reg8::A),
    }));
    if k_hi == 0 {
        buf.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Reg(Reg8::A),
        }));
    } else {
        buf.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(k_hi),
        }));
        buf.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Imm(0),
        }));
    }
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::B,
        src: Op8::Reg(Reg8::A),
    }));
    buf.push(LirLine::from(LirInst::Add16 {
        dst: Reg16::HL,
        src: Reg16::BC,
    }));
}
