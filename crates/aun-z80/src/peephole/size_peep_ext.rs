//! Extended Z80 size & cross-block peepholes (#407, #409, #410).

use std::collections::HashMap;

use super::buffer::LineBuffer;
use super::liveness::{OptBufLiveness, find_span_index};
use super::size_peep::{
    cond_jump_lir, is_gpr8_reg, is_hl_dead_lir, is_reg8_dead_lir, sym_expr_base_off,
};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet,
    SymExpr,
};

fn next_real_idx_lir(lines: &[Option<LirLine>], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        if let Some(line) = &lines[i]
            && !matches!(line.item, LirItem::Blank | LirItem::Comment(_))
        {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn is_terminator_lir(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(
            LirInst::Ret(None)
                | LirInst::Reti
                | LirInst::Retn
                | LirInst::JpInd(_)
                | LirInst::Jp { cond: None, .. }
                | LirInst::Jr { cond: None, .. }
        )
    )
}

fn uncond_jump_lir(line: &LirLine) -> Option<&str> {
    match &line.item {
        LirItem::Inst(LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target }) => {
            Some(target.as_str())
        }
        _ => None,
    }
}

fn cond_jump_full_lir(line: &LirLine) -> Option<(bool, Cond, &str)> {
    match &line.item {
        LirItem::Inst(LirInst::Jr {
            cond: Some(cc),
            target,
        }) => Some((true, *cc, target.as_str())),
        LirItem::Inst(LirInst::Jp {
            cond: Some(cc),
            target,
        }) => Some((false, *cc, target.as_str())),
        _ => None,
    }
}

fn label_name_lir(line: &LirLine) -> Option<&str> {
    match &line.item {
        LirItem::Label(l) => Some(l.as_str()),
        _ => None,
    }
}

fn is_aun_ram_sym(expr: &SymExpr) -> bool {
    matches!(expr, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s.starts_with("__aun_ram"))
}

#[derive(Clone, PartialEq, Eq)]
enum Ld16Src {
    Imm(SymExpr),
    Mem(SymExpr),
}

fn ld16_src(line: &LirLine, expected_dst: Reg16) -> Option<Ld16Src> {
    match &line.item {
        LirItem::Inst(LirInst::Ld16Imm { dst, val }) if *dst == expected_dst => {
            Some(Ld16Src::Imm(val.clone()))
        }
        LirItem::Inst(LirInst::Ld16Mem { dst, addr }) if *dst == expected_dst => {
            Some(Ld16Src::Mem(addr.clone()))
        }
        _ => None,
    }
}

fn ld16_from_src(dst: Reg16, src: Ld16Src) -> LirLine {
    match src {
        Ld16Src::Imm(val) => LirLine::from(LirInst::Ld16Imm { dst, val }),
        Ld16Src::Mem(addr) => LirLine::from(LirInst::Ld16Mem { dst, addr }),
    }
}

/// Counts incoming CFG edges (explicit jump/djnz references + fallthrough) for every label.
fn count_label_preds_lir(lines: &[Option<LirLine>]) -> HashMap<String, usize> {
    let mut preds: HashMap<String, usize> = HashMap::new();
    let mut prev_falls_through = false;
    for slot in lines {
        let Some(line) = slot else {
            continue;
        };
        if matches!(line.item, LirItem::Blank | LirItem::Comment(_)) {
            continue;
        }
        if let Some(lbl) = label_name_lir(line) {
            if prev_falls_through {
                *preds.entry(lbl.to_string()).or_default() += 1;
            }
            continue;
        }
        if let Some((_, tgt)) = cond_jump_lir(line) {
            *preds.entry(tgt.to_string()).or_default() += 1;
            prev_falls_through = true;
        } else if let Some(tgt) = uncond_jump_lir(line) {
            *preds.entry(tgt.to_string()).or_default() += 1;
            prev_falls_through = false;
        } else if let LirItem::Inst(LirInst::Djnz(tgt)) = &line.item {
            *preds.entry(tgt.clone()).or_default() += 1;
            prev_falls_through = true;
        } else if is_terminator_lir(line) {
            prev_falls_through = false;
        } else {
            if let LirItem::Inst(LirInst::Call { target, .. }) = &line.item {
                *preds.entry(target.clone()).or_default() += 2;
            }
            prev_falls_through = true;
        }
    }
    preds
}

/// Counts explicit jump/branch references (excluding fallthrough) to each label.
fn count_label_refs_lir(lines: &[Option<LirLine>]) -> HashMap<String, usize> {
    let mut refs: HashMap<String, usize> = HashMap::new();
    for slot in lines {
        let Some(line) = slot else {
            continue;
        };
        if matches!(
            line.item,
            LirItem::Blank | LirItem::Comment(_) | LirItem::Label(_)
        ) {
            continue;
        }
        if let Some((_, tgt)) = cond_jump_lir(line) {
            *refs.entry(tgt.to_string()).or_default() += 1;
        } else if let Some(tgt) = uncond_jump_lir(line) {
            *refs.entry(tgt.to_string()).or_default() += 1;
        } else if let LirItem::Inst(LirInst::Djnz(tgt)) = &line.item {
            *refs.entry(tgt.clone()).or_default() += 1;
        }
    }
    refs
}

fn ld16_at(slot: &Option<LirLine>, dst: Reg16) -> Option<Ld16Src> {
    slot.as_ref().and_then(|l| ld16_src(l, dst))
}

fn st16_mem(slot: &Option<LirLine>, src: Reg16) -> Option<&SymExpr> {
    match slot.as_ref().map(|l| &l.item) {
        Some(LirItem::Inst(LirInst::St16Mem { addr, src: s })) if *s == src => Some(addr),
        _ => None,
    }
}

fn is_ex_de_hl(slot: &Option<LirLine>) -> bool {
    matches!(
        slot.as_ref().map(|l| &l.item),
        Some(LirItem::Inst(LirInst::ExDeHl))
    )
}

fn is_or_a(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Or | AluOp8::And,
            src: Op8::Reg(Reg8::A)
        })
    )
}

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
        .and_then(|ti| next_real_idx_lir(out, ti + 1));
    let fall = next_real_idx_lir(out, br_idx + 1).and_then(|fi| {
        match out[fi].as_ref().and_then(label_name_lir) {
            Some(lbl) if preds.get(lbl).copied().unwrap_or(0) == 1 => {
                next_real_idx_lir(out, fi + 1)
            }
            None => Some(fi),
            _ => None,
        }
    });
    [taken, fall]
}

fn match_u32_hi_sub(
    out: &[Option<LirLine>],
    start: usize,
    ahi: &Ld16Src,
    bhi: &Ld16Src,
) -> Option<(SymExpr, usize, bool)> {
    let b5 = next_real_idx_lir(out, start)?;
    let b6 = next_real_idx_lir(out, b5 + 1)?;
    let b7 = next_real_idx_lir(out, b6 + 1)?;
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
        next_real_idx_lir(out, b7 + 1).filter(|&s| out[s].as_ref().is_some_and(is_sbc_hl_de))?
    } else {
        return None;
    };
    let s0 = next_real_idx_lir(out, b_sbc + 1)?;
    if let Some(addr) = st16_mem(&out[s0], Reg16::HL) {
        return Some((addr.clone(), s0, false));
    }
    if is_ex_de_hl(&out[s0])
        && let Some(s1) = next_real_idx_lir(out, s0 + 1)
        && let Some(addr) = st16_mem(&out[s1], Reg16::DE)
    {
        return Some((addr.clone(), s1, true));
    }
    None
}

fn is_xor_a(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Xor,
            src: Op8::Reg(Reg8::A)
        })
    )
}

fn is_sbc_hl_de(line: &LirLine) -> bool {
    matches!(line.item, LirItem::Inst(LirInst::SbcHl { src: Reg16::DE }))
}

fn is_add_hl_de(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::DE
        })
    )
}

fn is_add_hl_hl(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::HL
        })
    )
}

pub(super) fn optimize_z80_size_peepholes_ext(lines: &LineBuffer) -> (LineBuffer, bool) {
    let mut label_idx: HashMap<&str, usize> = HashMap::new();
    for (idx, line) in lines.iter().enumerate() {
        if let LirItem::Label(lbl) = &line.item {
            label_idx.entry(lbl.as_str()).or_insert(idx);
        }
    }
    let find_lbl = |buf: &[Option<LirLine>], lbl: &str| -> Option<usize> {
        label_idx.get(lbl).copied().filter(|&k| buf[k].is_some())
    };
    let mut out: Vec<Option<LirLine>> = lines.iter().cloned().map(Some).collect();
    let n = out.len();
    let mut live = OptBufLiveness::new();
    let mut changed = false;

    // Pattern A (#409.2): `ld hl, <imm16>; [inc hl | dec hl]*; push hl; pop ix` -> `ld ix, 0xNNNN`
    // when `HL` is dead after `pop ix`.
    let mut i = 0usize;
    while i + 2 < n {
        let Some(cur) = &out[i] else {
            i += 1;
            continue;
        };
        if let LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::Addr(base_val),
        }) = cur.item
        {
            let mut k = i + 1;
            let mut delta: i32 = 0;
            let mut steps = 0usize;
            while k < n && steps < 8 {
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
            if let Some(p_idx) = next_real_idx_lir(&out, k)
                && matches!(
                    out[p_idx].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
                )
                && let Some(pop_idx) = next_real_idx_lir(&out, p_idx + 1)
                && matches!(
                    out[pop_idx].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Pop(Reg16::IX)))
                )
                && is_hl_dead_lir(&mut live, &out, pop_idx + 1)
            {
                let folded = (i32::from(base_val) + delta) as u16;
                out[i] = Some(LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::IX,
                    val: SymExpr::Addr(folded),
                }));
                live.refresh_slot(i, out[i].as_ref());
                live.clear_range(&mut out, i + 1..pop_idx + 1);
                changed = true;
                i = pop_idx + 1;
                continue;
            }
        }
        i += 1;
    }

    // Pattern B (#410.2): Redundant `ld hl, (<addr>)` right after `ld hl, (<addr>); push hl; pop ix`.
    i = 0;
    while i + 3 < n {
        let Some(cur) = &out[i] else {
            i += 1;
            continue;
        };
        if let LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: mem1,
        }) = &cur.item
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Pop(Reg16::IX)))
            )
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && let Some(LirItem::Inst(LirInst::Ld16Mem {
                dst: Reg16::HL,
                addr: mem2,
            })) = out[i3].as_ref().map(|l| &l.item)
            && mem2 == mem1
        {
            live.set_slot(&mut out, i3, None);
            changed = true;
            i = i3 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern C (#410.3): Collapse short-circuit `0/1` materialization next to existing
    // `ld r, 0x00; jr merge` / `ld r, 0x01` blocks -> `jr/jp <cc>, <true_lbl>` (-6 B).
    let label_refs = count_label_refs_lir(&out);
    i = 0;
    while i + 9 < n {
        let Some(cur) = &out[i] else {
            i += 1;
            continue;
        };
        if matches!(
            cur.item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Imm(1),
            })
        ) && let Some(i_jr) = next_real_idx_lir(&out, i + 1)
            && let Some((is_jr, cc, cmp_lbl)) = out[i_jr].as_ref().and_then(cond_jump_full_lir)
            && label_refs.get(cmp_lbl).copied().unwrap_or(0) == 1
            && let Some(i_xor) = next_real_idx_lir(&out, i_jr + 1)
            && out[i_xor].as_ref().is_some_and(is_xor_a)
            && let Some(i_clbl) = next_real_idx_lir(&out, i_xor + 1)
            && out[i_clbl].as_ref().and_then(label_name_lir) == Some(cmp_lbl)
            && let Some(i_ldr) = next_real_idx_lir(&out, i_clbl + 1)
            && let Some(LirItem::Inst(LirInst::Ld8 {
                dst: reg_r,
                src: Op8::Reg(Reg8::A),
            })) = out[i_ldr].as_ref().map(|l| &l.item)
            && is_gpr8_reg(*reg_r)
            && let Some(i_jm) = next_real_idx_lir(&out, i_ldr + 1)
            && let Some(merge_lbl) = out[i_jm].as_ref().and_then(uncond_jump_lir)
            && let Some(i_flbl) = next_real_idx_lir(&out, i_jm + 1)
            && out[i_flbl].as_ref().and_then(label_name_lir).is_some()
            && let Some(i_ld0) = next_real_idx_lir(&out, i_flbl + 1)
            && matches!(
                out[i_ld0].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 { dst, src: Op8::Imm(0) })) if dst == reg_r
            )
            && let Some(i_jf) = next_real_idx_lir(&out, i_ld0 + 1)
            && out[i_jf].as_ref().and_then(uncond_jump_lir) == Some(merge_lbl)
            && let Some(i_tlbl) = next_real_idx_lir(&out, i_jf + 1)
            && let Some(true_lbl) = out[i_tlbl].as_ref().and_then(label_name_lir)
            && let Some(i_ld1) = next_real_idx_lir(&out, i_tlbl + 1)
            && matches!(
                out[i_ld1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 { dst, src: Op8::Imm(1) })) if dst == reg_r
            )
            && let Some(merge_idx) = find_lbl(&out, merge_lbl)
            && is_reg8_dead_lir(&mut live, &out, merge_idx + 1, Reg8::A, true)
        {
            let true_reaches_merge = next_real_idx_lir(&out, i_ld1 + 1).is_some_and(|nx| {
                let l = out[nx].as_ref().unwrap();
                label_name_lir(l) == Some(merge_lbl) || uncond_jump_lir(l) == Some(merge_lbl)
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
                live.set_slot(&mut out, i, Some(LirLine::from(jmp)));
                live.clear_range(&mut out, i + 1..i_jm + 1);
                changed = true;
                i = i_flbl;
                continue;
            }
        }
        i += 1;
    }

    // Pattern D (#407.2): Fuse u16 compare-and-subtract across single-pred branch or fallthrough.
    let label_preds = count_label_preds_lir(&out);
    i = 0;
    while i + 4 < n {
        let Some(cur) = &out[i] else {
            i += 1;
            continue;
        };
        if let Some(m1) = ld16_src(cur, Reg16::HL)
            && let Some(i_de) = next_real_idx_lir(&out, i + 1)
            && let Some(m2) = out[i_de].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
            && let Some(i_ora) = next_real_idx_lir(&out, i_de + 1)
            && out[i_ora].as_ref().is_some_and(is_or_a)
            && let Some(i_sbc) = next_real_idx_lir(&out, i_ora + 1)
            && out[i_sbc].as_ref().is_some_and(is_sbc_hl_de)
            && let Some(i_br) = next_real_idx_lir(&out, i_sbc + 1)
            && let Some((cc, tgt)) = out[i_br].as_ref().and_then(cond_jump_lir)
            && matches!(cc, Cond::C | Cond::NC)
        {
            let tgt_s = tgt.to_string();
            for b0 in single_pred_branch_starts(&out, &label_preds, &label_idx, i_br, &tgt_s)
                .into_iter()
                .flatten()
            {
                if out[b0].as_ref().and_then(|l| ld16_src(l, Reg16::HL)) == Some(m1.clone())
                    && let Some(b1) = next_real_idx_lir(&out, b0 + 1)
                {
                    let (b_ora, b_sbc) = if out[b1].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
                        == Some(m2.clone())
                    {
                        let o = next_real_idx_lir(&out, b1 + 1);
                        (o, o.and_then(|x| next_real_idx_lir(&out, x + 1)))
                    } else {
                        (Some(b1), next_real_idx_lir(&out, b1 + 1))
                    };
                    if let (Some(bo), Some(bs)) = (b_ora, b_sbc)
                        && out[bo].as_ref().is_some_and(is_or_a)
                        && out[bs].as_ref().is_some_and(is_sbc_hl_de)
                    {
                        live.clear_range(&mut out, b0..bs + 1);
                        changed = true;
                    }
                }
            }
            i = i_br + 1;
            continue;
        }
        i += 1;
    }

    // Pattern E (#407.3, #413): Fuse u32 compare-and-subtract across single-pred branch or fallthrough.
    let label_preds2 = if changed {
        count_label_preds_lir(&out)
    } else {
        label_preds
    };
    let mut insertions: Vec<(usize, Vec<LirLine>)> = Vec::new();
    i = 0;
    while i + 7 < n {
        let Some(cur) = &out[i] else {
            i += 1;
            continue;
        };
        if let Some(alo) = ld16_src(cur, Reg16::HL)
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && let Some(blo) = out[i1].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && out[i2].as_ref().is_some_and(is_or_a)
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && out[i3].as_ref().is_some_and(is_sbc_hl_de)
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && let Some(ahi) = out[i4].as_ref().and_then(|l| ld16_src(l, Reg16::HL))
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
            && let Some(bhi) = out[i5].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
            && let Some(i6) = next_real_idx_lir(&out, i5 + 1)
            && out[i6].as_ref().is_some_and(is_sbc_hl_de)
            && let Some(i7) = next_real_idx_lir(&out, i6 + 1)
            && let Some((cc, tgt)) = out[i7].as_ref().and_then(cond_jump_lir)
            && matches!(cc, Cond::C | Cond::NC)
        {
            let bc_dead = is_reg8_dead_lir(&mut live, &out, i7, Reg8::B, true)
                && is_reg8_dead_lir(&mut live, &out, i7, Reg8::C, true);
            let de_dead = !bc_dead
                && is_reg8_dead_lir(&mut live, &out, i7, Reg8::D, true)
                && is_reg8_dead_lir(&mut live, &out, i7, Reg8::E, true);
            if !bc_dead && !de_dead {
                i = i7 + 1;
                continue;
            }
            let lo_reg = if bc_dead { Reg16::BC } else { Reg16::DE };
            let tgt_s = tgt.to_string();
            let mut fused_here = false;
            for b0 in single_pred_branch_starts(&out, &label_preds2, &label_idx, i7, &tgt_s)
                .into_iter()
                .flatten()
            {
                if ld16_at(&out[b0], Reg16::HL).as_ref() == Some(&alo)
                    && let Some(b1) = next_real_idx_lir(&out, b0 + 1)
                    && ld16_at(&out[b1], Reg16::DE).as_ref() == Some(&blo)
                    && let Some(b2) = next_real_idx_lir(&out, b1 + 1)
                    && out[b2].as_ref().is_some_and(is_or_a)
                    && let Some(b3) = next_real_idx_lir(&out, b2 + 1)
                    && out[b3].as_ref().is_some_and(is_sbc_hl_de)
                    && let Some(b4) = next_real_idx_lir(&out, b3 + 1)
                    && let Some(dst_lo) = st16_mem(&out[b4], Reg16::HL)
                    && !matches!(&ahi, Ld16Src::Mem(a) if a == dst_lo)
                    && !matches!(&bhi, Ld16Src::Mem(a) if a == dst_lo)
                    && let Some((dst_hi, b_end, swapped)) =
                        match_u32_hi_sub(&out, b4 + 1, &ahi, &bhi)
                    && (!swapped || is_hl_dead_lir(&mut live, &out, b_end + 1))
                    && ((bc_dead && !swapped)
                        || (is_reg8_dead_lir(&mut live, &out, b_end + 1, Reg8::D, true)
                            && is_reg8_dead_lir(&mut live, &out, b_end + 1, Reg8::E, true)))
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
                    live.refresh_indices(&out, &[b0, b1]);
                    live.clear_range(&mut out, b2..b_end + 1);
                    fused_here = true;
                    changed = true;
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
            i = i7 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern F (#414.2): Redundant `push hl; push ix; pop hl; ...; pop hl` around ldir setup.
    i = 0;
    while i + 9 < n {
        if out[i].is_none() {
            i += 1;
            continue;
        }
        if matches!(
            out[i].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
        ) && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Pop(Reg16::IX)))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && let Some(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: imm_val,
            })) = out[i2].as_ref().map(|l| &l.item)
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Push(Reg16::HL)))
            )
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && matches!(
                out[i4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Push(Reg16::IX)))
            )
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
            && matches!(
                out[i5].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Pop(Reg16::HL)))
            )
            && let Some(i6) = next_real_idx_lir(&out, i5 + 1)
            && let Some(off_src) = out[i6].as_ref().and_then(|l| ld16_src(l, Reg16::DE))
            && let Some(i7) = next_real_idx_lir(&out, i6 + 1)
            && out[i7].as_ref().is_some_and(is_add_hl_de)
            && let Some(i8) = next_real_idx_lir(&out, i7 + 1)
            && matches!(
                out[i8].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::ExDeHl))
            )
            && let Some(i9) = next_real_idx_lir(&out, i8 + 1)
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
            live.refresh_indices(&out, &[i2, i3, i4, i5]);
            live.clear_range(&mut out, i6..i9 + 1);
            changed = true;
            i = i9 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern G (#414.3a): `ld l, a; ld h, <HI>; ld (hl), <r>; inc a; ld l, a; ld h, <HI>`
    // -> `inc l` when `a` is dead after `ld h, <HI>` (-3 B).
    i = 0;
    while i + 5 < n {
        if out[i].is_none() {
            i += 1;
            continue;
        }
        if matches!(
            out[i].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            }))
        ) && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && let Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(h_val),
            })) = out[i1].as_ref().map(|l| &l.item)
            && *h_val != 0
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::StHlInd8 { .. }))
            )
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A))))
            )
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && matches!(
                out[i4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                }))
            )
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
            && matches!(
                out[i5].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(h2),
                })) if h2 == h_val
            )
            && is_reg8_dead_lir(&mut live, &out, i5 + 1, Reg8::A, true)
        {
            out[i3] = Some(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L))));
            live.refresh_slot(i3, out[i3].as_ref());
            live.clear_slots(&mut out, &[i4, i5]);
            changed = true;
            i = i5 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern H (#414.3b): `ld <r>, a; cp <imm>; jr|jp <cc>, <tgt>` -> delete redundant `ld a, <r>`
    // at single-pred `<tgt>:` or single-pred fallthrough label (-1 B per site).
    let label_preds3 = if changed {
        count_label_preds_lir(&out)
    } else {
        label_preds2
    };
    i = 0;
    while i + 2 < n {
        let Some(cur) = &out[i] else {
            i += 1;
            continue;
        };
        if let LirItem::Inst(LirInst::Ld8 {
            dst: reg_r,
            src: Op8::Reg(Reg8::A),
        }) = cur.item
            && is_gpr8_reg(reg_r)
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Alu8 { op: AluOp8::Cp, .. }))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && let Some((_, tgt)) = out[i2].as_ref().and_then(cond_jump_lir)
        {
            let tgt_s = tgt.to_string();
            let mut cands = Vec::new();
            if label_preds3.get(&tgt_s).copied().unwrap_or(0) == 1
                && let Some(ti) = find_lbl(&out, &tgt_s)
            {
                cands.push(ti);
            }
            if let Some(fi) = next_real_idx_lir(&out, i2 + 1)
                && let Some(flbl) = out[fi].as_ref().and_then(label_name_lir)
                && label_preds3.get(flbl).copied().unwrap_or(0) == 1
            {
                cands.push(fi);
            }
            for lbl_idx in cands {
                if let Some(b0) = next_real_idx_lir(&out, lbl_idx + 1)
                    && matches!(
                        out[b0].as_ref().map(|l| &l.item),
                        Some(LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(r2),
                        })) if *r2 == reg_r
                    )
                {
                    live.set_slot(&mut out, b0, None);
                    changed = true;
                }
            }
            i = i2 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern I (#414.4): `ld d, b; ld e, c; ld (hl), e; inc hl; ld (hl), d`
    // -> `ld (hl), c; inc hl; ld (hl), b` when `d` and `e` are dead afterwards (-2 B).
    i = 0;
    while i + 4 < n {
        if out[i].is_none() {
            i += 1;
            continue;
        }
        if matches!(
            out[i].as_ref().map(|l| &l.item),
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::B),
            }))
        ) && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Reg(Reg8::C),
                }))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::E),
                }))
            )
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Inc16(Reg16::HL)))
            )
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && matches!(
                out[i4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::D),
                }))
            )
            && is_reg8_dead_lir(&mut live, &out, i4 + 1, Reg8::D, true)
            && is_reg8_dead_lir(&mut live, &out, i4 + 1, Reg8::E, true)
        {
            live.clear_slots(&mut out, &[i, i1]);
            out[i2] = Some(LirLine::from(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::C),
            }));
            out[i4] = Some(LirLine::from(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::B),
            }));
            live.refresh_indices(&out, &[i2, i4]);
            changed = true;
            i = i4 + 1;
            continue;
        }
        i += 1;
    }

    // Pattern J (#415.2): When `HL` holds `0xVVVV` (identical high/low byte) and `A` holds `0xVV`,
    // coalesce contiguous `ld (addr), a; ld (addr + 1), a` -> `ld (addr), hl` (-3 B).
    let mut hl_rep_byte: Option<u8> = None;
    let mut a_const_byte: Option<u8> = None;
    i = 0;
    while i < n {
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
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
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
            live.set_slot(&mut out, i1, None);
            changed = true;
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

    // Patterns K, M1, M2, M3, N1, N2, N3, N4, M3b.
    i = 0;
    while i + 3 < n {
        let Some(cur) = out[i].clone() else {
            i += 1;
            continue;
        };
        // Pattern K1 (#412): `ld l, c; ld h, 0x00; ld b, h; ld c, l` (HL dead) -> `ld b, 0x00`.
        if matches!(
            cur.item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::C),
            })
        ) && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(0),
                }))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Reg(Reg8::H),
                }))
            )
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::L),
                }))
            )
            && is_hl_dead_lir(&mut live, &out, i3 + 1)
        {
            out[i] = Some(LirLine::from(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Imm(0),
            }));
            live.refresh_slot(i, out[i].as_ref());
            live.clear_slots(&mut out, &[i1, i2, i3]);
            changed = true;
            i = i3 + 1;
            continue;
        }
        // Pattern K2 (#412): `ld h, b; ld l, c; ld (m1), hl; ld hl, m2; ld bc, (m1); ldir`
        if matches!(
            cur.item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::B),
            })
        ) && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && let Some(m1) = st16_mem(&out[i2], Reg16::HL)
            && is_aun_ram_sym(m1)
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && let Some(m2) = ld16_at(&out[i3], Reg16::HL)
            && !matches!(&m2, Ld16Src::Mem(a) if a == m1)
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && let Some(LirItem::Inst(LirInst::Ld16Mem {
                dst: Reg16::BC,
                addr: m1_load,
            })) = out[i4].as_ref().map(|l| &l.item)
            && m1_load == m1
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
            && matches!(
                out[i5].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ldir))
            )
        {
            live.clear_slots(&mut out, &[i, i1, i2, i4]);
            changed = true;
            i = i5 + 1;
            continue;
        }
        // Pattern M1 (#422.2): Page-aligned `0xHH00 + r` via HL/DE swap -> `ld d, 0xHH; ld e, r`.
        if let LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(r @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
        }) = cur.item
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(0),
                }))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && is_ex_de_hl(&out[i2])
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && let Some(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::Addr(base_u16),
            })) = out[i3].as_ref().map(|l| &l.item)
            && (base_u16 & 0x00FF) == 0
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && out[i4].as_ref().is_some_and(is_add_hl_de)
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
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
            live.refresh_indices(&out, &[i, i1]);
            live.clear_slots(&mut out, &[i2, i3, i4, i5]);
            changed = true;
            i = i5 + 1;
            continue;
        }
        // Pattern M2 (#422.1): Dead `ld hl, (__aun_ram...)` immediately overwritten before any
        // read of `h`/`l`/`hl`.
        if let LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: mem,
        }) = &cur.item
            && is_aun_ram_sym(mem)
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && let Some(LirItem::Inst(inst1)) = out[i1].as_ref().map(|l| &l.item)
            && matches!(
                inst1,
                LirInst::Ld8 { dst: Reg8::A, .. }
                    | LirInst::LdMem8 { dst: Reg8::A, .. }
                    | LirInst::LdAInd16(_)
            )
            && !inst1.effects().reads.intersects(RegSet::r16(Reg16::HL))
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
        {
            let dead_via_lh = matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                }))
            ) && next_real_idx_lir(&out, i2 + 1).is_some_and(|i3| {
                matches!(
                    out[i3].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 { dst: Reg8::H, .. }))
                )
            });
            let dead_via_de_hl = matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 { dst: Reg8::D, .. }))
            ) && next_real_idx_lir(&out, i2 + 1).is_some_and(|i3| {
                matches!(
                    out[i3].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    }))
                ) && next_real_idx_lir(&out, i3 + 1)
                    .is_some_and(|i4| ld16_at(&out[i4], Reg16::HL).is_some())
            });
            if dead_via_lh || dead_via_de_hl {
                live.set_slot(&mut out, i, None);
                changed = true;
                i = i1;
                continue;
            }
        }
        // Pattern M3 (#422.3, #426): Leaf `ldir` wrapper spilling `(A=pos, DE=src, C=len)` to RAM.
        if let LirItem::Inst(LirInst::StMem8 {
            addr: m_pos,
            src: Reg8::A,
        }) = &cur.item
            && is_aun_ram_sym(m_pos)
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && let Some(m_src) = st16_mem(&out[i1], Reg16::DE)
            && is_aun_ram_sym(m_src)
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }))
            )
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(0),
                }))
            )
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && let Some(m_len) = st16_mem(&out[i4], Reg16::HL)
            && is_aun_ram_sym(m_len)
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
            && matches!(
                out[i5].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }))
            )
            && let Some(i6) = next_real_idx_lir(&out, i5 + 1)
            && matches!(
                out[i6].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::L),
                }))
            )
            && let Some(i7) = next_real_idx_lir(&out, i6 + 1)
            && matches!(
                out[i7].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ret(Some(Cond::Z))))
            )
            && let Some(i8) = next_real_idx_lir(&out, i7 + 1)
            && let Some(i9) = next_real_idx_lir(&out, i8 + 1)
            && let Some(i10) = next_real_idx_lir(&out, i9 + 1)
            && let Some(i11) = next_real_idx_lir(&out, i10 + 1)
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
            && let Some(i12) = next_real_idx_lir(&out, i11 + 1)
            && matches!(
                out[i12].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::BC, addr })) if addr == m_len
            )
            && let Some(i13) = next_real_idx_lir(&out, i12 + 1)
            && matches!(
                out[i13].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ldir))
            )
            && let Some(i14) = next_real_idx_lir(&out, i13 + 1)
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
            live.refresh_indices(&out, &[i, i1, i2, i3, i8, i9]);
            live.clear_slots(&mut out, &[i4, i5, i6, i10, i11, i12]);
            // i13 stays `ldir`, i14 stays `ret`
            changed = true;
            i = i14 + 1;
            continue;
        }
        // Pattern N1 (#432.3): Page-aligned base `0xXX00 + u8` folding -> `ld l, r; ld h, 0xXX`.
        if let LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E),
        }) = cur.item
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(0),
                }))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && let Some(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(base_u16),
            })) = out[i2].as_ref().map(|l| &l.item)
            && (base_u16 & 0x00FF) == 0
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && out[i3].as_ref().is_some_and(is_add_hl_de)
            && is_reg8_dead_lir(&mut live, &out, i3 + 1, Reg8::D, true)
            && is_reg8_dead_lir(&mut live, &out, i3 + 1, Reg8::E, true)
        {
            let hi = (base_u16 >> 8) as u8;
            out[i1] = Some(LirLine::from(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(hi),
            }));
            live.refresh_slot(i1, out[i1].as_ref());
            live.clear_slots(&mut out, &[i2, i3]);
            changed = true;
            i = i3 + 1;
            continue;
        }
        // Pattern N2 (#432.2): Dead upper-byte `xor a` / 4x `rla` in `(u16 >> 4) as u8`.
        if is_xor_a(&cur)
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && out[i1].as_ref().is_some_and(is_add_hl_hl)
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Rla))
            )
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && out[i3].as_ref().is_some_and(is_add_hl_hl)
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && matches!(
                out[i4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Rla))
            )
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
            && out[i5].as_ref().is_some_and(is_add_hl_hl)
            && let Some(i6) = next_real_idx_lir(&out, i5 + 1)
            && matches!(
                out[i6].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Rla))
            )
            && let Some(i7) = next_real_idx_lir(&out, i6 + 1)
            && out[i7].as_ref().is_some_and(is_add_hl_hl)
            && let Some(i8) = next_real_idx_lir(&out, i7 + 1)
            && matches!(
                out[i8].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Rla))
            )
            && let Some(i9) = next_real_idx_lir(&out, i8 + 1)
        {
            if matches!(
                out[i9].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }))
            ) {
                live.clear_slots(&mut out, &[i, i2, i4, i6, i8]);
                changed = true;
                i = i9 + 1;
                continue;
            }
            if matches!(
                out[i9].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::H),
                }))
            ) && let Some(i10) = next_real_idx_lir(&out, i9 + 1)
                && matches!(
                    out[i10].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Reg(Reg8::A),
                    }))
                )
                && let Some(i11) = next_real_idx_lir(&out, i10 + 1)
                && let Some(LirItem::Inst(LirInst::Ld8 {
                    dst: dst_r @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E),
                    src: Op8::Reg(Reg8::L),
                })) = out[i11].as_ref().map(|l| &l.item)
                && (*dst_r == Reg8::A || is_reg8_dead_lir(&mut live, &out, i11 + 1, Reg8::A, true))
                && is_reg8_dead_lir(&mut live, &out, i11 + 1, Reg8::H, true)
                && is_reg8_dead_lir(&mut live, &out, i11 + 1, Reg8::L, true)
            {
                let dst_r = *dst_r;
                live.clear_slots(&mut out, &[i, i2, i4, i6, i8, i9, i10]);
                out[i11] = Some(LirLine::from(LirInst::Ld8 {
                    dst: dst_r,
                    src: Op8::Reg(Reg8::H),
                }));
                live.refresh_slot(i11, out[i11].as_ref());
                changed = true;
                i = i11 + 1;
                continue;
            }
        }
        // Pattern N3 (#432.1): Contiguous zero-init -> 10 B `djnz` loop when >= 6 bytes.
        if is_xor_a(&cur)
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && let Some(LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: base_expr,
            })) = out[i1].as_ref().map(|l| &l.item)
            && let Some(mut cur_idx) = next_real_idx_lir(&out, i1 + 1)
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
                let Some(ni) = next_real_idx_lir(&out, cur_idx + 1) else {
                    break;
                };
                if !matches!(
                    out[ni].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Inc16(Reg16::HL)))
                ) {
                    break;
                }
                let Some(ns) = next_real_idx_lir(&out, ni + 1) else {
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
                && let Some(w0) = next_real_idx_lir(&out, last_idx + 1)
                && matches!(
                    out[w0].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: SymExpr::Addr(0),
                    }))
                )
                && let Some(w1) = next_real_idx_lir(&out, w0 + 1)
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
                && is_reg8_dead_lir(&mut live, &out, last_idx + 1, Reg8::B, true)
                && (!merged_word
                    || (is_reg8_dead_lir(&mut live, &out, last_idx + 1, Reg8::H, true)
                        && is_reg8_dead_lir(&mut live, &out, last_idx + 1, Reg8::L, true)))
            {
                let lbl = format!("__aun_zrun_{i}");
                live.clear_range(&mut out, i1 + 1..last_idx + 1);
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
                changed = true;
                i = last_idx + 1;
                continue;
            }
        }
        // Pattern N4 (#431.2): Redundant `ld (hl), a; <1..3 non-A/HL/mem ops>; ld a, (hl)` -> drop reload.
        if matches!(
            cur.item,
            LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            })
        ) {
            let mut k = i + 1;
            let mut steps = 0usize;
            while steps < 4 {
                let Some(nk) = next_real_idx_lir(&out, k) else {
                    break;
                };
                if matches!(
                    out[nk].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::HlInd,
                    }))
                ) {
                    live.set_slot(&mut out, nk, None);
                    changed = true;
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
        // Pattern M3b (#422.3): Leaf `ldir` wrapper when `len` is already in `C`.
        if let LirItem::Inst(LirInst::StMem8 {
            addr: m_pos,
            src: Reg8::A,
        }) = &cur.item
            && is_aun_ram_sym(m_pos)
            && let Some(i1) = next_real_idx_lir(&out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                }))
            )
            && let Some(i2) = next_real_idx_lir(&out, i1 + 1)
            && out[i2].as_ref().is_some_and(is_or_a)
            && let Some(i3) = next_real_idx_lir(&out, i2 + 1)
            && matches!(
                out[i3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ret(Some(Cond::Z))))
            )
            && let Some(i4) = next_real_idx_lir(&out, i3 + 1)
            && let Some(m_src) = st16_mem(&out[i4], Reg16::DE)
            && is_aun_ram_sym(m_src)
            && let Some(i5) = next_real_idx_lir(&out, i4 + 1)
            && matches!(
                out[i5].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr })) if addr == m_pos
            )
            && let Some(i6) = next_real_idx_lir(&out, i5 + 1)
        {
            let addr_match: Option<(Option<u8>, Option<SymExpr>, usize)> =
                if let Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Imm(hi_imm),
                })) = out[i6].as_ref().map(|l| &l.item)
                    && let Some(i7) = next_real_idx_lir(&out, i6 + 1)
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
                ) && let Some(i7) = next_real_idx_lir(&out, i6 + 1)
                    && matches!(
                        out[i7].as_ref().map(|l| &l.item),
                        Some(LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm(0),
                        }))
                    )
                    && let Some(i8) = next_real_idx_lir(&out, i7 + 1)
                    && is_ex_de_hl(&out[i8])
                    && let Some(i9) = next_real_idx_lir(&out, i8 + 1)
                    && let Some(LirItem::Inst(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: base_sym,
                    })) = out[i9].as_ref().map(|l| &l.item)
                    && let Some(i10) = next_real_idx_lir(&out, i9 + 1)
                    && out[i10].as_ref().is_some_and(is_add_hl_de)
                    && let Some(i11) = next_real_idx_lir(&out, i10 + 1)
                    && is_ex_de_hl(&out[i11])
                {
                    Some((None, Some(base_sym.clone()), i11))
                } else {
                    None
                };
            if let Some((hi_opt, base_opt, addr_end)) = addr_match
                && let Some(mut next_i) = next_real_idx_lir(&out, addr_end + 1)
            {
                if matches!(
                    out[next_i].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C),
                    }))
                ) && let Some(ni) = next_real_idx_lir(&out, next_i + 1)
                {
                    next_i = ni;
                }
                if matches!(
                    out[next_i].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr })) if addr == m_src
                ) && let Some(i_b0) = next_real_idx_lir(&out, next_i + 1)
                    && matches!(
                        out[i_b0].as_ref().map(|l| &l.item),
                        Some(LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::B,
                            src: Op8::Imm(0),
                        }))
                    )
                    && let Some(i_ldir) = next_real_idx_lir(&out, i_b0 + 1)
                    && matches!(
                        out[i_ldir].as_ref().map(|l| &l.item),
                        Some(LirItem::Inst(LirInst::Ldir))
                    )
                    && let Some(i_ret) = next_real_idx_lir(&out, i_ldir + 1)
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
                    live.refresh_indices(&out, &[i, i1, i2, i3, i4]);
                    live.clear_range(&mut out, i5..i_ldir);
                    if let Some(hi_imm) = hi_opt {
                        out[i5] = Some(LirLine::from(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm(hi_imm),
                        }));
                        out[i6] = Some(LirLine::from(LirInst::ExDeHl));
                        live.refresh_indices(&out, &[i5, i6]);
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
                    changed = true;
                    i = i_ret + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    // Pattern L (#410.1): Late dead-register caching of repeatedly read spilled `u8` locals.
    if promote_late_dead_reg_u8_reads(&mut out, &mut insertions, &mut live) {
        changed = true;
    }
    let mut appended_helpers: Vec<LirLine> = Vec::new();
    if outline_countdown_to_zero_helpers(&mut out, &mut appended_helpers, &mut live, &label_idx) {
        changed = true;
    }

    if !changed {
        return (LineBuffer::from(lines.to_vec()), false);
    }

    let mut final_lines: Vec<LirLine> =
        Vec::with_capacity(out.len() + insertions.len() * 2 + appended_helpers.len());
    let mut ins_map: HashMap<usize, Vec<LirLine>> = HashMap::new();
    for (idx, extra) in insertions {
        ins_map.entry(idx).or_default().extend(extra);
    }
    for (idx, slot) in out.into_iter().enumerate() {
        if let Some(l) = slot {
            final_lines.push(l);
        }
        if let Some(extra) = ins_map.remove(&idx) {
            final_lines.extend(extra);
        }
    }
    if !appended_helpers.is_empty() {
        if let Some(last_ret) = final_lines
            .iter()
            .rposition(|l| matches!(l.item, LirItem::Inst(LirInst::Ret(None))))
        {
            final_lines.splice((last_ret + 1)..(last_ret + 1), appended_helpers);
        } else {
            final_lines.extend(appended_helpers);
        }
    }
    (LineBuffer::from(final_lines), true)
}

fn is_top_level_fn_label_lir(line: &LirLine) -> Option<&str> {
    let LirItem::Label(name) = &line.item else {
        return None;
    };
    if !name.is_empty()
        && !name.starts_with('.')
        && !name.contains("_bb")
        && !name.contains("_cmp_")
        && !name.contains("_ovf_")
        && !name.contains("_tail")
    {
        Some(name.as_str())
    } else {
        None
    }
}

fn inst_touches_reg_e_or_d_lir(line: &LirLine, r: Reg8) -> bool {
    match &line.item {
        LirItem::Inst(LirInst::Ret(_) | LirInst::Reti | LirInst::Retn) => line
            .annotations
            .live
            .as_ref()
            .is_none_or(|regs| regs.contains(&r)),
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || matches!(inst, LirInst::Djnz(_))
                || matches!(
                    eff.flow,
                    ControlFlow::Call { .. } | ControlFlow::Unknown | ControlFlow::Indirect { .. }
                )
                || (eff.reads | eff.writes).intersects(RegSet::r8(r))
        }
        _ => false,
    }
}

fn reg_a_dead_at_idx_lir(
    live: &mut OptBufLiveness,
    out: &[Option<LirLine>],
    start: usize,
    fn_e: usize,
) -> bool {
    live.is_dead_at_capped(
        out,
        start,
        fn_e,
        RegSet::r8(Reg8::A),
        FlagSet::NONE,
        false,
        None,
    )
}

/// #430: Outlines repeated 16-bit and 8-bit countdown-to-zero idioms
/// (`if t != 0 { t -= 1; if t == 0 { ... } }`) to shared `__aun_dec16_z` (15 B) and
/// `__aun_dec8_z` (8 B) helpers when net code size strictly decreases.
fn outline_countdown_to_zero_helpers(
    out: &mut [Option<LirLine>],
    appended_helpers: &mut Vec<LirLine>,
    live: &mut OptBufLiveness,
    label_idx: &HashMap<&str, usize>,
) -> bool {
    let has_dec16 = label_idx
        .get("__aun_dec16_z")
        .is_some_and(|&k| out[k].is_some());
    let has_dec8 = label_idx
        .get("__aun_dec8_z")
        .is_some_and(|&k| out[k].is_some());

    let mut fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_s: Option<usize> = None;
    let mut cur_n: Option<String> = None;
    for (idx, slot) in out.iter().enumerate() {
        if let Some(lbl) = slot.as_ref().and_then(is_top_level_fn_label_lir)
            && !cur_n
                .as_deref()
                .is_some_and(|fn_n| super::is_intra_fn_label(lbl, Some(fn_n)))
        {
            if let Some(s) = cur_s {
                fn_spans.push((s, idx));
            }
            cur_s = Some(idx);
            cur_n = Some(lbl.to_string());
        }
    }
    if let Some(s) = cur_s {
        fn_spans.push((s, out.len()));
    }
    let de_dead_in_enclosing_fn = |pos: usize| -> bool {
        find_span_index(&fn_spans, pos).is_some_and(|fi| {
            let (s, e) = fn_spans[fi];
            !out[s..e].iter().any(|slot| {
                slot.as_ref().is_some_and(|l| {
                    inst_touches_reg_e_or_d_lir(l, Reg8::D)
                        || inst_touches_reg_e_or_d_lir(l, Reg8::E)
                })
            })
        })
    };

    // 1. Find all 16-bit countdown sites.
    let mut dec16_sites: Vec<([usize; 9], SymExpr, LirLine)> = Vec::new();
    let mut i = 0usize;
    while i < out.len() {
        if let Some(LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: mem,
        })) = out[i].as_ref().map(|l| &l.item)
            && let Some(i1) = next_real_idx_lir(out, i + 1)
            && matches!(
                out[i1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }))
            )
            && let Some(i2) = next_real_idx_lir(out, i1 + 1)
            && matches!(
                out[i2].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::L),
                }))
            )
            && let Some(i3) = next_real_idx_lir(out, i2 + 1)
            && let Some(br_kind) = match out[i3].as_ref().map(|l| &l.item) {
                Some(LirItem::Inst(
                    LirInst::Jr {
                        cond: Some(Cond::Z),
                        target,
                    }
                    | LirInst::Jp {
                        cond: Some(Cond::Z),
                        target,
                    },
                )) => Some(Some(target.clone())),
                Some(LirItem::Inst(LirInst::Ret(Some(Cond::Z)))) => Some(None),
                _ => None,
            }
            && let Some(i4) = next_real_idx_lir(out, i3 + 1)
            && matches!(
                out[i4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Dec16(Reg16::HL)))
            )
            && let Some(i5) = next_real_idx_lir(out, i4 + 1)
            && matches!(
                out[i5].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::St16Mem { addr, src: Reg16::HL })) if addr == mem
            )
            && let Some(i6) = next_real_idx_lir(out, i5 + 1)
            && matches!(
                out[i6].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }))
            )
            && let Some(i7) = next_real_idx_lir(out, i6 + 1)
            && matches!(
                out[i7].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::L),
                }))
            )
            && let Some(i8) = next_real_idx_lir(out, i7 + 1)
            && (match &br_kind {
                Some(lbl1) => matches!(
                    out[i8].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target,
                        }
                    )) if target == lbl1
                ),
                None => matches!(
                    out[i8].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ret(Some(Cond::NZ))))
                ),
            })
            && (de_dead_in_enclosing_fn(i)
                || (is_reg8_dead_lir(live, out, i8 + 1, Reg8::D, true)
                    && is_reg8_dead_lir(live, out, i8 + 1, Reg8::E, true)
                    && match br_kind.as_deref() {
                        Some(lbl1) => label_idx
                            .get(lbl1)
                            .copied()
                            .filter(|&k| out[k].is_some())
                            .is_some_and(|tidx| {
                                is_reg8_dead_lir(live, out, tidx + 1, Reg8::D, true)
                                    && is_reg8_dead_lir(live, out, tidx + 1, Reg8::E, true)
                            }),
                        None => [i3, i8].into_iter().all(|ridx| {
                            out[ridx].as_ref().is_some_and(|l| {
                                !inst_touches_reg_e_or_d_lir(l, Reg8::D)
                                    && !inst_touches_reg_e_or_d_lir(l, Reg8::E)
                            })
                        }),
                    }))
        {
            let tail_inst = match br_kind {
                Some(lbl1) => LirLine::from(LirInst::Jp {
                    cond: Some(Cond::NZ),
                    target: lbl1,
                }),
                None => out[i8]
                    .clone()
                    .unwrap_or_else(|| LirLine::from(LirInst::Ret(Some(Cond::NZ)))),
            };
            dec16_sites.push(([i, i1, i2, i3, i4, i5, i6, i7, i8], mem.clone(), tail_inst));
            i = i8 + 1;
            continue;
        }
        i += 1;
    }

    // 2. Find all 8-bit countdown sites.
    let mut dec8_sites: Vec<(Vec<usize>, SymExpr, String, usize)> = Vec::new();
    let mut j = 0usize;
    while j < out.len() {
        if let Some(LirItem::Inst(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: mem,
        })) = out[j].as_ref().map(|l| &l.item)
            && let Some(j1) = next_real_idx_lir(out, j + 1)
            && out[j1].as_ref().is_some_and(is_or_a)
            && let Some(j2) = next_real_idx_lir(out, j1 + 1)
            && let Some((Cond::Z, lbl1)) = out[j2].as_ref().and_then(cond_jump_lir)
            && let Some(j3) = next_real_idx_lir(out, j2 + 1)
            && matches!(
                out[j3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::A))))
            )
            && let Some(j4) = next_real_idx_lir(out, j3 + 1)
            && matches!(
                out[j4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A })) if addr == mem
            )
            && let Some(j5) = next_real_idx_lir(out, j4 + 1)
            && let Some((Cond::NZ, lbl2)) = out[j5].as_ref().and_then(cond_jump_lir)
            && lbl1 == lbl2
            && is_reg8_dead_lir(live, out, j5 + 1, Reg8::H, true)
            && is_reg8_dead_lir(live, out, j5 + 1, Reg8::L, true)
            && label_idx
                .get(lbl1)
                .copied()
                .filter(|&k| out[k].is_some())
                .is_some_and(|tidx| {
                    is_reg8_dead_lir(live, out, tidx + 1, Reg8::H, true)
                        && is_reg8_dead_lir(live, out, tidx + 1, Reg8::L, true)
                })
        {
            dec8_sites.push((
                vec![j, j1, j2, j3, j4, j5],
                mem.clone(),
                lbl1.to_string(),
                4,
            ));
            j = j5 + 1;
            continue;
        }
        if let Some(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: addr_expr,
        })) = out[j].as_ref().map(|l| &l.item)
            && let Some(j1) = next_real_idx_lir(out, j + 1)
            && matches!(
                out[j1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd,
                }))
            )
            && let Some(j2) = next_real_idx_lir(out, j1 + 1)
            && out[j2].as_ref().is_some_and(is_or_a)
            && let Some(j3) = next_real_idx_lir(out, j2 + 1)
            && let Some((Cond::Z, lbl1)) = out[j3].as_ref().and_then(cond_jump_lir)
            && let Some(j4) = next_real_idx_lir(out, j3 + 1)
            && matches!(
                out[j4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Dec8(Op8::HlInd)))
            )
            && let Some(j5) = next_real_idx_lir(out, j4 + 1)
            && let Some((Cond::NZ, lbl2)) = out[j5].as_ref().and_then(cond_jump_lir)
            && lbl1 == lbl2
        {
            dec8_sites.push((
                vec![j, j1, j2, j3, j4, j5],
                addr_expr.clone(),
                lbl1.to_string(),
                2,
            ));
            j = j5 + 1;
            continue;
        }
        j += 1;
    }

    let mut changed = false;
    if dec16_sites.len() >= if has_dec16 { 1 } else { 3 } {
        for (idxs, addr, tail_inst) in dec16_sites {
            out[idxs[0]] = Some(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr,
            }));
            out[idxs[1]] = Some(LirLine::from(LirInst::Call {
                cond: None,
                target: "__aun_dec16_z".to_string(),
            }));
            out[idxs[2]] = Some(tail_inst);
            for &k in &idxs[3..] {
                out[k] = None;
            }
        }
        if !has_dec16 {
            appended_helpers.extend([
                LirLine::blank(),
                LirLine::label("__aun_dec16_z"),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::HlInd,
                }),
                LirLine::from(LirInst::Inc16(Reg16::HL)),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::HlInd,
                }),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::D),
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::E),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::Z),
                    target: "__aun_dec16_nz".to_string(),
                }),
                LirLine::from(LirInst::Dec16(Reg16::DE)),
                LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::D),
                }),
                LirLine::from(LirInst::Dec16(Reg16::HL)),
                LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::E),
                }),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::D),
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::E),
                }),
                LirLine::from(LirInst::Ret(None)),
                LirLine::label("__aun_dec16_nz"),
                LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::A))),
                LirLine::from(LirInst::Ret(None)),
            ]);
        }
        changed = true;
    }

    let dec8_savings: usize = dec8_sites.iter().map(|s| s.3).sum();
    if (!has_dec8 && dec8_savings > 8) || (has_dec8 && !dec8_sites.is_empty()) {
        for (idxs, addr, lbl, _) in dec8_sites {
            out[idxs[0]] = Some(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr,
            }));
            out[idxs[1]] = Some(LirLine::from(LirInst::Call {
                cond: None,
                target: "__aun_dec8_z".to_string(),
            }));
            out[idxs[2]] = Some(LirLine::from(LirInst::Jp {
                cond: Some(Cond::NZ),
                target: lbl,
            }));
            for &k in &idxs[3..] {
                out[k] = None;
            }
        }
        if !has_dec8 {
            appended_helpers.extend([
                LirLine::blank(),
                LirLine::label("__aun_dec8_z"),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd,
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::Z),
                    target: "__aun_dec8_nz".to_string(),
                }),
                LirLine::from(LirInst::Dec8(Op8::HlInd)),
                LirLine::from(LirInst::Ret(None)),
                LirLine::label("__aun_dec8_nz"),
                LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::A))),
                LirLine::from(LirInst::Ret(None)),
            ]);
        }
        changed = true;
    }

    changed
}

fn promote_late_dead_reg_u8_reads(
    out: &mut [Option<LirLine>],
    insertions: &mut Vec<(usize, Vec<LirLine>)>,
    live: &mut OptBufLiveness,
) -> bool {
    let mut fn_bounds: Vec<(usize, usize)> = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_name: Option<String> = None;
    for (idx, slot) in out.iter().enumerate() {
        if let Some(lbl) = slot.as_ref().and_then(is_top_level_fn_label_lir) {
            let is_intra = cur_name
                .as_deref()
                .is_some_and(|fn_n| super::is_intra_fn_label(lbl, Some(fn_n)));
            if !is_intra {
                if let Some(s) = cur_start {
                    fn_bounds.push((s, idx));
                }
                cur_start = Some(idx);
                cur_name = Some(lbl.to_string());
            }
        }
    }
    if let Some(s) = cur_start {
        fn_bounds.push((s, out.len()));
    }

    let mut any_changed = false;
    for (fn_s, fn_e) in fn_bounds {
        let mut label_idx: HashMap<String, usize> = HashMap::new();
        for (idx, slot) in out.iter().enumerate().take(fn_e).skip(fn_s) {
            if let Some(lbl) = slot.as_ref().and_then(label_name_lir) {
                label_idx.insert(lbl.to_string(), idx);
            }
        }
        let mut mem_reads: HashMap<SymExpr, Vec<usize>> = HashMap::new();
        let mut mem_order: Vec<SymExpr> = Vec::new();
        for (idx, slot) in out.iter().enumerate().take(fn_e).skip(fn_s) {
            if let Some(LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr })) =
                slot.as_ref().map(|l| &l.item)
                && is_aun_ram_sym(addr)
            {
                let entry = mem_reads.entry(addr.clone()).or_default();
                if entry.is_empty() {
                    mem_order.push(addr.clone());
                }
                entry.push(idx);
            }
        }

        let mut used_regs = [false; 2]; // [E, D]
        for mem in mem_order {
            let reads = &mem_reads[&mem];
            if reads.len() < 3 {
                continue;
            }
            let first = reads[0];
            let last_read = *reads.last().unwrap();
            let mut cache_pos = first;
            let mut cfg_ok = true;
            for _ in 0..16 {
                let mut pulled = cache_pos;
                for (idx, slot) in out.iter().enumerate().take(fn_e).skip(fn_s) {
                    let Some(line) = slot else {
                        continue;
                    };
                    let target = match &line.item {
                        LirItem::Inst(
                            LirInst::Jr { target, .. }
                            | LirInst::Jp { target, .. }
                            | LirInst::Djnz(target),
                        ) => Some(target.as_str()),
                        _ => None,
                    };
                    if let Some(lbl) = target {
                        if let Some(&tidx) = label_idx.get(lbl) {
                            if idx < pulled && tidx > pulled && tidx <= last_read {
                                pulled = idx;
                            }
                            if idx >= pulled && tidx < pulled {
                                pulled = tidx;
                            }
                        } else if idx >= pulled {
                            cfg_ok = false;
                            break;
                        }
                    }
                    let has_asm_lbl = match &line.item {
                        LirItem::Label(l) => l.contains("__aun_asm_"),
                        _ => {
                            let mut found = false;
                            line.item.for_each_sym_ref(|tok| {
                                if tok.contains("__aun_asm_") {
                                    found = true;
                                }
                            });
                            found
                        }
                    };
                    if idx >= pulled && has_asm_lbl {
                        cfg_ok = false;
                        break;
                    }
                }
                if !cfg_ok || pulled == cache_pos {
                    break;
                }
                cache_pos = pulled;
            }
            if !cfg_ok || cache_pos <= fn_s {
                continue;
            }
            // Verify `mem` is never written in `[cache_pos..fn_e)` or address-taken anywhere.
            let mem_modified_or_escaped =
                out[fn_s..fn_e].iter().enumerate().any(|(off, slot)| {
                    let idx = fn_s + off;
                    let Some(line) = slot else {
                        return false;
                    };
                    match &line.item {
                        LirItem::Inst(
                            LirInst::LdMem8 { addr, .. } | LirInst::Ld16Mem { addr, .. },
                        ) if addr == &mem => false,
                        LirItem::Inst(LirInst::StMem8 { .. } | LirInst::St16Mem { .. }) => {
                            idx >= cache_pos && super::line_overlaps_ram_span(line, &mem, 1, None)
                        }
                        _ => super::line_overlaps_ram_span(line, &mem, 1, None),
                    }
                });
            if mem_modified_or_escaped {
                continue;
            }
            let mut chosen: Option<(usize, Reg8)> = None;
            for (ri, r) in [(0, Reg8::E), (1, Reg8::D)] {
                if !used_regs[ri]
                    && !out[cache_pos..fn_e].iter().any(|slot| {
                        slot.as_ref()
                            .is_some_and(|l| inst_touches_reg_e_or_d_lir(l, r))
                    })
                {
                    chosen = Some((ri, r));
                    break;
                }
            }
            let Some((ri, r)) = chosen else {
                continue;
            };
            if cache_pos == first {
                used_regs[ri] = true;
                insertions.push((
                    first,
                    vec![LirLine::from(LirInst::Ld8 {
                        dst: r,
                        src: Op8::Reg(Reg8::A),
                    })],
                ));
                for &ridx in &reads[1..] {
                    out[ridx] = Some(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r),
                    }));
                    live.refresh_slot(ridx, out[ridx].as_ref());
                }
                any_changed = true;
            } else {
                let mut hoist_site: Option<(usize, Vec<LirLine>)> = None;
                let mut probe = cache_pos;
                while probe > fn_s {
                    if out[probe].as_ref().and_then(label_name_lir).is_some() {
                        if reg_a_dead_at_idx_lir(live, out, probe + 1, fn_e) {
                            hoist_site = Some((
                                probe,
                                vec![
                                    LirLine::from(LirInst::LdMem8 {
                                        dst: Reg8::A,
                                        addr: mem.clone(),
                                    }),
                                    LirLine::from(LirInst::Ld8 {
                                        dst: r,
                                        src: Op8::Reg(Reg8::A),
                                    }),
                                ],
                            ));
                        }
                        break;
                    }
                    if reg_a_dead_at_idx_lir(live, out, probe, fn_e) {
                        hoist_site = Some((
                            probe - 1,
                            vec![
                                LirLine::from(LirInst::LdMem8 {
                                    dst: Reg8::A,
                                    addr: mem.clone(),
                                }),
                                LirLine::from(LirInst::Ld8 {
                                    dst: r,
                                    src: Op8::Reg(Reg8::A),
                                }),
                            ],
                        ));
                        break;
                    }
                    let prev = probe - 1;
                    if prev > fn_s
                        && let Some(prev_line) = &out[prev]
                        && matches!(
                            &prev_line.item,
                            LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A }) if addr == &mem
                        )
                        && !inst_touches_reg_e_or_d_lir(prev_line, r)
                    {
                        hoist_site = Some((
                            prev,
                            vec![LirLine::from(LirInst::Ld8 {
                                dst: r,
                                src: Op8::Reg(Reg8::A),
                            })],
                        ));
                        break;
                    }
                    if prev <= fn_s {
                        break;
                    }
                    if let Some(prev_line) = &out[prev]
                        && (label_name_lir(prev_line).is_some()
                            || inst_touches_reg_e_or_d_lir(prev_line, r)
                            || matches!(
                                prev_line.item,
                                LirItem::Inst(
                                    LirInst::Jr { .. } | LirInst::Jp { .. } | LirInst::Ret(_)
                                )
                            ))
                    {
                        break;
                    }
                    probe = prev;
                }
                let Some((ins_after, ins_lines)) = hoist_site else {
                    continue;
                };
                used_regs[ri] = true;
                insertions.push((ins_after, ins_lines));
                for &ridx in reads {
                    out[ridx] = Some(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r),
                    }));
                    live.refresh_slot(ridx, out[ridx].as_ref());
                }
                any_changed = true;
            }
            // Fold `ld a, r; and (1<<bit); jr/jp/ret z|nz` -> `bit {bit}, r` (-1 B each).
            for &ridx in reads {
                if !matches!(
                    out[ridx].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(rr),
                    })) if *rr == r
                ) {
                    continue;
                }
                let Some(i_and) = next_real_idx_lir(out, ridx + 1) else {
                    continue;
                };
                if i_and >= fn_e {
                    continue;
                }
                let Some(LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::And,
                    src: Op8::Imm(mask),
                })) = out[i_and].as_ref().map(|l| &l.item)
                else {
                    continue;
                };
                if mask.count_ones() != 1 {
                    continue;
                }
                let mask = *mask;
                let Some(i_br) = next_real_idx_lir(out, i_and + 1) else {
                    continue;
                };
                if i_br >= fn_e {
                    continue;
                }
                let br_line = out[i_br].as_ref().unwrap();
                let br_target: Option<Option<&str>> = match &br_line.item {
                    LirItem::Inst(
                        LirInst::Jr {
                            cond: Some(Cond::Z | Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::Z | Cond::NZ),
                            target,
                        },
                    ) => Some(Some(target.as_str())),
                    LirItem::Inst(LirInst::Ret(Some(Cond::Z | Cond::NZ))) => Some(None),
                    _ => None,
                };
                let Some(target_opt) = br_target else {
                    continue;
                };
                let fall_dead = reg_a_dead_at_idx_lir(live, out, i_br + 1, fn_e);
                let target_dead = match target_opt {
                    None => br_line
                        .annotations
                        .live
                        .as_ref()
                        .is_some_and(|regs| !regs.contains(&Reg8::A)),
                    Some(lbl) => label_idx
                        .get(lbl)
                        .is_some_and(|&tidx| reg_a_dead_at_idx_lir(live, out, tidx + 1, fn_e)),
                };
                if fall_dead && target_dead {
                    let bit = mask.trailing_zeros() as u8;
                    live.set_slot(out, ridx, None);
                    out[i_and] = Some(LirLine::from(LirInst::Bit {
                        bit,
                        target: Op8::Reg(r),
                    }));
                    live.refresh_slot(i_and, out[i_and].as_ref());
                    any_changed = true;
                }
            }
        }
    }
    any_changed
}

#[cfg(test)]
#[path = "size_peep_ext_tests.rs"]
mod tests;
