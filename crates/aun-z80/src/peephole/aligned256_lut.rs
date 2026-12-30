//! Peephole optimizations for 256-byte aligned ROM lookup tables (#825).
//!
//! 1. Rewrites paired high-byte loads `ld h, >SYM_A; ...; ld h, >SYM_B` to `inc h` when `SYM_B`
//!    is statically guaranteed to lie at `SYM_A + 0x0100` (either `SymOffset(s, off + 256)` or
//!    an adjacent 256-byte-aligned ROM table placed directly 256 bytes after `SYM_A` with no
//!    intervening `.bndry`).
//! 2. Eliminates the 2-byte scratch RAM spill when assembling a 16-bit `(hi << 8) | lo` value
//!    from two consecutive page-aligned byte lookups:
//!    `ld a, (hl); ld (M), a; <ld h, >HI | inc h>; ld a, (hl); ld (M+1), a; [indep]; ld hl, (M)`
//!    -> `ld a, (hl); <ld h, >HI | inc h>; ld h, (hl); ld l, a; [indep]`.

use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};
use std::collections::{HashMap, HashSet};

/// Scans ROM data tables in `lines` and records `(sym_a -> sym_b)` whenever `sym_a` is
/// 256-byte aligned (preceded by `.bndry 256`) and `sym_b` is emitted in the same contiguous
/// data block at exact byte offset `+256` from `sym_a` with no intervening `.bndry`.
fn collect_adjacent_256_pages(lines: &[LirLine]) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let mut i = 0usize;
    while i < lines.len() {
        if let LirItem::Bndry(align) = lines[i].item
            && align >= 256
            && align.is_multiple_of(256)
        {
            // Find the label immediately after `.bndry 256`.
            let mut j = i + 1;
            while j < lines.len() && matches!(lines[j].item, LirItem::Comment(_) | LirItem::Blank) {
                j += 1;
            }
            if j < lines.len()
                && let LirItem::Label(ref sym_a) = lines[j].item
            {
                let mut cur_sym = sym_a.clone();
                let mut bytes_since_cur = 0usize;
                let mut k = j + 1;
                while k < lines.len() {
                    match &lines[k].item {
                        LirItem::DataBytes(b) => bytes_since_cur += b.len(),
                        LirItem::DataWords(w) => bytes_since_cur += w.len() * 2,
                        LirItem::Label(next_sym) => {
                            if bytes_since_cur == 256 {
                                map.insert(cur_sym.clone(), next_sym.clone());
                                cur_sym = next_sym.clone();
                                bytes_since_cur = 0;
                            } else {
                                break;
                            }
                        }
                        LirItem::Comment(_) => {}
                        _ => break,
                    }
                    if bytes_since_cur > 256 {
                        break;
                    }
                    k += 1;
                }
                i = k;
                continue;
            }
        }
        i += 1;
    }
    map
}

fn is_next_page(prev: &SymExpr, next: &SymExpr, adjacent_256: &HashMap<String, String>) -> bool {
    match (prev, next) {
        (SymExpr::Sym(a), SymExpr::SymOffset(b, 256)) if a == b => true,
        (SymExpr::SymOffset(a, oa), SymExpr::SymOffset(b, ob))
            if a == b && ob.wrapping_sub(*oa) == 256 =>
        {
            true
        }
        (SymExpr::Sym(a), SymExpr::Sym(b)) => adjacent_256.get(a).is_some_and(|n| n == b),
        _ => false,
    }
}

fn sym_plus_one(addr: &SymExpr) -> Option<SymExpr> {
    match addr {
        SymExpr::Sym(s) => Some(SymExpr::SymOffset(s.clone(), 1)),
        SymExpr::SymOffset(s, off) => off.checked_add(1).map(|o| SymExpr::SymOffset(s.clone(), o)),
        SymExpr::Addr(a) => a.checked_add(1).map(SymExpr::Addr),
    }
}

fn is_private_ram_word(
    addr: &SymExpr,
    uchiguri_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
    sb_range: Option<(u16, u16)>,
) -> bool {
    super::is_private_ram_span(addr, 2, uchiguri_base, priv_ranges, sb_range)
}

/// Returns `true` if `line` touches the 2-byte word at `word_addr` (`word_addr` or `word_addr + 1`).
fn line_touches_ram_word(line: &LirLine, word_addr: &SymExpr) -> bool {
    super::line_overlaps_ram_span(line, word_addr, 2, None)
}

pub(super) fn optimize_aligned256_lut_pairs(
    lines: &mut Vec<LirLine>,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
) {
    let adjacent_256 = collect_adjacent_256_pages(lines);

    // Pass 0: narrow `ld rr, SYM; ld lo, src` (where `lo` is overwritten before being read, and
    // `src` does not dereference `(hl)` when `rr == HL`) into `ld hi, >SYM; ld lo, src`
    // (-1 B, -3 T), exposing `Ld8SymHi` to Pass 1 (`inc h`) for VMIR-lowered 256B-aligned LUTs.
    let n_lines = lines.len();
    for i in 0..n_lines {
        if lines[i].inline_asm || lines[i].is_barrier() {
            continue;
        }
        let LirItem::Inst(LirInst::Ld16Imm { dst, val }) = &lines[i].item else {
            continue;
        };
        let Some((hi, lo)) = (match dst {
            Reg16::HL => Some((Reg8::H, Reg8::L)),
            Reg16::DE => Some((Reg8::D, Reg8::E)),
            Reg16::BC => Some((Reg8::B, Reg8::C)),
            _ => None,
        }) else {
            continue;
        };
        let mut j = i + 1;
        while j < n_lines
            && !lines[j].inline_asm
            && !lines[j].is_barrier()
            && matches!(lines[j].item, LirItem::Blank | LirItem::Comment(_))
        {
            j += 1;
        }
        if j >= n_lines || lines[j].inline_asm || lines[j].is_barrier() {
            continue;
        }
        let LirItem::Inst(LirInst::Ld8 { dst: d8, src }) = &lines[j].item else {
            continue;
        };
        if *d8 != lo {
            continue;
        }
        let reads_lo = match src {
            Op8::Reg(r) => *r == lo,
            Op8::HlInd => *dst == Reg16::HL,
            Op8::Imm(_) | Op8::Indexed(_, _) => false,
        };
        if reads_lo {
            continue;
        }
        let narrowed = match val {
            SymExpr::Addr(a) => LirInst::Ld8 {
                dst: hi,
                src: Op8::Imm((a >> 8) as u8),
            },
            sym => LirInst::Ld8SymHi {
                dst: hi,
                sym: sym.clone(),
            },
        };
        lines[i] = LirLine::from(narrowed);
    }

    // Pass 1: rewrite `ld h, >SYM_A; ... (H preserved); ld h, >SYM_B` -> `inc h`, and drop
    // redundant `ld l, r/imm` reloads when `L` already holds the identical value across `inc h`.
    let mut cur_h_sym: Option<SymExpr> = None;
    let mut cur_l_src: Option<Op8> = None;
    let mut drop_redundant_l: Vec<usize> = Vec::new();
    for (idx, line) in lines.iter_mut().enumerate() {
        if line.inline_asm || line.is_barrier() {
            cur_h_sym = None;
            cur_l_src = None;
            continue;
        }
        match &line.item {
            LirItem::Label(_) => {
                cur_h_sym = None;
                cur_l_src = None;
            }
            LirItem::Inst(inst) => {
                if let LirInst::Ld8SymHi { dst: Reg8::H, sym } = inst {
                    if let Some(ref prev) = cur_h_sym
                        && is_next_page(prev, sym, &adjacent_256)
                    {
                        let next_sym = sym.clone();
                        *line = LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::H)));
                        cur_h_sym = Some(next_sym);
                        continue;
                    }
                    cur_h_sym = Some(sym.clone());
                    continue;
                }
                if let LirInst::Ld8 { dst: Reg8::L, src } = inst
                    && matches!(src, Op8::Reg(r) if *r != Reg8::L)
                {
                    if cur_l_src.as_ref() == Some(src) {
                        drop_redundant_l.push(idx);
                        continue;
                    }
                    cur_l_src = Some(*src);
                    continue;
                }
                let eff = inst.effects();
                if eff.is_reg_opaque() || eff.flow != crate::lir::ControlFlow::Next {
                    cur_h_sym = None;
                    cur_l_src = None;
                    continue;
                }
                if eff.writes.intersects(RegSet::r8(Reg8::H)) {
                    cur_h_sym = None;
                }
                if eff.writes.intersects(RegSet::r8(Reg8::L))
                    || cur_l_src.is_some_and(|s| match s {
                        Op8::Reg(r) => eff.writes.intersects(RegSet::r8(r)),
                        _ => false,
                    })
                {
                    cur_l_src = None;
                }
            }
            _ => {}
        }
    }
    let dropped_any_l = !drop_redundant_l.is_empty();
    for idx in drop_redundant_l.into_iter().rev() {
        lines.remove(idx);
    }

    // Pass 1b: if Pass 1 removed a redundant `ld l, r` reload, an earlier `ld r, s; ...; ld l, r`
    // may now have `r` dead right after the sole remaining `ld l, r` -> fold into `ld l, s`
    // (-1 B, -4 T, e.g. `ld d, a; ld c, e; ld h, >LUT; ld l, d` -> `ld c, e; ld h, >LUT; ld l, a`).
    if dropped_any_l {
        let kinds1: Vec<RuleKind> = lines.iter().map(rule_view).collect();
        let spans1 = collect_fn_spans(lines, &kinds1);
        let mut to_del: Vec<usize> = Vec::new();
        let mut rewrites: Vec<(usize, LirLine)> = Vec::new();
        for &(start, end) in &spans1 {
            let mut label_pos: HashMap<&str, usize> = HashMap::new();
            for (k, kind) in kinds1.iter().enumerate().take(end).skip(start) {
                if let RuleKind::Label(lbl) = kind {
                    label_pos.insert(lbl.as_str(), k);
                }
            }
            for i in start..end {
                if lines[i].inline_asm || lines[i].is_barrier() {
                    continue;
                }
                let LirItem::Inst(LirInst::Ld8 {
                    dst: r,
                    src: Op8::Reg(s),
                }) = lines[i].item
                else {
                    continue;
                };
                if r == Reg8::L || r == s {
                    continue;
                }
                let r_mask = RegSet::r8(r);
                let s_mask = RegSet::r8(s);
                let mut found_use = None;
                for (k, line) in lines.iter().enumerate().take(end).skip(i + 1) {
                    if line.inline_asm || line.is_barrier() {
                        break;
                    }
                    match &line.item {
                        LirItem::Blank | LirItem::Comment(_) => continue,
                        LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::L,
                            src: Op8::Reg(r2),
                        }) if *r2 == r => {
                            found_use = Some(k);
                            break;
                        }
                        LirItem::Inst(inst) => {
                            let eff = inst.effects();
                            if eff.is_reg_opaque()
                                || eff.flow != crate::lir::ControlFlow::Next
                                || eff.reads.intersects(r_mask)
                                || eff.writes.intersects(r_mask | s_mask)
                            {
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                if let Some(u) = found_use
                    && is_dead_at(
                        lines,
                        &kinds1,
                        end,
                        &label_pos,
                        u + 1,
                        r_mask,
                        FlagSet::NONE,
                    )
                {
                    to_del.push(i);
                    rewrites.push((
                        u,
                        LirLine::from(LirInst::Ld8 {
                            dst: Reg8::L,
                            src: Op8::Reg(s),
                        }),
                    ));
                }
            }
        }
        for (u, rep) in rewrites {
            lines[u] = rep;
        }
        to_del.sort_unstable();
        to_del.dedup();
        for idx in to_del.into_iter().rev() {
            lines.remove(idx);
        }
    }

    // Pass 2: fold paired `(hl)` lo/hi byte spills into `ld a, (hl); <step H>; ld h, (hl); ld l, a`.
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let spans = collect_fn_spans(lines, &kinds);
    let mut edits: Vec<(usize, usize, Vec<LirLine>)> = Vec::new();

    for &(start, end) in &spans {
        let fn_name = match &lines[start].item {
            LirItem::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let priv_ranges: &[(u16, u16)] = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let sb_range = fn_sb_ranges.get(fn_name).copied();
        let allow_bc = !no_bc_fns.contains(fn_name);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut i = start;
        while i < end {
            // Match `i0: ld a, (hl)`.
            if !matches!(
                lines[i].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            ) {
                i += 1;
                continue;
            }
            let next_real = |from: usize| -> Option<usize> {
                ((from)..end)
                    .find(|&k| !matches!(lines[k].item, LirItem::Comment(_) | LirItem::Blank))
            };
            let Some(i1) = next_real(i + 1) else {
                break;
            };
            let LirItem::Inst(LirInst::StMem8 {
                addr: m_lo,
                src: Reg8::A,
            }) = &lines[i1].item
            else {
                i += 1;
                continue;
            };
            if !is_private_ram_word(m_lo, uchiguri_base, priv_ranges, sb_range) {
                i += 1;
                continue;
            }
            let Some(m_hi) = sym_plus_one(m_lo) else {
                i += 1;
                continue;
            };

            let Some(i2) = next_real(i1 + 1) else {
                break;
            };
            let is_h_step = matches!(
                lines[i2].item,
                LirItem::Inst(
                    LirInst::Ld8SymHi { dst: Reg8::H, .. }
                        | LirInst::Inc8(Op8::Reg(Reg8::H))
                        | LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm(_)
                        }
                )
            );
            if !is_h_step {
                i += 1;
                continue;
            }

            let Some(i3) = next_real(i2 + 1) else {
                break;
            };
            if !matches!(
                lines[i3].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            ) {
                i += 1;
                continue;
            }

            let Some(i4) = next_real(i3 + 1) else {
                break;
            };
            if !matches!(
                &lines[i4].item,
                LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A }) if addr == &m_hi
            ) {
                i += 1;
                continue;
            }

            // Scan 0..=4 independent instructions between `i4` and `ld hl, (M)`, also folding
            // the common u8->u16 widening idiom `[dead ld d, _]; ld l, r; ld h, imm; ex de, hl`
            // into `ld d, imm; [ld e, r]` so `HL` is not clobbered before `ld h, (hl); ld l, a` (#834).
            let mut indep_repl: Vec<LirLine> = Vec::new();
            let mut cur = i4 + 1;
            let mut found_ld_hl = None;
            for _ in 0..=4 {
                let Some(nxt) = next_real(cur) else {
                    break;
                };
                if matches!(
                    &lines[nxt].item,
                    LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr }) if addr == m_lo
                ) {
                    found_ld_hl = Some(nxt);
                    break;
                }
                // Match `[optional dead ld d, _]; ld l, r; ld h, imm; ex de, hl` (only when `r != H/L/A`).
                let mut w_start = nxt;
                if matches!(
                    lines[w_start].item,
                    LirItem::Inst(LirInst::Ld8 { dst: Reg8::D, .. })
                ) && let Some(after_d) = next_real(w_start + 1)
                    && matches!(
                        lines[after_d].item,
                        LirItem::Inst(LirInst::Ld8 { dst: Reg8::L, .. })
                    )
                {
                    w_start = after_d;
                }
                if let LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(r_lo),
                }) = lines[w_start].item
                    && !matches!(r_lo, Reg8::A | Reg8::H | Reg8::L)
                    && let Some(w1) = next_real(w_start + 1)
                    && let LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(imm_hi),
                    }) = lines[w1].item
                    && let Some(w2) = next_real(w1 + 1)
                    && matches!(lines[w2].item, LirItem::Inst(LirInst::ExDeHl))
                {
                    if r_lo != Reg8::E {
                        indep_repl.push(LirLine::from(LirInst::Ld8 {
                            dst: Reg8::E,
                            src: Op8::Reg(r_lo),
                        }));
                    }
                    indep_repl.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Imm(imm_hi),
                    }));
                    cur = w2 + 1;
                    continue;
                }
                let LirItem::Inst(inst) = &lines[nxt].item else {
                    break;
                };
                let eff = inst.effects();
                let forbidden = RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL);
                if eff.is_reg_opaque()
                    || eff.flow != crate::lir::ControlFlow::Next
                    || eff.reads.intersects(forbidden)
                    || eff.writes.intersects(forbidden)
                    || line_touches_ram_word(&lines[nxt], m_lo)
                {
                    break;
                }
                indep_repl.push(lines[nxt].clone());
                cur = nxt + 1;
            }
            let Some(i_ld_hl) = found_ld_hl else {
                i += 1;
                continue;
            };

            // Verify `(m_lo, m_hi)` are not touched anywhere else in this function.
            let outside_touch = (start..end).any(|k| {
                k != i1 && k != i4 && k != i_ld_hl && line_touches_ram_word(&lines[k], m_lo)
            });
            if outside_touch {
                i += 1;
                continue;
            }

            // Choose a dead 8-bit temp register to hold `lo` across `ld h, (hl); ld l, r`.
            // Prefer `A` (no BC clobber); fall back to `C` or `B` when `allow_bc` holds (Aun's
            // Z80 ABI and sdcccall(1) never return a value in `BC`, and `!no_bc_fns` guarantees
            // no caller keeps `BC` live across this function).
            let reg_unused_through_straight_ret = |r: Reg8| -> bool {
                let rmask = RegSet::r8(r);
                let mut cur = i_ld_hl + 1;
                while cur < end {
                    match &lines[cur].item {
                        LirItem::Comment(_) | LirItem::Blank => {
                            cur += 1;
                            continue;
                        }
                        LirItem::Inst(inst) => {
                            let eff = inst.effects();
                            if eff.reads.intersects(rmask) {
                                return false;
                            }
                            if eff.writes.intersects(rmask) {
                                return true;
                            }
                            match eff.flow {
                                crate::lir::ControlFlow::Next => {
                                    cur += 1;
                                }
                                crate::lir::ControlFlow::Return { conditional: false } => {
                                    return true;
                                }
                                _ => return false,
                            }
                        }
                        _ => return false,
                    }
                }
                false
            };
            let indep_clean_of = |r: Reg8| -> bool {
                let rmask = RegSet::r8(r);
                indep_repl.iter().all(|line| {
                    let LirItem::Inst(inst) = &line.item else {
                        return false;
                    };
                    let eff = inst.effects();
                    !eff.reads.intersects(rmask) && !eff.writes.intersects(rmask)
                })
            };
            let a_unused_to_hl_ret = || -> bool {
                let amask = RegSet::r8(Reg8::A);
                let mut cur = i_ld_hl + 1;
                while cur < end {
                    match &lines[cur].item {
                        LirItem::Comment(_) | LirItem::Blank => {
                            cur += 1;
                            continue;
                        }
                        LirItem::Inst(inst) => {
                            let eff = inst.effects();
                            if eff.reads.intersects(amask) {
                                return false;
                            }
                            if eff.writes.intersects(amask) {
                                return true;
                            }
                            match eff.flow {
                                crate::lir::ControlFlow::Next => cur += 1,
                                crate::lir::ControlFlow::Return { conditional: false } => {
                                    // `i_ld_hl` just assembled a 16-bit result in `HL`; in Aun's
                                    // Z80 ABI a function never returns both `HL` and `A`.
                                    return lines[cur]
                                        .annotations
                                        .live
                                        .as_ref()
                                        .is_none_or(|regs| !regs.contains(&Reg8::A));
                                }
                                _ => return false,
                            }
                        }
                        _ => return false,
                    }
                }
                false
            };
            let temp_reg = if is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i_ld_hl + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) || a_unused_to_hl_ret()
            {
                Reg8::A
            } else if allow_bc
                && indep_clean_of(Reg8::C)
                && (is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i_ld_hl + 1,
                    RegSet::r8(Reg8::C),
                    FlagSet::NONE,
                ) || reg_unused_through_straight_ret(Reg8::C))
            {
                Reg8::C
            } else if allow_bc
                && indep_clean_of(Reg8::B)
                && (is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i_ld_hl + 1,
                    RegSet::r8(Reg8::B),
                    FlagSet::NONE,
                ) || reg_unused_through_straight_ret(Reg8::B))
            {
                Reg8::B
            } else {
                i += 1;
                continue;
            };

            let mut repl = Vec::with_capacity(4 + indep_repl.len());
            repl.push(LirLine::from(LirInst::Ld8 {
                dst: temp_reg,
                src: Op8::HlInd,
            })); // ld r, (hl)
            repl.push(lines[i2].clone()); // ld h, >HI | inc h
            repl.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::HlInd,
            })); // ld h, (hl)
            repl.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(temp_reg),
            })); // ld l, r
            repl.extend(indep_repl);
            edits.push((i, i_ld_hl + 1, repl));
            i = i_ld_hl + 1;
        }
    }

    if !edits.is_empty() {
        let mut new_lines = Vec::with_capacity(lines.len());
        let mut cursor = 0usize;
        for (s, e, repl) in edits {
            new_lines.extend_from_slice(&lines[cursor..s]);
            new_lines.extend(repl);
            cursor = e;
        }
        new_lines.extend_from_slice(&lines[cursor..]);
        *lines = new_lines;
    }

    optimize_rot_carry_after_spill(lines);
    optimize_strided_store_djnz_loop(lines, no_bc_fns);
}

/// #834: Hoists loop-invariant `mask` (into `C`) and `stride` (into `DE`) out of simple
/// strided-store `djnz` loops (`ex de, hl; ld a, (M); ld (hl), a; ld de, (S); add hl, de;
/// ld d, h; ld e, l; djnz L`) -> `ex de, hl; ld a, (M); ld c, a; ld de, (S); L: ld (hl), c;
/// add hl, de; djnz L; [ex de, hl]`.
fn optimize_strided_store_djnz_loop(lines: &mut Vec<LirLine>, no_bc_fns: &HashSet<String>) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let mut edits: Vec<(usize, usize, Vec<LirLine>)> = Vec::new();

    for (start, end) in collect_fn_spans(lines, &kinds) {
        let fn_name = match &lines[start].item {
            LirItem::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let allow_bc = !no_bc_fns.contains(fn_name);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        // Count branches targeting each label in this function so we only hoist before
        // single-backedge fallthrough loop headers.
        let mut label_refs: HashMap<&str, usize> = HashMap::new();
        for line in lines.iter().take(end).skip(start) {
            if let LirItem::Inst(
                LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
            ) = &line.item
            {
                *label_refs.entry(target.as_str()).or_insert(0) += 1;
            }
        }

        let mut i = start;
        while i + 8 < end {
            let LirItem::Label(ref loop_lbl) = lines[i].item else {
                i += 1;
                continue;
            };
            if label_refs.get(loop_lbl.as_str()).copied().unwrap_or(0) != 1 {
                i += 1;
                continue;
            }
            let next_real = |from: usize| -> Option<usize> {
                ((from)..end)
                    .find(|&k| !matches!(lines[k].item, LirItem::Comment(_) | LirItem::Blank))
            };
            let Some(i0) = next_real(i + 1) else { break };
            let Some(i1) = next_real(i0 + 1) else { break };
            let Some(i2) = next_real(i1 + 1) else { break };
            let Some(i3) = next_real(i2 + 1) else { break };
            let Some(i4) = next_real(i3 + 1) else { break };
            let Some(i5) = next_real(i4 + 1) else { break };
            let Some(i6) = next_real(i5 + 1) else { break };
            let Some(i7) = next_real(i6 + 1) else { break };

            let (
                LirItem::Inst(LirInst::ExDeHl),
                LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: mask_addr,
                }),
                LirItem::Inst(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::A),
                }),
                LirItem::Inst(LirInst::Ld16Mem {
                    dst: Reg16::DE,
                    addr: stride_addr,
                }),
                LirItem::Inst(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE,
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Reg(Reg8::H),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Reg(Reg8::L),
                }),
                LirItem::Inst(LirInst::Djnz(target)),
            ) = (
                &lines[i0].item,
                &lines[i1].item,
                &lines[i2].item,
                &lines[i3].item,
                &lines[i4].item,
                &lines[i5].item,
                &lines[i6].item,
                &lines[i7].item,
            )
            else {
                i += 1;
                continue;
            };
            if target != loop_lbl {
                i += 1;
                continue;
            }
            let c_dead = allow_bc
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i7 + 1,
                    RegSet::r8(Reg8::C),
                    FlagSet::NONE,
                );
            let a_dead = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i7 + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            );
            let mask_reg = if a_dead {
                Reg8::A
            } else if c_dead {
                Reg8::C
            } else {
                i += 1;
                continue;
            };
            let de_dead = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i7 + 1,
                RegSet::r16(Reg16::DE),
                FlagSet::NONE,
            );
            let mut repl = vec![
                LirLine::from(LirInst::ExDeHl),
                LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: mask_addr.clone(),
                }),
            ];
            if mask_reg != Reg8::A {
                repl.push(LirLine::from(LirInst::Ld8 {
                    dst: mask_reg,
                    src: Op8::Reg(Reg8::A),
                }));
            }
            repl.push(LirLine::from(LirInst::Ld16Mem {
                dst: Reg16::DE,
                addr: stride_addr.clone(),
            }));
            repl.push(lines[i].clone()); // loop_lbl:
            repl.push(LirLine::from(LirInst::StHlInd8 {
                src: Op8::Reg(mask_reg),
            }));
            repl.push(LirLine::from(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE,
            }));
            repl.push(lines[i7].clone()); // djnz loop_lbl
            if !de_dead {
                repl.push(LirLine::from(LirInst::ExDeHl));
            }
            edits.push((i, i7 + 1, repl));
            i = i7 + 1;
        }
    }

    if !edits.is_empty() {
        let mut new_lines = Vec::with_capacity(lines.len());
        let mut cursor = 0usize;
        for (s, e, repl) in edits {
            new_lines.extend_from_slice(&lines[cursor..s]);
            new_lines.extend(repl);
            cursor = e;
        }
        new_lines.extend_from_slice(&lines[cursor..]);
        *lines = new_lines;
    }
}

/// #834: Rewrites `rrca; [flag-preserving insts like ld (nn), a]; and 0x80; jr/jp z|nz, L`
/// -> `rrca; [flag-preserving insts]; jr/jp nc|c, L` (and `rlca` + `and 0x01`) when `A` is
/// dead after the branch.
fn optimize_rot_carry_after_spill(lines: &mut Vec<LirLine>) {
    use crate::lir::{AluOp8, Cond};
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let mut to_remove: Vec<usize> = Vec::new();
    let mut rewrites: Vec<(usize, LirInst)> = Vec::new();

    for (start, end) in collect_fn_spans(lines, &kinds) {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut i = start;
        while i < end {
            let expected_mask = match lines[i].item {
                LirItem::Inst(LirInst::Rrca) => 0x80u8,
                LirItem::Inst(LirInst::Rlca) => 0x01u8,
                _ => {
                    i += 1;
                    continue;
                }
            };
            // Scan 0..=4 flag-preserving, A-preserving instructions (e.g. `ld (__aun_ram + 30), a`).
            let mut j = i + 1;
            let mut steps = 0usize;
            let mut and_idx = None;
            while j < end && steps <= 4 {
                match &lines[j].item {
                    LirItem::Comment(_) | LirItem::Blank => {
                        j += 1;
                        continue;
                    }
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::And,
                        src: Op8::Imm(m),
                    }) if *m == expected_mask => {
                        and_idx = Some(j);
                        break;
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != crate::lir::ControlFlow::Next
                            || eff.flags_written.contains(FlagSet::C)
                            || eff.writes.contains(RegSet::r8(Reg8::A))
                        {
                            break;
                        }
                        steps += 1;
                        j += 1;
                    }
                    _ => break,
                }
            }
            let Some(i_and) = and_idx else {
                i += 1;
                continue;
            };
            let mut k = i_and + 1;
            while k < end && matches!(lines[k].item, LirItem::Comment(_) | LirItem::Blank) {
                k += 1;
            }
            if k >= end {
                i += 1;
                continue;
            }
            let new_br = match &lines[k].item {
                LirItem::Inst(LirInst::Jr {
                    cond: Some(c @ (Cond::Z | Cond::NZ)),
                    target,
                }) => {
                    let nc = if *c == Cond::Z { Cond::NC } else { Cond::C };
                    Some((
                        target.as_str(),
                        LirInst::Jr {
                            cond: Some(nc),
                            target: target.clone(),
                        },
                    ))
                }
                LirItem::Inst(LirInst::Jp {
                    cond: Some(c @ (Cond::Z | Cond::NZ)),
                    target,
                }) => {
                    let nc = if *c == Cond::Z { Cond::NC } else { Cond::C };
                    Some((
                        target.as_str(),
                        LirInst::Jp {
                            cond: Some(nc),
                            target: target.clone(),
                        },
                    ))
                }
                _ => None,
            };
            let Some((tgt, repl_br)) = new_br else {
                i += 1;
                continue;
            };
            // `and 0x80` clobbered `A` and flags (Z/S/P/H); safe to remove when `A` and `Z`
            // are dead on both the fallthrough and branch target paths.
            let dead_after = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                k + 1,
                RegSet::r8(Reg8::A),
                FlagSet::Z | FlagSet::C,
            );
            let dead_tgt = label_pos.get(tgt).is_some_and(|&tpos| {
                is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    tpos,
                    RegSet::r8(Reg8::A),
                    FlagSet::Z | FlagSet::C,
                )
            });
            if dead_after && dead_tgt {
                to_remove.push(i_and);
                rewrites.push((k, repl_br));
                i = k + 1;
                continue;
            }
            i += 1;
        }
    }

    if !to_remove.is_empty() {
        for (idx, inst) in rewrites {
            lines[idx].item = LirItem::Inst(inst);
        }
        to_remove.sort_unstable();
        for idx in to_remove.into_iter().rev() {
            lines.remove(idx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn is_private_ram_word_rejects_non_private_aun_ram_globals() {
        let priv_ranges = [(0xC010u16, 0xC020u16)];
        let global_slot = SymExpr::SymOffset("__aun_ram".into(), 0);
        let private_slot = SymExpr::SymOffset("__aun_ram".into(), 16);
        let straddling_slot = SymExpr::SymOffset("__aun_ram".into(), 31);

        assert!(!is_private_ram_word(
            &global_slot,
            Some(0xC000),
            &priv_ranges,
            None
        ));
        assert!(is_private_ram_word(
            &private_slot,
            Some(0xC000),
            &priv_ranges,
            None
        ));
        assert!(!is_private_ram_word(
            &straddling_slot,
            Some(0xC000),
            &priv_ranges,
            None
        ));
        assert!(!is_private_ram_word(
            &private_slot,
            None,
            &priv_ranges,
            None
        ));
    }
}
