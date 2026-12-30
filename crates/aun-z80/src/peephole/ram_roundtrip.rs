//! Intra-BB and diamond RAM spill/reload roundtrip eliminations (#950):
//! 1. Dead 2-register swap (`A <-> r`) through two private `__aun_ram` slots -> `ld tmp, a; ...; ld a, r; ld r, tmp`.
//! 2. `push de; ex de, hl; ld (m), hl; [HL-overwriting insns]; pop de` -> `ld (m), de; [...]`,
//!    forwarding `DE` across preserved paths (`ld bc, (m)` -> `ld b, d; ld c, e`, `ld hl, (m); ld (m2), hl` -> `ld (m2), de`),
//!    and dropping dead `ld (m), de` stores.
//! 3. Reordering disjoint non-volatile `(ix/iy + d)` word stores when `HL` already holds the
//!    second slot's value, eliminating redundant `ld hl, (m)` reloads and dead `ld (m), hl` spills.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    ControlFlow, FlagSet, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16, RegSet, SymExpr,
};

fn is_aun_ram_sym(sym: &SymExpr) -> bool {
    matches!(sym, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s == "__aun_ram")
}

fn sym_base_off(sym: &SymExpr) -> Option<(&str, i32)> {
    match sym {
        SymExpr::Sym(s) => Some((s.as_str(), 0)),
        SymExpr::SymOffset(s, o) => Some((s.as_str(), i32::from(*o))),
        _ => None,
    }
}

fn sym_overlaps_range(line: &LirLine, sym: &SymExpr, width: i32) -> bool {
    if sym_base_off(sym).is_none() {
        return true;
    }
    super::line_overlaps_ram_span(line, sym, width, None)
}

fn next_code_in_bb(kinds: &[RuleKind], mut idx: usize, end: usize) -> Option<usize> {
    while idx < end {
        match &kinds[idx] {
            RuleKind::EmptyOrComment => idx += 1,
            RuleKind::Inst { .. } => return Some(idx),
            _ => return None,
        }
    }
    None
}

fn sym_is_in_priv_ranges(
    sym: &SymExpr,
    uchiguri_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
) -> bool {
    super::is_private_ram_span(sym, 1, uchiguri_base, priv_ranges, None)
}

/// Returns `true` if the 1-byte `__aun_ram` slot `sym` is not address-taken outside `skip_range`
/// and is dead immediately from `from_idx` (overwritten by a byte/word store covering `sym` or
/// reaching a function return / `__aun_bank_exit_*` on every reachable path without any read).
#[allow(clippy::too_many_arguments)]
fn is_ram_byte_dead_after(
    lines: &[LirLine],
    label_pos: &HashMap<&str, usize>,
    fn_s: usize,
    fn_e: usize,
    from_idx: usize,
    sym: &SymExpr,
    skip_range: (usize, usize),
    is_priv: bool,
) -> bool {
    if !is_priv {
        return false;
    }
    let Some((s_base, s_off)) = sym_base_off(sym) else {
        return false;
    };
    let (sk_lo, sk_hi) = skip_range;
    // Reject if `sym` is address-taken by any `Ld16Imm` or non-block-xfer `Raw` outside `skip_range`.
    let addr_taken_or_raw = (fn_s..fn_e).any(|k| {
        if k >= sk_lo && k <= sk_hi {
            return false;
        }
        matches!(
            &lines[k].item,
            LirItem::Inst(LirInst::Ld16Imm { .. } | LirInst::Raw(_))
        ) && sym_overlaps_range(&lines[k], sym, 1)
    });
    if addr_taken_or_raw {
        return false;
    }
    // Fast path: if `sym` is never referenced anywhere outside `skip_range`, it is trivially dead.
    let used_outside = (fn_s..fn_e).any(|k| {
        if k >= sk_lo && k <= sk_hi {
            return false;
        }
        sym_overlaps_range(&lines[k], sym, 1)
    });
    if !used_outside {
        return true;
    }

    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: Vec<usize> = vec![from_idx];
    while let Some(mut cur) = work.pop() {
        while cur < fn_e {
            if matches!(lines[cur].item, LirItem::Blank | LirItem::Comment(_))
                && !matches!(lines[cur].annotations.region, Some(LirRegion::AsmBegin))
            {
                cur += 1;
                continue;
            }
            if !visited.insert(cur) {
                break;
            }
            if visited.len() > 1024 {
                return false;
            }
            if cur >= sk_lo && cur <= sk_hi {
                cur += 1;
                continue;
            }
            if matches!(lines[cur].annotations.region, Some(LirRegion::AsmBegin)) {
                let mut scan = cur + 1;
                let mut ae = None;
                while scan < fn_e {
                    if matches!(lines[scan].annotations.region, Some(LirRegion::AsmEnd)) {
                        ae = Some(scan);
                        break;
                    }
                    if sym_overlaps_range(&lines[scan], sym, 1) {
                        ae = None;
                        break;
                    }
                    scan += 1;
                }
                if let Some(end_idx) = ae {
                    cur = end_idx + 1;
                    continue;
                }
                return false;
            }
            match &lines[cur].item {
                LirItem::Inst(LirInst::StMem8 { addr, .. }) if addr == sym => break,
                LirItem::Inst(LirInst::St16Mem { addr, .. })
                    if sym_base_off(addr)
                        .is_some_and(|(ab, ao)| ab == s_base && s_off >= ao && s_off < ao + 2) =>
                {
                    // Full 16-bit overwrite covering byte `sym` (e.g. uchiguri reusing
                    // `(1176, 1177)` or `(1199, 1200)` as a 16-bit scratch slot).
                    break;
                }
                LirItem::Inst(LirInst::Ret(None) | LirInst::Reti | LirInst::Retn) => break,
                LirItem::Inst(LirInst::Jp { cond: None, target })
                | LirItem::Inst(LirInst::Jr { cond: None, target }) => {
                    if target.starts_with("__aun_bank_exit_") {
                        break;
                    }
                    if let Some(&tp) = label_pos.get(target.as_str()) {
                        work.push(tp);
                        break;
                    }
                    return false;
                }
                LirItem::Inst(LirInst::Jp {
                    cond: Some(_),
                    target,
                })
                | LirItem::Inst(LirInst::Jr {
                    cond: Some(_),
                    target,
                })
                | LirItem::Inst(LirInst::Djnz(target)) => {
                    if target.starts_with("__aun_bank_exit_") {
                        cur += 1;
                        continue;
                    }
                    if let Some(&tp) = label_pos.get(target.as_str()) {
                        work.push(tp);
                        cur += 1;
                        continue;
                    }
                    return false;
                }
                LirItem::Inst(LirInst::Call { .. }) => {
                    // Private uchiguri frame slots cannot be accessed by callees.
                    cur += 1;
                    continue;
                }
                LirItem::Inst(LirInst::JpInd(_)) => return false,
                _ => {
                    if sym_overlaps_range(&lines[cur], sym, 1) {
                        return false;
                    }
                    cur += 1;
                }
            }
        }
    }
    true
}

/// Runs all #950 RAM roundtrip eliminations.
#[cfg(test)]
pub(super) fn eliminate_ram_roundtrips(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    eliminate_ram_roundtrips_with_priv(lines, &HashMap::new(), no_bc_fns)
}

pub(super) fn eliminate_ram_roundtrips_with_priv(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let lines = fold_dead_reg_swap_ram_roundtrips(lines, fn_private_ranges, no_bc_fns);
    let lines = fold_hl_walk_dead_reg_swap(&lines, fn_private_ranges, no_bc_fns);
    let lines = fold_single_dead_byte_ram_roundtrip(&lines, fn_private_ranges, no_bc_fns);
    let lines = fold_push_ex_store_de_and_forward(&lines);
    fold_immediate_hl_spill_reload_pairs(&lines, fn_private_ranges)
}

/// #950 Case 1: Eliminate dead intra-BB `A <-> r` register swaps via two private `__aun_ram` slots:
/// `ld (m1), a; [0..=4 insns not touching r/tmp/m1/m2]; ld a, r; ld (m2), a; ld a, (m1); ld r, a; ld a, (m2)`
/// -> `ld tmp, a; [insns]; ld a, r; ld r, tmp` (saves 48 T and 11 B).
fn fold_dead_reg_swap_ram_roundtrips(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let forbid_bc = no_bc_fns.contains(fn_name);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut replace_line: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut delete_idxs: HashSet<usize> = HashSet::new();

        for i in fn_s..fn_e {
            if delete_idxs.contains(&i) || replace_line.contains_key(&i) {
                continue;
            }
            if lines[i].inline_asm || lines[i].is_barrier() {
                continue;
            }
            let LirItem::Inst(LirInst::StMem8 {
                addr: m1,
                src: Reg8::A,
            }) = &lines[i].item
            else {
                continue;
            };
            if !is_aun_ram_sym(m1) {
                continue;
            }

            struct SwapMatch {
                s1: usize,
                s2: usize,
                r1: usize,
                r2: usize,
                r3: usize,
                r_swap: Reg8,
                m2: SymExpr,
                gap2_touched: RegSet,
            }
            // Scan forward up to 4 instructions (`gap1`) for `ld a, r; ld (m2), a`, followed by
            // `0..=4` independent instructions (`gap2`) and `ld a, (m1); ld r, a; ld a, (m2)`.
            let mut gap1_touched = RegSet::NONE;
            let mut gap1_count = 0usize;
            let mut scan = i + 1;
            let mut matched: Option<SwapMatch> = None;

            while scan < fn_e && gap1_count <= 4 {
                if lines[scan].inline_asm || lines[scan].is_barrier() {
                    break;
                }
                match &kinds[scan] {
                    RuleKind::EmptyOrComment => {
                        scan += 1;
                        continue;
                    }
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        // Try matching `s1: ld a, r_swap; s2: ld (m2), a; [gap2]; r1: ld a, (m1); r2: ld r_swap, a; r3: ld a, (m2)`.
                        if let LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(r_swap),
                        } = inst
                            && *r_swap != Reg8::A
                            && !gap1_touched.intersects(RegSet::r8(*r_swap))
                            && let Some(s2) = next_code_in_bb(&kinds, scan + 1, fn_e)
                            && !lines[s2].inline_asm
                            && !lines[s2].is_barrier()
                            && let LirItem::Inst(LirInst::StMem8 {
                                addr: m2,
                                src: Reg8::A,
                            }) = &lines[s2].item
                            && is_aun_ram_sym(m2)
                            && m2 != m1
                        {
                            let mut gap2_touched = RegSet::NONE;
                            let mut gap2_a_written = false;
                            let mut gap2_count = 0usize;
                            let mut g2 = s2 + 1;
                            while g2 < fn_e && gap2_count <= 4 {
                                if lines[g2].inline_asm || lines[g2].is_barrier() {
                                    break;
                                }
                                match &kinds[g2] {
                                    RuleKind::EmptyOrComment => {
                                        g2 += 1;
                                        continue;
                                    }
                                    RuleKind::Label(_) | RuleKind::Directive => break,
                                    RuleKind::Inst { inst: g2_inst, .. } => {
                                        if matches!(
                                            g2_inst,
                                            LirInst::LdMem8 {
                                                dst: Reg8::A,
                                                addr,
                                            } if addr == m1
                                        ) && let Some(r2) = next_code_in_bb(&kinds, g2 + 1, fn_e)
                                            && !lines[r2].inline_asm
                                            && !lines[r2].is_barrier()
                                            && matches!(
                                                &lines[r2].item,
                                                LirItem::Inst(LirInst::Ld8 {
                                                    dst,
                                                    src: Op8::Reg(Reg8::A),
                                                }) if dst == r_swap
                                            )
                                            && let Some(r3) = next_code_in_bb(&kinds, r2 + 1, fn_e)
                                            && !lines[r3].inline_asm
                                            && !lines[r3].is_barrier()
                                            && matches!(
                                                &lines[r3].item,
                                                LirItem::Inst(LirInst::LdMem8 {
                                                    dst: Reg8::A,
                                                    addr,
                                                }) if addr == m2
                                            )
                                        {
                                            matched = Some(SwapMatch {
                                                s1: scan,
                                                s2,
                                                r1: g2,
                                                r2,
                                                r3,
                                                r_swap: *r_swap,
                                                m2: m2.clone(),
                                                gap2_touched,
                                            });
                                            break;
                                        }
                                        let g2_eff = g2_inst.effects();
                                        let a_mask = RegSet::r8(Reg8::A);
                                        if g2_eff.is_reg_opaque()
                                            || g2_eff.flow != ControlFlow::Next
                                            || sym_overlaps_range(&lines[g2], m1, 1)
                                            || sym_overlaps_range(&lines[g2], m2, 1)
                                            || (g2_eff.reads | g2_eff.writes)
                                                .intersects(RegSet::r8(*r_swap))
                                            || (!gap2_a_written && g2_eff.reads.intersects(a_mask))
                                        {
                                            break;
                                        }
                                        if g2_eff.writes.intersects(a_mask) {
                                            gap2_a_written = true;
                                        }
                                        gap2_touched |= g2_eff.reads | g2_eff.writes;
                                        gap2_count += 1;
                                        g2 += 1;
                                    }
                                }
                            }
                            if matched.is_some() {
                                break;
                            }
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != ControlFlow::Next
                            || sym_overlaps_range(&lines[scan], m1, 1)
                        {
                            break;
                        }
                        gap1_touched |= eff.reads | eff.writes;
                        gap1_count += 1;
                        scan += 1;
                    }
                }
            }

            let Some(SwapMatch {
                s1,
                s2,
                r1,
                r2,
                r3,
                r_swap,
                m2,
                gap2_touched,
            }) = matched
            else {
                continue;
            };
            let gap_touched = gap1_touched | gap2_touched;
            // Verify both `m1` and `m2` are dead after `r3` (including when uchiguri later
            // reuses the pair as a 16-bit scratch slot overwritten before any read).
            let m1_priv = sym_is_in_priv_ranges(m1, uchiguri_base, priv_ranges);
            let m2_priv = sym_is_in_priv_ranges(&m2, uchiguri_base, priv_ranges);
            let m1_dead =
                is_ram_byte_dead_after(lines, &label_pos, fn_s, fn_e, r3 + 1, m1, (i, r3), m1_priv);
            let m2_dead = is_ram_byte_dead_after(
                lines,
                &label_pos,
                fn_s,
                fn_e,
                r3 + 1,
                &m2,
                (i, r3),
                m2_priv,
            );
            if !m1_dead || !m2_dead {
                continue;
            }
            // Pick a free scratch register `tmp` untouched in `gap_touched`, distinct from `A`/`r_swap`,
            // and dead immediately after `r3`.
            let tmp_opt = [Reg8::D, Reg8::H, Reg8::L, Reg8::B, Reg8::C]
                .into_iter()
                .find(|&cand| {
                    cand != r_swap
                        && !(forbid_bc && matches!(cand, Reg8::B | Reg8::C))
                        && !gap_touched.intersects(RegSet::r8(cand))
                        && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            r3 + 1,
                            RegSet::r8(cand),
                            FlagSet::NONE,
                        )
                });
            let Some(tmp) = tmp_opt else {
                continue;
            };

            replace_line.insert(
                i,
                vec![LirLine::from(LirInst::Ld8 {
                    dst: tmp,
                    src: Op8::Reg(Reg8::A),
                })],
            );
            delete_idxs.insert(s1);
            delete_idxs.insert(s2);
            replace_line.insert(
                r1,
                vec![
                    LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r_swap),
                    }),
                    LirLine::from(LirInst::Ld8 {
                        dst: r_swap,
                        src: Op8::Reg(tmp),
                    }),
                ],
            );
            delete_idxs.insert(r2);
            delete_idxs.insert(r3);
        }

        for (i, line) in lines.iter().enumerate().take(fn_e).skip(fn_s) {
            if delete_idxs.contains(&i) {
                continue;
            }
            if let Some(repl) = replace_line.get(&i) {
                out.extend_from_slice(repl);
            } else {
                out.push(line.clone());
            }
        }
    }
    out
}

/// #950 Case 1b: Eliminate dead `A <-> r` RAM-swap roundtrips that `walk_ram_arg_loads_via_hl`
/// already lowered into an `HL` pointer walk (`ld hl, __aun_ram + k; ld (hl), a; inc/dec hl; ...;
/// ld e, (hl); inc hl; ld a, (hl)`), e.g. `_gfx_save_draw_2x5` (72 T, 14 B -> 29 T, 7 B).
fn fold_hl_walk_dead_reg_swap(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    use std::collections::BTreeMap;

    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let forbid_bc = no_bc_fns.contains(fn_name);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut i = fn_s;
        while i < fn_e {
            if lines[i].inline_asm || lines[i].is_barrier() {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            let LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: base_sym,
            }) = &lines[i].item
            else {
                out.push(lines[i].clone());
                i += 1;
                continue;
            };
            let Some((base_name, base_off)) = sym_base_off(base_sym) else {
                out.push(lines[i].clone());
                i += 1;
                continue;
            };
            if base_name != "__aun_ram" {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            // Symbolically trace a straight-line `(hl)` walk of `inc hl` / `dec hl` /
            // `ld (hl), r` / `ld r, (hl)` (where `r` is in `A, B, C, D, E`).
            let mut reg_val: HashMap<Reg8, Reg8> = [
                (Reg8::A, Reg8::A),
                (Reg8::B, Reg8::B),
                (Reg8::C, Reg8::C),
                (Reg8::D, Reg8::D),
                (Reg8::E, Reg8::E),
            ]
            .into_iter()
            .collect();
            let mut slot_val: BTreeMap<i32, Reg8> = BTreeMap::new();
            let mut slot_read: HashSet<i32> = HashSet::new();
            let mut cur_off = base_off;
            let mut walk_end = None;
            let mut steps = 0usize;
            let mut scan = i + 1;
            let mut ok = true;

            while scan < fn_e && steps < 18 {
                if lines[scan].inline_asm || lines[scan].is_barrier() {
                    break;
                }
                match &kinds[scan] {
                    RuleKind::EmptyOrComment => {
                        scan += 1;
                        continue;
                    }
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        match inst {
                            LirInst::Inc16(Reg16::HL) => {
                                cur_off += 1;
                                steps += 1;
                            }
                            LirInst::Dec16(Reg16::HL) => {
                                cur_off -= 1;
                                steps += 1;
                            }
                            LirInst::StHlInd8 {
                                src: Op8::Reg(src_r),
                            } if !matches!(src_r, Reg8::H | Reg8::L) => {
                                let Some(&orig) = reg_val.get(src_r) else {
                                    ok = false;
                                    break;
                                };
                                slot_val.insert(cur_off, orig);
                                walk_end = Some(scan);
                                steps += 1;
                            }
                            LirInst::Ld8 {
                                dst,
                                src: Op8::HlInd,
                            } if !matches!(dst, Reg8::H | Reg8::L) => {
                                let Some(&orig) = slot_val.get(&cur_off) else {
                                    ok = false;
                                    break;
                                };
                                slot_read.insert(cur_off);
                                reg_val.insert(*dst, orig);
                                walk_end = Some(scan);
                                steps += 1;
                            }
                            _ => break,
                        }
                        scan += 1;
                    }
                }
            }

            if let Some(we) = walk_end
                && ok
                && slot_read.len() >= 2
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    we + 1,
                    hl_mask,
                    FlagSet::NONE,
                )
            {
                // Check if modified GPRs are an exact `A <-> r_swap` swap.
                let mut modified: Vec<(Reg8, Reg8)> = Vec::new();
                for r in [Reg8::A, Reg8::B, Reg8::C, Reg8::D, Reg8::E] {
                    let cur = reg_val[&r];
                    if cur != r {
                        modified.push((r, cur));
                    }
                }
                let swap_r = if modified.len() == 2
                    && modified[0].0 == Reg8::A
                    && modified[1].1 == Reg8::A
                    && modified[0].1 == modified[1].0
                {
                    Some(modified[1].0)
                } else {
                    None
                };

                if let Some(r_swap) = swap_r {
                    // Classify written slots into dead roundtrip slots vs escaping live stores.
                    let slot_dead_after = |off: i32| -> bool {
                        let sym = if off == 0 {
                            SymExpr::Sym("__aun_ram".to_string())
                        } else {
                            SymExpr::SymOffset("__aun_ram".to_string(), off as i16)
                        };
                        let is_priv = sym_is_in_priv_ranges(&sym, uchiguri_base, priv_ranges);
                        is_ram_byte_dead_after(
                            lines,
                            &label_pos,
                            fn_s,
                            fn_e,
                            we + 1,
                            &sym,
                            (i, we),
                            is_priv,
                        )
                    };

                    let mut dead_slots = 0usize;
                    let mut live_stores: Vec<(i32, Reg8)> = Vec::new();
                    for (&off, &orig_r) in &slot_val {
                        if slot_read.contains(&off) && slot_dead_after(off) {
                            dead_slots += 1;
                        } else {
                            live_stores.push((off, orig_r));
                        }
                    }

                    if dead_slots >= 2 && live_stores.len() <= 2 {
                        let live_srcs = live_stores
                            .iter()
                            .fold(RegSet::NONE, |acc, &(_, r)| acc | RegSet::r8(r));
                        let tmp_opt = [Reg8::B, Reg8::D, Reg8::H, Reg8::L, Reg8::C]
                            .into_iter()
                            .find(|&cand| {
                                cand != r_swap
                                    && !(forbid_bc && matches!(cand, Reg8::B | Reg8::C))
                                    && !live_srcs.intersects(RegSet::r8(cand))
                                    && is_dead_at(
                                        lines,
                                        &kinds,
                                        fn_e,
                                        &label_pos,
                                        we + 1,
                                        RegSet::r8(cand),
                                        FlagSet::NONE,
                                    )
                            });
                        if let Some(tmp) = tmp_opt {
                            out.push(LirLine::from(LirInst::Ld8 {
                                dst: tmp,
                                src: Op8::Reg(Reg8::A),
                            }));
                            for &(off, orig_r) in &live_stores {
                                let addr = if off == 0 {
                                    SymExpr::Sym("__aun_ram".to_string())
                                } else {
                                    SymExpr::SymOffset("__aun_ram".to_string(), off as i16)
                                };
                                if orig_r == Reg8::A {
                                    out.push(LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::A,
                                        src: Op8::Reg(tmp),
                                    }));
                                } else {
                                    out.push(LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::A,
                                        src: Op8::Reg(orig_r),
                                    }));
                                }
                                out.push(LirLine::from(LirInst::StMem8 { addr, src: Reg8::A }));
                            }
                            out.push(LirLine::from(LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(r_swap),
                            }));
                            out.push(LirLine::from(LirInst::Ld8 {
                                dst: r_swap,
                                src: Op8::Reg(tmp),
                            }));
                            i = we + 1;
                            continue;
                        }
                    }
                }
            }

            out.push(lines[i].clone());
            i += 1;
        }
    }
    out
}

/// #950 Case 1c: Eliminate a single dead intra-BB 8-bit RAM roundtrip
/// `[ld a, src_r;] ld (m), a; [1..=8 insns not touching tmp/m]; ld a, (m)`
/// into `ld tmp, src_r; [insns]; ld a, tmp` (or `ld tmp, a; [insns]; ld a, tmp`), e.g.
/// `Game__Play___gfx_blit_1x5_pair_alu` where `intra` already promoted the first swap slot to `H`
/// leaving the second slot (`__aun_ram + 1177`) round-tripping through RAM while `L` is free.
fn fold_single_dead_byte_ram_roundtrip(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let a_mask = RegSet::r8(Reg8::A);

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let forbid_bc = no_bc_fns.contains(fn_name);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut replace_line: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut delete_idxs: HashSet<usize> = HashSet::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();

        for i in fn_s..fn_e {
            if delete_idxs.contains(&i)
                || replace_line.contains_key(&i)
                || claimed.iter().any(|&(a, b)| i >= a && i <= b)
            {
                continue;
            }
            if lines[i].inline_asm || lines[i].is_barrier() {
                continue;
            }
            let LirItem::Inst(LirInst::StMem8 {
                addr: m,
                src: Reg8::A,
            }) = &lines[i].item
            else {
                continue;
            };
            if !is_aun_ram_sym(m) {
                continue;
            }

            let mut gap_touched = RegSet::NONE;
            let mut gap_a_written = false;
            let mut gap_reads_a_before_write = false;
            let mut gap_count = 0usize;
            let mut scan = i + 1;
            let mut reload_idx = None;

            while scan < fn_e && gap_count <= 8 {
                if lines[scan].inline_asm || lines[scan].is_barrier() {
                    break;
                }
                match &kinds[scan] {
                    RuleKind::EmptyOrComment => {
                        scan += 1;
                        continue;
                    }
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::LdMem8 {
                                dst: Reg8::A,
                                addr,
                            } if addr == m
                        ) {
                            if gap_count >= 1 {
                                reload_idx = Some(scan);
                            }
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != ControlFlow::Next
                            || sym_overlaps_range(&lines[scan], m, 1)
                        {
                            break;
                        }
                        if !gap_a_written && eff.reads.intersects(a_mask) {
                            gap_reads_a_before_write = true;
                        }
                        if eff.writes.intersects(a_mask) {
                            gap_a_written = true;
                        }
                        gap_touched |= eff.reads | eff.writes;
                        gap_count += 1;
                        scan += 1;
                    }
                }
            }

            let Some(r_idx) = reload_idx else {
                continue;
            };
            if claimed.iter().any(|&(a, b)| r_idx >= a && i <= b) {
                continue;
            }
            let m_priv = sym_is_in_priv_ranges(m, uchiguri_base, priv_ranges);
            if !is_ram_byte_dead_after(
                lines,
                &label_pos,
                fn_s,
                fn_e,
                r_idx + 1,
                m,
                (i, r_idx),
                m_priv,
            ) {
                continue;
            }

            let tmp_opt = [Reg8::L, Reg8::H, Reg8::D, Reg8::B, Reg8::C]
                .into_iter()
                .find(|&cand| {
                    if forbid_bc && matches!(cand, Reg8::B | Reg8::C) {
                        return false;
                    }
                    !gap_touched.intersects(RegSet::r8(cand))
                        && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            r_idx + 1,
                            RegSet::r8(cand),
                            FlagSet::NONE,
                        )
                });
            let Some(tmp) = tmp_opt else {
                continue;
            };

            // Check if `i` is immediately preceded by `ld a, src_r` (`src_r != A`) and `A` is
            // dead between `i` and `r_idx` (`!gap_reads_a_before_write`), so we can collapse
            // `ld a, src_r; ld (m), a` directly into `ld tmp, src_r`.
            let prev_ld_a = if !gap_reads_a_before_write {
                (fn_s..i)
                    .rev()
                    .find(|&k| !matches!(&kinds[k], RuleKind::EmptyOrComment))
                    .and_then(|p| {
                        if delete_idxs.contains(&p)
                            || replace_line.contains_key(&p)
                            || lines[p].inline_asm
                            || lines[p].is_barrier()
                            || claimed.iter().any(|&(a, b)| p >= a && p <= b)
                        {
                            return None;
                        }
                        if let LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(src_r),
                        }) = &lines[p].item
                            && *src_r != Reg8::A
                        {
                            Some((p, *src_r))
                        } else {
                            None
                        }
                    })
            } else {
                None
            };

            if let Some((p, src_r)) = prev_ld_a {
                delete_idxs.insert(p);
                if src_r == tmp {
                    delete_idxs.insert(i);
                } else {
                    replace_line.insert(
                        i,
                        vec![LirLine::from(LirInst::Ld8 {
                            dst: tmp,
                            src: Op8::Reg(src_r),
                        })],
                    );
                }
                claimed.push((p, r_idx));
            } else {
                replace_line.insert(
                    i,
                    vec![LirLine::from(LirInst::Ld8 {
                        dst: tmp,
                        src: Op8::Reg(Reg8::A),
                    })],
                );
                claimed.push((i, r_idx));
            }
            replace_line.insert(
                r_idx,
                vec![LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(tmp),
                })],
            );
        }

        for (i, line) in lines.iter().enumerate().take(fn_e).skip(fn_s) {
            if delete_idxs.contains(&i) {
                continue;
            }
            if let Some(repl) = replace_line.get(&i) {
                out.extend_from_slice(repl);
            } else {
                out.push(line.clone());
            }
        }
    }
    out
}

/// #950 Case 2:
/// (a) Collapse `push de; ex de, hl; ld (m), hl; [0..=4 insns overwriting HL without reading HL/DE]; pop de`
///     into `ld (m), de; [insns]` (-21 T, -2 B).
/// (b) Forward `ld (m), de` across a branch diamond where `DE` is preserved (`ld bc, (m)` ->
///     `ld b, d; ld c, e`, `ld hl, (m); ld (m2), hl` -> `ld (m2), de`), and delete `ld (m), de`
///     once no reads of `m` remain in the function.
fn fold_push_ex_store_de_and_forward(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut pass1 = LineBuffer::with_capacity(lines.len());
    let de_mask = RegSet::r16(Reg16::DE);
    let hl_mask = RegSet::r16(Reg16::HL);

    // Sub-pass 2a: `push de; ex de, hl; ld (m), hl; [...]; pop de` -> `ld (m), de; [...]`
    for (fn_s, fn_e) in &fn_spans {
        let (fn_s, fn_e) = (*fn_s, *fn_e);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut i = fn_s;
        while i < fn_e {
            if !lines[i].inline_asm
                && !lines[i].is_barrier()
                && matches!(lines[i].item, LirItem::Inst(LirInst::Push(Reg16::DE)))
                && let Some(k1) = next_code_in_bb(&kinds, i + 1, fn_e)
                && !lines[k1].inline_asm
                && !lines[k1].is_barrier()
                && matches!(lines[k1].item, LirItem::Inst(LirInst::ExDeHl))
                && let Some(k2) = next_code_in_bb(&kinds, k1 + 1, fn_e)
                && !lines[k2].inline_asm
                && !lines[k2].is_barrier()
                && let LirItem::Inst(LirInst::St16Mem {
                    addr: m_sym,
                    src: Reg16::HL,
                }) = &lines[k2].item
            {
                let mut pop_idx = None;
                let mut mid_ok = true;
                let mut hl_written = RegSet::NONE;
                let mut steps = 0usize;
                let mut cur = k2 + 1;
                while cur < fn_e && steps <= 6 {
                    if lines[cur].inline_asm || lines[cur].is_barrier() {
                        mid_ok = false;
                        break;
                    }
                    match &kinds[cur] {
                        RuleKind::EmptyOrComment => {
                            cur += 1;
                            continue;
                        }
                        RuleKind::Label(_) | RuleKind::Directive => {
                            mid_ok = false;
                            break;
                        }
                        RuleKind::Inst {
                            inst: LirInst::Pop(Reg16::DE),
                            ..
                        } => {
                            pop_idx = Some(cur);
                            break;
                        }
                        RuleKind::Inst { inst, .. } => {
                            steps += 1;
                            let eff = inst.effects();
                            if eff.is_reg_opaque()
                                || eff.flow != ControlFlow::Next
                                || eff.reads.intersects(de_mask)
                                || eff.writes.intersects(de_mask)
                                || matches!(inst, LirInst::Push(_) | LirInst::Pop(_))
                            {
                                mid_ok = false;
                                break;
                            }
                            let unread_hl = hl_mask.without(hl_written);
                            if eff.reads.intersects(unread_hl) {
                                mid_ok = false;
                                break;
                            }
                            if eff.writes.intersects(RegSet::r8(Reg8::H)) {
                                hl_written |= RegSet::r8(Reg8::H);
                            }
                            if eff.writes.intersects(RegSet::r8(Reg8::L)) {
                                hl_written |= RegSet::r8(Reg8::L);
                            }
                            cur += 1;
                        }
                    }
                }
                if mid_ok
                    && let Some(pop_i) = pop_idx
                    && (hl_written == hl_mask
                        || is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            pop_i + 1,
                            hl_mask.without(hl_written),
                            FlagSet::NONE,
                        ))
                {
                    pass1.push(LirLine::from(LirInst::St16Mem {
                        addr: m_sym.clone(),
                        src: Reg16::DE,
                    }));
                    for line in &lines[(k2 + 1)..pop_i] {
                        pass1.push(line.clone());
                    }
                    i = pop_i + 1;
                    continue;
                }
            }
            pass1.push(lines[i].clone());
            i += 1;
        }
    }

    // Sub-pass 2b: Forward `ld (m), de` along straight-line fallthrough and single-predecessor
    // conditional-branch targets while `DE` is unmodified, then delete dead `ld (m), de`.
    let kinds2: Vec<RuleKind> = pass1.iter().map(rule_view).collect();
    let fn_spans2 = collect_fn_spans(&pass1, &kinds2);
    let mut out = LineBuffer::with_capacity(pass1.len());

    for (fn_s, fn_e) in fn_spans2 {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        let mut label_in_deg: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds2.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
                // Count fallthrough predecessor if previous instruction can fall through.
                let falls_in = (fn_s..idx)
                    .rev()
                    .find(|&p| !matches!(&kinds2[p], RuleKind::EmptyOrComment))
                    .is_some_and(|p| match &kinds2[p] {
                        RuleKind::Inst { inst, .. } => !matches!(
                            inst,
                            LirInst::Jr { cond: None, .. }
                                | LirInst::Jp { cond: None, .. }
                                | LirInst::Ret(None)
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::JpInd(_)
                                | LirInst::Halt
                        ),
                        _ => true,
                    });
                if falls_in {
                    *label_in_deg.entry(lbl.as_str()).or_default() += 1;
                }
            }
        }
        for kind in &kinds2[fn_s..fn_e] {
            if let RuleKind::Inst { inst, .. } = kind
                && let Some(t) = match inst {
                    LirInst::Jr { target, .. }
                    | LirInst::Jp { target, .. }
                    | LirInst::Djnz(target) => Some(target.as_str()),
                    _ => None,
                }
            {
                *label_in_deg.entry(t).or_default() += 1;
            }
        }

        let mut replace_line: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut delete_idxs: HashSet<usize> = HashSet::new();

        for i in fn_s..fn_e {
            if pass1[i].inline_asm || pass1[i].is_barrier() {
                continue;
            }
            let LirItem::Inst(LirInst::St16Mem {
                addr: m_sym,
                src: Reg16::DE,
            }) = &pass1[i].item
            else {
                continue;
            };
            if !is_aun_ram_sym(m_sym) {
                continue;
            }
            // Only rewrite when `m_sym` is stored solely at `i` (no other stores/addr-taken in fn).
            let other_write_or_addr = (fn_s..fn_e).any(|k| {
                if k == i {
                    return false;
                }
                match &pass1[k].item {
                    LirItem::Inst(
                        LirInst::St16Mem { .. }
                        | LirInst::StMem8 { .. }
                        | LirInst::Ld16Imm { .. }
                        | LirInst::Raw(_),
                    ) => sym_overlaps_range(&pass1[k], m_sym, 2),
                    _ => false,
                }
            });
            if other_write_or_addr {
                continue;
            }

            // Walk forward from `i + 1` (and into single-predecessor branch targets while `DE`
            // is untouched), forwarding reloads of `m_sym`.
            let mut work: Vec<usize> = vec![i + 1];
            let mut visited: HashSet<usize> = HashSet::new();
            let mut forwarded_sites: HashSet<usize> = HashSet::new();

            while let Some(mut cur) = work.pop() {
                while cur < fn_e {
                    if !visited.insert(cur) {
                        break;
                    }
                    if pass1[cur].inline_asm || pass1[cur].is_barrier() {
                        break;
                    }
                    match &kinds2[cur] {
                        RuleKind::EmptyOrComment => {
                            cur += 1;
                            continue;
                        }
                        RuleKind::Label(lbl) => {
                            if label_in_deg.get(lbl.as_str()).copied().unwrap_or(2) != 1 {
                                break;
                            }
                            cur += 1;
                            continue;
                        }
                        RuleKind::Directive => break,
                        RuleKind::Inst { inst, .. } => {
                            if let LirInst::Ld16Mem {
                                dst: Reg16::BC,
                                addr,
                            } = inst
                                && addr == m_sym
                            {
                                replace_line.insert(
                                    cur,
                                    vec![
                                        LirLine::from(LirInst::Ld8 {
                                            dst: Reg8::B,
                                            src: Op8::Reg(Reg8::D),
                                        }),
                                        LirLine::from(LirInst::Ld8 {
                                            dst: Reg8::C,
                                            src: Op8::Reg(Reg8::E),
                                        }),
                                    ],
                                );
                                forwarded_sites.insert(cur);
                                cur += 1;
                                continue;
                            }
                            if let LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr,
                            } = inst
                                && addr == m_sym
                                && let Some(next_i) = next_code_in_bb(&kinds2, cur + 1, fn_e)
                                && !pass1[next_i].inline_asm
                                && !pass1[next_i].is_barrier()
                                && let LirItem::Inst(LirInst::St16Mem {
                                    addr: dst_m,
                                    src: Reg16::HL,
                                }) = &pass1[next_i].item
                                && dst_m != m_sym
                                && is_dead_at(
                                    &pass1,
                                    &kinds2,
                                    fn_e,
                                    &label_pos,
                                    next_i + 1,
                                    hl_mask,
                                    FlagSet::NONE,
                                )
                            {
                                delete_idxs.insert(cur);
                                replace_line.insert(
                                    next_i,
                                    vec![LirLine::from(LirInst::St16Mem {
                                        addr: dst_m.clone(),
                                        src: Reg16::DE,
                                    })],
                                );
                                forwarded_sites.insert(cur);
                                cur = next_i + 1;
                                continue;
                            }
                            if let LirInst::Jr {
                                cond: Some(_),
                                target,
                            }
                            | LirInst::Jp {
                                cond: Some(_),
                                target,
                            } = inst
                            {
                                if label_in_deg.get(target.as_str()).copied().unwrap_or(2) == 1
                                    && let Some(&tp) = label_pos.get(target.as_str())
                                {
                                    work.push(tp + 1);
                                }
                                cur += 1;
                                continue;
                            }
                            let eff = inst.effects();
                            if eff.is_reg_opaque()
                                || eff.flow != ControlFlow::Next
                                || eff.writes.intersects(de_mask)
                            {
                                break;
                            }
                            cur += 1;
                        }
                    }
                }
            }

            if !forwarded_sites.is_empty() {
                let any_remaining_ref = (fn_s..fn_e).any(|k| {
                    k != i
                        && !forwarded_sites.contains(&k)
                        && sym_overlaps_range(&pass1[k], m_sym, 2)
                });
                if !any_remaining_ref {
                    delete_idxs.insert(i);
                }
            }
        }

        for (i, line) in pass1.iter().enumerate().take(fn_e).skip(fn_s) {
            if delete_idxs.contains(&i) {
                continue;
            }
            if let Some(repl) = replace_line.get(&i) {
                out.extend_from_slice(repl);
            } else {
                out.push(line.clone());
            }
        }
    }

    out
}

/// #950 Case 3: Reorder adjacent disjoint non-volatile `(ix/iy + d)` word stores when `HL`
/// already holds the second store's RAM slot value (`ld (m_b), hl; ld hl, (m_a); ld (ix+d1), l;
/// ld (ix+d1+1), h; ld hl, (m_b); ld (ix+d2), l; ld (ix+d2+1), h`), then eliminate redundant
/// same-BB `ld hl, (m)` reloads and dead `ld (m_b), hl` spills.
fn fold_immediate_hl_spill_reload_pairs(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut step1 = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);

    let match_idx_word_store = |lines: &[LirLine],
                                kinds: &[RuleKind],
                                start_idx: usize,
                                end: usize|
     -> Option<(usize, usize, crate::lir::IndexReg, i8, i8)> {
        if lines[start_idx].inline_asm || lines[start_idx].is_barrier() {
            return None;
        }
        let LirItem::Inst(LirInst::LdInd8 {
            reg: r1,
            disp: d1,
            src: Op8::Reg(s1),
        }) = &lines[start_idx].item
        else {
            return None;
        };
        if !matches!(s1, Reg8::L | Reg8::H) {
            return None;
        }
        let k2 = next_code_in_bb(kinds, start_idx + 1, end)?;
        if lines[k2].inline_asm || lines[k2].is_barrier() {
            return None;
        }
        let LirItem::Inst(LirInst::LdInd8 {
            reg: r2,
            disp: d2,
            src: Op8::Reg(s2),
        }) = &lines[k2].item
        else {
            return None;
        };
        if r1 != r2 || s1 == s2 || !matches!(s2, Reg8::L | Reg8::H) {
            return None;
        }
        Some((start_idx, k2, *r1, *d1, *d2))
    };

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut in_volatile = false;
        let mut i = fn_s;
        while i < fn_e {
            match lines[i].annotations.region {
                Some(LirRegion::VolatileBegin) => in_volatile = true,
                Some(LirRegion::VolatileEnd) => in_volatile = false,
                _ => {}
            }
            if !in_volatile
                && !lines[i].inline_asm
                && !lines[i].is_barrier()
                && let LirItem::Inst(LirInst::St16Mem {
                    addr: m_b,
                    src: Reg16::HL,
                }) = &lines[i].item
                && is_aun_ram_sym(m_b)
                && let Some(ld_a) = next_code_in_bb(&kinds, i + 1, fn_e)
                && let LirItem::Inst(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr: m_a,
                }) = &lines[ld_a].item
                && is_aun_ram_sym(m_a)
                && m_a != m_b
                && let Some(st_a1_s) = next_code_in_bb(&kinds, ld_a + 1, fn_e)
                && let Some((st_a1, st_a2, reg_a, da1, da2)) =
                    match_idx_word_store(lines, &kinds, st_a1_s, fn_e)
                && let Some(ld_b) = next_code_in_bb(&kinds, st_a2 + 1, fn_e)
                && matches!(
                    &lines[ld_b].item,
                    LirItem::Inst(LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    }) if addr == m_b
                )
                && let Some(st_b1_s) = next_code_in_bb(&kinds, ld_b + 1, fn_e)
                && let Some((st_b1, st_b2, reg_b, db1, db2)) =
                    match_idx_word_store(lines, &kinds, st_b1_s, fn_e)
                && reg_a == reg_b
                && da1 != db1
                && da1 != db2
                && da2 != db1
                && da2 != db2
                && !((i + 1)..=st_b2).any(|k| {
                    matches!(
                        lines[k].annotations.region,
                        Some(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
                    )
                })
            {
                // Valid if the next instruction reloads `m_a` into `HL` (which will become redundant!)
                // OR `HL` is dead immediately after `st_b2`.
                let next_reloads_a = next_code_in_bb(&kinds, st_b2 + 1, fn_e).is_some_and(|nk| {
                    matches!(
                        &lines[nk].item,
                        LirItem::Inst(LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr,
                        }) if addr == m_a
                    )
                });
                let hl_dead_after = next_reloads_a
                    || is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        st_b2 + 1,
                        hl_mask,
                        FlagSet::NONE,
                    );
                if hl_dead_after {
                    let sym_addr_taken = |sym: &SymExpr| {
                        (fn_s..fn_e).any(|k| {
                            matches!(
                                &lines[k].item,
                                LirItem::Inst(LirInst::Ld16Imm { .. } | LirInst::Raw(_))
                            ) && sym_overlaps_range(&lines[k], sym, 2)
                        })
                    };
                    if sym_addr_taken(m_a) || sym_addr_taken(m_b) {
                        step1.push(lines[i].clone());
                        i += 1;
                        continue;
                    }
                    let mb_used_elsewhere = (fn_s..fn_e)
                        .any(|k| k != i && k != ld_b && sym_overlaps_range(&lines[k], m_b, 2));
                    let mb_is_priv =
                        super::is_private_ram_span(m_b, 2, uchiguri_base, priv_ranges, None);
                    if mb_used_elsewhere || !mb_is_priv {
                        step1.push(lines[i].clone());
                    }
                    // Store `m_b` first directly from `HL` (omitting `ld hl, (m_b)`!), then load and store `m_a`.
                    step1.push(lines[st_b1].clone());
                    step1.push(lines[st_b2].clone());
                    step1.push(lines[ld_a].clone());
                    step1.push(lines[st_a1].clone());
                    step1.push(lines[st_a2].clone());
                    i = st_b2 + 1;
                    continue;
                }
            }
            step1.push(lines[i].clone());
            i += 1;
        }
    }

    // Intra-BB redundant `ld hl, (m)` elimination: if `HL` already holds private `m` (from an
    // earlier `ld hl, (m)` or `ld (m), hl` in the same BB with no intervening `HL` or `m` write),
    // drop the redundant reload.
    let kinds2: Vec<RuleKind> = step1.iter().map(rule_view).collect();
    let fn_spans2 = collect_fn_spans(&step1, &kinds2);
    let mut out = LineBuffer::with_capacity(step1.len());

    for (fn_s, fn_e) in fn_spans2 {
        let fn_name = match &kinds2[fn_s] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut hl_holds: Option<SymExpr> = None;
        for (idx, line) in step1.iter().enumerate().take(fn_e).skip(fn_s) {
            if line.inline_asm || line.is_barrier() {
                hl_holds = None;
                out.push(line.clone());
                continue;
            }
            match &kinds2[idx] {
                RuleKind::EmptyOrComment => {
                    out.push(line.clone());
                }
                RuleKind::Label(_) | RuleKind::Directive => {
                    hl_holds = None;
                    out.push(line.clone());
                }
                RuleKind::Inst { inst, .. } => {
                    if let LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    } = inst
                        && is_aun_ram_sym(addr)
                    {
                        if hl_holds.as_ref() == Some(addr) {
                            continue;
                        }
                        hl_holds = Some(addr.clone());
                        out.push(line.clone());
                        continue;
                    }
                    if let LirInst::St16Mem {
                        addr,
                        src: Reg16::HL,
                    } = inst
                        && is_aun_ram_sym(addr)
                    {
                        hl_holds = Some(addr.clone());
                        out.push(line.clone());
                        continue;
                    }
                    let eff = inst.effects();
                    if eff.is_reg_opaque()
                        || eff.flow != ControlFlow::Next
                        || eff.writes.intersects(hl_mask)
                    {
                        hl_holds = None;
                    } else if let Some(ref sym) = hl_holds {
                        let writes_mem = eff.memory.iter().flatten().any(|m| {
                            matches!(
                                m.kind,
                                crate::lir::MemoryKind::Write | crate::lir::MemoryKind::ReadWrite
                            )
                        });
                        if writes_mem {
                            let indirect_write = eff.memory.iter().flatten().any(|m| {
                                matches!(
                                    m.kind,
                                    crate::lir::MemoryKind::Write
                                        | crate::lir::MemoryKind::ReadWrite
                                ) && !matches!(
                                    m.address,
                                    crate::lir::MemoryAddress::Fixed(_)
                                        | crate::lir::MemoryAddress::Indirect {
                                            base: Reg16::SP,
                                            ..
                                        }
                                )
                            });
                            let is_priv = super::is_private_ram_span(
                                sym,
                                2,
                                uchiguri_base,
                                priv_ranges,
                                None,
                            );
                            if super::line_overlaps_ram_span(line, sym, 2, uchiguri_base)
                                || (indirect_write
                                    && (!is_priv
                                        || matches!(
                                            inst,
                                            LirInst::StHlInd8 { .. } | LirInst::StInd16A(_)
                                        )
                                        || (fn_s..fn_e).any(|k| {
                                            matches!(
                                                &step1[k].item,
                                                LirItem::Inst(
                                                    LirInst::Ld16Imm { .. } | LirInst::Raw(_)
                                                )
                                            ) && sym_overlaps_range(&step1[k], sym, 2)
                                        })))
                            {
                                hl_holds = None;
                            }
                        }
                    }
                    out.push(line.clone());
                }
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_lines(src: &str) -> Vec<LirLine> {
        src.lines().map(LirLine::from).collect()
    }

    fn format_lines(lines: &[LirLine]) -> String {
        lines
            .iter()
            .map(LirLine::render_zilog)
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn issue950_eliminates_dead_a_e_swap_ram_roundtrip() {
        let asm = "\
__aun_ram = 0xE000
save_draw_2x5:
    ld (__aun_ram + 10), a
    ld a, c
    ld (__aun_ram + 12), a
    ld a, e
    ld (__aun_ram + 11), a
    ld a, (__aun_ram + 10)
    ld e, a
    ld a, (__aun_ram + 11)
    call gvram_off_lut ; @uses=a,e
    ret ; @live=h,l
";
        let lines = parse_lines(asm);
        let priv_1 = HashMap::from([("save_draw_2x5".to_string(), vec![(0xE000, 0xE020)])]);
        let out = eliminate_ram_roundtrips_with_priv(&lines, &priv_1, &HashSet::new());
        let got = format_lines(&out);
        assert!(
            !got.contains("__aun_ram + 10") && !got.contains("__aun_ram + 11"),
            "issue #950 Case 1: dead swap RAM slots must be eliminated:\n{got}"
        );
        assert!(
            got.contains("ld d, a\n    ld a, c\n    ld (__aun_ram + 12), a\n    ld a, e\n    ld e, d\n    call gvram_off_lut"),
            "issue #950 Case 1: expected register swap via D:\n{got}"
        );

        // #950 reopen: real sites with (1) a later `ldi` block and callee summary for
        // `gvram_off_lut`, and (2) intervening `ld a, d; ld (m), a; push iy` between
        // `ld (m2), a` and `ld a, (m1)`.
        let asm_reopen = "\
__aun_ram = 0xE000
gvram_off_lut:
    ld l, e
    ld h, 0x00
    ld d, 0x00
    add hl, de
    ret ; @live=h,l
_gfx_save_draw_2x5:
    ld (__aun_ram + 1199), a
    ld a, c
    ld (__aun_ram + 1201), a
    ld a, e
    ld (__aun_ram + 1200), a
    ld a, (__aun_ram + 1199)
    ld e, a
    ld a, (__aun_ram + 1200)
    call gvram_off_lut ; @uses=a,e
    push bc
; @aun:asm_begin @uses=h,l,d,e @clobbers=a,b,c,d,e,h,l
    ld bc, 0x0050
    ldi
    ldi
; @aun:asm_end
    pop bc
    ret ; @live=
_gfx_blit_1x5_pair_alu:
    push ix
    ld (__aun_ram + 1178), bc
    ld (__aun_ram + 1176), a
    ld a, e
    ld (__aun_ram + 1177), a
    ld a, d
    ld (__aun_ram + 1180), a
    push iy
    ld a, (__aun_ram + 1176)
    ld e, a
    ld a, (__aun_ram + 1177)
    call gvram_off_lut ; @uses=a,e
    pop iy
    pop ix
    ret ; @live=
";
        let lines_r = parse_lines(asm_reopen);
        let priv_r = HashMap::from([
            ("_gfx_save_draw_2x5".to_string(), vec![(0xE000, 0xE800)]),
            ("_gfx_blit_1x5_pair_alu".to_string(), vec![(0xE000, 0xE800)]),
        ]);
        let summaries = super::super::context::compute_module_callee_summaries(&lines_r, &priv_r);
        let out_r = super::super::context::with_module_callee_summaries(summaries, || {
            eliminate_ram_roundtrips_with_priv(&lines_r, &priv_r, &HashSet::new())
        });
        let got_r = format_lines(&out_r);
        assert!(
            !got_r.contains("__aun_ram + 1199")
                && !got_r.contains("__aun_ram + 1200")
                && !got_r.contains("__aun_ram + 1176")
                && !got_r.contains("__aun_ram + 1177"),
            "issue #950 reopen: expected both _gfx_save_draw_2x5 and _gfx_blit_1x5_pair_alu RAM swaps eliminated:\n{got_r}"
        );
        assert!(
            got_r.contains("ld h, a\n    ld a, d\n    ld (__aun_ram + 1180), a\n    push iy\n    ld a, e\n    ld e, h\n    call gvram_off_lut"),
            "issue #950 reopen: expected _gfx_blit_1x5_pair_alu swap via H across gap2:\n{got_r}"
        );

        // #950 reopen 2/3:
        // (1) `_gfx_save_draw_2x5` after `walk_ram_arg_loads_via_hl`, where uchiguri later
        //     overwrites `(__aun_ram + 1199)` as a 16-bit word (`ld (__aun_ram + 1199), hl`).
        // (2) `Game__Play___gfx_blit_1x5_pair_alu` where uchiguri overwrites `(__aun_ram + 1176)`
        //     as a 16-bit word right after `call gvram_off_lut`, covering byte `1177`.
        let asm_reopen2 = "\
__aun_ram = 0xE000
gvram_off_lut:
    ld l, e
    ld h, 0x00
    ld d, 0x00
    add hl, de
    ret ; @live=h,l
_gfx_save_draw_2x5_walk:
    ld hl, __aun_ram + 1199
    ld (hl), a
    inc hl
    inc hl
    ld (hl), c
    dec hl
    ld (hl), e
    dec hl
    ld e, (hl)
    inc hl
    ld a, (hl)
    call gvram_off_lut ; @uses=a,e
    ld (__aun_ram + 1199), hl
    ld hl, (__aun_ram + 1199)
    jp __aun_bank_exit_HighWindow_ei_d0
_gfx_blit_1x5_pair_alu_half:
    ld (__aun_ram + 1178), bc
    ld h, a
    ld a, e
    ld (__aun_ram + 1177), a
    ld a, d
    ld (__aun_ram + 1180), a
    ld e, h
    ld a, (__aun_ram + 1177)
    call gvram_off_lut ; @uses=a,e
    ld (__aun_ram + 1176), hl
    ld hl, (__aun_ram + 1176)
    jp __aun_bank_exit_HighWindow_ei_d0
";
        let lines_r2 = parse_lines(asm_reopen2);
        let mut priv_r2: HashMap<String, Vec<(u16, u16)>> = HashMap::new();
        priv_r2.insert(
            "_gfx_save_draw_2x5_walk".to_string(),
            vec![(0xE000, 0xE800)],
        );
        priv_r2.insert(
            "_gfx_blit_1x5_pair_alu_half".to_string(),
            vec![(0xE000, 0xE800)],
        );
        let summaries2 =
            super::super::context::compute_module_callee_summaries(&lines_r2, &priv_r2);
        let out_r2 = super::super::context::with_module_callee_summaries(summaries2, || {
            eliminate_ram_roundtrips_with_priv(&lines_r2, &priv_r2, &HashSet::new())
        });
        let got_r2 = format_lines(&out_r2);
        assert!(
            !got_r2.contains("ld hl, __aun_ram + 1199")
                && !got_r2.contains("__aun_ram + 1177")
                && got_r2.contains("ld (__aun_ram + 1201), a"),
            "issue #950 reopen 2/3: expected HL-walk swap and single dead byte roundtrip eliminated despite later 16-bit reuse:\n{got_r2}"
        );
        assert!(
            got_r2.contains("ld h, a\n    ld l, e\n    ld a, d\n    ld (__aun_ram + 1180), a\n    ld e, h\n    ld a, l\n    call gvram_off_lut"),
            "issue #950 reopen 2/3: expected _gfx_blit_1x5_pair_alu to use L for E:\n{got_r2}"
        );

        // Regression guard: `ld ix, __aun_ram + 6` + `add a, (ix - 1)` reads `__aun_ram + 5`,
        // so `ld (__aun_ram + 5), a; ...; ld a, (__aun_ram + 5)` must NOT be eliminated.
        let asm_ix_neg = "\
__aun_ram = 0xE000
bresenham_ix_neg:
    ld a, c
    ld (__aun_ram + 5), a
    ld a, b
    ld (__aun_ram + 6), a
    ld a, (__aun_ram + 5)
    push ix
    ld ix, __aun_ram + 6
    add a, (ix - 1)
    pop ix
    ret ; @live=a
";
        let lines_ix = parse_lines(asm_ix_neg);
        let priv_ix = HashMap::from([("bresenham_ix_neg".to_string(), vec![(0xE000, 0xE020)])]);
        let out_ix = eliminate_ram_roundtrips_with_priv(&lines_ix, &priv_ix, &HashSet::new());
        let got_ix = format_lines(&out_ix);
        assert!(
            got_ix.contains("ld (__aun_ram + 5), a"),
            "issue #950 soundness: must preserve __aun_ram + 5 when ld ix, __aun_ram + 6 is in function:\n{got_ix}"
        );
    }

    #[test]
    fn issue950_collapses_push_ex_store_de_and_forwards_across_diamond() {
        let asm = "\
oct_dist_bb6:
    push de
    ex de, hl
    ld (__aun_ram + 146), hl
    ld h, b
    ld l, c
    pop de
    or a
    sbc hl, de
    jr c, oct_dist_bb7
    ld h, b
    ld l, c
    ld (__aun_ram + 148), hl
    ld bc, (__aun_ram + 146)
    jr oct_dist_bb9
oct_dist_bb7:
    ld hl, (__aun_ram + 146)
    ld (__aun_ram + 148), hl
oct_dist_bb9:
    ld l, c
    ld h, b
    srl h
    rr l
    ex de, hl
    ld hl, (__aun_ram + 148)
    add hl, de
    ret ; @live=h,l
";
        let lines = parse_lines(asm);
        let out = eliminate_ram_roundtrips(&lines, &HashSet::new());
        let got = format_lines(&out);
        assert!(
            !got.contains("push de") && !got.contains("pop de") && !got.contains("__aun_ram + 146"),
            "issue #950 Case 2: push/ex/store/pop and __aun_ram + 146 roundtrips must be eliminated:\n{got}"
        );
        assert!(
            got.contains("ld b, d\n    ld c, e")
                && got.contains("oct_dist_bb7:\n    ld (__aun_ram + 148), de"),
            "issue #950 Case 2: expected DE forwarded into BC and (__aun_ram + 148):\n{got}"
        );
    }

    #[test]
    fn issue950_eliminates_immediate_hl_spill_reload_pairs_in_shuriken() {
        let asm = "\
__aun_ram = 0xE000
step_shuriken:
    ld hl, (__aun_ram + 2)
    ld e, (ix + 5)
    ld d, (ix + 6)
    add hl, de
    ld (__aun_ram + 6), hl
    ld hl, (__aun_ram + 4)
    ld e, (ix + 7)
    ld d, (ix + 8)
    add hl, de
    ld (__aun_ram + 8), hl
    ld hl, (__aun_ram + 6)
    ld (ix + 1), l
    ld (ix + 2), h
    ld hl, (__aun_ram + 8)
    ld (ix + 3), l
    ld (ix + 4), h
    ld hl, (__aun_ram + 6)
    bit 7, h
    ret ; @live=
";
        let lines = parse_lines(asm);
        let priv_s = HashMap::from([("step_shuriken".to_string(), vec![(0xE000, 0xE020)])]);
        let out = eliminate_ram_roundtrips_with_priv(&lines, &priv_s, &HashSet::new());
        let got = format_lines(&out);
        assert!(
            !got.contains("__aun_ram + 8"),
            "issue #950 Case 3: dead ny spill and reload (__aun_ram + 8) must be eliminated:\n{got}"
        );
        assert_eq!(
            got.matches("ld hl, (__aun_ram + 6)").count(),
            1,
            "issue #950 Case 3: redundant 2nd reload of nx before bit 7, h must be eliminated:\n{got}"
        );
        assert!(
            got.contains("ld (ix + 3), l\n    ld (ix + 4), h\n    ld hl, (__aun_ram + 6)\n    ld (ix + 1), l\n    ld (ix + 2), h\n    bit 7, h"),
            "issue #950 Case 3: expected reordered stores with zero extra reloads:\n{got}"
        );
    }

    #[test]
    fn non_private_ram_stores_and_indirect_writes_are_preserved() {
        // Non-private global byte stores must never be treated as dead by `is_ram_byte_dead_after`.
        let asm_swap = "\
__aun_ram = 0xE000
save_global:
    ld (__aun_ram + 10), a
    ld a, c
    ld (__aun_ram + 12), a
    ld a, e
    ld (__aun_ram + 11), a
    ld a, (__aun_ram + 10)
    ld e, a
    ld a, (__aun_ram + 11)
    call gvram_off_lut ; @uses=a,e
    ret ; @live=h,l
";
        let lines_swap = parse_lines(asm_swap);
        let out_swap = eliminate_ram_roundtrips(&lines_swap, &HashSet::new());
        let got_swap = format_lines(&out_swap);
        assert!(
            got_swap.contains("ld (__aun_ram + 10), a")
                && got_swap.contains("ld (__aun_ram + 11), a"),
            "non-private global byte stores must not be deleted:\n{got_swap}"
        );

        // Indirect `(ix + d)` store must invalidate `hl_holds` for non-private `__aun_ram` slots.
        let asm_ind = "\
__aun_ram = 0xE000
global_ix_alias:
    ld hl, (__aun_ram + 6)
    ld (ix + 1), l
    ld (ix + 2), h
    ld hl, (__aun_ram + 6)
    ret ; @live=h,l
";
        let lines_ind = parse_lines(asm_ind);
        let out_ind = eliminate_ram_roundtrips(&lines_ind, &HashSet::new());
        let got_ind = format_lines(&out_ind);
        assert_eq!(
            got_ind.matches("ld hl, (__aun_ram + 6)").count(),
            2,
            "indirect indexed store must invalidate cached reload of non-private slot:\n{got_ind}"
        );
    }
}
