//! Promote the hottest private 16-bit RAM spill slot in `#[requires(di)]` leaf functions
//! into the Z80 shadow register `HL'` via `EXX` (#827).
//!
//! Because `#[requires(di)]` functions execute with interrupts disabled and leaf functions
//! never invoke other functions (which might themselves use `EXX`), the shadow register bank
//! `(BC', DE', HL')` is completely unobservable to both callers and ISRs.
//!
//! For a candidate private 16-bit RAM slot `M` (touched only via 16-bit `ld hl, (M)` /
//! `ld (M), hl`, never byte-wise or via address-of):
//! - `ld hl, IMM; ld (M), hl` (with main `HL` dead after) -> `exx; ld hl, IMM; exx`
//! - `ld hl, (M); <shadow-safe body>; ld (M), hl` (with main `HL` dead after) -> `exx; <body>; exx`
//! - `ld hl, (M); <shadow-safe read-only body>` (with main `HL` dead after) -> `exx; <body>; exx`
//!
//! Every `exx` is paired in straight-line code with no branches or calls inside, preserving
//! main `BC`, `DE`, `HL` across the shadow window while eliminating 3-byte / 16-T RAM spills
//! on every loop iteration.

use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{ControlFlow, FlagSet, LirInst, LirItem, LirLine, Reg16, RegSet, SymExpr};
use std::collections::{HashMap, HashSet};

fn resolve_ram_addr(addr: &SymExpr, aun_ram_base: Option<u16>) -> Option<u16> {
    match addr {
        SymExpr::Addr(a) => Some(*a),
        SymExpr::Sym(s) if s == "__aun_ram" => aun_ram_base,
        SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
            aun_ram_base.map(|b| b.wrapping_add(*off as u16))
        }
        _ => None,
    }
}

fn is_private_word_addr(
    addr: &SymExpr,
    aun_ram_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
    sb_range: Option<(u16, u16)>,
) -> Option<u16> {
    let a = resolve_ram_addr(addr, aun_ram_base)?;
    let in_priv = priv_ranges
        .iter()
        .any(|&(lo, hi)| a >= lo && a.saturating_add(1) < hi)
        || sb_range.is_some_and(|(lo, hi)| a >= lo && a.saturating_add(1) < hi);
    in_priv.then_some(a)
}

fn inst_touches_word(inst: &LirInst, word_addr: u16, aun_ram_base: Option<u16>) -> bool {
    let overlaps = |addr: &SymExpr, width: i32| -> bool {
        if let Some(a) = resolve_ram_addr(addr, aun_ram_base) {
            let a0 = i32::from(a);
            let b0 = i32::from(word_addr);
            a0 < b0 + 2 && b0 < a0 + width
        } else {
            false
        }
    };
    match inst {
        LirInst::LdMem8 { addr, .. } | LirInst::StMem8 { addr, .. } => overlaps(addr, 1),
        LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } => overlaps(addr, 2),
        LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. } => {
            if let Some(a) = resolve_ram_addr(val, aun_ram_base) {
                let a0 = i32::from(a);
                let b0 = i32::from(word_addr);
                a0 - 128 < b0 + 2 && b0 < a0 + 128
            } else {
                false
            }
        }
        LirInst::Raw(_) => true,
        _ => false,
    }
}

/// Checks whether a straight-line slice of instructions can execute inside `exx ... exx`
/// with `HL'` holding the slot value.
///
/// Inside `exx ... exx`, `BC`/`DE`/`HL` refer to the shadow bank (`BC'`/`DE'`/`HL'`), while
/// `A`, `F`, `IX`, `IY`, `SP`, and memory are shared with the main bank. Therefore an
/// instruction is shadow-safe if it has sequential control flow, does not touch `SP`, and
/// does not read `BC` or `DE` before writing them inside the same shadow window (e.g.
/// `ld de, 80; add hl, de` is shadow-safe because `DE'` is freshly loaded from an immediate!).
fn body_is_shadow_safe(
    lines: &[LirLine],
    idxs: &[usize],
    word_addr: u16,
    aun_ram_base: Option<u16>,
) -> Option<RegSet> {
    let mut written_shadow = RegSet::r16(Reg16::HL);
    let mut written_bc_de = RegSet::NONE;
    let bc_de = RegSet::r16(Reg16::BC) | RegSet::r16(Reg16::DE);
    for &idx in idxs {
        let LirItem::Inst(inst) = &lines[idx].item else {
            return None;
        };
        if inst_touches_word(inst, word_addr, aun_ram_base) {
            return None;
        }
        let eff = inst.effects();
        if eff.is_reg_opaque()
            || eff.flow != ControlFlow::Next
            || eff.stack != crate::lir::StackEffect::Adjust(0)
        {
            return None;
        }
        // Reject any read of `BC`/`DE` that was not defined inside this shadow window.
        if eff.reads.without(written_shadow).intersects(bc_de) {
            return None;
        }
        for r in [
            crate::lir::Reg8::B,
            crate::lir::Reg8::C,
            crate::lir::Reg8::D,
            crate::lir::Reg8::E,
        ] {
            let rm = RegSet::r8(r);
            if eff.writes.intersects(rm) {
                written_shadow |= rm;
                written_bc_de |= rm;
            }
        }
    }
    Some(written_bc_de)
}

/// Collects Z80 symbols of `#[requires(di)]` non-ISR leaf functions without inline asm.
pub(crate) fn build_di_leaf_fns(
    program: &aun_ir::IrProgram,
    analysis: &crate::analysis::ProgramAnalysis,
) -> HashSet<String> {
    let mut out = HashSet::new();
    for (i, f) in program.functions.iter().enumerate() {
        if f.requires_di
            && f.interrupt_source.is_none()
            && !f.is_test
            && !f.blocks.is_empty()
            && analysis
                .fns
                .get(i)
                .is_some_and(|fa| fa.is_leaf && !fa.has_inline_asm)
        {
            out.insert(crate::analysis::z80_sym(&f.name));
        }
    }
    out
}

/// Promotes the single hottest eligible private 16-bit RAM spill slot to `HL'` via `EXX`
/// inside each function in `di_leaf_fns`, preserving line annotations on `ret`.
pub(crate) fn promote_di_leaf_spills_to_exx(
    asm: crate::lir::LirEmission,
    di_leaf_fns: &HashSet<String>,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> crate::lir::LirEmission {
    if di_leaf_fns.is_empty() {
        return asm;
    }
    let mut lines: Vec<LirLine> = asm.lines().to_vec();
    let aun_ram_base: Option<u16> = lines.iter().find_map(|l| match &l.item {
        LirItem::Equ(name, val) if name == "__aun_ram" => Some(*val),
        _ => None,
    });
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let spans = collect_fn_spans(&lines, &kinds);

    let mut any_changed = false;
    let mut all_edits: Vec<(usize, usize, Vec<LirLine>)> = Vec::new();

    for &(start, end) in &spans {
        let LirItem::Label(ref fn_name) = lines[start].item else {
            continue;
        };
        if !di_leaf_fns.contains(fn_name) {
            continue;
        }
        // Double-check the lowered function body has no calls, `ei`, `exx`, or raw asm.
        let body_safe = (start..end).all(|k| match &lines[k].item {
            LirItem::Inst(inst) => !matches!(
                inst,
                LirInst::Call { .. }
                    | LirInst::Ei
                    | LirInst::ExAf
                    | LirInst::Exx
                    | LirInst::JpInd(_)
                    | LirInst::Raw(_)
            ),
            _ => true,
        });
        if !body_safe {
            continue;
        }

        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let sb_range = fn_sb_ranges.get(fn_name).copied();

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // Collect all private 16-bit candidate addresses touched by `Ld16Mem(HL, M)` / `St16Mem(M, HL)`.
        let mut candidate_counts: HashMap<u16, usize> = HashMap::new();
        let mut disqualified: HashSet<u16> = HashSet::new();
        for line in lines.iter().take(end).skip(start) {
            let LirItem::Inst(inst) = &line.item else {
                continue;
            };
            match inst {
                LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr,
                }
                | LirInst::St16Mem {
                    addr,
                    src: Reg16::HL,
                } if is_private_word_addr(addr, aun_ram_base, priv_ranges, sb_range).is_some() => {
                    if let Some(a) = resolve_ram_addr(addr, aun_ram_base) {
                        *candidate_counts.entry(a).or_insert(0) += 1;
                    }
                }
                LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } => {
                    if let Some(a) = resolve_ram_addr(addr, aun_ram_base) {
                        disqualified.insert(a);
                        disqualified.insert(a.wrapping_sub(1));
                        disqualified.insert(a.wrapping_add(1));
                    }
                }
                LirInst::LdMem8 { addr, .. } | LirInst::StMem8 { addr, .. } => {
                    if let Some(a) = resolve_ram_addr(addr, aun_ram_base) {
                        disqualified.insert(a);
                        disqualified.insert(a.wrapping_sub(1));
                    }
                }
                LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. } => {
                    if let Some(a) = resolve_ram_addr(val, aun_ram_base) {
                        disqualified.insert(a);
                        disqualified.insert(a.wrapping_sub(1));
                    }
                }
                _ => {}
            }
        }

        // Try candidates in descending access-count order (require >= 3 accesses so we
        // strictly save both bytes and cycles).
        let mut candidates: Vec<(u16, usize)> = candidate_counts
            .into_iter()
            .filter(|(a, cnt)| *cnt >= 3 && !disqualified.contains(a))
            .collect();
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let next_real = |from: usize| -> Option<usize> {
            (from..end).find(|&k| !matches!(lines[k].item, LirItem::Comment(_) | LirItem::Blank))
        };

        for (cand_addr, _) in candidates {
            let mut fn_edits: Vec<(usize, usize, Vec<LirLine>)> = Vec::new();
            let mut covered: HashSet<usize> = HashSet::new();
            let mut ok = true;

            let mut i = start;
            while i < end {
                let LirItem::Inst(inst) = &lines[i].item else {
                    i += 1;
                    continue;
                };
                // Pattern A: `ld hl, IMM; ld (M), hl` (init store)
                if let LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val,
                } = inst
                    && let Some(i1) = next_real(i + 1)
                    && matches!(
                        &lines[i1].item,
                        LirItem::Inst(LirInst::St16Mem {
                            addr,
                            src: Reg16::HL
                        }) if resolve_ram_addr(addr, aun_ram_base) == Some(cand_addr)
                    )
                    && is_dead_at(
                        &lines,
                        &kinds,
                        end,
                        &label_pos,
                        i1 + 1,
                        RegSet::r16(Reg16::HL),
                        FlagSet::NONE,
                    )
                {
                    covered.insert(i1);
                    fn_edits.push((
                        i,
                        i1 + 1,
                        vec![
                            LirLine::from(LirInst::Exx),
                            LirLine::from(LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val: val.clone(),
                            }),
                            LirLine::from(LirInst::Exx),
                        ],
                    ));
                    i = i1 + 1;
                    continue;
                }

                // Pattern B: `ld hl, (M); <body 1..=6 insts>; ld (M), hl` (RMW in HL')
                // or Pattern C: `ld hl, (M); <body 1..=3 insts>` (read-only in HL', HL dead after)
                if matches!(
                    inst,
                    LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    } if resolve_ram_addr(addr, aun_ram_base) == Some(cand_addr)
                ) {
                    // First try Pattern B (closing `ld (M), hl` within 6 instructions).
                    let mut body_idxs = Vec::new();
                    let mut cur = i + 1;
                    let mut matched = false;
                    for _ in 0..=6 {
                        let Some(nxt) = next_real(cur) else {
                            break;
                        };
                        if matches!(
                            &lines[nxt].item,
                            LirItem::Inst(LirInst::St16Mem {
                                addr,
                                src: Reg16::HL
                            }) if resolve_ram_addr(addr, aun_ram_base) == Some(cand_addr)
                        ) {
                            if !body_idxs.is_empty()
                                && let Some(written_bc_de) =
                                    body_is_shadow_safe(&lines, &body_idxs, cand_addr, aun_ram_base)
                                && is_dead_at(
                                    &lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    nxt + 1,
                                    RegSet::r16(Reg16::HL) | written_bc_de,
                                    FlagSet::NONE,
                                )
                            {
                                covered.insert(i);
                                covered.insert(nxt);
                                let mut repl = Vec::with_capacity(body_idxs.len() + 2);
                                repl.push(LirLine::from(LirInst::Exx));
                                for &bi in &body_idxs {
                                    repl.push(lines[bi].clone());
                                }
                                repl.push(LirLine::from(LirInst::Exx));
                                fn_edits.push((i, nxt + 1, repl));
                                i = nxt + 1;
                                matched = true;
                            }
                            break;
                        }
                        if matches!(lines[nxt].item, LirItem::Label(_)) {
                            break;
                        }
                        body_idxs.push(nxt);
                        cur = nxt + 1;
                    }
                    if matched {
                        continue;
                    }

                    // Next try Pattern C (read-only `ld hl, (M); <1..=3 insts>` where `HL` is not
                    // modified and dies immediately after).
                    body_idxs.clear();
                    cur = i + 1;
                    for _ in 0..3 {
                        let Some(nxt) = next_real(cur) else {
                            break;
                        };
                        let LirItem::Inst(binst) = &lines[nxt].item else {
                            break;
                        };
                        if binst.effects().writes.intersects(RegSet::r16(Reg16::HL)) {
                            break;
                        }
                        body_idxs.push(nxt);
                        if let Some(written_bc_de) =
                            body_is_shadow_safe(&lines, &body_idxs, cand_addr, aun_ram_base)
                            && is_dead_at(
                                &lines,
                                &kinds,
                                end,
                                &label_pos,
                                nxt + 1,
                                RegSet::r16(Reg16::HL) | written_bc_de,
                                FlagSet::NONE,
                            )
                        {
                            covered.insert(i);
                            let mut repl = Vec::with_capacity(body_idxs.len() + 2);
                            repl.push(LirLine::from(LirInst::Exx));
                            for &bi in &body_idxs {
                                repl.push(lines[bi].clone());
                            }
                            repl.push(LirLine::from(LirInst::Exx));
                            fn_edits.push((i, nxt + 1, repl));
                            i = nxt + 1;
                            matched = true;
                            break;
                        }
                        cur = nxt + 1;
                    }
                    if matched {
                        continue;
                    }
                    // Unmatched access to `cand_addr` -> cannot promote this slot safely.
                    ok = false;
                    break;
                }

                // Any bare `ld (M), hl` not covered by Pattern A/B disqualifies this candidate.
                if matches!(
                    inst,
                    LirInst::St16Mem {
                        addr,
                        src: Reg16::HL,
                    } if resolve_ram_addr(addr, aun_ram_base) == Some(cand_addr)
                ) && !covered.contains(&i)
                {
                    ok = false;
                    break;
                }
                i += 1;
            }

            if ok && !fn_edits.is_empty() {
                all_edits.extend(fn_edits);
                any_changed = true;
                break; // One shadow `HL'` slot per function.
            }
        }
    }

    if any_changed {
        all_edits.sort_by_key(|(s, _, _)| *s);
        let mut new_lines = Vec::with_capacity(lines.len());
        let mut cursor = 0usize;
        for (s, e, repl) in all_edits {
            new_lines.extend_from_slice(&lines[cursor..s]);
            new_lines.extend(repl);
            cursor = e;
        }
        new_lines.extend_from_slice(&lines[cursor..]);
        lines = new_lines;
        crate::lir::LirEmission::from_lines(lines)
    } else {
        asm
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ld16imm_touches_word_across_signed_8bit_indexed_range() {
        let base = Some(0xC000u16);
        let ld_ix = LirInst::Ld16Imm {
            dst: Reg16::IX,
            val: SymExpr::SymOffset("__aun_ram".into(), 6),
        };
        assert!(inst_touches_word(&ld_ix, 0xC004, base));
        assert!(inst_touches_word(&ld_ix, 0xC005, base));
        assert!(inst_touches_word(&ld_ix, 0xC006 + 127, base));
        assert!(!inst_touches_word(&ld_ix, 0xC006 + 128, base));
    }
}
