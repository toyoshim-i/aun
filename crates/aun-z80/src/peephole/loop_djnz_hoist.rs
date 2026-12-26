//! Multi-BB `djnz` loop hoisting for invariant 8-bit `__aun_ram` reloads and spilled
//! second loop-carried pointers when `IX` is free (#946).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    ControlFlow, FlagSet, IndexReg, LirInst, LirLine, LirRegion, MemoryAddress, MemoryKind, Op8,
    Reg8, Reg16, RegSet, SymExpr,
};

fn is_non_volatile_barrier(line: &LirLine) -> bool {
    let is_vol = matches!(
        line.annotations.region,
        Some(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
    );
    line.is_barrier() && !is_vol
}

fn sym_to_abs(sym: &SymExpr, base: u16) -> Option<u16> {
    match sym {
        SymExpr::Sym(s) if s == "__aun_ram" => Some(base),
        SymExpr::SymOffset(s, off) if s == "__aun_ram" => base.checked_add_signed(*off),
        SymExpr::Addr(a) => Some(*a),
        _ => None,
    }
}

fn is_in_ranges(addr: u16, ranges: &[(u16, u16)]) -> bool {
    ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

fn sym_overlaps_abs(inst: &LirInst, abs: u16, width: u16, base: u16) -> bool {
    let (addr, iw) = match inst {
        LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } => (addr, 2u16),
        LirInst::LdMem8 { addr, .. } | LirInst::StMem8 { addr, .. } => (addr, 1u16),
        LirInst::Ld16Imm { val, .. } => (val, 2u16),
        LirInst::Raw(_) => return true,
        _ => return false,
    };
    let Some(a) = sym_to_abs(addr, base) else {
        return false;
    };
    let a_lo = u32::from(a);
    let a_hi = a_lo + u32::from(iw);
    let s_lo = u32::from(abs);
    let s_hi = s_lo + u32::from(width);
    a_lo < s_hi && s_lo < a_hi
}

fn has_fallthrough_into(kinds: &[RuleKind], start: usize, hdr: usize) -> bool {
    let mut prev = hdr;
    while prev > start {
        prev -= 1;
        match &kinds[prev] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Label(_) => return true,
            RuleKind::Directive => return false,
            RuleKind::Inst { inst, .. } => {
                return !matches!(
                    inst,
                    LirInst::Jp { cond: None, .. }
                        | LirInst::Jr { cond: None, .. }
                        | LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Halt
                        | LirInst::JpInd(_)
                );
            }
        }
    }
    false
}

fn has_external_entry(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    start: usize,
    end: usize,
    hdr: usize,
    be: usize,
) -> bool {
    kinds
        .iter()
        .enumerate()
        .take(end)
        .skip(start)
        .any(|(idx, k)| {
            if idx >= hdr && idx <= be {
                return false;
            }
            let RuleKind::Inst { inst, .. } = k else {
                return false;
            };
            let tgt = match inst {
                LirInst::Djnz(t)
                | LirInst::Jr { target: t, .. }
                | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                _ => None,
            };
            tgt.and_then(|t| label_pos.get(t))
                .is_some_and(|&tp| tp >= hdr && tp <= be)
        })
}

fn next_code_in_range(kinds: &[RuleKind], mut idx: usize, limit: usize) -> Option<usize> {
    while idx < limit {
        match &kinds[idx] {
            RuleKind::EmptyOrComment => idx += 1,
            RuleKind::Inst { .. } => return Some(idx),
            _ => return None,
        }
    }
    None
}

/// Runs both #946 sub-passes over the function list:
/// 1. Hoist loop-invariant 8-bit `__aun_ram` reloads into free 8-bit registers (`C`, `H`, `L`,
///    `D`, `E`) in multi-BB `djnz` loops (and fold `ld a, (M); ld r_tmp, a; ld a, src; alu r_tmp`
///    into `ld a, src; alu R`).
/// 2. Promote a spilled second loop-carried 16-bit pointer in a `djnz` loop into `IX` when `IX`
///    is already saved by the function, untouched in the loop, and dead at all loop exits.
pub(super) fn hoist_multibb_djnz_invariants_and_ix_cursor(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let lines = hoist_multibb_djnz_invariant_u8_reloads(lines, fn_private_ranges, no_bc_fns);
    promote_spilled_second_djnz_ptr_to_ix(&lines, fn_private_ranges)
}

fn hoist_multibb_djnz_invariant_u8_reloads(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 16);

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => {
                out.extend_from_slice(&lines[start..end]);
                continue;
            }
        };
        let Some(priv_ranges) = fn_private_ranges.get(fn_name).map(Vec::as_slice) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let forbid_bc = no_bc_fns.contains(fn_name);

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let RuleKind::Inst {
                inst: LirInst::Djnz(target),
                ..
            } = kind
            else {
                continue;
            };
            let Some(&hdr) = label_pos.get(target.as_str()) else {
                continue;
            };
            if !(start < hdr && hdr < be) {
                continue;
            }
            if claimed.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }
            if !has_fallthrough_into(&kinds, start, hdr)
                || has_external_entry(&kinds, &label_pos, start, end, hdr, be)
            {
                continue;
            }
            // Preheader loads use `A` (`ld a, (M); ld r, a`), so `A` must be dead entering `hdr`.
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                hdr + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                continue;
            }

            let mut body_ok = true;
            let mut body_touched = RegSet::NONE;
            let mut exits: Vec<usize> = Vec::new();
            if be + 1 < end {
                exits.push(be + 1);
            }
            let mut ret_sites: Vec<usize> = Vec::new();
            let mut load_sites: BTreeMap<u16, (SymExpr, Vec<usize>)> = BTreeMap::new();

            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::Exx
                                | LirInst::JpInd(_)
                                | LirInst::Djnz(_)
                                | LirInst::Raw(_)
                        ) {
                            body_ok = false;
                            break;
                        }
                        if matches!(inst, LirInst::Ret(_)) {
                            ret_sites.push(idx);
                        }
                        if let LirInst::Jr { target: t, .. } | LirInst::Jp { target: t, .. } = inst
                        {
                            let Some(&tp) = label_pos.get(t.as_str()) else {
                                body_ok = false;
                                break;
                            };
                            if tp < hdr || tp > be {
                                exits.push(tp);
                            }
                        }
                        let eff = inst.effects();
                        if eff.unknown || matches!(eff.flow, ControlFlow::Unknown) {
                            body_ok = false;
                            break;
                        }
                        body_touched |= eff.reads | eff.writes;
                        if let LirInst::LdMem8 { dst: Reg8::A, addr } = inst
                            && let Some(abs) = sym_to_abs(addr, uchiguri_base)
                            && is_in_ranges(abs, priv_ranges)
                        {
                            load_sites
                                .entry(abs)
                                .or_insert_with(|| (addr.clone(), Vec::new()))
                                .1
                                .push(idx);
                        }
                    }
                }
            }
            if !body_ok || load_sites.is_empty() {
                continue;
            }

            // Exclude any candidate slot written or address-taken anywhere inside the loop body,
            // or aliased by an indirect store `(hl)`/`(de)`/`(bc)`/`(ix+d)`/`(iy+d)` if its
            // address was taken anywhere in the function.
            let body_has_indirect_store = ((hdr + 1)..be).any(|idx| {
                let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                    return false;
                };
                inst.effects().memory.iter().flatten().any(|m| {
                    matches!(m.kind, MemoryKind::Write | MemoryKind::ReadWrite)
                        && !matches!(m.address, MemoryAddress::Fixed(_))
                })
            });

            let mut valid_cands: Vec<(u16, SymExpr, Vec<usize>)> = Vec::new();
            for (abs, (sym, sites)) in load_sites {
                let mutated_in_loop = ((hdr + 1)..be).any(|idx| {
                    let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                        return false;
                    };
                    match inst {
                        LirInst::StMem8 { .. }
                        | LirInst::St16Mem { .. }
                        | LirInst::Ld16Imm { .. } => sym_overlaps_abs(inst, abs, 1, uchiguri_base),
                        _ => false,
                    }
                });
                if mutated_in_loop {
                    continue;
                }
                if body_has_indirect_store {
                    let addr_taken_in_fn = (start..end).any(|idx| {
                        matches!(
                            &kinds[idx],
                            RuleKind::Inst {
                                inst: LirInst::Ld16Imm { .. },
                                ..
                            }
                        ) && match &kinds[idx] {
                            RuleKind::Inst { inst, .. } => {
                                sym_overlaps_abs(inst, abs, 1, uchiguri_base)
                            }
                            _ => false,
                        }
                    });
                    if addr_taken_in_fn {
                        continue;
                    }
                }
                valid_cands.push((abs, sym, sites));
            }
            if valid_cands.is_empty() {
                continue;
            }

            // Find free 8-bit registers (`C`, `H`, `L`, `D`, `E`).
            let mut free_regs: Vec<Reg8> = Vec::new();
            for &r in &[Reg8::C, Reg8::H, Reg8::L, Reg8::D, Reg8::E] {
                if r == Reg8::C && forbid_bc {
                    continue;
                }
                if body_touched.intersects(RegSet::r8(r)) {
                    continue;
                }
                let dead_at_rets = ret_sites.iter().all(|&ri| {
                    lines[ri]
                        .annotations
                        .live
                        .as_ref()
                        .is_some_and(|regs| !regs.contains(&r))
                });
                if !dead_at_rets {
                    continue;
                }
                let dead_at_exits = exits.iter().all(|&ex| {
                    is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        ex,
                        RegSet::r8(r),
                        FlagSet::NONE,
                    )
                });
                if dead_at_exits {
                    free_regs.push(r);
                }
            }
            if free_regs.is_empty() {
                continue;
            }

            let mut promoted_any = false;
            let pre = insert_before.entry(hdr).or_default();
            for ((_, sym, sites), reg) in valid_cands.into_iter().zip(free_regs.into_iter()) {
                pre.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: sym,
                }));
                pre.push(LirLine::from(LirInst::Ld8 {
                    dst: reg,
                    src: Op8::Reg(Reg8::A),
                }));
                for site in sites {
                    // #946 Case 1: `ld a, (M); ld r_tmp, a; ld a, src; <alu> r_tmp`
                    // (when `r_tmp` is dead after `<alu> r_tmp` and `src` doesn't read `r_tmp`)
                    // -> `ld a, src; <alu> reg` (eliminating `ld a, reg; ld r_tmp, a`).
                    let folded_cmp = (|| -> Option<(usize, usize, usize)> {
                        let i1 = next_code_in_range(&kinds, site + 1, be)?;
                        let RuleKind::Inst {
                            inst:
                                LirInst::Ld8 {
                                    dst: r_tmp,
                                    src: Op8::Reg(Reg8::A),
                                },
                            ..
                        } = &kinds[i1]
                        else {
                            return None;
                        };
                        if *r_tmp == Reg8::A || *r_tmp == reg {
                            return None;
                        }
                        let i2 = next_code_in_range(&kinds, i1 + 1, be)?;
                        let RuleKind::Inst { inst: ld2, .. } = &kinds[i2] else {
                            return None;
                        };
                        if !matches!(
                            ld2,
                            LirInst::Ld8 { dst: Reg8::A, .. }
                                | LirInst::LdMem8 { dst: Reg8::A, .. }
                                | LirInst::LdAInd16(_)
                        ) || ld2.effects().reads.intersects(RegSet::r8(*r_tmp))
                        {
                            return None;
                        }
                        let i3 = next_code_in_range(&kinds, i2 + 1, be)?;
                        let RuleKind::Inst {
                            inst:
                                LirInst::Alu8 {
                                    src: Op8::Reg(alu_r),
                                    ..
                                },
                            ..
                        } = &kinds[i3]
                        else {
                            return None;
                        };
                        if *alu_r != *r_tmp {
                            return None;
                        }
                        if !is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            i3 + 1,
                            RegSet::r8(*r_tmp),
                            FlagSet::NONE,
                        ) {
                            return None;
                        }
                        Some((i1, i2, i3))
                    })();
                    if let Some((i1, _i2, i3)) = folded_cmp
                        && let RuleKind::Inst {
                            inst: LirInst::Alu8 { op, .. },
                            ..
                        } = &kinds[i3]
                    {
                        delete_indices.insert(site);
                        delete_indices.insert(i1);
                        replace_line.insert(
                            i3,
                            LirLine::from(LirInst::Alu8 {
                                op: *op,
                                src: Op8::Reg(reg),
                            }),
                        );
                    } else {
                        replace_line.insert(
                            site,
                            LirLine::from(LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(reg),
                            }),
                        );
                    }
                }
                promoted_any = true;
            }
            if promoted_any {
                claimed.push((hdr, be));
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(pre) = insert_before.get(&i) {
                out.extend_from_slice(pre);
            }
            if delete_indices.contains(&i) {
                continue;
            }
            if let Some(rep) = replace_line.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
        }
    }

    out
}

/// #946 Case 3: Promote a spilled second loop-carried 16-bit pointer `m_sym` in a `djnz` loop
/// into `IX` (`ld ix, (m_sym)` in preheader, `ld a, (ix + 0)` for reads, `inc/dec ix` for steps)
/// when the function already saves `IX`, `IX` is untouched in the loop, and `IX` is dead on all
/// loop exits.
fn promote_spilled_second_djnz_ptr_to_ix(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 16);
    let ix_mask = RegSet::r16(Reg16::IX);
    let hl_mask = RegSet::r16(Reg16::HL);

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => {
                out.extend_from_slice(&lines[start..end]);
                continue;
            }
        };
        let Some(priv_ranges) = fn_private_ranges.get(fn_name).map(Vec::as_slice) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        // Only touch `IX` in functions that already save/restore `IX` (`push ix` in prologue).
        let fn_saves_ix = kinds[start..end].iter().any(|k| {
            matches!(
                k,
                RuleKind::Inst {
                    inst: LirInst::Push(Reg16::IX),
                    ..
                }
            )
        });
        if !fn_saves_ix {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let RuleKind::Inst {
                inst: LirInst::Djnz(target),
                ..
            } = kind
            else {
                continue;
            };
            let Some(&hdr) = label_pos.get(target.as_str()) else {
                continue;
            };
            if !(start < hdr && hdr < be) {
                continue;
            }
            if claimed.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }
            if !has_fallthrough_into(&kinds, start, hdr)
                || has_external_entry(&kinds, &label_pos, start, end, hdr, be)
            {
                continue;
            }

            let mut body_ok = true;
            let mut exits: Vec<usize> = Vec::new();
            if be + 1 < end {
                exits.push(be + 1);
            }
            let mut ret_sites: Vec<usize> = Vec::new();
            let mut cand_slots: HashMap<u16, SymExpr> = HashMap::new();

            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::Exx
                                | LirInst::JpInd(_)
                                | LirInst::Djnz(_)
                                | LirInst::Raw(_)
                        ) {
                            body_ok = false;
                            break;
                        }
                        if matches!(inst, LirInst::Ret(_)) {
                            ret_sites.push(idx);
                        }
                        if let LirInst::Jr { target: t, .. } | LirInst::Jp { target: t, .. } = inst
                        {
                            let Some(&tp) = label_pos.get(t.as_str()) else {
                                body_ok = false;
                                break;
                            };
                            if tp < hdr || tp > be {
                                exits.push(tp);
                            }
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.reads.intersects(ix_mask)
                            || eff.writes.intersects(ix_mask)
                        {
                            body_ok = false;
                            break;
                        }
                        if let LirInst::St16Mem {
                            addr,
                            src: Reg16::HL,
                        } = inst
                            && let Some(abs) = sym_to_abs(addr, uchiguri_base)
                            && is_in_ranges(abs, priv_ranges)
                        {
                            cand_slots.entry(abs).or_insert_with(|| addr.clone());
                        }
                    }
                }
            }
            if !body_ok || cand_slots.is_empty() {
                continue;
            }
            // Verify `IX` is dead on every exit path (will be restored by `pop ix` before `ret`).
            let ix_dead_on_exits = ret_sites.is_empty()
                && exits.iter().all(|&ex| {
                    is_dead_at(lines, &kinds, end, &label_pos, ex, ix_mask, FlagSet::NONE)
                });
            if !ix_dead_on_exits {
                continue;
            }

            let mut sorted_cands: Vec<(u16, SymExpr)> = cand_slots.into_iter().collect();
            sorted_cands.sort_by_key(|(abs, _)| *abs);

            for (abs, sym) in sorted_cands {
                // Reject if `sym` is referenced anywhere after `be` (or address-taken in fn).
                let used_after = ((be + 1)..end).any(|k| match &kinds[k] {
                    RuleKind::Inst { inst, .. } => sym_overlaps_abs(inst, abs, 2, uchiguri_base),
                    _ => false,
                });
                let addr_taken = (start..end).any(|k| {
                    matches!(
                        &kinds[k],
                        RuleKind::Inst {
                            inst: LirInst::Ld16Imm { .. },
                            ..
                        }
                    ) && match &kinds[k] {
                        RuleKind::Inst { inst, .. } => {
                            sym_overlaps_abs(inst, abs, 2, uchiguri_base)
                        }
                        _ => false,
                    }
                });
                if used_after || addr_taken {
                    continue;
                }

                // Match EVERY reference to `sym` inside `(hdr + 1)..be` as either:
                // - `ld hl, (sym); ld r, (hl)` (r != H, L) with `HL` dead after `ld r, (hl)`
                // - `ld hl, (sym); inc/dec hl; ld (sym), hl` with `HL` dead after `ld (sym), hl`
                let mut ops_ok = true;
                let mut step_count = 0usize;
                let mut read_rewrites: Vec<(usize, usize, Reg8)> = Vec::new();
                let mut step_rewrites: Vec<(usize, usize, usize, bool)> = Vec::new();
                let mut consumed: HashSet<usize> = HashSet::new();

                for idx in (hdr + 1)..be {
                    if consumed.contains(&idx) {
                        continue;
                    }
                    let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                        continue;
                    };
                    if !sym_overlaps_abs(inst, abs, 2, uchiguri_base) {
                        continue;
                    }
                    let LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    } = inst
                    else {
                        ops_ok = false;
                        break;
                    };
                    if addr != &sym {
                        ops_ok = false;
                        break;
                    }
                    let Some(i1) = next_code_in_range(&kinds, idx + 1, be) else {
                        ops_ok = false;
                        break;
                    };
                    match &kinds[i1] {
                        RuleKind::Inst {
                            inst:
                                LirInst::Ld8 {
                                    dst: r,
                                    src: Op8::HlInd,
                                },
                            ..
                        } if !matches!(r, Reg8::H | Reg8::L)
                            && super::liveness::is_dead_at_tracking_ex_de_hl(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                i1 + 1,
                                hl_mask,
                                FlagSet::NONE,
                            ) =>
                        {
                            consumed.insert(idx);
                            consumed.insert(i1);
                            read_rewrites.push((idx, i1, *r));
                        }
                        RuleKind::Inst {
                            inst: LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL),
                            ..
                        } => {
                            let is_inc = matches!(
                                &kinds[i1],
                                RuleKind::Inst {
                                    inst: LirInst::Inc16(Reg16::HL),
                                    ..
                                }
                            );
                            let Some(i2) = next_code_in_range(&kinds, i1 + 1, be) else {
                                ops_ok = false;
                                break;
                            };
                            if matches!(
                                &kinds[i2],
                                RuleKind::Inst {
                                    inst: LirInst::St16Mem {
                                        addr: a2,
                                        src: Reg16::HL,
                                    },
                                    ..
                                } if a2 == &sym
                            ) && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                i2 + 1,
                                hl_mask,
                                FlagSet::NONE,
                            ) {
                                consumed.insert(idx);
                                consumed.insert(i1);
                                consumed.insert(i2);
                                step_rewrites.push((idx, i1, i2, is_inc));
                                step_count += 1;
                            } else {
                                ops_ok = false;
                                break;
                            }
                        }
                        _ => {
                            ops_ok = false;
                            break;
                        }
                    }
                }
                if !ops_ok || step_count == 0 {
                    continue;
                }

                insert_before
                    .entry(hdr)
                    .or_default()
                    .push(LirLine::from(LirInst::Ld16Mem {
                        dst: Reg16::IX,
                        addr: sym,
                    }));
                for (ld_i, rd_i, r) in read_rewrites {
                    delete_indices.insert(ld_i);
                    replace_line.insert(
                        rd_i,
                        LirLine::from(LirInst::Ld8 {
                            dst: r,
                            src: Op8::Indexed(IndexReg::IX, 0),
                        }),
                    );
                }
                for (ld_i, step_i, st_i, is_inc) in step_rewrites {
                    delete_indices.insert(ld_i);
                    delete_indices.insert(st_i);
                    replace_line.insert(
                        step_i,
                        LirLine::from(if is_inc {
                            LirInst::Inc16(Reg16::IX)
                        } else {
                            LirInst::Dec16(Reg16::IX)
                        }),
                    );
                }
                claimed.push((hdr, be));
                break;
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(pre) = insert_before.get(&i) {
                out.extend_from_slice(pre);
            }
            if delete_indices.contains(&i) {
                continue;
            }
            if let Some(rep) = replace_line.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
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
        lines.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn issue946_hoists_invariant_u8_reloads_and_folds_cp_in_multibb_djnz() {
        let asm = "\
__aun_ram = 0xE000
rz_balls_overlap_rect:
    ld ix, 0xF0A7
    ld b, 0x04
rz_balls_overlap_rect_bb5:
    ld a, (ix + 0)
    cp h
    jr nc, rz_balls_overlap_rect_bb6
    ld a, (__aun_ram + 2)
    ld d, a
    ld a, (ix + 3)
    cp d
    jr nc, rz_balls_overlap_rect_bb6
    ld a, 0x01
    ret ; @live=a
rz_balls_overlap_rect_bb6:
    inc ix
    djnz rz_balls_overlap_rect_bb5
    xor a
    ret ; @live=a
";
        let lines = parse_lines(asm);
        let priv_ranges =
            HashMap::from([("rz_balls_overlap_rect".to_string(), vec![(0xE000, 0xE020)])]);
        let out =
            hoist_multibb_djnz_invariants_and_ix_cursor(&lines, &priv_ranges, &HashSet::new());
        let got = format_lines(&out);
        let body = got
            .split("rz_balls_overlap_rect_bb5:\n")
            .nth(1)
            .unwrap()
            .split("djnz rz_balls_overlap_rect_bb5")
            .next()
            .unwrap();
        assert!(
            !body.contains("__aun_ram + 2"),
            "issue #946 Case 1: invariant reload must be hoisted out of multi-BB djnz:\n{got}"
        );
        assert!(
            body.contains("ld a, (ix + 3)\n    cp c"),
            "issue #946 Case 1: expected folded `ld a, (ix + 3); cp c`:\n{got}"
        );
    }

    #[test]
    fn issue946_hoists_two_invariant_u8_reloads_and_stride_in_s4_ambient() {
        let asm = "\
__aun_ram = 0xE000
s4_step_ambient:
    ld b, 0x04
s4_step_ambient_bb22:
    ld d, (iy + 1)
    ld a, (__aun_ram + 10)
    sub d
    add a, 0x06
    cp 0x0D
    jr nc, s4_step_ambient_bb23
    ld d, (iy + 2)
    ld a, (__aun_ram + 11)
    sub d
    add a, 0x05
    cp 0x0B
    jr c, s4_step_ambient_bb25
s4_step_ambient_bb23:
    ld de, 0x0003
    add iy, de
    djnz s4_step_ambient_bb22
    xor a
    ret ; @live=a
s4_step_ambient_bb25:
    ld a, 0x01
    ret ; @live=a
";
        let lines = parse_lines(asm);
        let priv_ranges = HashMap::from([("s4_step_ambient".to_string(), vec![(0xE000, 0xE020)])]);
        // Run the exact pipeline sequence: late_peep -> hoist_stride_de -> loop_djnz_hoist
        let lines = super::super::late_peep::run_late_peep_folds(&lines);
        let lines = super::super::spill::hoist_loop_invariant_ix_iy_stride_de(&lines, &priv_ranges);
        let out =
            hoist_multibb_djnz_invariants_and_ix_cursor(&lines, &priv_ranges, &HashSet::new());
        let got = format_lines(&out);
        let body = got
            .split("s4_step_ambient_bb22:\n")
            .nth(1)
            .unwrap()
            .split("djnz s4_step_ambient_bb22")
            .next()
            .unwrap();
        assert!(
            !body.contains("ld de, 0x0003"),
            "issue #946 Case 2: ld de, 0x0003 must be hoisted after #891 frees D:\n{got}"
        );
        assert!(
            !body.contains("__aun_ram + 10") && !body.contains("__aun_ram + 11"),
            "issue #946 Case 2: both invariant 8-bit reloads must be hoisted into free regs:\n{got}"
        );
    }

    #[test]
    fn issue946_promotes_spilled_second_djnz_ptr_to_free_ix() {
        let asm = "\
__aun_ram = 0xE000
render_boss_anim:
    push ix
    ld de, 0xF000
    ld hl, 0xF0DF
    ld (__aun_ram + 14), hl
    ld b, 0x06
render_boss_anim_bb46:
    ld h, d
    ld l, e
    ld a, (hl)
    or a
    jr z, render_boss_anim_bb47
    ld hl, (__aun_ram + 14)
    ld a, (hl)
    or a
    jr z, render_boss_anim_bb49
render_boss_anim_bb47:
    ex de, hl
    ld de, 0x0005
    add hl, de
    ex de, hl
    ld hl, (__aun_ram + 14)
    inc hl
    ld (__aun_ram + 14), hl
    djnz render_boss_anim_bb46
render_boss_anim_bb49:
    pop ix
    ret ; @live=
";
        let lines = parse_lines(asm);
        let priv_ranges = HashMap::from([("render_boss_anim".to_string(), vec![(0xE000, 0xE020)])]);
        let out =
            hoist_multibb_djnz_invariants_and_ix_cursor(&lines, &priv_ranges, &HashSet::new());
        let got = format_lines(&out);
        let body = got
            .split("render_boss_anim_bb46:\n")
            .nth(1)
            .unwrap()
            .split("djnz render_boss_anim_bb46")
            .next()
            .unwrap();
        assert!(
            !body.contains("__aun_ram + 14"),
            "issue #946 Case 3: spilled 2nd loop pointer must be promoted to IX:\n{got}"
        );
        assert!(
            got.contains("ld ix, (__aun_ram + 14)\nrender_boss_anim_bb46:")
                && body.contains("ld a, (ix + 0)")
                && body.contains("inc ix"),
            "issue #946 Case 3: expected ld ix, (m) in preheader + ld a, (ix+0) + inc ix:\n{got}"
        );
    }
}
