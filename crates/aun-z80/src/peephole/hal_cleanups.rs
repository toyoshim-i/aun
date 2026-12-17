//! Targeted Z80 peephole cleanups for HAL / I/O routines (#694):
//! 1. Elide redundant `ld tmp, src ... ld a, tmp` copies when `src` is unchanged (e.g. across
//!    `in a, (c)`), and fold `ld a, r; inc a; ld r, a` into `inc r; ld a, r`.
//! 2. Strip dead `push ix`/`pop ix` and `push iy`/`pop iy` pairs left behind after IX/IY loop
//!    demotion in call-free functions.
//! 3. Collapse `ex de, hl; ld a, (hl); ...; ex de, hl` into `ld a, (de); ...` and drop redundant
//!    `ld (M), de ... ld de, (M)` spills when `DE` is preserved across the region.
//! 4. Promote single-store function-local invariant `u8` `__aun_ram` slots into an unused `E`/`D`
//!    register in call-free functions.
//! 5. Fold `ld l, (hl); ld h, d; ex de, hl` (dead `HL`) into `ld e, (hl)` and cancel the
//!    surrounding `push hl; ld d, (hl); inc hl; ld e, (hl); pop hl; inc hl; inc hl`.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet,
    SymExpr,
};

fn is_private_ram(addr: &SymExpr) -> bool {
    matches!(addr, SymExpr::SymOffset(s, _) | SymExpr::Sym(s) if s == "__aun_ram")
}

fn overlaps_sym(line: &LirLine, sym: &SymExpr, width: i16) -> bool {
    let LirItem::Inst(inst) = &line.item else {
        return false;
    };
    let exact = sym.format_zilog();
    if line.contains(&exact) {
        return true;
    }
    if let SymExpr::SymOffset(s, off) = sym {
        for delta in 1..width {
            let plus = SymExpr::SymOffset(s.clone(), off + delta).format_zilog();
            if line.contains(&plus) {
                return true;
            }
        }
        if *off > 0 && matches!(inst, LirInst::Ld16Mem { .. } | LirInst::St16Mem { .. }) {
            let minus1 = SymExpr::SymOffset(s.clone(), off - 1).format_zilog();
            if line.contains(&minus1) {
                return true;
            }
        }
    }
    false
}

fn is_call_free_local_fn(
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    label_pos: &HashMap<&str, usize>,
) -> bool {
    for kind in &kinds[start..end] {
        let RuleKind::Inst { inst, .. } = kind else {
            continue;
        };
        let eff = inst.effects();
        if eff.unknown
            || matches!(
                eff.flow,
                ControlFlow::Call { .. } | ControlFlow::Indirect { .. }
            )
        {
            return false;
        }
        if let LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target) =
            inst
            && !label_pos.contains_key(target.as_str())
        {
            return false;
        }
    }
    true
}

/// Runs before IX->HL loop demotion: eliminates `ld tmp, src; ...; ld a, tmp` when `src` is
/// unmodified and `tmp` is dead after `ld a, tmp`, and folds `ld a, r; inc a; ld r, a` into
/// `inc r; ld a, r`.
pub(super) fn elide_redundant_reg_copies(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let RuleKind::Inst {
                inst:
                    LirInst::Ld8 {
                        dst: tmp,
                        src: Op8::Reg(src),
                    },
                ..
            } = &kinds[i]
            else {
                continue;
            };
            if *tmp == *src || *tmp == Reg8::A || *src == Reg8::A {
                continue;
            }
            let tmp_mask = RegSet::r8(*tmp);
            let src_mask = RegSet::r8(*src);
            let mut found_j = None;
            for (j, kj) in kinds.iter().enumerate().take(end).skip(i + 1) {
                if delete.contains(&j) {
                    continue;
                }
                match kj {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Ld8 { dst: Reg8::A, src: Op8::Reg(r) } if *r == *tmp
                        ) {
                            found_j = Some(j);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(tmp_mask)
                            || eff.writes.intersects(tmp_mask | src_mask)
                        {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            let Some(j) = found_j else {
                continue;
            };
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                j + 1,
                tmp_mask,
                FlagSet::NONE,
            ) {
                continue;
            }
            delete.insert(i);
            fn_lines[j - start] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(*src),
            });

            // Check if `ld a, src` is immediately followed by `inc a; ld src, a` -> `inc src; ld a, src`.
            let next_inst = |from: usize| -> Option<usize> {
                for (k, kk) in kinds.iter().enumerate().take(end).skip(from) {
                    if delete.contains(&k) || matches!(kk, RuleKind::EmptyOrComment) {
                        continue;
                    }
                    return matches!(kk, RuleKind::Inst { .. }).then_some(k);
                }
                None
            };
            if let Some(k1) = next_inst(j + 1)
                && matches!(
                    &kinds[k1],
                    RuleKind::Inst {
                        inst: LirInst::Inc8(Op8::Reg(Reg8::A)),
                        ..
                    }
                )
                && let Some(k2) = next_inst(k1 + 1)
                && matches!(
                    &kinds[k2],
                    RuleKind::Inst {
                        inst: LirInst::Ld8 { dst, src: Op8::Reg(Reg8::A) },
                        ..
                    } if *dst == *src
                )
            {
                fn_lines[j - start] = LirLine::from(LirInst::Inc8(Op8::Reg(*src)));
                fn_lines[k1 - start] = LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(*src),
                });
                delete.insert(k2);
            }
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    out
}

/// Runs after loop demotion passes: strips dead `push/pop ix|iy`, collapses
/// `ex de, hl; ld a, (hl); ...; ex de, hl` + redundant `DE` spills, promotes invariant
/// call-free `u8` RAM slots into free `E`/`D`, and folds `u16` `(hi << 8) | lo` builds.
pub(super) fn cleanup_hal_leftovers(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let lines = strip_dead_ix_iy_saves(lines);
    let lines = simplify_ex_de_hl_and_de_spill(&lines);
    let lines = promote_invariant_u8_ram_slot(&lines, fn_private_ranges);
    fold_u16_hi_lo_build_and_hl_push_pop(&lines)
}

fn strip_dead_ix_iy_saves(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut delete: HashSet<usize> = HashSet::new();
        if is_call_free_local_fn(&kinds, start, end, &label_pos) {
            for reg in [Reg16::IX, Reg16::IY] {
                let mask = RegSet::r16(reg);
                let mut pushes = Vec::new();
                let mut pops = Vec::new();
                let mut other_use = false;
                let mut seen_branch_or_label = false;
                let mut push_in_entry = true;
                for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
                    match kind {
                        RuleKind::Label(_) if idx > start => seen_branch_or_label = true,
                        RuleKind::Inst { inst, .. } => {
                            if *inst == LirInst::Push(reg) {
                                if seen_branch_or_label {
                                    push_in_entry = false;
                                }
                                pushes.push(idx);
                            } else if *inst == LirInst::Pop(reg) {
                                pops.push(idx);
                            } else {
                                let eff = inst.effects();
                                if eff.reads.intersects(mask) || eff.writes.intersects(mask) {
                                    other_use = true;
                                    break;
                                }
                                if eff.flow != ControlFlow::Next {
                                    seen_branch_or_label = true;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if other_use || pushes.len() != 1 || pops.is_empty() || !push_in_entry {
                    continue;
                }
                // Verify every `ret` in the function is preceded by a `pop reg` (ignoring
                // sibling `pop ix|iy` and comments) and every `pop reg` feeds a `ret`.
                let mut rets_ok = true;
                let mut matched_pops: HashSet<usize> = HashSet::new();
                for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
                    let RuleKind::Inst {
                        inst: LirInst::Ret(cond),
                        ..
                    } = kind
                    else {
                        continue;
                    };
                    if cond.is_some() {
                        rets_ok = false;
                        break;
                    }
                    let mut p = idx;
                    let mut found_pop = None;
                    while p > start {
                        p -= 1;
                        match &kinds[p] {
                            RuleKind::EmptyOrComment => continue,
                            RuleKind::Inst {
                                inst: LirInst::Pop(r),
                                ..
                            } if *r == reg => {
                                found_pop = Some(p);
                                break;
                            }
                            RuleKind::Inst {
                                inst: LirInst::Pop(Reg16::IX | Reg16::IY),
                                ..
                            } => continue,
                            _ => break,
                        }
                    }
                    if let Some(pp) = found_pop {
                        matched_pops.insert(pp);
                    } else {
                        rets_ok = false;
                        break;
                    }
                }
                if rets_ok && matched_pops.len() == pops.len() {
                    delete.insert(pushes[0]);
                    delete.extend(pops);
                }
            }
        }
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if !delete.contains(&idx) {
                out.push(line.clone());
            }
        }
    }
    out
}

fn simplify_ex_de_hl_and_de_spill(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_de_mask = RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        // Pass A: `ex de, hl; ld a, (hl); <no HL/DE touch, self-contained jumps>; ex de, hl`
        // -> `ld a, (de); ...`
        for i in start..end {
            if delete.contains(&i)
                || !matches!(
                    &kinds[i],
                    RuleKind::Inst {
                        inst: LirInst::ExDeHl,
                        ..
                    }
                )
            {
                continue;
            }
            let mut next_i = i + 1;
            while next_i < end && matches!(kinds[next_i], RuleKind::EmptyOrComment) {
                next_i += 1;
            }
            if next_i >= end
                || !matches!(
                    &kinds[next_i],
                    RuleKind::Inst {
                        inst: LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::HlInd,
                        },
                        ..
                    }
                )
            {
                continue;
            }
            let mut match_end = None;
            let mut internal_labels: HashSet<&str> = HashSet::new();
            let mut internal_jumps: Vec<&str> = Vec::new();
            for (k, kk) in kinds.iter().enumerate().take(end).skip(next_i + 1) {
                match kk {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(lbl) => {
                        internal_labels.insert(lbl.as_str());
                    }
                    RuleKind::Inst { inst, .. } => {
                        if *inst == LirInst::ExDeHl {
                            match_end = Some(k);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || matches!(
                                eff.flow,
                                ControlFlow::Call { .. }
                                    | ControlFlow::Return { .. }
                                    | ControlFlow::Indirect { .. }
                            )
                            || eff.reads.intersects(hl_de_mask)
                            || eff.writes.intersects(hl_de_mask)
                        {
                            break;
                        }
                        if let LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target) = inst
                        {
                            internal_jumps.push(target.as_str());
                        }
                    }
                    _ => break,
                }
            }
            let Some(k_end) = match_end else {
                continue;
            };
            // Verify all jumps inside `(next_i+1..k_end)` stay inside and no external jump targets
            // any internal label.
            let jumps_contained = internal_jumps.iter().all(|t| internal_labels.contains(t));
            let no_ext_entry = (start..end).all(|idx| {
                if idx > i && idx < k_end {
                    return true;
                }
                let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                    return true;
                };
                match inst {
                    LirInst::Jp { target, .. }
                    | LirInst::Jr { target, .. }
                    | LirInst::Djnz(target) => !internal_labels.contains(target.as_str()),
                    _ => true,
                }
            });
            if jumps_contained && no_ext_entry {
                delete.insert(i);
                fn_lines[next_i - start] = LirLine::from(LirInst::LdAInd16(Reg16::DE));
                delete.insert(k_end);
            }
        }

        // Pass B: `ld (M), de; <no DE writes, self-contained>; ld de, (M)` where `M` is private
        // and not referenced anywhere else in the function -> delete both.
        let de_mask = RegSet::r16(Reg16::DE);
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let LirItem::Inst(LirInst::St16Mem {
                addr: sym,
                src: Reg16::DE,
            }) = &fn_lines[i - start].item
            else {
                continue;
            };
            if !is_private_ram(sym) {
                continue;
            }
            let sym = sym.clone();
            let mut load_idx = None;
            let mut internal_labels: HashSet<&str> = HashSet::new();
            let mut internal_jumps: Vec<&str> = Vec::new();
            for k in (i + 1)..end {
                if delete.contains(&k) {
                    continue;
                }
                match &fn_lines[k - start].item {
                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => continue,
                    LirItem::Label(lbl) => {
                        internal_labels.insert(lbl.as_str());
                    }
                    LirItem::Inst(inst) => {
                        if matches!(inst, LirInst::Ld16Mem { dst: Reg16::DE, addr } if *addr == sym)
                        {
                            load_idx = Some(k);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || matches!(
                                eff.flow,
                                ControlFlow::Call { .. }
                                    | ControlFlow::Return { .. }
                                    | ControlFlow::Indirect { .. }
                            )
                            || eff.writes.intersects(de_mask)
                        {
                            break;
                        }
                        if let LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target) = inst
                        {
                            internal_jumps.push(target.as_str());
                        }
                    }
                    _ => break,
                }
            }
            let Some(k_load) = load_idx else {
                continue;
            };
            let jumps_contained = internal_jumps.iter().all(|t| internal_labels.contains(t));
            let other_ref = (start..end).any(|idx| {
                idx != i
                    && idx != k_load
                    && !delete.contains(&idx)
                    && overlaps_sym(&fn_lines[idx - start], &sym, 2)
            });
            if jumps_contained && !other_ref {
                delete.insert(i);
                delete.insert(k_load);
            }
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    out
}

fn promote_invariant_u8_ram_slot(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let priv_ranges = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(|v| v.as_slice()),
            _ => None,
        };
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        if let Some(ranges) = priv_ranges
            && !ranges.is_empty()
            && is_call_free_local_fn(&kinds, start, end, &label_pos)
        {
            let in_priv = |addr: &SymExpr| -> bool {
                let abs_opt = match addr {
                    SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
                    SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
                        Some(uchiguri_base.wrapping_add(*off as u16))
                    }
                    _ => None,
                };
                abs_opt.is_some_and(|a| ranges.iter().any(|&(lo, hi)| a >= lo && a < hi))
            };
            let mut used_regs = RegSet::NONE;
            for kind in &kinds[start..end] {
                if let RuleKind::Inst { inst, .. } = kind {
                    let eff = inst.effects();
                    used_regs = used_regs | eff.reads | eff.writes;
                }
            }
            let free_reg = [Reg8::E, Reg8::D]
                .into_iter()
                .find(|&r| !used_regs.intersects(RegSet::r8(r)));
            if let Some(reg) = free_reg {
                // Find a private Uchiguri byte slot stored once in the entry block via `ld (M), a`
                // and only read via `ld a, (M)` strictly after the store.
                let mut candidate: Option<(usize, SymExpr, Vec<usize>)> = None;
                for (i, ki) in kinds.iter().enumerate().take(end).skip(start) {
                    match ki {
                        RuleKind::Label(_) if i > start => break,
                        RuleKind::Inst {
                            inst: LirInst::StMem8 { addr, src: Reg8::A },
                            ..
                        } if in_priv(addr) => {
                            let mut loads = Vec::new();
                            let mut bad = false;
                            for (k, lk) in lines.iter().enumerate().take(end).skip(start) {
                                if k == i {
                                    continue;
                                }
                                if !overlaps_sym(lk, addr, 1) {
                                    continue;
                                }
                                if k > i
                                    && matches!(
                                        &lk.item,
                                        LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr: a2 }) if a2 == addr
                                    )
                                {
                                    loads.push(k);
                                } else {
                                    bad = true;
                                    break;
                                }
                            }
                            if !bad && !loads.is_empty() {
                                candidate = Some((i, addr.clone(), loads));
                                break;
                            }
                        }
                        RuleKind::Inst { inst, .. } if inst.effects().flow != ControlFlow::Next => {
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some((store_idx, _, load_idxs)) = candidate {
                    fn_lines[store_idx - start] = LirLine::from(LirInst::Ld8 {
                        dst: reg,
                        src: Op8::Reg(Reg8::A),
                    });
                    for lidx in load_idxs {
                        fn_lines[lidx - start] = LirLine::from(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(reg),
                        });
                    }
                }
            }
        }
        for line in fn_lines {
            out.push(line);
        }
    }
    out
}

fn fold_u16_hi_lo_build_and_hl_push_pop(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        let next_code = |from: usize, del: &HashSet<usize>| -> Option<usize> {
            for (k, kk) in kinds.iter().enumerate().take(end).skip(from) {
                if del.contains(&k) || matches!(kk, RuleKind::EmptyOrComment) {
                    continue;
                }
                return matches!(kk, RuleKind::Inst { .. }).then_some(k);
            }
            None
        };

        // Pass A: `ld l, (hl); ld h, d; ex de, hl` (with `HL` dead after `ex de, hl`) -> `ld e, (hl)`.
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            if !matches!(
                &kinds[i],
                RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::HlInd,
                    },
                    ..
                }
            ) {
                continue;
            }
            let Some(i1) = next_code(i + 1, &delete) else {
                continue;
            };
            let Some(i2) = next_code(i1 + 1, &delete) else {
                continue;
            };
            if matches!(
                &kinds[i1],
                RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Reg(Reg8::D),
                    },
                    ..
                }
            ) && matches!(
                &kinds[i2],
                RuleKind::Inst {
                    inst: LirInst::ExDeHl,
                    ..
                }
            ) && is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i2 + 1,
                hl_mask,
                FlagSet::NONE,
            ) {
                fn_lines[i - start] = LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::HlInd,
                });
                delete.insert(i1);
                delete.insert(i2);
            }
        }

        // Pass B: `push hl; ld d, (hl); inc hl; ld e, (hl); pop hl; inc hl; inc hl`
        // -> `ld d, (hl); inc hl; ld e, (hl); inc hl`
        let next_live = |from: usize, del: &HashSet<usize>, fl: &[LirLine]| -> Option<usize> {
            for k in from..end {
                if del.contains(&k) {
                    continue;
                }
                match &fl[k - start].item {
                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => continue,
                    LirItem::Inst(_) => return Some(k),
                    _ => return None,
                }
            }
            None
        };
        for i in start..end {
            if delete.contains(&i)
                || !matches!(
                    &fn_lines[i - start].item,
                    LirItem::Inst(LirInst::Push(Reg16::HL))
                )
            {
                continue;
            }
            let Some(i1) = next_live(i + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i2) = next_live(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i3) = next_live(i2 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i4) = next_live(i3 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i5) = next_live(i4 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i6) = next_live(i5 + 1, &delete, &fn_lines) else {
                continue;
            };
            let ok = matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::HlInd,
                })
            ) && matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            ) && matches!(
                &fn_lines[i3 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::HlInd,
                })
            ) && matches!(
                &fn_lines[i4 - start].item,
                LirItem::Inst(LirInst::Pop(Reg16::HL))
            ) && matches!(
                &fn_lines[i5 - start].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            ) && matches!(
                &fn_lines[i6 - start].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            );
            if ok {
                delete.insert(i);
                delete.insert(i4);
                delete.insert(i5);
            }
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    out
}

/// Issue #701 peepholes:
/// 1. Fuse consecutive same-target `nz` byte-zero tests:
///    `or a; jr nz, L; ld a, <op2>; or a; jr nz, L` -> `or <op2>; jr nz, L`
///    (and chains `or <op1>; jr nz, L; ld a, <op2>; or a; jr nz, L` -> `or <op1>; or <op2>; jr nz, L`)
///    when `A` and flags are dead at `L`.
/// 2. Rewrite 16-bit constant subtract `ld rr, K; or a; sbc hl, rr` (with `rr` in `{DE, BC}`,
///    `K != 0`) into `ld rr, -K; add hl, rr` when `rr` and flags are dead afterwards.
pub(super) fn fuse_zero_tests_and_const_sub16(lines: &LineBuffer) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in spans {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        let next_in_bb = |mut idx: usize, del: &HashSet<usize>, fl: &[LirLine]| -> Option<usize> {
            while idx < end {
                if del.contains(&idx) {
                    idx += 1;
                    continue;
                }
                match &fl[idx - start].item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        idx += 1;
                    }
                    LirItem::Inst(_) => return Some(idx),
                    _ => return None,
                }
            }
            None
        };

        // Pass 1: fuse consecutive same-target `nz` byte-zero tests.
        let mut changed = true;
        while changed {
            changed = false;
            for i in start..end {
                if delete.contains(&i) {
                    continue;
                }
                let is_or_a = match &fn_lines[i - start].item {
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src,
                    }) => matches!(src, Op8::Reg(Reg8::A)),
                    _ => continue,
                };
                let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                    continue;
                };
                let (t1, br1_is_jp) = match &fn_lines[i1 - start].item {
                    LirItem::Inst(LirInst::Jr {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.clone(), false),
                    LirItem::Inst(LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.clone(), true),
                    _ => continue,
                };
                let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                    continue;
                };
                let op2 = match &fn_lines[i2 - start].item {
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: src @ (Op8::Reg(_) | Op8::HlInd | Op8::Indexed(_, _)),
                    }) if !matches!(src, Op8::Reg(Reg8::A)) => *src,
                    _ => continue,
                };
                let Some(i3) = next_in_bb(i2 + 1, &delete, &fn_lines) else {
                    continue;
                };
                if !matches!(
                    &fn_lines[i3 - start].item,
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    })
                ) {
                    continue;
                }
                let Some(i4) = next_in_bb(i3 + 1, &delete, &fn_lines) else {
                    continue;
                };
                let (t2, br2_is_jp) = match &fn_lines[i4 - start].item {
                    LirItem::Inst(LirInst::Jr {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.as_str(), false),
                    LirItem::Inst(LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.as_str(), true),
                    _ => continue,
                };
                if t1 != t2 {
                    continue;
                }
                let Some(&target_pos) = label_pos.get(t1.as_str()) else {
                    continue;
                };
                if !is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    target_pos,
                    RegSet::r8(Reg8::A),
                    FlagSet::ALL,
                ) {
                    continue;
                }
                if is_or_a {
                    fn_lines[i - start] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: op2,
                    });
                    delete.insert(i1);
                } else {
                    fn_lines[i1 - start] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: op2,
                    });
                }
                delete.insert(i2);
                delete.insert(i3);
                if br1_is_jp && !br2_is_jp {
                    fn_lines[i4 - start] = LirLine::from(LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target: t1,
                    });
                }
                changed = true;
                break;
            }
        }

        // Pass 2: `ld rr, K; or a; sbc hl, rr` -> `ld rr, -K; add hl, rr` when `rr` & flags dead.
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let (rr, k) = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Ld16Imm {
                    dst: rr @ (Reg16::DE | Reg16::BC),
                    val: SymExpr::Addr(k),
                }) if *k != 0 => (*rr, *k),
                _ => continue,
            };
            let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or | AluOp8::And,
                    src: Op8::Reg(Reg8::A),
                })
            ) {
                continue;
            }
            let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::SbcHl { src }) if *src == rr
            ) {
                continue;
            }
            let rr_mask = RegSet::r16(rr);
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i2 + 1,
                rr_mask,
                FlagSet::ALL,
            ) {
                continue;
            }
            fn_lines[i - start] = LirLine::from(LirInst::Ld16Imm {
                dst: rr,
                val: SymExpr::Addr(0u16.wrapping_sub(k)),
            });
            delete.insert(i1);
            fn_lines[i2 - start] = LirLine::from(LirInst::Add16 {
                dst: Reg16::HL,
                src: rr,
            });
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}
