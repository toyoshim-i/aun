//! Promotes stride loops whose base pointer is kept in `DE` (causing `DE <-> HL`
//! ping-pong and unhoisted `ld de, N` inside the loop) to keep the pointer in `HL`
//! with a hoisted `ld de, N` stride register (#598).

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::collect_fn_spans;
use super::{RuleKind, rule_view};
use crate::lir::{ControlFlow, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};

fn next_code_in_block(kinds: &[RuleKind], from: usize, end_incl: usize) -> Option<usize> {
    let mut i = from;
    while i <= end_incl {
        match &kinds[i] {
            RuleKind::EmptyOrComment => i += 1,
            RuleKind::Inst { .. } => return Some(i),
            _ => return None,
        }
    }
    None
}

fn is_ld8_reg(line: &LirLine, dst: Reg8, src: Reg8) -> bool {
    matches!(
        &line.item,
        LirItem::Inst(LirInst::Ld8 { dst: d, src: Op8::Reg(s) }) if *d == dst && *s == src
    )
}

/// Matches `ld h, d; ld l, e` or `ld l, e; ld h, d` starting at `pos` without crossing labels.
fn match_de_to_hl(
    lines: &[LirLine],
    kinds: &[RuleKind],
    pos: usize,
    end_incl: usize,
) -> Option<usize> {
    let next = next_code_in_block(kinds, pos + 1, end_incl)?;
    let pair = (is_ld8_reg(&lines[pos], Reg8::H, Reg8::D)
        && is_ld8_reg(&lines[next], Reg8::L, Reg8::E))
        || (is_ld8_reg(&lines[pos], Reg8::L, Reg8::E)
            && is_ld8_reg(&lines[next], Reg8::H, Reg8::D));
    pair.then_some(next)
}

/// Matches `ex de, hl` or `ld d, h; ld e, l` / `ld e, l; ld d, h` starting at `pos`.
fn match_hl_to_de(
    lines: &[LirLine],
    kinds: &[RuleKind],
    pos: usize,
    end_incl: usize,
) -> Option<Vec<usize>> {
    if matches!(&lines[pos].item, LirItem::Inst(LirInst::ExDeHl)) {
        return Some(vec![pos]);
    }
    let next = next_code_in_block(kinds, pos + 1, end_incl)?;
    let pair = (is_ld8_reg(&lines[pos], Reg8::D, Reg8::H)
        && is_ld8_reg(&lines[next], Reg8::E, Reg8::L))
        || (is_ld8_reg(&lines[pos], Reg8::E, Reg8::L)
            && is_ld8_reg(&lines[next], Reg8::D, Reg8::H));
    pair.then(|| vec![pos, next])
}

struct StrideMatch {
    stride: u16,
    add_idx: usize,
    delete_idxs: Vec<usize>,
    last_idx: usize,
    /// True if this stride step overwrites `HL` before reading it (Idioms A and B),
    /// false if it reads incoming `HL` (Idiom C).
    kills_incoming_hl: bool,
}

/// Matches a `DE += K` stride-update sequence starting at `pos`:
/// - Idiom A: `(ex de, hl | ld h, d; ld l, e); ld de, K; add hl, de; (ex de, hl | ld d, h; ld e, l)`
/// - Idiom B: `ld hl, K; add hl, de; (ex de, hl | ld d, h; ld e, l)`
/// - Idiom C: `ld de, K; add hl, de; (ex de, hl | ld d, h; ld e, l)`
fn match_stride_step(
    lines: &[LirLine],
    kinds: &[RuleKind],
    pos: usize,
    end_incl: usize,
) -> Option<StrideMatch> {
    // Idiom A: starts with `ex de, hl` or `ld h, d; ld l, e`.
    let lead_opt: Option<(Vec<usize>, usize)> =
        if matches!(&lines[pos].item, LirItem::Inst(LirInst::ExDeHl)) {
            Some((vec![pos], pos))
        } else {
            match_de_to_hl(lines, kinds, pos, end_incl).map(|end2| (vec![pos, end2], end2))
        };
    if let Some((mut del, after_lead)) = lead_opt
        && let Some(ld_de_idx) = next_code_in_block(kinds, after_lead + 1, end_incl)
        && let LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Addr(k),
        }) = &lines[ld_de_idx].item
        && let Some(add_idx) = next_code_in_block(kinds, ld_de_idx + 1, end_incl)
        && matches!(
            &lines[add_idx].item,
            LirItem::Inst(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE
            })
        )
        && let Some(tail_start) = next_code_in_block(kinds, add_idx + 1, end_incl)
        && let Some(tail_idxs) = match_hl_to_de(lines, kinds, tail_start, end_incl)
    {
        let last_idx = *tail_idxs.last().unwrap();
        del.push(ld_de_idx);
        del.extend(tail_idxs);
        return Some(StrideMatch {
            stride: *k,
            add_idx,
            delete_idxs: del,
            last_idx,
            kills_incoming_hl: true,
        });
    }

    // Idiom B: `ld hl, K; add hl, de; (ex de, hl | ld d, h; ld e, l)`
    if let LirItem::Inst(LirInst::Ld16Imm {
        dst: Reg16::HL,
        val: SymExpr::Addr(k),
    }) = &lines[pos].item
        && let Some(add_idx) = next_code_in_block(kinds, pos + 1, end_incl)
        && matches!(
            &lines[add_idx].item,
            LirItem::Inst(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE
            })
        )
        && let Some(tail_start) = next_code_in_block(kinds, add_idx + 1, end_incl)
        && let Some(tail_idxs) = match_hl_to_de(lines, kinds, tail_start, end_incl)
    {
        let last_idx = *tail_idxs.last().unwrap();
        let mut del = vec![pos];
        del.extend(tail_idxs);
        return Some(StrideMatch {
            stride: *k,
            add_idx,
            delete_idxs: del,
            last_idx,
            kills_incoming_hl: true,
        });
    }

    // Idiom C: `ld de, K; add hl, de; (ex de, hl | ld d, h; ld e, l)`
    if let LirItem::Inst(LirInst::Ld16Imm {
        dst: Reg16::DE,
        val: SymExpr::Addr(k),
    }) = &lines[pos].item
        && let Some(add_idx) = next_code_in_block(kinds, pos + 1, end_incl)
        && matches!(
            &lines[add_idx].item,
            LirItem::Inst(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE
            })
        )
        && let Some(tail_start) = next_code_in_block(kinds, add_idx + 1, end_incl)
        && let Some(tail_idxs) = match_hl_to_de(lines, kinds, tail_start, end_incl)
    {
        let last_idx = *tail_idxs.last().unwrap();
        let mut del = vec![pos];
        del.extend(tail_idxs);
        return Some(StrideMatch {
            stride: *k,
            add_idx,
            delete_idxs: del,
            last_idx,
            kills_incoming_hl: false,
        });
    }

    None
}

fn reg16_regs(r: Reg16) -> (Reg8, Reg8) {
    match r {
        Reg16::DE => (Reg8::D, Reg8::E),
        Reg16::HL => (Reg8::H, Reg8::L),
        Reg16::BC => (Reg8::B, Reg8::C),
        _ => (Reg8::H, Reg8::L),
    }
}

/// Forward worklist verifying that `pair` is dead (overwritten before read, or reaches
/// `ret` / external tail `jp` whose live/uses annotation excludes `pair`) along all paths
/// starting from `starts` inside `start..end`.
fn is_regpair_dead_from(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    starts: &[usize],
    pair: Reg16,
) -> bool {
    let mask = RegSet::r16(pair);
    let (hi, lo) = reg16_regs(pair);
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: Vec<usize> = starts.to_vec();

    while let Some(mut cur) = work.pop() {
        while cur < end {
            if !visited.insert(cur) {
                break;
            }
            if visited.len() > 256 || lines[cur].is_barrier() {
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment | RuleKind::Label(_) => {
                    cur += 1;
                }
                RuleKind::Directive => return false,
                RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } => {
                    if matches!(inst, LirInst::Raw(_))
                        || matches!(mnemonic.as_str(), "call" | "rst" | "reti" | "retn" | "exx")
                    {
                        return false;
                    }
                    if mnemonic == "ret" {
                        if lines[cur]
                            .annotations
                            .live
                            .as_ref()
                            .is_none_or(|regs| regs.iter().any(|r| *r == hi || *r == lo))
                        {
                            return false;
                        }
                        if ops.is_empty() {
                            break;
                        }
                        cur += 1;
                        continue;
                    }
                    let eff = inst.effects();
                    if eff.reads.intersects(mask) {
                        return false;
                    }
                    if eff.writes.contains(mask) {
                        break;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                        if let Some(tgt) = ops.last() {
                            if let Some(&tp) = label_pos.get(tgt.trim()) {
                                work.push(tp);
                                if is_uncond {
                                    break;
                                }
                                cur += 1;
                                continue;
                            }
                            // External tail-call jump: consult `@uses` annotation if present.
                            if is_uncond
                                && mnemonic == "jp"
                                && let Some(uses) = &lines[cur].annotations.uses
                                && !uses.iter().any(|r| *r == hi || *r == lo)
                            {
                                break;
                            }
                        }
                        return false;
                    }
                    cur += 1;
                }
            }
        }
    }
    true
}

/// Verifies that along all paths starting at `hdr + 1` inside `hdr..=be`, `HL` is never
/// read before hitting an instruction in `hl_kill_starts` (a `DE -> HL` copy or an
/// Idiom A/B stride step). Exits out of `hdr..=be` are safe because callers also verify
/// `HL` is dead on every exit.
fn is_hl_not_live_in_loop(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    hdr: usize,
    be: usize,
    hl_kill_starts: &HashSet<usize>,
) -> bool {
    let hl_mask = RegSet::r16(Reg16::HL);
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: Vec<usize> = vec![hdr + 1];

    while let Some(mut cur) = work.pop() {
        while cur <= be {
            if !visited.insert(cur) {
                break;
            }
            if hl_kill_starts.contains(&cur) {
                break;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment | RuleKind::Label(_) => {
                    cur += 1;
                }
                RuleKind::Directive => return false,
                RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } => {
                    if mnemonic == "ret" {
                        if ops.is_empty() {
                            break;
                        }
                        cur += 1;
                        continue;
                    }
                    let eff = inst.effects();
                    if eff.reads.intersects(hl_mask) {
                        return false;
                    }
                    if eff.writes.contains(hl_mask) {
                        break;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                        if let Some(tgt) = ops.last()
                            && let Some(&tp) = label_pos.get(tgt.trim())
                            && tp >= hdr
                            && tp <= be
                        {
                            work.push(tp);
                        }
                        if is_uncond {
                            break;
                        }
                    }
                    cur += 1;
                }
            }
        }
    }
    true
}

/// Keeps a strided loop's `DE` pointer in `HL` and hoists the constant `DE` stride to
/// the loop preheader, eliminating per-iteration `ld h, d; ld l, e` and `ex de, hl`
/// ping-pong (#598).
pub(super) fn promote_de_stride_loop_to_hl(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let de_mask = RegSet::r16(Reg16::DE);
    let hl_mask = RegSet::r16(Reg16::HL);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (i, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + i);
            }
        }

        let mut edges: Vec<(usize, Option<usize>)> = Vec::new();
        for (i, kind) in kinds.iter().enumerate().take(end).skip(start + 1) {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && matches!(mnemonic.as_str(), "djnz" | "jr" | "jp")
                && let Some(tgt) = ops.last()
                && !tgt.trim().starts_with('(')
            {
                edges.push((i, label_pos.get(tgt.trim()).copied()));
            }
        }

        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut claimed_ranges: Vec<(usize, usize)> = Vec::new();

        for &(be, tgt_opt) in &edges {
            let Some(hdr) = tgt_opt else { continue };
            if !(start < hdr && hdr < be) {
                continue;
            }
            if claimed_ranges.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }

            // Verify fallthrough entry into `hdr`.
            let mut prev = hdr;
            let mut prev_ok = false;
            while prev > start {
                prev -= 1;
                match &kinds[prev] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) => {
                        prev_ok = true;
                        break;
                    }
                    RuleKind::Directive => break,
                    RuleKind::Inst { mnemonic, ops, .. } => {
                        let uncond = (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1)
                            || (matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                                && ops.is_empty());
                        prev_ok = !uncond;
                        break;
                    }
                }
            }
            if !prev_ok {
                continue;
            }

            // No external branch/jump may enter `hdr..=be`.
            let external_entry = edges.iter().any(|&(src, tgt)| {
                (src < hdr || src > be) && tgt.is_some_and(|t| t >= hdr && t <= be)
            });
            if external_entry {
                continue;
            }

            let mut stride_val: Option<u16> = None;
            let mut loop_deletes: Vec<usize> = Vec::new();
            let mut hl_kill_starts: HashSet<usize> = HashSet::new();
            let mut loop_ok = true;
            let mut i = hdr + 1;
            while i <= be {
                if lines[i].is_barrier() {
                    loop_ok = false;
                    break;
                }
                match &kinds[i] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => {
                        i += 1;
                    }
                    RuleKind::Directive => {
                        loop_ok = false;
                        break;
                    }
                    RuleKind::Inst { mnemonic, inst, .. } => {
                        if matches!(inst, LirInst::Raw(_))
                            || matches!(
                                mnemonic.as_str(),
                                "call"
                                    | "rst"
                                    | "reti"
                                    | "retn"
                                    | "exx"
                                    | "ldir"
                                    | "lddr"
                                    | "ldi"
                                    | "ldd"
                                    | "cpir"
                                    | "cpdr"
                                    | "cpi"
                                    | "cpd"
                            )
                        {
                            loop_ok = false;
                            break;
                        }
                        // Check stride step BEFORE bare `DE -> HL` copy, because Idiom A
                        // can begin with `ld h, d; ld l, e`.
                        if let Some(sm) = match_stride_step(lines, &kinds, i, be) {
                            if stride_val.is_some_and(|prev_k| prev_k != sm.stride) {
                                loop_ok = false;
                                break;
                            }
                            stride_val = Some(sm.stride);
                            if sm.kills_incoming_hl {
                                hl_kill_starts.insert(i);
                            }
                            let _ = sm.add_idx;
                            loop_deletes.extend(sm.delete_idxs);
                            i = sm.last_idx + 1;
                            continue;
                        }
                        // Match `ld h, d; ld l, e` / `ld l, e; ld h, d`.
                        if let Some(end2) = match_de_to_hl(lines, &kinds, i, be) {
                            hl_kill_starts.insert(i);
                            loop_deletes.push(i);
                            loop_deletes.push(end2);
                            i = end2 + 1;
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.reads.intersects(de_mask)
                            || eff.writes.intersects(de_mask)
                            || eff.writes.intersects(hl_mask)
                            || matches!(
                                eff.flow,
                                ControlFlow::Unknown | ControlFlow::Indirect { .. }
                            )
                        {
                            loop_ok = false;
                            break;
                        }
                        i += 1;
                    }
                }
            }
            let Some(k) = stride_val else { continue };
            if !loop_ok || loop_deletes.is_empty() {
                continue;
            }

            // Prove `HL` is not live-in to `hdr`.
            if !is_hl_not_live_in_loop(&kinds, &label_pos, hdr, be, &hl_kill_starts) {
                continue;
            }

            // Collect exit points and verify BOTH `DE` and `HL` are dead on every exit.
            let mut exit_starts: Vec<usize> = Vec::new();
            let mut exit_ok = true;
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[be] {
                let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                if !is_uncond && be + 1 < end {
                    exit_starts.push(be + 1);
                }
            }
            for &(src, tgt) in &edges {
                if src >= hdr && src <= be {
                    match tgt {
                        Some(t) if t < hdr || t > be => exit_starts.push(t),
                        Some(_) => {}
                        None => {
                            // External tail-call jump: allow only if `@uses` proves both DE & HL dead.
                            let ok_ext = matches!(&kinds[src], RuleKind::Inst { mnemonic, ops, .. }
                                if mnemonic == "jp" && ops.len() == 1)
                                && lines[src].annotations.uses.as_ref().is_some_and(|uses| {
                                    !uses
                                        .iter()
                                        .any(|r| matches!(r, Reg8::D | Reg8::E | Reg8::H | Reg8::L))
                                });
                            if !ok_ext {
                                exit_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            if !exit_ok {
                continue;
            }
            for idx in (hdr + 1)..=be {
                if let RuleKind::Inst { mnemonic, .. } = &kinds[idx]
                    && mnemonic == "ret"
                    && lines[idx].annotations.live.as_ref().is_none_or(|regs| {
                        regs.iter()
                            .any(|r| matches!(r, Reg8::D | Reg8::E | Reg8::H | Reg8::L))
                    })
                {
                    exit_ok = false;
                    break;
                }
            }
            if !exit_ok {
                continue;
            }
            if !is_regpair_dead_from(lines, &kinds, &label_pos, end, &exit_starts, Reg16::DE)
                || !is_regpair_dead_from(lines, &kinds, &label_pos, end, &exit_starts, Reg16::HL)
            {
                continue;
            }

            // Inspect preheader immediately preceding `hdr` in the same basic block to fold
            // `DE` initialization into `HL` directly where possible.
            let mut pre_deletes: Vec<usize> = Vec::new();
            let mut pre_replace: Option<(usize, LirLine)> = None;
            let mut need_pre_ex = true;
            let mut p = hdr;
            while p > start {
                p -= 1;
                if lines[p].is_barrier() || claimed_ranges.iter().any(|&(a, b)| p >= a && p <= b) {
                    break;
                }
                match &kinds[p] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { mnemonic, inst, .. } => {
                        if matches!(
                            mnemonic.as_str(),
                            "jp" | "jr" | "djnz" | "call" | "rst" | "ret" | "reti" | "retn" | "exx"
                        ) {
                            break;
                        }
                        if matches!(inst, LirInst::ExDeHl) {
                            if !delete_indices.contains(&p) && !replace_line.contains_key(&p) {
                                pre_deletes.push(p);
                                need_pre_ex = false;
                            }
                            break;
                        }
                        if let LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val,
                        } = inst
                        {
                            if !delete_indices.contains(&p) && !replace_line.contains_key(&p) {
                                pre_replace = Some((
                                    p,
                                    LirLine::from(LirInst::Ld16Imm {
                                        dst: Reg16::HL,
                                        val: val.clone(),
                                    }),
                                ));
                                need_pre_ex = false;
                            }
                            break;
                        }
                        if let LirInst::Ld16Mem {
                            dst: Reg16::DE,
                            addr,
                        } = inst
                        {
                            if !delete_indices.contains(&p) && !replace_line.contains_key(&p) {
                                pre_replace = Some((
                                    p,
                                    LirLine::from(LirInst::Ld16Mem {
                                        dst: Reg16::HL,
                                        addr: addr.clone(),
                                    }),
                                ));
                                need_pre_ex = false;
                            }
                            break;
                        }
                        // Check `ld d, h; ld e, l` or `ld e, l; ld d, h` ending at `p`.
                        if is_ld8_reg(&lines[p], Reg8::E, Reg8::L)
                            || is_ld8_reg(&lines[p], Reg8::D, Reg8::H)
                        {
                            let want_prev = if is_ld8_reg(&lines[p], Reg8::E, Reg8::L) {
                                (Reg8::D, Reg8::H)
                            } else {
                                (Reg8::E, Reg8::L)
                            };
                            let mut q = p;
                            while q > start && matches!(kinds[q - 1], RuleKind::EmptyOrComment) {
                                q -= 1;
                            }
                            if q > start
                                && is_ld8_reg(&lines[q - 1], want_prev.0, want_prev.1)
                                && !delete_indices.contains(&p)
                                && !delete_indices.contains(&(q - 1))
                            {
                                pre_deletes.push(q - 1);
                                pre_deletes.push(p);
                                need_pre_ex = false;
                            }
                            break;
                        }
                        let eff = inst.effects();
                        if eff.reads.intersects(de_mask)
                            || eff.writes.intersects(de_mask)
                            || eff.reads.intersects(hl_mask)
                            || eff.writes.intersects(hl_mask)
                        {
                            break;
                        }
                    }
                }
            }

            let mut pre_insns = Vec::with_capacity(2);
            if need_pre_ex {
                pre_insns.push(LirLine::from(LirInst::ExDeHl));
            }
            pre_insns.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(k),
            }));

            insert_before.insert(hdr, pre_insns);
            for idx in pre_deletes {
                delete_indices.insert(idx);
            }
            if let Some((idx, line)) = pre_replace {
                replace_line.insert(idx, line);
            }
            for idx in loop_deletes {
                delete_indices.insert(idx);
            }
            claimed_ranges.push((hdr, be));
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(insns) = insert_before.get(&i) {
                for ins in insns {
                    out.push(ins.clone());
                }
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
