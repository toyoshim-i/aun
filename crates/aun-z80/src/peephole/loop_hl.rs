//! Promotes stride loops whose base pointer is kept in `DE` (causing `DE <-> HL`
//! ping-pong and unhoisted `ld de, N` inside the loop) to keep the pointer in `HL`
//! with a hoisted `ld de, N` stride register (#598).

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16,
    RegSet, SymExpr,
};

pub(super) fn is_non_volatile_barrier(line: &LirLine) -> bool {
    line.is_barrier()
        && !matches!(
            line.annotations.region,
            Some(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
        )
}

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

/// Forward worklist verifying that `pair` is dead (overwritten before read, or reaches
/// `ret` / external tail `jp` whose live/uses annotation excludes `pair`) along all paths
/// starting from `starts` inside `start..end`.
pub(super) fn is_regpair_dead_from(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    starts: &[usize],
    pair: Reg16,
) -> bool {
    let full_mask = RegSet::r16(pair);
    let mut visited: HashSet<(usize, u16)> = HashSet::new();
    let mut work: Vec<(usize, RegSet)> = starts.iter().map(|&s| (s, full_mask)).collect();

    while let Some((mut cur, mut rem)) = work.pop() {
        while cur < end {
            if rem == RegSet::NONE {
                break;
            }
            if !visited.insert((cur, rem.bits())) {
                break;
            }
            if visited.len() > 256 || is_non_volatile_barrier(&lines[cur]) {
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
                            .is_none_or(|regs| regs.iter().any(|&r| rem.intersects(RegSet::r8(r))))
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
                    if eff.reads.intersects(rem) {
                        return false;
                    }
                    rem = rem.without(eff.writes);
                    if rem == RegSet::NONE {
                        break;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                        if let Some(tgt) = ops.last() {
                            if let Some(&tp) = label_pos.get(tgt.trim()) {
                                work.push((tp, rem));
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
                                && !uses.iter().any(|&r| rem.intersects(RegSet::r8(r)))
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
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();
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
            let mut inc_dec_de: Vec<(usize, LirInst)> = Vec::new();
            let mut saw_ex_pair = false;
            let mut loop_deletes: Vec<usize> = Vec::new();
            let mut hl_kill_starts: HashSet<usize> = HashSet::new();
            let mut loop_ok = true;
            // #823: Also recognize a single-block loop wrapped in paired `ex de, hl; ...; ex de, hl`
            // (e.g. `ex de, hl; ld (hl), 0xAA; inc hl; ex de, hl; djnz`) where no interior
            // instruction touches `DE`. Hoisting `ex de, hl` before `hdr` keeps the pointer in `HL`.
            let first_body_code = next_code_in_block(&kinds, hdr + 1, be.saturating_sub(1));
            let last_body_code = ((hdr + 1)..be)
                .rev()
                .find(|&k| matches!(kinds[k], RuleKind::Inst { .. }));
            if let (Some(f_idx), Some(l_idx)) = (first_body_code, last_body_code)
                && f_idx < l_idx
                && matches!(
                    (&kinds[f_idx], &kinds[l_idx]),
                    (
                        RuleKind::Inst {
                            inst: LirInst::ExDeHl,
                            ..
                        },
                        RuleKind::Inst {
                            inst: LirInst::ExDeHl,
                            ..
                        }
                    )
                )
            {
                let mut pair_ok = true;
                for k in (f_idx + 1)..l_idx {
                    if is_non_volatile_barrier(&lines[k]) {
                        pair_ok = false;
                        break;
                    }
                    match &kinds[k] {
                        RuleKind::EmptyOrComment => {}
                        RuleKind::Label(_) | RuleKind::Directive => {
                            pair_ok = false;
                            break;
                        }
                        RuleKind::Inst { inst, .. } => {
                            let eff = inst.effects();
                            if eff.reads.intersects(de_mask)
                                || eff.writes.intersects(de_mask)
                                || matches!(
                                    eff.flow,
                                    ControlFlow::Unknown | ControlFlow::Indirect { .. }
                                )
                            {
                                pair_ok = false;
                                break;
                            }
                        }
                    }
                }
                if pair_ok {
                    saw_ex_pair = true;
                    hl_kill_starts.insert(f_idx);
                    loop_deletes.push(f_idx);
                    loop_deletes.push(l_idx);
                }
            }
            let mut i = if saw_ex_pair { be + 1 } else { hdr + 1 };
            while i <= be {
                if is_non_volatile_barrier(&lines[i]) {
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
                        if matches!(inst, LirInst::Inc16(Reg16::DE) | LirInst::Dec16(Reg16::DE)) {
                            let repl = if matches!(inst, LirInst::Inc16(_)) {
                                LirInst::Inc16(Reg16::HL)
                            } else {
                                LirInst::Dec16(Reg16::HL)
                            };
                            inc_dec_de.push((i, repl));
                            i += 1;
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
            if (!saw_ex_pair && stride_val.is_none() && inc_dec_de.is_empty())
                || (stride_val.is_some() && !inc_dec_de.is_empty())
                || !loop_ok
                || loop_deletes.is_empty()
            {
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
            let hl_dead_after =
                is_regpair_dead_from(lines, &kinds, &label_pos, end, &exit_starts, Reg16::HL);
            let de_dead_after =
                is_regpair_dead_from(lines, &kinds, &label_pos, end, &exit_starts, Reg16::DE);
            if !hl_dead_after {
                continue;
            }
            let need_post_ex = if de_dead_after {
                false
            } else if stride_val.is_none() && exit_starts == [be + 1] {
                true
            } else {
                continue;
            };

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
            if let Some(k) = stride_val {
                pre_insns.push(LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: SymExpr::Addr(k),
                }));
            }

            if !pre_insns.is_empty() {
                insert_before.insert(hdr, pre_insns);
            }
            if need_post_ex {
                insert_after
                    .entry(be)
                    .or_default()
                    .push(LirLine::from(LirInst::ExDeHl));
            }
            for (idx, repl_inst) in inc_dec_de {
                replace_line.insert(idx, LirLine::from(repl_inst));
            }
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
            if let Some(post) = insert_after.get(&i) {
                for ins in post {
                    out.push(ins.clone());
                }
            }
        }
    }

    out
}

fn bias_sym_expr(expr: &SymExpr, disp: i8) -> Option<SymExpr> {
    if disp == 0 {
        return Some(expr.clone());
    }
    match expr {
        SymExpr::Addr(a) => Some(SymExpr::Addr(a.wrapping_add(disp as i16 as u16))),
        SymExpr::Sym(s) => Some(SymExpr::SymOffset(s.clone(), i16::from(disp))),
        SymExpr::SymOffset(s, off) => {
            let next = off.checked_add(i16::from(disp))?;
            Some(if next == 0 {
                SymExpr::Sym(s.clone())
            } else {
                SymExpr::SymOffset(s.clone(), next)
            })
        }
    }
}

/// If `inst` references `IX`, returns `Some((rewritten_hl_inst, opt_disp))` when it is either:
/// - a single `(ix + d)` memory access rewritten to `(hl)` (returning `Some(d)`), or
/// - an `IX` pointer step (`add ix, bc|de|sp|ix`, `inc ix`, `dec ix`) rewritten to `HL` (`None`).
///
/// Returns `None` if `inst` touches `IX` in any other unsupported way.
pub(super) fn rewrite_ix_loop_inst(inst: &LirInst) -> Option<(LirInst, Option<i8>)> {
    match inst {
        LirInst::Ld8 {
            dst,
            src: Op8::Indexed(IndexReg::IX, d),
        } if !matches!(dst, Reg8::H | Reg8::L) => Some((
            LirInst::Ld8 {
                dst: *dst,
                src: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::LdInd8 {
            reg: IndexReg::IX,
            disp,
            src,
        } if !matches!(
            src,
            Op8::Reg(Reg8::H | Reg8::L) | Op8::HlInd | Op8::Indexed(_, _)
        ) =>
        {
            Some((LirInst::StHlInd8 { src: *src }, Some(*disp)))
        }
        LirInst::Alu8 {
            op,
            src: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Alu8 {
                op: *op,
                src: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Inc8(Op8::Indexed(IndexReg::IX, d)) => Some((LirInst::Inc8(Op8::HlInd), Some(*d))),
        LirInst::Dec8(Op8::Indexed(IndexReg::IX, d)) => Some((LirInst::Dec8(Op8::HlInd), Some(*d))),
        LirInst::Shift8 {
            op,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Shift8 {
                op: *op,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Bit {
            bit,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Bit {
                bit: *bit,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Set {
            bit,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Set {
                bit: *bit,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Res {
            bit,
            target: Op8::Indexed(IndexReg::IX, d),
        } => Some((
            LirInst::Res {
                bit: *bit,
                target: Op8::HlInd,
            },
            Some(*d),
        )),
        LirInst::Add16 {
            dst: Reg16::IX,
            src,
        } => {
            let new_src = match src {
                Reg16::BC => Reg16::BC,
                Reg16::DE => Reg16::DE,
                Reg16::SP => Reg16::SP,
                Reg16::IX => Reg16::HL,
                _ => return None,
            };
            Some((
                LirInst::Add16 {
                    dst: Reg16::HL,
                    src: new_src,
                },
                None,
            ))
        }
        LirInst::Inc16(Reg16::IX) => Some((LirInst::Inc16(Reg16::HL), None)),
        LirInst::Dec16(Reg16::IX) => Some((LirInst::Dec16(Reg16::HL), None)),
        _ => None,
    }
}

fn rewrite_iy_loop_inst_to_de(inst: &LirInst) -> Option<(LirInst, bool)> {
    match inst {
        LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Indexed(IndexReg::IY, 0),
        } => Some((LirInst::LdAInd16(Reg16::DE), false)),
        LirInst::LdInd8 {
            reg: IndexReg::IY,
            disp: 0,
            src: Op8::Reg(Reg8::A),
        } => Some((LirInst::StInd16A(Reg16::DE), false)),
        LirInst::Inc16(Reg16::IY) => Some((LirInst::Inc16(Reg16::DE), true)),
        LirInst::Dec16(Reg16::IY) => Some((LirInst::Dec16(Reg16::DE), true)),
        _ => None,
    }
}

/// Folds `ld r, (ix/iy + d); ld dst, a; ld a, r` -> `ld dst, a; ld a, (ix/iy + d)` when `r`
/// is a dead 8-bit scratch register (`r != dst`), saving 1 B + 4 T and freeing `r` (e.g. `E`
/// in `set_pal`, #672) so `DE` can hold the second array pointer instead of `IY`.
fn fold_dead_indexed_load_through_reg(lines: &[LirLine]) -> Vec<LirLine> {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = Vec::with_capacity(lines.len());
    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut i = start;
        while i < end {
            if i + 2 < end
                && !lines[i].is_barrier()
                && !lines[i].inline_asm
                && !lines[i + 1].is_barrier()
                && !lines[i + 1].inline_asm
                && !lines[i + 2].is_barrier()
                && !lines[i + 2].inline_asm
                && let RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst: r,
                            src: Op8::Indexed(idx_reg, disp),
                        },
                    ..
                } = &kinds[i]
                && *r != Reg8::A
                && let RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst: mid_dst,
                            src: Op8::Reg(Reg8::A),
                        },
                    ..
                } = &kinds[i + 1]
                && *mid_dst != *r
                && *mid_dst != Reg8::A
                && let RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(r2),
                        },
                    ..
                } = &kinds[i + 2]
                && *r2 == *r
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i + 3,
                    RegSet::r8(*r),
                    FlagSet::NONE,
                )
            {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: *mid_dst,
                    src: Op8::Reg(Reg8::A),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Indexed(*idx_reg, *disp),
                }));
                i += 3;
                continue;
            }
            out.push(lines[i].clone());
            i += 1;
        }
    }
    out
}

/// Demotes single-field `IX` struct-array scan loops (`ld ix, BASE; ... (ix + K) ...; add ix, de; djnz`)
/// to biased `HL = BASE + K` with `(hl)` and `add hl, de` when `HL` is unused inside the loop and
/// both `HL` and `IX` are dead on all loop exits, then strips any now-unused `push ix` / `pop ix`
/// prologue/epilogue pair (#607). Also demotes sequential `push hl; pop ix` (+ optional
/// `ex de, hl; push hl; pop iy`) array-parameter loops into `HL` / `DE` (#672).
pub(super) fn demote_single_field_ix_loop_to_biased_hl(lines: &[LirLine]) -> LineBuffer {
    let folded = fold_dead_indexed_load_through_reg(lines);
    let lines = folded.as_slice();
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut fn_span_map: HashMap<&str, (usize, usize)> = HashMap::with_capacity(fn_spans.len());
    for &(s, e) in &fn_spans {
        if let RuleKind::Label(lbl) = &kinds[s] {
            fn_span_map.insert(lbl.as_str(), (s, e));
        }
    }
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);
    let de_mask = RegSet::r16(Reg16::DE);
    let ix_mask = RegSet::r16(Reg16::IX);
    let iy_mask = RegSet::r16(Reg16::IY);
    let callee_preserves_reg =
        |target: &str, reg: Reg16| -> bool {
            let Some(&(fs, fe)) = fn_span_map.get(target) else {
                return super::hal_cleanups_ext::module_callee_preserves_reg(target, reg);
            };
            let mask = RegSet::r16(reg);
            for idx in (fs + 1)..fe {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    return false;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
                    RuleKind::Directive => return false,
                    RuleKind::Inst { inst, .. } => {
                        if matches!(inst, LirInst::Ret(_)) {
                            if reg == Reg16::HL
                                && lines[idx].annotations.live.as_ref().is_none_or(|l| {
                                    l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                })
                            {
                                return false;
                            }
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || !matches!(eff.flow, ControlFlow::Next | ControlFlow::Branch { .. })
                            || eff.reads.intersects(mask)
                            || eff.writes.intersects(mask)
                        {
                            return false;
                        }
                    }
                }
            }
            true
        };
    let callee_preserves_hl = |target: &str| callee_preserves_reg(target, Reg16::HL);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // Collect all backward branches `(hdr, backedge)` in this function span.
        let mut backedges: Vec<(usize, usize)> = Vec::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Inst { inst, .. } = kind
                && let Some(target) = match inst {
                    LirInst::Djnz(t)
                    | LirInst::Jr { target: t, .. }
                    | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                    _ => None,
                }
                && let Some(&hdr) = label_pos.get(target)
                && hdr < idx
            {
                backedges.push((hdr, idx));
            }
        }

        let mut replace_line: HashMap<usize, Option<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut claimed_ranges: Vec<(usize, usize)> = Vec::new();

        for (hdr, be) in backedges {
            if claimed_ranges.iter().any(|&(a, b)| !(be < a || hdr > b)) {
                continue;
            }
            // Reject loops with any external entry into `(hdr..=be)` (other than fallthrough at `hdr`).
            let mut has_ext_entry = false;
            for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
                if idx >= hdr && idx <= be {
                    continue;
                }
                if let RuleKind::Inst { inst, .. } = kind
                    && let Some(target) = match inst {
                        LirInst::Djnz(t)
                        | LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                        _ => None,
                    }
                    && let Some(&tp) = label_pos.get(target)
                    && tp >= hdr
                    && tp <= be
                {
                    has_ext_entry = true;
                    break;
                }
            }
            if has_ext_entry {
                continue;
            }

            // Scan loop body `(hdr + 1)..=be`:
            // - No calls, barriers, inline asm, or `HL` uses/defs.
            // - All `IX` uses must be a single constant displacement `d` plus `IX` step ops.
            let mut single_disp: Option<i8> = None;
            let mut saw_disp = false;
            let mut saw_step = false;
            let mut loop_rewrites: Vec<(usize, LirLine)> = Vec::new();
            let mut exit_starts: Vec<usize> = Vec::new();
            let mut body_ok = true;
            // Track consecutive 2-store `(ix + 0) = v0; (ix + 1) = v1; inc ix; inc ix` (#691).
            let mut ix_ops: Vec<(usize, LirInst, Option<i8>)> = Vec::new();

            for idx in (hdr + 1)..=be {
                let is_vol_region = matches!(
                    lines[idx].item,
                    LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
                );
                if is_vol_region {
                    continue;
                }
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
                        // Allow internal `call`s whose body is proven to neither read nor
                        // clobber `HL` (e.g. a leaf `io_in` helper clobbering only `A`/`F`, #684).
                        if let LirInst::Call { target, .. } = inst {
                            if !callee_preserves_hl(target.as_str()) {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        if matches!(inst, LirInst::Ret(_)) {
                            let hl_dead =
                                lines[idx].annotations.live.as_ref().is_some_and(|l| {
                                    !l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                            if !hl_dead {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || !matches!(eff.flow, ControlFlow::Next | ControlFlow::Branch { .. })
                            || eff.reads.intersects(hl_mask)
                            || eff.writes.intersects(hl_mask)
                        {
                            body_ok = false;
                            break;
                        }
                        // Collect exits outside `(hdr..=be)`.
                        if let Some(target) = match inst {
                            LirInst::Djnz(t)
                            | LirInst::Jr { target: t, .. }
                            | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                            _ => None,
                        } {
                            match label_pos.get(target) {
                                Some(&tp) if tp >= hdr && tp <= be => {}
                                Some(&tp) => exit_starts.push(tp + 1),
                                None => {
                                    body_ok = false;
                                    break;
                                }
                            }
                        }
                        if eff.reads.intersects(ix_mask) || eff.writes.intersects(ix_mask) {
                            let Some((new_inst, disp_opt)) = rewrite_ix_loop_inst(inst) else {
                                body_ok = false;
                                break;
                            };
                            ix_ops.push((idx, new_inst.clone(), disp_opt));
                            if let Some(d) = disp_opt {
                                if !saw_disp {
                                    saw_disp = true;
                                    single_disp = Some(d);
                                } else if single_disp != Some(d) {
                                    // Defer rejection: may still match 2-store `(ix+0)/(ix+1); inc ix; inc ix`.
                                    single_disp = None;
                                }
                            } else {
                                saw_step = true;
                            }
                            loop_rewrites.push((idx, LirLine::from(new_inst)));
                        }
                    }
                }
            }
            // Check 2-store consecutive `(ix + 0) = v0; (ix + 1) = v1; inc ix; inc ix` ->
            // `ld (hl), v0; inc hl; ld (hl), v1; inc hl` (#691).
            if body_ok
                && single_disp.is_none()
                && ix_ops.len() == 4
                && ix_ops[0].2 == Some(0)
                && ix_ops[1].2 == Some(1)
                && ix_ops[2].2.is_none()
                && ix_ops[3].2.is_none()
                && matches!(ix_ops[0].1, LirInst::StHlInd8 { .. })
                && matches!(ix_ops[1].1, LirInst::StHlInd8 { .. })
                && matches!(ix_ops[2].1, LirInst::Inc16(Reg16::HL))
                && matches!(ix_ops[3].1, LirInst::Inc16(Reg16::HL))
                && ((ix_ops[0].0 + 1)..ix_ops[3].0).all(|k| {
                    k == ix_ops[1].0
                        || k == ix_ops[2].0
                        || matches!(kinds[k], RuleKind::EmptyOrComment)
                })
            {
                single_disp = Some(0);
                saw_step = true;
                loop_rewrites = vec![
                    (ix_ops[0].0, LirLine::from(ix_ops[0].1.clone())),
                    (ix_ops[1].0, LirLine::from(LirInst::Inc16(Reg16::HL))),
                    (ix_ops[2].0, LirLine::from(ix_ops[1].1.clone())),
                    (ix_ops[3].0, LirLine::from(LirInst::Inc16(Reg16::HL))),
                ];
            }
            // #889: 2-store strided `(ix + 0) = v0; (ix + 1) = v1; add ix, de` ->
            // `ld (hl), v0; inc hl; ld (hl), v1; add hl, de` with preheader `ld de, stride - 1`.
            let mut strided_2store: Option<(usize, u16, usize)> = None;
            if body_ok
                && single_disp.is_none()
                && ix_ops.len() == 3
                && ix_ops[0].2 == Some(0)
                && ix_ops[1].2 == Some(1)
                && ix_ops[2].2.is_none()
                && matches!(ix_ops[0].1, LirInst::StHlInd8 { .. })
                && matches!(ix_ops[1].1, LirInst::StHlInd8 { .. })
                && matches!(
                    ix_ops[2].1,
                    LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE
                    }
                )
                && ((ix_ops[0].0 + 1)..ix_ops[2].0)
                    .all(|k| k == ix_ops[1].0 || matches!(kinds[k], RuleKind::EmptyOrComment))
                && ((hdr + 1)..=be).all(|k| {
                    k == ix_ops[2].0
                        || !matches!(&kinds[k], RuleKind::Inst { inst, .. } if {
                            let e = inst.effects();
                            e.reads.intersects(de_mask) || e.writes.intersects(de_mask)
                        })
                })
            {
                let mut q = hdr;
                while q > start {
                    q -= 1;
                    if matches!(kinds[q], RuleKind::EmptyOrComment) {
                        continue;
                    }
                    if let RuleKind::Inst {
                        inst:
                            LirInst::Ld16Imm {
                                dst: Reg16::DE,
                                val: SymExpr::Addr(stride),
                            },
                        ..
                    } = &kinds[q]
                        && *stride >= 1
                        && !replace_line.contains_key(&q)
                    {
                        strided_2store = Some((q, *stride - 1, ix_ops[0].0));
                    }
                    break;
                }
                if strided_2store.is_some()
                    && exit_starts
                        .iter()
                        .copied()
                        .chain((be + 1 < end).then_some(be + 1))
                        .all(|es| {
                            is_dead_at(lines, &kinds, end, &label_pos, es, de_mask, FlagSet::NONE)
                        })
                {
                    single_disp = Some(0);
                    saw_step = true;
                    loop_rewrites = ix_ops
                        .iter()
                        .map(|(i, inst, _)| (*i, LirLine::from(inst.clone())))
                        .collect();
                } else {
                    strided_2store = None;
                }
            }
            let Some(disp) = single_disp else {
                continue;
            };
            if !body_ok || !saw_step {
                continue;
            }
            if be + 1 < end {
                exit_starts.push(be + 1);
            }

            // Both `HL` and `IX` must be dead on every loop exit.
            if !exit_starts.iter().all(|&es| {
                is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    es,
                    hl_mask | ix_mask,
                    FlagSet::NONE,
                )
            }) {
                continue;
            }

            // Walk backward in the preheader (same basic block before `hdr`) to find:
            // - `ld ix, BASE` (any single displacement `disp`),
            // - `push hl; pop ix` (when `disp == 0`, #672), or
            // - `push hl; pop ix; ex de, hl; push hl; pop iy` (when `disp == 0`, #672)
            // with no intervening `IX` or `HL` touch.
            enum PreInit {
                Imm(usize, SymExpr),
                Mem(usize, SymExpr),
                PushHlPopIx(usize, usize),
                PushDePopIx(usize, usize),
                DualHlDeToIxIy {
                    push_hl1: usize,
                    pop_ix: usize,
                    ex_de_hl: usize,
                    push_hl2: usize,
                    pop_iy: usize,
                },
                DualHlMemToIxIy {
                    push_hl1: usize,
                    pop_ix: usize,
                    ld_hl_m2: usize,
                    addr_m2: SymExpr,
                    push_hl2: usize,
                    pop_iy: usize,
                },
            }
            let prev_non_empty = |from: usize| -> Option<usize> {
                let mut q = from;
                while q > start {
                    q -= 1;
                    if matches!(kinds[q], RuleKind::EmptyOrComment) {
                        continue;
                    }
                    if is_non_volatile_barrier(&lines[q])
                        || lines[q].inline_asm
                        || replace_line.contains_key(&q)
                    {
                        return None;
                    }
                    return Some(q);
                }
                None
            };
            let mut pre_init: Option<PreInit> = None;
            let mut p = hdr;
            while p > start {
                p -= 1;
                if is_non_volatile_barrier(&lines[p])
                    || lines[p].inline_asm
                    || claimed_ranges.iter().any(|&(a, b)| p >= a && p <= b)
                {
                    break;
                }
                match &kinds[p] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        if let LirInst::Pop(Reg16::IY) = inst
                            && disp == 0
                            && !replace_line.contains_key(&p)
                            && let Some(p_hl2) = prev_non_empty(p)
                            && matches!(
                                kinds[p_hl2],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                            && let Some(ex_idx) = prev_non_empty(p_hl2)
                            && matches!(
                                kinds[ex_idx],
                                RuleKind::Inst {
                                    inst: LirInst::ExDeHl,
                                    ..
                                }
                            )
                            && let Some(p_ix) = prev_non_empty(ex_idx)
                            && matches!(
                                kinds[p_ix],
                                RuleKind::Inst {
                                    inst: LirInst::Pop(Reg16::IX),
                                    ..
                                }
                            )
                            && let Some(p_hl1) = prev_non_empty(p_ix)
                            && matches!(
                                kinds[p_hl1],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            pre_init = Some(PreInit::DualHlDeToIxIy {
                                push_hl1: p_hl1,
                                pop_ix: p_ix,
                                ex_de_hl: ex_idx,
                                push_hl2: p_hl2,
                                pop_iy: p,
                            });
                            break;
                        }
                        if let LirInst::Pop(Reg16::IY) = inst
                            && disp == 0
                            && !replace_line.contains_key(&p)
                            && let Some(p_hl2) = prev_non_empty(p)
                            && matches!(
                                kinds[p_hl2],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                            && let Some(ld_idx) = prev_non_empty(p_hl2)
                            && let RuleKind::Inst {
                                inst:
                                    LirInst::Ld16Mem {
                                        dst: Reg16::HL,
                                        addr: m2,
                                    },
                                ..
                            } = &kinds[ld_idx]
                            && let Some(p_ix) = prev_non_empty(ld_idx)
                            && matches!(
                                kinds[p_ix],
                                RuleKind::Inst {
                                    inst: LirInst::Pop(Reg16::IX),
                                    ..
                                }
                            )
                            && let Some(p_hl1) = prev_non_empty(p_ix)
                            && matches!(
                                kinds[p_hl1],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            pre_init = Some(PreInit::DualHlMemToIxIy {
                                push_hl1: p_hl1,
                                pop_ix: p_ix,
                                ld_hl_m2: ld_idx,
                                addr_m2: m2.clone(),
                                push_hl2: p_hl2,
                                pop_iy: p,
                            });
                            break;
                        }
                        if let LirInst::Pop(Reg16::IX) = inst
                            && disp == 0
                            && !replace_line.contains_key(&p)
                        {
                            if let Some(q) = prev_non_empty(p) {
                                match &kinds[q] {
                                    RuleKind::Inst {
                                        inst: LirInst::Push(Reg16::HL),
                                        ..
                                    } => {
                                        pre_init = Some(PreInit::PushHlPopIx(q, p));
                                    }
                                    RuleKind::Inst {
                                        inst: LirInst::Push(Reg16::DE),
                                        ..
                                    } => {
                                        pre_init = Some(PreInit::PushDePopIx(q, p));
                                    }
                                    _ => {}
                                }
                            }
                            break;
                        }
                        // Allow stepping past a preheader zero-trip guard branch (`jr cc, exit`
                        // or `jp cc, exit` or `ret cc`) whose exit path leaves `HL`/`IX` dead (#684).
                        if let Some(target) = match inst {
                            LirInst::Jr {
                                cond: Some(_),
                                target: t,
                            }
                            | LirInst::Jp {
                                cond: Some(_),
                                target: t,
                            } => Some(t.as_str()),
                            _ => None,
                        } {
                            if let Some(&tp) = label_pos.get(target)
                                && (tp < hdr || tp > be)
                                && is_dead_at(
                                    lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    tp + 1,
                                    hl_mask | ix_mask,
                                    FlagSet::NONE,
                                )
                            {
                                continue;
                            }
                            break;
                        }
                        if matches!(inst, LirInst::Ret(Some(_))) {
                            let hl_dead =
                                lines[p].annotations.live.as_ref().is_some_and(|l| {
                                    !l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                            if hl_dead {
                                continue;
                            }
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(hl_mask)
                            || eff.writes.intersects(hl_mask)
                        {
                            break;
                        }
                        if let LirInst::Ld16Imm {
                            dst: Reg16::IX,
                            val,
                        } = inst
                        {
                            if !replace_line.contains_key(&p) {
                                pre_init = Some(PreInit::Imm(p, val.clone()));
                            }
                            break;
                        }
                        if let LirInst::Ld16Mem {
                            dst: Reg16::IX,
                            addr,
                        } = inst
                        {
                            if disp == 0 && !replace_line.contains_key(&p) {
                                pre_init = Some(PreInit::Mem(p, addr.clone()));
                            }
                            break;
                        }
                        if eff.reads.intersects(ix_mask) || eff.writes.intersects(ix_mask) {
                            break;
                        }
                    }
                }
            }
            let mut iy_rewrites: Vec<(usize, LirLine)> = Vec::new();
            match pre_init {
                Some(PreInit::Imm(init_idx, base_expr)) => {
                    let Some(biased_expr) = bias_sym_expr(&base_expr, disp) else {
                        continue;
                    };
                    replace_line.insert(
                        init_idx,
                        Some(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: biased_expr,
                        })),
                    );
                }
                Some(PreInit::Mem(init_idx, addr)) => {
                    replace_line.insert(
                        init_idx,
                        Some(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr,
                        })),
                    );
                }
                Some(PreInit::PushHlPopIx(push_idx, pop_idx)) => {
                    replace_line.insert(push_idx, None);
                    replace_line.insert(pop_idx, None);
                }
                Some(PreInit::PushDePopIx(push_idx, pop_idx)) => {
                    if is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        pop_idx + 1,
                        de_mask,
                        FlagSet::NONE,
                    ) {
                        replace_line.insert(push_idx, Some(LirLine::from(LirInst::ExDeHl)));
                        replace_line.insert(pop_idx, None);
                    } else {
                        replace_line.insert(
                            push_idx,
                            Some(LirLine::from(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Reg(Reg8::D),
                            })),
                        );
                        replace_line.insert(
                            pop_idx,
                            Some(LirLine::from(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(Reg8::E),
                            })),
                        );
                    }
                }
                Some(PreInit::DualHlDeToIxIy {
                    push_hl1,
                    pop_ix,
                    ex_de_hl,
                    push_hl2,
                    pop_iy,
                }) => {
                    // Check whether `DE` is untouched between `pop_iy` and `hdr` AND inside the
                    // loop, and every `IY` access in the loop can be rewritten to `(de)` / `inc de`.
                    let mut de_clean = true;
                    for kind in kinds.iter().take(hdr).skip(pop_iy + 1) {
                        if let RuleKind::Inst { inst, .. } = kind {
                            let eff = inst.effects();
                            if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                de_clean = false;
                                break;
                            }
                        }
                    }
                    let mut iy_ok = de_clean;
                    let mut iy_saw_deref = false;
                    let mut iy_saw_step = false;
                    if iy_ok {
                        for (idx, kind) in kinds.iter().enumerate().take(be + 1).skip(hdr + 1) {
                            if let RuleKind::Inst { inst, .. } = kind {
                                let eff = inst.effects();
                                if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                    iy_ok = false;
                                    break;
                                }
                                if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                                    if let Some((new_inst, is_step)) =
                                        rewrite_iy_loop_inst_to_de(inst)
                                    {
                                        if is_step {
                                            iy_saw_step = true;
                                        } else {
                                            iy_saw_deref = true;
                                        }
                                        iy_rewrites.push((idx, LirLine::from(new_inst)));
                                    } else {
                                        iy_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if iy_ok
                        && iy_saw_deref
                        && iy_saw_step
                        && exit_starts.iter().all(|&es| {
                            is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                es,
                                de_mask | iy_mask,
                                FlagSet::NONE,
                            )
                        })
                    {
                        replace_line.insert(push_hl1, None);
                        replace_line.insert(pop_ix, None);
                        replace_line.insert(ex_de_hl, None);
                        replace_line.insert(push_hl2, None);
                        replace_line.insert(pop_iy, None);
                    } else {
                        // Still demote `IX -> HL` and replace `ex de, hl; push hl; pop iy` with `push de; pop iy`.
                        iy_rewrites.clear();
                        replace_line.insert(push_hl1, None);
                        replace_line.insert(pop_ix, None);
                        replace_line.insert(ex_de_hl, None);
                        replace_line
                            .insert(push_hl2, Some(LirLine::from(LirInst::Push(Reg16::DE))));
                    }
                }
                Some(PreInit::DualHlMemToIxIy {
                    push_hl1,
                    pop_ix,
                    ld_hl_m2,
                    addr_m2,
                    push_hl2,
                    pop_iy,
                }) => {
                    let mut de_clean = true;
                    for kind in kinds.iter().take(hdr).skip(pop_iy + 1) {
                        if let RuleKind::Inst { inst, .. } = kind {
                            let eff = inst.effects();
                            if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                de_clean = false;
                                break;
                            }
                        }
                    }
                    let mut iy_ok = de_clean;
                    let mut iy_saw_deref = false;
                    let mut iy_saw_step = false;
                    if iy_ok {
                        for (idx, kind) in kinds.iter().enumerate().take(be + 1).skip(hdr + 1) {
                            if let RuleKind::Inst { inst, .. } = kind {
                                let eff = inst.effects();
                                if eff.reads.intersects(de_mask) || eff.writes.intersects(de_mask) {
                                    iy_ok = false;
                                    break;
                                }
                                if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                                    if let Some((new_inst, is_step)) =
                                        rewrite_iy_loop_inst_to_de(inst)
                                    {
                                        if is_step {
                                            iy_saw_step = true;
                                        } else {
                                            iy_saw_deref = true;
                                        }
                                        iy_rewrites.push((idx, LirLine::from(new_inst)));
                                    } else {
                                        iy_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    if iy_ok
                        && iy_saw_deref
                        && iy_saw_step
                        && exit_starts.iter().all(|&es| {
                            is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                es,
                                de_mask | iy_mask,
                                FlagSet::NONE,
                            )
                        })
                    {
                        replace_line.insert(push_hl1, None);
                        replace_line.insert(pop_ix, None);
                        replace_line.insert(
                            ld_hl_m2,
                            Some(LirLine::from(LirInst::Ld16Mem {
                                dst: Reg16::DE,
                                addr: addr_m2,
                            })),
                        );
                        replace_line.insert(push_hl2, None);
                        replace_line.insert(pop_iy, None);
                    } else {
                        continue;
                    }
                }
                None => continue,
            }
            if let Some((ld_de_idx, new_stride, inc_after_idx)) = strided_2store {
                let ld_de = LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: SymExpr::Addr(new_stride),
                };
                replace_line.insert(ld_de_idx, Some(LirLine::from(ld_de)));
                insert_after
                    .entry(inc_after_idx)
                    .or_default()
                    .push(LirLine::from(LirInst::Inc16(Reg16::HL)));
            }
            for (idx, rep) in loop_rewrites {
                replace_line.insert(idx, Some(rep));
            }
            for (idx, rep) in iy_rewrites {
                replace_line.insert(idx, Some(rep));
            }
            claimed_ranges.push((hdr, be));
        }

        // Build rewritten span lines, then strip unused `push iy`/`pop iy` and `push ix`/`pop ix`
        // if this pass eliminated every other reference to them in the function.
        let mut fn_lines: Vec<LirLine> = Vec::with_capacity(end - start + insert_after.len());
        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            match replace_line.remove(&i) {
                Some(Some(rep)) => fn_lines.push(rep),
                Some(None) => {}
                None => fn_lines.push(line.clone()),
            }
            if let Some(extra) = insert_after.remove(&i) {
                fn_lines.extend(extra);
            }
        }

        if !claimed_ranges.is_empty() {
            fold_ex_de_hl_ld_a_hl_pair(&mut fn_lines);
            drop_noop_entry_de_spill(&mut fn_lines);
            strip_unused_index_save_restore(&mut fn_lines, Reg16::IY, &callee_preserves_reg);
            strip_unused_index_save_restore(&mut fn_lines, Reg16::IX, &callee_preserves_reg);
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    super::loop_djnz::demote_whole_fn_disp0_ix_to_hl(&out)
}

/// Removes a balanced `push ix`/`pop ix` or `push iy`/`pop iy` (at function entry / before
/// every `ret`, including nested `push ix; push iy ... pop iy; pop ix; ret`) when no other
/// instruction in the function touches that index register or depends on stack layout.
/// Folds `ex de, hl; ld a, (hl); <no HL/DE/CF>; ex de, hl` into `ld a, (de); <...>` (#686),
/// saving 2 bytes and exposing `DE` as unmodified for entry spill elimination.
fn fold_ex_de_hl_ld_a_hl_pair(fn_lines: &mut Vec<LirLine>) {
    let hlde = RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE);
    let mut i = 0;
    while i < fn_lines.len() {
        if !matches!(fn_lines[i].item, LirItem::Inst(LirInst::ExDeHl)) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < fn_lines.len() && matches!(fn_lines[j].item, LirItem::Comment(_) | LirItem::Blank)
        {
            j += 1;
        }
        if j >= fn_lines.len()
            || !matches!(
                fn_lines[j].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd,
                }) | LirItem::Inst(LirInst::LdAInd16(Reg16::HL))
            )
        {
            i += 1;
            continue;
        }
        let mut k = j + 1;
        let mut match_end = None;
        while k < fn_lines.len() {
            if fn_lines[k].is_barrier() || fn_lines[k].inline_asm {
                break;
            }
            match &fn_lines[k].item {
                LirItem::Comment(_) | LirItem::Blank => {
                    k += 1;
                }
                LirItem::Inst(LirInst::ExDeHl) => {
                    match_end = Some(k);
                    break;
                }
                LirItem::Inst(inst) => {
                    let eff = inst.effects();
                    if eff.unknown
                        || eff.flow != ControlFlow::Next
                        || eff.reads.intersects(hlde)
                        || eff.writes.intersects(hlde)
                    {
                        break;
                    }
                    k += 1;
                }
                _ => break,
            }
        }
        if let Some(ex2) = match_end {
            fn_lines[j] = LirLine::from(LirInst::LdAInd16(Reg16::DE));
            fn_lines.remove(ex2);
            fn_lines.remove(i);
            continue;
        }
        i += 1;
    }
}

/// Drops an entry-block `ld (M), de` ... `ld de, (M)` pair when `M` is a private `__aun_ram`
/// slot with no other (or byte-overlapping) touches in the function, no instruction in
/// `(store + 1)..reload` writes `DE` (allowing forward-only branches such as `if/else`
/// accumulator init), and no jump from outside `(store + 1)..reload` can enter that span
/// (#686). Runs right after `DualHlMemToIxIy` + `fold_ex_de_hl_ld_a_hl_pair` so `push ix` /
/// `push iy` become adjacent and get stripped immediately.
fn drop_noop_entry_de_spill(fn_lines: &mut Vec<LirLine>) {
    let de_mask = RegSet::r16(Reg16::DE);
    let is_private_sym = |sym: &SymExpr| matches!(sym, SymExpr::SymOffset(s, _) | SymExpr::Sym(s) if s == "__aun_ram");
    let mut i = 0;
    while i < fn_lines.len() {
        let LirItem::Inst(LirInst::St16Mem {
            addr,
            src: Reg16::DE,
        }) = &fn_lines[i].item
        else {
            if matches!(fn_lines[i].item, LirItem::Label(_)) && i > 0 {
                break;
            }
            if let LirItem::Inst(inst) = &fn_lines[i].item
                && inst.effects().flow != ControlFlow::Next
            {
                break;
            }
            i += 1;
            continue;
        };
        if !is_private_sym(addr) {
            i += 1;
            continue;
        }
        let target_addr = addr.clone();
        // Scan forward to `ld de, (target_addr)` with no write to DE and no call/barrier.
        let mut reload_idx = None;
        let mut ok = true;
        let mut span_labels: HashSet<&str> = HashSet::new();
        for (k, line) in fn_lines.iter().enumerate().skip(i + 1) {
            if line.is_barrier() || line.inline_asm {
                ok = false;
                break;
            }
            match &line.item {
                LirItem::Comment(_) | LirItem::Blank => continue,
                LirItem::Label(lbl) => {
                    span_labels.insert(lbl.as_str());
                }
                LirItem::Inst(LirInst::Ld16Mem {
                    dst: Reg16::DE,
                    addr: la,
                }) if *la == target_addr => {
                    reload_idx = Some(k);
                    break;
                }
                LirItem::Inst(inst) => {
                    let eff = inst.effects();
                    if eff.unknown
                        || !matches!(
                            eff.flow,
                            ControlFlow::Next
                                | ControlFlow::Branch { .. }
                                | ControlFlow::Return { .. }
                        )
                        || eff.writes.intersects(de_mask)
                    {
                        ok = false;
                        break;
                    }
                }
                _ => {
                    ok = false;
                    break;
                }
            }
        }
        let Some(r_idx) = reload_idx.filter(|_| ok) else {
            i += 1;
            continue;
        };
        // Reject if any instruction outside `(i + 1)..r_idx` can jump into `span_labels`
        // (e.g. a backedge making `r_idx` part of a loop) or performs an indirect jump.
        let external_entry = fn_lines.iter().enumerate().any(|(k, l)| {
            let LirItem::Inst(inst) = &l.item else {
                return false;
            };
            let eff = inst.effects();
            if eff.unknown
                || !matches!(
                    eff.flow,
                    ControlFlow::Next
                        | ControlFlow::Branch { .. }
                        | ControlFlow::Call { .. }
                        | ControlFlow::Return { .. }
                )
            {
                return true;
            }
            if k > i && k < r_idx {
                return false;
            }
            match inst {
                LirInst::Djnz(t)
                | LirInst::Jr { target: t, .. }
                | LirInst::Jp { target: t, .. } => span_labels.contains(t.as_str()),
                _ => false,
            }
        });
        if external_entry {
            i += 1;
            continue;
        }
        // Ensure `target_addr` (and its adjacent byte offsets) are not touched anywhere else.
        let mut watch_syms = vec![target_addr.format_zilog()];
        if let SymExpr::SymOffset(s, off) = &target_addr {
            watch_syms.push(SymExpr::SymOffset(s.clone(), off + 1).format_zilog());
            if *off > 0 {
                watch_syms.push(SymExpr::SymOffset(s.clone(), off - 1).format_zilog());
            }
        }
        let other_touch = fn_lines.iter().enumerate().any(|(k, l)| {
            k != i
                && k != r_idx
                && matches!(l.item, LirItem::Inst(_))
                && watch_syms.iter().any(|s| l.contains(s))
        });
        if !other_touch {
            fn_lines.remove(r_idx);
            fn_lines.remove(i);
            continue;
        }
        i += 1;
    }
}

pub(super) fn strip_unused_index_save_restore(
    fn_lines: &mut Vec<LirLine>,
    reg: Reg16,
    callee_preserves_reg: &impl Fn(&str, Reg16) -> bool,
) {
    let first_inst = fn_lines
        .iter()
        .position(|l| matches!(l.item, LirItem::Inst(_)));
    let Some(first_idx) = first_inst else {
        return;
    };
    let (push_idx, outer_reg) = if matches!(fn_lines[first_idx].item, LirItem::Inst(LirInst::Push(r)) if r == reg)
    {
        (first_idx, None)
    } else if reg == Reg16::IY
        && matches!(
            fn_lines[first_idx].item,
            LirItem::Inst(LirInst::Push(Reg16::IX))
        )
        && let Some(second_idx) = fn_lines[first_idx + 1..]
            .iter()
            .position(|l| matches!(l.item, LirItem::Inst(_)))
            .map(|o| first_idx + 1 + o)
        && matches!(
            fn_lines[second_idx].item,
            LirItem::Inst(LirInst::Push(Reg16::IY))
        )
    {
        (second_idx, Some(Reg16::IX))
    } else {
        return;
    };

    let fn_labels: HashSet<&str> = fn_lines
        .iter()
        .filter_map(|l| match &l.item {
            LirItem::Label(s) => Some(s.as_str()),
            _ => None,
        })
        .collect();
    let mut pop_indices: Vec<usize> = Vec::new();
    let mut i = push_idx + 1;
    let reg_mask = RegSet::r16(reg);
    while i < fn_lines.len() {
        let is_vol_region = matches!(
            fn_lines[i].item,
            LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
        );
        if is_vol_region {
            i += 1;
            continue;
        }
        if fn_lines[i].is_barrier() || fn_lines[i].inline_asm {
            return;
        }
        let LirItem::Inst(inst) = &fn_lines[i].item else {
            i += 1;
            continue;
        };
        if matches!(inst, LirInst::Pop(r) if *r == reg) {
            // Must be immediately followed by `[pop outer_reg;] ret`.
            let mut j = i + 1;
            while j < fn_lines.len()
                && matches!(fn_lines[j].item, LirItem::Comment(_) | LirItem::Blank)
            {
                j += 1;
            }
            if let Some(outer) = outer_reg {
                if j >= fn_lines.len()
                    || !matches!(fn_lines[j].item, LirItem::Inst(LirInst::Pop(r)) if r == outer)
                {
                    return;
                }
                j += 1;
                while j < fn_lines.len()
                    && matches!(fn_lines[j].item, LirItem::Comment(_) | LirItem::Blank)
                {
                    j += 1;
                }
            }
            if j < fn_lines.len() && matches!(fn_lines[j].item, LirItem::Inst(LirInst::Ei)) {
                j += 1;
                while j < fn_lines.len()
                    && matches!(fn_lines[j].item, LirItem::Comment(_) | LirItem::Blank)
                {
                    j += 1;
                }
            }
            if j < fn_lines.len()
                && matches!(
                    fn_lines[j].item,
                    LirItem::Inst(LirInst::Ret(None) | LirInst::Jp { cond: None, .. })
                )
            {
                pop_indices.push(i);
                i = j + 1;
                continue;
            }
            return;
        }
        // Any jump outside this function span aborts cleanup.
        if let Some(target) = match inst {
            LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target) => {
                Some(target.as_str())
            }
            _ => None,
        } && !fn_labels.contains(target)
        {
            return;
        }
        // Allow internal calls whose callee is proven not to touch `reg` (#684).
        if let LirInst::Call { target, .. } = inst {
            if !callee_preserves_reg(target.as_str(), reg) {
                return;
            }
            i += 1;
            continue;
        }
        // Any other touch of `reg`, SP-relative instruction, conditional/unmatched `ret`, or
        // inter-function tail jump aborts cleanup.
        let eff = inst.effects();
        if eff.unknown
            || eff.reads.intersects(reg_mask)
            || eff.writes.intersects(reg_mask)
            || matches!(
                inst,
                LirInst::Ret(_)
                    | LirInst::Reti
                    | LirInst::Retn
                    | LirInst::LdSp(_)
                    | LirInst::ExSpHl
                    | LirInst::ExSpIndex(_)
                    | LirInst::Add16 { src: Reg16::SP, .. }
                    | LirInst::Inc16(Reg16::SP)
                    | LirInst::Dec16(Reg16::SP)
                    | LirInst::Push(_)
                    | LirInst::Pop(_)
                    | LirInst::Call { .. }
                    | LirInst::JpInd(_)
            )
        {
            return;
        }
        i += 1;
    }
    if pop_indices.is_empty() {
        return;
    }
    let mut drop: HashSet<usize> = HashSet::with_capacity(pop_indices.len() + 1);
    drop.insert(push_idx);
    drop.extend(pop_indices);
    let mut idx = 0usize;
    fn_lines.retain(|_| {
        let keep = !drop.contains(&idx);
        idx += 1;
        keep
    });
}

/// Keeps a `djnz` loop's 8-bit accumulator directly in `A` instead of reloading/storing a
/// scratch register `r` (`C`/`D`/`E`) on every iteration (`ld r, imm; ... hdr: ld a, r;
/// <A ops>; ld r, a; <non-A/r ops>; djnz hdr` -> `xor a / ld a, imm; ... hdr: <A ops>;
/// <non-A/r ops>; djnz hdr`) when `r` is dead on loop exit (#607).
pub(super) fn keep_djnz_acc_in_a(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let a_mask = RegSet::r8(Reg8::A);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let RuleKind::Inst { inst, .. } = kind else {
                continue;
            };
            let Some(target) = (match inst {
                LirInst::Djnz(t) => Some(t.as_str()),
                LirInst::Jr {
                    cond: Some(_),
                    target: t,
                }
                | LirInst::Jp {
                    cond: Some(_),
                    target: t,
                } => Some(t.as_str()),
                _ => None,
            }) else {
                continue;
            };
            let Some(&hdr) = label_pos.get(target) else {
                continue;
            };
            if hdr >= be {
                continue;
            }
            // Require single-entry straight-line loop body (no other jumps to `hdr`, no inner labels/branches/calls).
            let mut single_entry = true;
            for (idx, k) in kinds.iter().enumerate().take(end).skip(start) {
                if idx == be {
                    continue;
                }
                if let RuleKind::Inst { inst, .. } = k
                    && let Some(t) = match inst {
                        LirInst::Djnz(t)
                        | LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                        _ => None,
                    }
                    && label_pos.get(t) == Some(&hdr)
                {
                    single_entry = false;
                    break;
                }
            }
            if !single_entry {
                continue;
            }

            let mut load_i: Option<(usize, Reg8)> = None;
            let mut store_i: Option<usize> = None;
            let mut body_ok = true;
            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        let eff = inst.effects();
                        if eff.unknown || eff.flow != ControlFlow::Next {
                            body_ok = false;
                            break;
                        }
                        if let Some((_, acc_r)) = load_i {
                            let r_mask = RegSet::r8(acc_r);
                            if store_i.is_none() {
                                if let LirInst::Ld8 {
                                    dst,
                                    src: Op8::Reg(Reg8::A),
                                } = inst
                                    && *dst == acc_r
                                {
                                    store_i = Some(idx);
                                    continue;
                                }
                                if eff.reads.intersects(r_mask) || eff.writes.intersects(r_mask) {
                                    body_ok = false;
                                    break;
                                }
                            } else if eff.reads.intersects(a_mask)
                                || eff.writes.intersects(a_mask)
                                || eff.reads.intersects(r_mask)
                                || eff.writes.intersects(r_mask)
                            {
                                body_ok = false;
                                break;
                            }
                        } else {
                            if let LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(r),
                            } = inst
                                && matches!(r, Reg8::C | Reg8::D | Reg8::E)
                            {
                                load_i = Some((idx, *r));
                                continue;
                            }
                            if eff.reads.intersects(a_mask) || eff.writes.intersects(a_mask) {
                                body_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            let (Some((load_idx, acc_r)), Some(store_idx)) = (load_i, store_i) else {
                continue;
            };
            if !body_ok {
                continue;
            }
            // Confirm `acc_r` was also untouched in `(hdr + 1)..load_idx`.
            let r_mask = RegSet::r8(acc_r);
            if ((hdr + 1)..load_idx).any(|idx| {
                matches!(&kinds[idx], RuleKind::Inst { inst, .. } if {
                    let eff = inst.effects();
                    eff.reads.intersects(r_mask) || eff.writes.intersects(r_mask)
                })
            }) {
                continue;
            }

            // Check exit liveness of `acc_r` after `djnz` (optionally absorbing a trailing `ld a, r`).
            let mut trailing_load_del: Option<usize> = None;
            let exit_ok = if is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                r_mask,
                FlagSet::NONE,
            ) {
                true
            } else if let Some(nxt) = next_code_in_block(&kinds, be + 1, end.saturating_sub(1))
                && is_ld8_reg(&lines[nxt], Reg8::A, acc_r)
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    nxt + 1,
                    r_mask,
                    FlagSet::NONE,
                )
            {
                trailing_load_del = Some(nxt);
                true
            } else {
                false
            };
            if !exit_ok {
                continue;
            }

            // Walk backward in the preheader (same block before `hdr`) to find `ld r, imm`.
            let mut init_match: Option<(usize, u8)> = None;
            let mut p = hdr;
            while p > start {
                p -= 1;
                if lines[p].is_barrier() || lines[p].inline_asm {
                    break;
                }
                match &kinds[p] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        let eff = inst.effects();
                        if eff.unknown || eff.flow != ControlFlow::Next {
                            break;
                        }
                        if let LirInst::Ld8 {
                            dst,
                            src: Op8::Imm(imm),
                        } = inst
                            && *dst == acc_r
                        {
                            init_match = Some((p, *imm));
                            break;
                        }
                        if eff.reads.intersects(a_mask)
                            || eff.writes.intersects(a_mask)
                            || eff.reads.intersects(r_mask)
                            || eff.writes.intersects(r_mask)
                        {
                            break;
                        }
                    }
                }
            }
            let Some((init_idx, init_imm)) = init_match else {
                continue;
            };
            if delete_indices.contains(&init_idx) || replace_line.contains_key(&init_idx) {
                continue;
            }

            let new_init = if init_imm == 0
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    init_idx + 1,
                    RegSet::NONE,
                    FlagSet::ALL,
                ) {
                LirInst::Alu8 {
                    op: AluOp8::Xor,
                    src: Op8::Reg(Reg8::A),
                }
            } else {
                LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Imm(init_imm),
                }
            };
            replace_line.insert(init_idx, LirLine::from(new_init));
            delete_indices.insert(load_idx);
            delete_indices.insert(store_idx);
            if let Some(ti) = trailing_load_del {
                delete_indices.insert(ti);
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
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
