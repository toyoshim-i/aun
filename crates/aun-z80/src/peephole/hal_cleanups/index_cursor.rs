//! `IX`/`IY` cursors: demotion to `HL`, and preservation across an inner loop.

use super::callee_facts::{CalleeFacts, cross_fn_label_owners};
use super::register_shuffle::FnBody;
use super::rewrite_inst_unit_to_hl;
use crate::lir::{
    ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr,
};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::index_copy::{collect_fn_spans, is_dead_at};
use crate::peephole::{RuleKind, detect_uchiguri_base, is_private_ram_span, rule_view};
use std::collections::{HashMap, HashSet};

/// Demotes a `push hl; pop iy` cursor (`ld 0(iy), r` / `ld r, 0(iy)` / `inc/dec iy`) to `HL` when
/// `HL` is otherwise unused in the rest of the function, and drops the `push/pop iy` save (#714).
/// Returns the calls that must be wrapped in `push hl` / `pop hl`: those that overwrite `HL` but do
/// not take it as input, when wrapping them is still smaller (#742).
pub(super) fn demote_iy_cursor_to_hl(
    body: &mut FnBody<'_>,
    facts: &CalleeFacts<'_>,
    label_owners: &HashMap<&str, usize>,
    fn_idx: usize,
) -> HashSet<usize> {
    let (start, end) = (body.start, body.end);
    let hl_mask = RegSet::r16(Reg16::HL);
    let iy_mask = RegSet::r16(Reg16::IY);
    let mut init_pair: Option<(usize, usize)> = None;
    let mut multiple_iy_init = false;
    for idx in start..end {
        if body.delete.contains(&idx) {
            continue;
        }
        if matches!(
            body.fn_lines[idx - start].item,
            LirItem::Inst(LirInst::Push(Reg16::HL))
        ) && let Some(next_i) = body.next_in_bb(idx + 1)
            && matches!(
                body.fn_lines[next_i - start].item,
                LirItem::Inst(LirInst::Pop(Reg16::IY))
            )
        {
            if init_pair.is_some() {
                multiple_iy_init = true;
            } else {
                init_pair = Some((idx, next_i));
            }
        }
    }
    let Some((p_hl, p_iy)) = init_pair.filter(|_| !multiple_iy_init) else {
        return HashSet::new();
    };
    let mut can_demote = true;
    let mut push_iy_positions: Vec<usize> = Vec::new();
    let mut pop_iy_positions: Vec<usize> = Vec::new();
    for idx in start..p_hl {
        if body.delete.contains(&idx) {
            continue;
        }
        if body.fn_lines[idx - start].annotations.region.is_some() {
            can_demote = false;
            break;
        }
        if let LirItem::Inst(inst) = &body.fn_lines[idx - start].item {
            if matches!(inst, LirInst::Push(Reg16::IY)) {
                push_iy_positions.push(idx);
            } else if inst.effects().reads.intersects(iy_mask)
                || inst.effects().writes.intersects(iy_mask)
            {
                can_demote = false;
                break;
            }
            if let LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target) =
                inst
                && let Some(&tp) = body.label_pos.get(target.as_str())
                && tp > p_hl
            {
                can_demote = false;
                break;
            }
        }
    }
    let mut rewrites: Vec<(usize, LirInst)> = Vec::new();
    let mut clobbering_calls: HashSet<usize> = HashSet::new();
    let mut has_call = false;
    if can_demote {
        for idx in (p_iy + 1)..end {
            if body.delete.contains(&idx) {
                continue;
            }
            if body.fn_lines[idx - start].annotations.region.is_some() {
                can_demote = false;
                break;
            }
            if let LirItem::Inst(inst) = &body.fn_lines[idx - start].item {
                match inst {
                    LirInst::Pop(Reg16::IY) => pop_iy_positions.push(idx),
                    LirInst::Push(Reg16::IY) | LirInst::JpInd(_) => {
                        can_demote = false;
                        break;
                    }
                    LirInst::Call { cond, target } => {
                        has_call = true;
                        let c = facts.clobbers_of(target);
                        if c.intersects(hl_mask) {
                            // #742 C4: wrap HL-clobbering calls that do not take HL as
                            // input with `push hl; call; pop hl` when strictly smaller.
                            if cond.is_none() && facts.fn_no_hl_input.contains(target.as_str()) {
                                clobbering_calls.insert(idx);
                            } else {
                                can_demote = false;
                                break;
                            }
                        }
                    }
                    LirInst::Jp { target, .. }
                    | LirInst::Jr { target, .. }
                    | LirInst::Djnz(target) => {
                        if body
                            .label_pos
                            .get(target.as_str())
                            .is_none_or(|&tp| tp <= p_iy)
                        {
                            can_demote = false;
                            break;
                        }
                    }
                    _ => {
                        let eff = inst.effects();
                        if eff.reads.intersects(hl_mask) || eff.writes.intersects(hl_mask) {
                            can_demote = false;
                            break;
                        }
                        if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                            if let Some(rw) = rewrite_inst_unit_to_hl(inst, IndexReg::IY) {
                                rewrites.push((idx, rw));
                            } else {
                                can_demote = false;
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    let has_external_label = (start..end).any(|idx| {
        matches!(&body.fn_lines[idx - start].item, LirItem::Label(lbl)
                    if idx > start
                        && label_owners
                            .get(lbl.as_str())
                            .is_some_and(|&owner| owner != fn_idx))
    });
    let can_strip_iy_save =
        !has_external_label && push_iy_positions.len() == 1 && !pop_iy_positions.is_empty();
    let wrap_profitable = if clobbering_calls.is_empty() {
        true
    } else if !can_strip_iy_save {
        false
    } else {
        let rewrite_savings: usize = rewrites
            .iter()
            .map(|(_, rw)| match rw {
                LirInst::Inc16(_) | LirInst::Dec16(_) => 1,
                _ => 2,
            })
            .sum();
        let total_savings = 3 + 2 + 2 * pop_iy_positions.len() + rewrite_savings;
        total_savings > 2 * clobbering_calls.len()
    };
    if !(can_demote && has_call && !rewrites.is_empty() && wrap_profitable) {
        return HashSet::new();
    }
    body.delete.insert(p_hl);
    body.delete.insert(p_iy);
    for (idx, rw) in rewrites {
        body.fn_lines[idx - start] = LirLine::from(rw);
    }
    if can_strip_iy_save {
        body.delete.insert(push_iy_positions[0]);
        body.delete.extend(pop_iy_positions);
    }
    clobbering_calls
}

/// #742 C1 & C3: Demote a straight-line sequential `IX` field-read prefix
/// (`push ix; push hl; pop ix; ld r, (ix + d)...; [ld l, (ix + k); ld h, (ix + k + 1)]; ...; pop ix`)
/// to sequential `HL` walks (`ld r, (hl); inc hl; ...`) and collapse duplicate `(ix + d)` loads
/// across a call when the second destination register is preserved by the call.
pub(super) fn demote_sequential_ix_reads_to_hl(
    lines: &[LirLine],
    facts: &CalleeFacts<'_>,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let hl_mask = RegSet::r16(Reg16::HL);
    let ix_mask = RegSet::r16(Reg16::IX);

    let label_owners = cross_fn_label_owners(lines, &fn_spans);

    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (fi, &(start, end)) in fn_spans.iter().enumerate() {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let next_in_bb = |mut idx: usize| -> Option<usize> {
            while idx < end {
                if lines[idx].annotations.region.is_some() {
                    return None;
                }
                match &lines[idx].item {
                    LirItem::Blank | LirItem::Comment(_) => idx += 1,
                    LirItem::Inst(_) => return Some(idx),
                    _ => return None,
                }
            }
            None
        };

        // Find unique `push hl; pop ix` in the entry block.
        let mut init_pair: Option<(usize, usize)> = None;
        let mut multi_init = false;
        for idx in start..end {
            if matches!(lines[idx].item, LirItem::Inst(LirInst::Push(Reg16::HL)))
                && let Some(ni) = next_in_bb(idx + 1)
                && matches!(lines[ni].item, LirItem::Inst(LirInst::Pop(Reg16::IX)))
            {
                if init_pair.is_some() {
                    multi_init = true;
                } else {
                    init_pair = Some((idx, ni));
                }
            }
        }
        let Some((p_hl, p_ix)) = (!multi_init).then_some(init_pair).flatten() else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        // Check prologue before `p_hl`: at most 1 `push ix`, no other IX uses, no labels/branches.
        let mut ok = true;
        let mut push_ix_positions: Vec<usize> = Vec::new();
        for (idx, line) in lines.iter().enumerate().take(p_hl).skip(start + 1) {
            if line.annotations.region.is_some() {
                ok = false;
                break;
            }
            match &line.item {
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Inst(LirInst::Push(Reg16::IX)) => push_ix_positions.push(idx),
                LirItem::Inst(inst) => {
                    let eff = inst.effects();
                    if eff.flow != ControlFlow::Next
                        || eff.reads.intersects(ix_mask)
                        || eff.writes.intersects(ix_mask)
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

        // Find last non-`pop ix` use of `IX` after `p_ix`, and collect all `pop ix` positions.
        let mut last_ix_use: Option<usize> = None;
        let mut pop_ix_positions: Vec<usize> = Vec::new();
        if ok {
            for (idx, line) in lines.iter().enumerate().take(end).skip(p_ix + 1) {
                if let LirItem::Inst(inst) = &line.item {
                    match inst {
                        LirInst::Pop(Reg16::IX) => pop_ix_positions.push(idx),
                        LirInst::Push(Reg16::IX) => {
                            ok = false;
                            break;
                        }
                        _ => {
                            let eff = inst.effects();
                            if eff.reads.intersects(ix_mask) || eff.writes.intersects(ix_mask) {
                                last_ix_use = Some(idx);
                            }
                        }
                    }
                }
            }
        }

        let has_external_label = (start..end).any(|idx| {
            matches!(&lines[idx].item, LirItem::Label(lbl)
                if idx > start
                    && label_owners
                        .get(lbl.as_str())
                        .is_some_and(|&owner| owner != fi))
        });
        let can_strip_ix_save =
            !has_external_label && push_ix_positions.len() == 1 && !pop_ix_positions.is_empty();

        let Some(last_use) = (ok && can_strip_ix_save).then_some(last_ix_use).flatten() else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        // Ensure no branch in the function jumps into `(start + 1)..=last_use`.
        let has_branch_into_prefix = (start..end).any(|idx| {
            matches!(
                &lines[idx].item,
                LirItem::Inst(
                    LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target)
                ) if label_pos.get(target.as_str()).is_some_and(|&tp| tp <= last_use)
            )
        });
        if has_branch_into_prefix {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Detect optional trailing 16-bit load into HL: `ld l, (ix + k); ld h, (ix + k + 1)`.
        let mut tail_hl_pair: Option<(usize, usize, i8, Reg8)> = None;
        if let LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Indexed(IndexReg::IX, d_hi),
        }) = lines[last_use].item
            && d_hi >= 1
        {
            let mut prev = last_use;
            while prev > p_ix + 1 {
                prev -= 1;
                if !matches!(lines[prev].item, LirItem::Blank | LirItem::Comment(_)) {
                    break;
                }
            }
            if let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Indexed(IndexReg::IX, d_lo),
            }) = lines[prev].item
                && d_lo + 1 == d_hi
            {
                let scratch = [Reg8::A, Reg8::D, Reg8::E, Reg8::B, Reg8::C]
                    .into_iter()
                    .find(|&r| {
                        is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            last_use + 1,
                            RegSet::r8(r),
                            FlagSet::NONE,
                        )
                    });
                if let Some(scr) = scratch {
                    tail_hl_pair = Some((prev, last_use, d_lo, scr));
                }
            }
        }

        // Validate every instruction in `(p_ix + 1)..=last_use`.
        let mut prefix_ok = true;
        let mut reads: Vec<(usize, Reg8, i8)> = Vec::new();
        let mut clobbering_calls: HashSet<usize> = HashSet::new();
        let scan_end = tail_hl_pair.map_or(last_use + 1, |(lo_idx, _, _, _)| lo_idx);

        for (idx, line) in lines.iter().enumerate().take(scan_end).skip(p_ix + 1) {
            if line.annotations.region.is_some() {
                prefix_ok = false;
                break;
            }
            match &line.item {
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Inst(LirInst::Call { cond, target }) => {
                    let c = facts.clobbers_of(target);
                    if c.intersects(hl_mask) {
                        if cond.is_none() && facts.fn_no_hl_input.contains(target.as_str()) {
                            clobbering_calls.insert(idx);
                        } else {
                            prefix_ok = false;
                            break;
                        }
                    }
                }
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Indexed(IndexReg::IX, d),
                }) if *d >= 0 && !matches!(dst, Reg8::H | Reg8::L) => {
                    reads.push((idx, *dst, *d));
                }
                LirItem::Inst(inst) => {
                    let eff = inst.effects();
                    if eff.is_reg_opaque()
                        || eff.flow != ControlFlow::Next
                        || eff.reads.intersects(ix_mask | hl_mask)
                        || eff.writes.intersects(ix_mask | hl_mask)
                    {
                        prefix_ok = false;
                        break;
                    }
                }
                _ => {
                    prefix_ok = false;
                    break;
                }
            }
        }

        if !prefix_ok || (reads.is_empty() && tail_hl_pair.is_none()) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Optional C3: collapse duplicate `(ix + d)` loads across a call when the second
        // destination register is preserved by all intervening instructions/calls and dead
        // between the two loads.
        let mut copy_after: HashMap<usize, Vec<(Reg8, Reg8)>> = HashMap::new();
        let mut collapsed_reads: HashSet<usize> = HashSet::new();
        for ri in 1..reads.len() {
            let (idx2, dst2, d2) = reads[ri];
            if let Some(&(idx1, dst1, _)) = reads[..ri].iter().rev().find(|&&(_, _, d1)| d1 == d2) {
                let dst2_mask = RegSet::r8(dst2);
                let mut can_copy = dst1 != dst2;
                if can_copy {
                    for mline in lines.iter().take(idx2).skip(idx1 + 1) {
                        if let LirItem::Inst(inst) = &mline.item {
                            match inst {
                                LirInst::Call { target, .. } => {
                                    let c = facts.clobbers_of(target);
                                    if c.intersects(dst2_mask) {
                                        can_copy = false;
                                        break;
                                    }
                                }
                                _ => {
                                    let eff = inst.effects();
                                    if eff.reads.intersects(dst2_mask)
                                        || eff.writes.intersects(dst2_mask)
                                    {
                                        can_copy = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if can_copy {
                    copy_after.entry(idx1).or_default().push((dst2, dst1));
                    collapsed_reads.insert(idx2);
                }
            }
        }

        // Verify non-decreasing offsets with step <= 2 and compute exact byte delta.
        let mut cur_off = 0i8;
        let mut total_incs = 0usize;
        let mut step_ok = true;
        let mut read_incs: HashMap<usize, usize> = HashMap::new();
        for &(idx, _, d) in &reads {
            if collapsed_reads.contains(&idx) {
                continue;
            }
            if d < cur_off || (d - cur_off) > 2 {
                step_ok = false;
                break;
            }
            let delta = (d - cur_off) as usize;
            read_incs.insert(idx, delta);
            total_incs += delta;
            cur_off = d;
        }
        let mut tail_incs = 0usize;
        if let Some((_, _, d_lo, _)) = tail_hl_pair {
            if d_lo < cur_off || (d_lo - cur_off) > 2 {
                step_ok = false;
            } else {
                tail_incs = (d_lo - cur_off) as usize;
                total_incs += tail_incs;
            }
        }
        if step_ok
            && tail_hl_pair.is_none()
            && !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                last_use + 1,
                hl_mask,
                FlagSet::NONE,
            )
        {
            step_ok = false;
        }
        if !step_ok {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let old_bytes = 3
            + 2
            + 2 * pop_ix_positions.len()
            + reads.len() * 3
            + if tail_hl_pair.is_some() { 6 } else { 0 };
        let new_bytes = total_incs
            + (reads.len() - collapsed_reads.len())
            + collapsed_reads.len()
            + clobbering_calls.len() * 2
            + if tail_hl_pair.is_some() { 4 } else { 0 };
        if new_bytes >= old_bytes {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let pop_ix_set: HashSet<usize> = pop_ix_positions.into_iter().collect();
        let push_ix_idx = push_ix_positions[0];
        let mut idx = start;
        while idx < end {
            if idx == push_ix_idx || idx == p_hl || idx == p_ix || pop_ix_set.contains(&idx) {
                idx += 1;
                continue;
            }
            if collapsed_reads.contains(&idx) {
                idx += 1;
                continue;
            }
            if let Some((lo_idx, hi_idx, _, scr)) = tail_hl_pair
                && idx == lo_idx
            {
                for _ in 0..tail_incs {
                    out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                }
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: scr,
                    src: Op8::HlInd,
                }));
                out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::HlInd,
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(scr),
                }));
                idx = hi_idx + 1;
                continue;
            }
            if let Some(&delta) = read_incs.get(&idx)
                && let LirItem::Inst(LirInst::Ld8 { dst, .. }) = lines[idx].item
            {
                for _ in 0..delta {
                    out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                }
                out.push(LirLine::from(LirInst::Ld8 {
                    dst,
                    src: Op8::HlInd,
                }));
                if let Some(copies) = copy_after.get(&idx) {
                    for &(dst2, src1) in copies {
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: dst2,
                            src: Op8::Reg(src1),
                        }));
                    }
                }
                idx += 1;
                continue;
            }
            if clobbering_calls.contains(&idx) {
                out.push(LirLine::from(LirInst::Push(Reg16::HL)));
                out.push(lines[idx].clone());
                out.push(LirLine::from(LirInst::Pop(Reg16::HL)));
                idx += 1;
                continue;
            }
            out.push(lines[idx].clone());
            idx += 1;
        }
    }

    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}

/// #742 A1: Keep outer-loop-invariant `IX`/`IY` base pointers in `IX`/`IY` across an inner loop
/// via `push idx; ...; pop idx` instead of spilling to `__aun_ram` on entry and reloading via
/// `ld hl, (M); push hl; pop idx` on every outer iteration.
pub(super) fn keep_outer_loop_idx_cursor_via_push_pop(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    facts: &CalleeFacts<'_>,
) -> LineBuffer {
    let mut cur: Vec<LirLine> = lines.to_vec();
    for r16 in [Reg16::IX, Reg16::IY] {
        cur = keep_one_outer_loop_idx_cursor(&cur, r16, fn_private_ranges, facts).into_vec();
    }
    cur.into()
}

fn keep_one_outer_loop_idx_cursor(
    lines: &[LirLine],
    r16: Reg16,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    facts: &CalleeFacts<'_>,
) -> LineBuffer {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let idx_mask = RegSet::r16(r16);
    let hl_mask = RegSet::r16(Reg16::HL);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
        let priv_ranges: &[(u16, u16)] = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[]),
            _ => &[],
        };
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        let mut target_refs: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            match &line.item {
                LirItem::Label(lbl) => {
                    label_pos.insert(lbl.as_str(), idx);
                }
                LirItem::Inst(
                    LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
                ) => {
                    target_refs.entry(target.as_str()).or_default().push(idx);
                }
                _ => {}
            }
        }

        let mut entry_stores: Vec<(usize, SymExpr, Reg16)> = Vec::new();
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            match &line.item {
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Label(_) => break,
                LirItem::Inst(LirInst::St16Mem { addr, src })
                    if is_private_ram_span(addr, 2, uchiguri_base, priv_ranges, None)
                        && matches!(src, Reg16::HL | Reg16::DE | Reg16::BC) =>
                {
                    entry_stores.push((idx, addr.clone(), *src));
                }
                LirItem::Inst(inst) if inst.effects().flow != ControlFlow::Next => break,
                _ => {}
            }
        }

        let next_inst = |mut idx: usize| -> Option<usize> {
            while idx < end {
                match &lines[idx].item {
                    LirItem::Blank | LirItem::Comment(_) => idx += 1,
                    LirItem::Inst(_) => return Some(idx),
                    _ => return None,
                }
            }
            None
        };

        struct OuterIdxMatch {
            store_idx: usize,
            src_rr: Reg16,
            late_push_idx: Option<usize>,
            r_ld: usize,
            r_phl: usize,
            r_pidx: usize,
            inner_end: usize,
        }
        let mut found: Option<OuterIdxMatch> = None;
        for (store_idx, slot, src_rr) in entry_stores {
            let mut reload: Option<(usize, usize, usize)> = None;
            let mut bad_slot_use = false;
            for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
                if idx == store_idx {
                    continue;
                }
                let touches_slot = match &line.item {
                    LirItem::Inst(
                        LirInst::Ld16Mem { addr, .. }
                        | LirInst::St16Mem { addr, .. }
                        | LirInst::LdMem8 { addr, .. }
                        | LirInst::StMem8 { addr, .. }
                        | LirInst::Ld16Imm { val: addr, .. },
                    ) => addr == &slot,
                    _ => false,
                };
                if !touches_slot {
                    continue;
                }
                if reload.is_none()
                    && idx > store_idx
                    && matches!(
                        &line.item,
                        LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr }) if addr == &slot
                    )
                    && let Some(p_hl) = next_inst(idx + 1)
                    && matches!(lines[p_hl].item, LirItem::Inst(LirInst::Push(Reg16::HL)))
                    && let Some(p_idx) = next_inst(p_hl + 1)
                    && matches!(lines[p_idx].item, LirItem::Inst(LirInst::Pop(rr)) if rr == r16)
                {
                    reload = Some((idx, p_hl, p_idx));
                } else {
                    bad_slot_use = true;
                    break;
                }
            }
            let Some((r_ld, r_phl, r_pidx)) = (!bad_slot_use).then_some(reload).flatten() else {
                continue;
            };
            if !facts.is_reg_dead(lines, &kinds, end, &label_pos, r_pidx + 1, hl_mask) {
                continue;
            }
            let mut inner_lbl = None;
            for (k, lk) in lines.iter().enumerate().take(end).skip(r_pidx + 1) {
                match &lk.item {
                    LirItem::Label(lbl) => {
                        inner_lbl = Some((k, lbl.as_str()));
                        break;
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if eff.flow != ControlFlow::Next
                            || eff.reads.intersects(idx_mask)
                            || eff.writes.intersects(idx_mask)
                        {
                            break;
                        }
                    }
                    LirItem::Blank | LirItem::Comment(_) => {}
                    _ => break,
                }
            }
            let Some((ilbl_idx, ilbl_name)) = inner_lbl else {
                continue;
            };
            let Some(irefs) = target_refs.get(ilbl_name) else {
                continue;
            };
            if irefs.len() != 1 || irefs[0] <= ilbl_idx {
                continue;
            }
            let inner_end = irefs[0];
            let inner_clean = ((ilbl_idx + 1)..inner_end).all(|k| {
                if lines[k].annotations.region.is_some() {
                    return false;
                }
                match &lines[k].item {
                    LirItem::Blank | LirItem::Comment(_) => true,
                    LirItem::Inst(LirInst::Call { target, .. }) => {
                        let c = facts.clobbers_of(target);
                        !c.intersects(idx_mask)
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        !eff.is_reg_opaque() && eff.flow == ControlFlow::Next
                    }
                    _ => false,
                }
            });
            if !inner_clean {
                continue;
            }
            let mut late_push_idx: Option<usize> = None;
            let mut pre_ok = true;
            let mut seen_label = false;
            let mut seen_stack_before_late_push = false;
            for (k, lk) in lines.iter().enumerate().take(r_ld).skip(store_idx + 1) {
                match &lk.item {
                    LirItem::Label(_) => seen_label = true,
                    LirItem::Inst(LirInst::Push(rr)) if *rr == r16 && !seen_label => {
                        if late_push_idx.is_some() || seen_stack_before_late_push {
                            pre_ok = false;
                            break;
                        }
                        late_push_idx = Some(k);
                    }
                    LirItem::Inst(LirInst::Push(_) | LirInst::Pop(_)) if !seen_label => {
                        if late_push_idx.is_none() {
                            seen_stack_before_late_push = true;
                        }
                    }
                    LirItem::Inst(LirInst::Call { target, .. }) => {
                        let c = facts.clobbers_of(target);
                        if c.intersects(idx_mask)
                            || !facts.fn_no_mem_write.contains(target.as_str())
                        {
                            pre_ok = false;
                            break;
                        }
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if eff.reads.intersects(idx_mask) || eff.writes.intersects(idx_mask) {
                            pre_ok = false;
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let post_ok = pre_ok
                && ((inner_end + 1)..end).all(|k| match &lines[k].item {
                    LirItem::Inst(LirInst::Pop(rr)) if *rr == r16 => true,
                    LirItem::Inst(LirInst::Call { target, .. }) => {
                        let c = facts.clobbers_of(target);
                        !c.intersects(idx_mask)
                    }
                    LirItem::Inst(
                        LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target),
                    ) => label_pos
                        .get(target.as_str())
                        .is_none_or(|&tp| tp <= r_ld || tp > inner_end),
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        !eff.reads.intersects(idx_mask) && !eff.writes.intersects(idx_mask)
                    }
                    _ => true,
                });
            if post_ok {
                found = Some(OuterIdxMatch {
                    store_idx,
                    src_rr,
                    late_push_idx,
                    r_ld,
                    r_phl,
                    r_pidx,
                    inner_end,
                });
                break;
            }
        }

        let Some(OuterIdxMatch {
            store_idx,
            src_rr,
            late_push_idx,
            r_ld,
            r_phl,
            r_pidx,
            inner_end,
        }) = found
        else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if idx == store_idx {
                if late_push_idx.is_some() {
                    out.push(LirLine::from(LirInst::Push(r16)));
                }
                out.push(LirLine::from(LirInst::Push(src_rr)));
                out.push(LirLine::from(LirInst::Pop(r16)));
            } else if Some(idx) == late_push_idx || idx == r_phl || idx == r_pidx {
                continue;
            } else if idx == r_ld {
                out.push(LirLine::from(LirInst::Push(r16)));
            } else if idx == inner_end {
                out.push(line.clone());
                out.push(LirLine::from(LirInst::Pop(r16)));
            } else {
                out.push(line.clone());
            }
        }
    }

    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}
