//! Issue #742 Z80 peephole cleanups (#732 / #733 leftovers):
//! 1. `demote_sequential_ix_reads_to_hl` (#732 C1 & C3): demote straight-line sequential `IX`
//!    field-read prefixes to `HL` (`ld r, (hl); inc hl; ...`) and collapse duplicate `(ix + d)`
//!    loads across calls that preserve the second destination register.
//! 2. `hoist_invariant_ram_byte_in_call_loop` (#732 A3): hoist loop-invariant private-RAM byte
//!    loads (`>= 2×`) in a single-entry, single-block loop whose callees perform no memory writes
//!    into a free 8-bit register preserved by those callees and dead on loop exit.
//! 3. `keep_outer_loop_idx_cursor_via_push_pop` (#732 A1): keep outer-loop-invariant `IX`/`IY`
//!    base pointers in `IX`/`IY` across an inner loop via `push idx; ...; pop idx` instead of
//!    spilling to `__aun_ram` on entry and reloading every outer iteration.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::hal_cleanups::is_private_ram;
use super::hal_cleanups_ext::{all_gpr_mask, is_dead_714};
use super::index_copy::{collect_fn_spans, is_dead_at, known_runtime_call_abi};
use super::{RuleKind, rule_view};
use crate::lir::{
    ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, MemoryAddress,
    MemoryKind, Op8, Reg8, Reg16, RegSet, SymExpr,
};

/// CFG deadness check aware of `fn_kills_a`, `fn_no_hl_input`, and `fn_clobbers` across calls
/// (#742 A1/A3).
#[allow(clippy::too_many_arguments)]
fn is_dead_742(
    lines: &[LirLine],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    fn_clobbers: &HashMap<&str, RegSet>,
    fn_kills_a: &HashSet<&str>,
    fn_no_hl_input: &HashSet<&str>,
    from_idx: usize,
    reg_mask: RegSet,
) -> bool {
    let a_mask = RegSet::r8(Reg8::A);
    let hl_mask = RegSet::r16(Reg16::HL);
    let abi_ret_mask = a_mask | RegSet::r16(Reg16::DE) | hl_mask;
    let mut visited: HashSet<(usize, u16)> = HashSet::new();
    let mut work: Vec<(usize, RegSet)> = vec![(from_idx, reg_mask)];
    while let Some((mut cur, mut rem_regs)) = work.pop() {
        while cur < end {
            if rem_regs == RegSet::NONE {
                break;
            }
            if !visited.insert((cur, rem_regs.bits())) {
                break;
            }
            if visited.len() > 256 {
                return false;
            }
            if matches!(lines[cur].annotations.region, Some(LirRegion::AsmBegin)) {
                return false;
            }
            match &lines[cur].item {
                LirItem::Blank
                | LirItem::Comment(_)
                | LirItem::Label(_)
                | LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd) => {
                    cur += 1;
                }
                LirItem::Inst(inst) => match inst {
                    LirInst::Call {
                        cond: None, target, ..
                    } => {
                        if rem_regs.intersects(a_mask) && fn_kills_a.contains(target.as_str()) {
                            rem_regs = rem_regs.without(a_mask);
                        }
                        if rem_regs.intersects(hl_mask) && fn_no_hl_input.contains(target.as_str())
                        {
                            let clob = known_runtime_call_abi(target)
                                .map(|(_, cl)| cl)
                                .or_else(|| fn_clobbers.get(target.as_str()).copied())
                                .unwrap_or(all_gpr_mask());
                            if clob.contains(hl_mask) {
                                rem_regs = rem_regs.without(hl_mask);
                            } else if !clob.intersects(hl_mask) {
                                // Call neither reads nor writes HL; keep tracking `rem_regs` past call.
                                if rem_regs.without(hl_mask) == RegSet::NONE {
                                    cur += 1;
                                    continue;
                                }
                            }
                        }
                        if rem_regs != RegSet::NONE {
                            return false;
                        }
                        break;
                    }
                    LirInst::Ret(None) => {
                        let live = lines[cur]
                            .annotations
                            .live
                            .as_ref()
                            .map_or(abi_ret_mask, |r| {
                                r.iter().fold(RegSet::NONE, |acc, &x| acc | RegSet::r8(x))
                            });
                        if live.intersects(rem_regs) {
                            return false;
                        }
                        break;
                    }
                    LirInst::Djnz(target) => {
                        if rem_regs.intersects(RegSet::r8(Reg8::B)) {
                            return false;
                        }
                        let Some(&tp) = label_pos.get(target.as_str()) else {
                            return false;
                        };
                        work.push((tp, rem_regs));
                        cur += 1;
                    }
                    LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target } => {
                        let Some(&tp) = label_pos.get(target.as_str()) else {
                            return false;
                        };
                        work.push((tp, rem_regs));
                        break;
                    }
                    LirInst::Jr {
                        cond: Some(_),
                        target,
                    }
                    | LirInst::Jp {
                        cond: Some(_),
                        target,
                    } => {
                        let Some(&tp) = label_pos.get(target.as_str()) else {
                            return false;
                        };
                        work.push((tp, rem_regs));
                        cur += 1;
                    }
                    LirInst::JpInd(_) | LirInst::Ret(_) | LirInst::Reti | LirInst::Retn => {
                        return false;
                    }
                    _ => {
                        let eff = inst.effects();
                        if eff.unknown || eff.reads.intersects(rem_regs) {
                            return false;
                        }
                        rem_regs = rem_regs.without(eff.writes);
                        cur += 1;
                    }
                },
                _ => return false,
            }
        }
    }
    true
}

/// #742 C1 & C3: Demote a straight-line sequential `IX` field-read prefix
/// (`push ix; push hl; pop ix; ld r, (ix + d)...; [ld l, (ix + k); ld h, (ix + k + 1)]; ...; pop ix`)
/// to sequential `HL` walks (`ld r, (hl); inc hl; ...`) and collapse duplicate `(ix + d)` loads
/// across a call when the second destination register is preserved by the call.
pub(super) fn demote_sequential_ix_reads_to_hl(
    lines: &[LirLine],
    _size_mode: bool,
    fn_clobbers: &HashMap<&str, RegSet>,
    fn_no_hl_input: &HashSet<&str>,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let all_regs = all_gpr_mask();
    let hl_mask = RegSet::r16(Reg16::HL);
    let ix_mask = RegSet::r16(Reg16::IX);

    let mut external_targets: HashMap<&str, usize> = HashMap::new();
    for (fi, &(s, e)) in fn_spans.iter().enumerate() {
        for line in &lines[s..e] {
            if let LirItem::Inst(
                LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
            ) = &line.item
            {
                let entry = external_targets.entry(target.as_str()).or_insert(fi);
                if *entry != fi {
                    *entry = usize::MAX;
                }
            }
        }
    }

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
                    && external_targets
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
                    let c = known_runtime_call_abi(target)
                        .map(|(_, cl)| cl)
                        .or_else(|| fn_clobbers.get(target.as_str()).copied())
                        .unwrap_or(all_regs);
                    if c.intersects(hl_mask) {
                        if cond.is_none() && fn_no_hl_input.contains(target.as_str()) {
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
                    if eff.unknown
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
                                    let c = known_runtime_call_abi(target)
                                        .map(|(_, cl)| cl)
                                        .or_else(|| fn_clobbers.get(target.as_str()).copied())
                                        .unwrap_or(all_regs);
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

/// #742 A3: Hoist loop-invariant private-RAM byte loads (`>= 2×` `ld a, (M)` in a single-entry,
/// single-block loop whose callees perform no memory writes) into a free 8-bit register preserved
/// by the loop's callees and dead on loop exit.
pub(super) fn hoist_invariant_ram_byte_in_call_loop(
    lines: &[LirLine],
    fn_clobbers: &HashMap<&str, RegSet>,
    fn_kills_a: &HashSet<&str>,
    fn_no_hl_input: &HashSet<&str>,
    fn_no_mem_write: &HashSet<&str>,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let all_regs = all_gpr_mask();
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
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

        let mut match_info: Option<(usize, usize, SymExpr, Reg8)> = None;
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            let LirItem::Label(lbl) = &line.item else {
                continue;
            };
            let Some(refs) = target_refs.get(lbl.as_str()) else {
                continue;
            };
            if refs.len() != 1 || refs[0] <= idx {
                continue;
            }
            let loop_end = refs[0];
            let mut body_ok = true;
            let mut used_regs = RegSet::NONE;
            let mut load_counts: HashMap<SymExpr, usize> = HashMap::new();
            let mut written_addrs: Vec<SymExpr> = Vec::new();
            for lk in lines.iter().take(loop_end).skip(idx + 1) {
                if lk.annotations.region.is_some() {
                    body_ok = false;
                    break;
                }
                match &lk.item {
                    LirItem::Blank | LirItem::Comment(_) => {}
                    LirItem::Inst(LirInst::Call { target, .. }) => {
                        if let Some((_, c)) = known_runtime_call_abi(target) {
                            used_regs |= c;
                        } else if fn_no_mem_write.contains(target.as_str())
                            && let Some(&c) = fn_clobbers.get(target.as_str())
                        {
                            used_regs |= c;
                        } else {
                            used_regs = all_regs;
                            body_ok = false;
                            break;
                        }
                    }
                    LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr })
                        if is_private_ram(addr) =>
                    {
                        *load_counts.entry(addr.clone()).or_insert(0) += 1;
                        used_regs |= RegSet::r8(Reg8::A);
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if eff.unknown || eff.flow != ControlFlow::Next {
                            body_ok = false;
                            break;
                        }
                        used_regs |= eff.reads | eff.writes;
                        for mem in eff.memory.into_iter().flatten() {
                            let is_write =
                                matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite);
                            let is_stack = matches!(
                                mem.address,
                                MemoryAddress::Indirect {
                                    base: Reg16::SP,
                                    ..
                                }
                            );
                            if is_write && !is_stack {
                                match mem.address {
                                    MemoryAddress::Fixed(a) => written_addrs.push(a.clone()),
                                    _ => {
                                        body_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if !body_ok {
                            break;
                        }
                    }
                    _ => {
                        body_ok = false;
                        break;
                    }
                }
            }
            if !body_ok {
                continue;
            }
            if let LirItem::Inst(back_inst) = &lines[loop_end].item {
                let eff = back_inst.effects();
                used_regs |= eff.reads | eff.writes;
            }
            let Some((slot, _)) = load_counts
                .into_iter()
                .filter(|(a, cnt)| *cnt >= 2 && !written_addrs.contains(a))
                .max_by_key(|(_, cnt)| *cnt)
            else {
                continue;
            };
            if !is_dead_714(
                lines,
                end,
                &label_pos,
                fn_kills_a,
                idx,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
                false,
            ) {
                continue;
            }
            let free_reg = [Reg8::L, Reg8::H, Reg8::E, Reg8::D, Reg8::C, Reg8::B]
                .into_iter()
                .find(|&r| {
                    !used_regs.intersects(RegSet::r8(r))
                        && is_dead_742(
                            lines,
                            end,
                            &label_pos,
                            fn_clobbers,
                            fn_kills_a,
                            fn_no_hl_input,
                            loop_end + 1,
                            RegSet::r8(r),
                        )
                });
            if let Some(reg) = free_reg {
                match_info = Some((idx, loop_end, slot, reg));
                break;
            }
        }

        let Some((loop_lbl, loop_end, slot, reg)) = match_info else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        let mut idx = start;
        while idx < end {
            if idx == loop_lbl {
                out.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: slot.clone(),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: reg,
                    src: Op8::Reg(Reg8::A),
                }));
                out.push(lines[idx].clone());
                idx += 1;
                continue;
            }
            if idx > loop_lbl
                && idx < loop_end
                && matches!(
                    &lines[idx].item,
                    LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) if *addr == slot
                )
            {
                let mut next_i = idx + 1;
                while next_i < loop_end
                    && matches!(lines[next_i].item, LirItem::Blank | LirItem::Comment(_))
                {
                    next_i += 1;
                }
                if next_i < loop_end
                    && let LirItem::Inst(LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(Reg8::A),
                    }) = lines[next_i].item
                    && dst != Reg8::A
                    && is_dead_714(
                        lines,
                        end,
                        &label_pos,
                        fn_kills_a,
                        next_i + 1,
                        RegSet::r8(Reg8::A),
                        FlagSet::NONE,
                        false,
                    )
                {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(reg),
                    }));
                    idx = next_i + 1;
                    continue;
                }
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(reg),
                }));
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
    fn_clobbers: &HashMap<&str, RegSet>,
    fn_kills_a: &HashSet<&str>,
    fn_no_hl_input: &HashSet<&str>,
    fn_no_mem_write: &HashSet<&str>,
) -> LineBuffer {
    let mut cur: Vec<LirLine> = lines.to_vec();
    for r16 in [Reg16::IX, Reg16::IY] {
        cur = keep_one_outer_loop_idx_cursor(
            &cur,
            r16,
            fn_clobbers,
            fn_kills_a,
            fn_no_hl_input,
            fn_no_mem_write,
        )
        .into_vec();
    }
    cur.into()
}

fn keep_one_outer_loop_idx_cursor(
    lines: &[LirLine],
    r16: Reg16,
    fn_clobbers: &HashMap<&str, RegSet>,
    fn_kills_a: &HashSet<&str>,
    fn_no_hl_input: &HashSet<&str>,
    fn_no_mem_write: &HashSet<&str>,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let idx_mask = RegSet::r16(r16);
    let hl_mask = RegSet::r16(Reg16::HL);
    let all_regs = all_gpr_mask();
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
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
                    if is_private_ram(addr) && matches!(src, Reg16::HL | Reg16::DE | Reg16::BC) =>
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
            if !is_dead_742(
                lines,
                end,
                &label_pos,
                fn_clobbers,
                fn_kills_a,
                fn_no_hl_input,
                r_pidx + 1,
                hl_mask,
            ) {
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
                        let c = known_runtime_call_abi(target)
                            .map(|(_, cl)| cl)
                            .or_else(|| fn_clobbers.get(target.as_str()).copied())
                            .unwrap_or(all_regs);
                        !c.intersects(idx_mask)
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        !eff.unknown && eff.flow == ControlFlow::Next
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
                        let c = known_runtime_call_abi(target)
                            .map(|(_, cl)| cl)
                            .or_else(|| fn_clobbers.get(target.as_str()).copied())
                            .unwrap_or(all_regs);
                        if c.intersects(idx_mask) || !fn_no_mem_write.contains(target.as_str()) {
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
                        let c = known_runtime_call_abi(target)
                            .map(|(_, cl)| cl)
                            .or_else(|| fn_clobbers.get(target.as_str()).copied())
                            .unwrap_or(all_regs);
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

/// #748: Eliminate unnecessary `__aun_ram` word spills in call-free leaf functions
/// (such as `fetch_u8` and `clamp_i16`):
/// 1. `promote_leaf_ram_word_spill_to_bc`: keep a private RAM word slot in `BC` when `BC` is
///    unused after the entry store (even if `BC` was read/pushed before the store), folding
///    `ld de, (M); add hl, de` into `add hl, bc`.
/// 2. `fold_leaf_ptr_rmw_inc_without_reload`: eliminate `ld (M), hl; ...; ld hl, (M)` around
///    an in-place 16-bit pointer read-modify-write (`ld e,(hl); inc hl; ld d,(hl); ex de,hl;
///    [push hl;] inc/dec hl; ex de,hl; ld hl,(M); ld (hl),e; inc hl; ld (hl),d`), writing
///    `ld (hl), d; dec hl; ld (hl), e` directly from `HL = M + 1`.
/// 3. `promote_leaf_bc_param_spill_to_stack_and_bc`: in a call-free leaf function that spills
///    entry `BC` to private RAM (`ld (M), bc; ld b, h; ld c, l`) and reloads `M` after copying
///    `BC -> DE` at a join label, keep `BC` on the stack (`push bc` / `pop bc`) and use `DE`
///    for the copied value instead of `__aun_ram`.
pub(super) fn eliminate_leaf_ram_word_spills(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let out = promote_leaf_ram_word_spill_to_bc(lines, no_bc_fns);
    let out = fold_leaf_ptr_rmw_inc_without_reload(&out);
    promote_leaf_bc_param_spill_to_stack_and_bc(&out, no_bc_fns)
}

fn sym_overlaps_word(addr: &SymExpr, slot: &SymExpr) -> bool {
    if addr == slot {
        return true;
    }
    fn to_off(s: &SymExpr) -> Option<(&str, i32)> {
        match s {
            SymExpr::Sym(n) => Some((n.as_str(), 0)),
            SymExpr::SymOffset(n, o) => Some((n.as_str(), i32::from(*o))),
            _ => None,
        }
    }
    if let (Some((n1, o1)), Some((n2, o2))) = (to_off(addr), to_off(slot)) {
        return n1 == n2 && (o1 - o2).abs() <= 1;
    }
    false
}

fn line_touches_word_slot(line: &LirLine, slot: &SymExpr) -> bool {
    match &line.item {
        LirItem::Inst(
            LirInst::Ld16Mem { addr, .. }
            | LirInst::St16Mem { addr, .. }
            | LirInst::LdMem8 { addr, .. }
            | LirInst::StMem8 { addr, .. }
            | LirInst::Ld16Imm { val: addr, .. },
        ) => sym_overlaps_word(addr, slot),
        _ => false,
    }
}

fn is_call_free_leaf(lines: &[LirLine], start: usize, end: usize) -> bool {
    for line in &lines[(start + 1)..end] {
        if line.annotations.region.is_some() || matches!(rule_view(line), RuleKind::Directive) {
            return false;
        }
        match &line.item {
            LirItem::Inst(
                LirInst::Call { .. } | LirInst::JpInd(_) | LirInst::Reti | LirInst::Retn,
            ) => return false,
            LirItem::Inst(inst) if inst.effects().unknown => return false,
            _ => {}
        }
    }
    true
}

fn promote_leaf_ram_word_spill_to_bc(lines: &[LirLine], no_bc_fns: &HashSet<String>) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let bc_mask = RegSet::r16(Reg16::BC);
    let de_mask = RegSet::r16(Reg16::DE);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let fn_name = match &lines[start].item {
            LirItem::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        if no_bc_fns.contains(fn_name) || !is_call_free_leaf(lines, start, end) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // Find entry-block `ld (M), HL|DE` where `BC` is never touched after `store_idx`.
        let mut candidate: Option<(usize, Reg16, SymExpr, Vec<usize>)> = None;
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            match &line.item {
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Label(_) => break,
                LirItem::Inst(LirInst::St16Mem { addr, src })
                    if is_private_ram(addr) && matches!(src, Reg16::HL | Reg16::DE) =>
                {
                    let bc_unused_after = ((idx + 1)..end).all(|k| {
                        let LirItem::Inst(inst) = &lines[k].item else {
                            return true;
                        };
                        let eff = inst.effects();
                        !eff.reads.intersects(bc_mask) && !eff.writes.intersects(bc_mask)
                    });
                    if !bc_unused_after {
                        continue;
                    }
                    let has_back_branch = ((idx + 1)..end).any(|k| {
                        matches!(
                            &lines[k].item,
                            LirItem::Inst(
                                LirInst::Jp { target, .. }
                                    | LirInst::Jr { target, .. }
                                    | LirInst::Djnz(target)
                            ) if label_pos.get(target.as_str()).is_some_and(|&tp| tp <= idx)
                        )
                    });
                    if has_back_branch {
                        continue;
                    }
                    let mut reads = Vec::new();
                    let mut bad = false;
                    for (k, lk) in lines.iter().enumerate().take(end).skip(start + 1) {
                        if k == idx || !line_touches_word_slot(lk, addr) {
                            continue;
                        }
                        if k > idx
                            && matches!(
                                &lk.item,
                                LirItem::Inst(LirInst::Ld16Mem {
                                    dst: Reg16::HL | Reg16::DE,
                                    addr: a2
                                }) if a2 == addr
                            )
                        {
                            reads.push(k);
                        } else {
                            bad = true;
                            break;
                        }
                    }
                    if !bad && !reads.is_empty() {
                        candidate = Some((idx, *src, addr.clone(), reads));
                        break;
                    }
                }
                LirItem::Inst(inst) if inst.effects().flow != ControlFlow::Next => break,
                _ => {}
            }
        }

        let Some((store_idx, src_rr, _, reads)) = candidate else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        let read_set: HashSet<usize> = reads.into_iter().collect();
        let next_inst = |mut i: usize| -> Option<usize> {
            while i < end {
                match &lines[i].item {
                    LirItem::Blank | LirItem::Comment(_) => i += 1,
                    LirItem::Inst(_) => return Some(i),
                    _ => return None,
                }
            }
            None
        };

        let mut idx = start;
        while idx < end {
            if idx == store_idx {
                let (hi, lo) = match src_rr {
                    Reg16::HL => (Reg8::H, Reg8::L),
                    Reg16::DE => (Reg8::D, Reg8::E),
                    _ => unreachable!(),
                };
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Reg(hi),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(lo),
                }));
                idx += 1;
                continue;
            }
            if read_set.contains(&idx)
                && let LirItem::Inst(LirInst::Ld16Mem { dst, .. }) = lines[idx].item
            {
                if dst == Reg16::DE
                    && let Some(ni) = next_inst(idx + 1)
                    && matches!(
                        lines[ni].item,
                        LirItem::Inst(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::DE
                        })
                    )
                    && is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        ni + 1,
                        de_mask,
                        FlagSet::NONE,
                    )
                {
                    out.push(LirLine::from(LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::BC,
                    }));
                    idx = ni + 1;
                    continue;
                }
                let (hi, lo) = match dst {
                    Reg16::HL => (Reg8::H, Reg8::L),
                    Reg16::DE => (Reg8::D, Reg8::E),
                    _ => unreachable!(),
                };
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: hi,
                    src: Op8::Reg(Reg8::B),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: lo,
                    src: Op8::Reg(Reg8::C),
                }));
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

fn fold_leaf_ptr_rmw_inc_without_reload(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let hl_mask = RegSet::r16(Reg16::HL);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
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

        let next_inst = |mut i: usize| -> Option<usize> {
            while i < end {
                if lines[i].annotations.region.is_some() {
                    return None;
                }
                match &lines[i].item {
                    LirItem::Blank | LirItem::Comment(_) => i += 1,
                    LirItem::Inst(_) => return Some(i),
                    _ => return None,
                }
            }
            None
        };

        // Match `ld (M), hl; ld e, (hl); inc hl; ld d, (hl); ex de, hl; [push hl;] (inc|dec hl)+;
        //        ex de, hl; ld hl, (M); ld (hl), e; inc hl; ld (hl), d` (with HL dead after).
        let mut matched: Option<(usize, usize, usize, usize, usize)> = None;
        for i0 in (start + 1)..end {
            let LirItem::Inst(LirInst::St16Mem {
                addr: ref slot,
                src: Reg16::HL,
            }) = lines[i0].item
            else {
                continue;
            };
            if !is_private_ram(slot) {
                continue;
            }
            let Some(i1) = next_inst(i0 + 1) else {
                continue;
            };
            let Some(i2) = next_inst(i1 + 1) else {
                continue;
            };
            let Some(i3) = next_inst(i2 + 1) else {
                continue;
            };
            let Some(i4) = next_inst(i3 + 1) else {
                continue;
            };
            let is_load_de = matches!(
                lines[i1].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::HlInd
                })
            ) && matches!(
                lines[i2].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            ) && matches!(
                lines[i3].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::HlInd
                })
            ) && matches!(lines[i4].item, LirItem::Inst(LirInst::ExDeHl));
            if !is_load_de {
                continue;
            }
            let Some(mut cur) = next_inst(i4 + 1) else {
                continue;
            };
            if matches!(lines[cur].item, LirItem::Inst(LirInst::Push(Reg16::HL))) {
                let Some(nx) = next_inst(cur + 1) else {
                    continue;
                };
                cur = nx;
            }
            let mut inc_count = 0usize;
            while matches!(
                lines[cur].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL))
            ) {
                inc_count += 1;
                let Some(nx) = next_inst(cur + 1) else {
                    break;
                };
                cur = nx;
            }
            if inc_count == 0 || !matches!(lines[cur].item, LirItem::Inst(LirInst::ExDeHl)) {
                continue;
            }
            let Some(i_reload) = next_inst(cur + 1) else {
                continue;
            };
            let Some(i_st_e) = next_inst(i_reload + 1) else {
                continue;
            };
            let Some(i_inc) = next_inst(i_st_e + 1) else {
                continue;
            };
            let Some(i_st_d) = next_inst(i_inc + 1) else {
                continue;
            };
            let is_store_de =
                matches!(
                    &lines[i_reload].item,
                    LirItem::Inst(LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr
                    }) if addr == slot
                ) && matches!(
                    lines[i_st_e].item,
                    LirItem::Inst(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::E)
                    })
                ) && matches!(lines[i_inc].item, LirItem::Inst(LirInst::Inc16(Reg16::HL)))
                    && matches!(
                        lines[i_st_d].item,
                        LirItem::Inst(LirInst::StHlInd8 {
                            src: Op8::Reg(Reg8::D)
                        })
                    );
            if !is_store_de {
                continue;
            }
            // Verify `slot` is touched nowhere else in the function and `HL` is dead after `i_st_d`.
            let slot_only_here = ((start + 1)..end)
                .all(|k| k == i0 || k == i_reload || !line_touches_word_slot(&lines[k], slot));
            if slot_only_here
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i_st_d + 1,
                    hl_mask,
                    FlagSet::NONE,
                )
            {
                matched = Some((i0, i_reload, i_st_e, i_inc, i_st_d));
                break;
            }
        }

        let Some((i0, i_reload, i_st_e, i_inc, i_st_d)) = matched else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if idx == i0 || idx == i_reload {
                continue;
            } else if idx == i_st_e {
                out.push(LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::D),
                }));
            } else if idx == i_inc {
                out.push(LirLine::from(LirInst::Dec16(Reg16::HL)));
            } else if idx == i_st_d {
                out.push(LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::E),
                }));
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

fn promote_leaf_bc_param_spill_to_stack_and_bc(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let bc_mask = RegSet::r16(Reg16::BC);
    let de_mask = RegSet::r16(Reg16::DE);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let fn_name = match &lines[start].item {
            LirItem::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        if no_bc_fns.contains(fn_name) || !is_call_free_leaf(lines, start, end) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        // Require zero existing Push/Pop in the function so stack depth is identically 0.
        let has_stack_op = ((start + 1)..end).any(|k| {
            matches!(
                lines[k].item,
                LirItem::Inst(LirInst::Push(_) | LirInst::Pop(_))
            )
        });
        if has_stack_op {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let next_inst = |mut i: usize| -> Option<usize> {
            while i < end {
                match &lines[i].item {
                    LirItem::Blank | LirItem::Comment(_) => i += 1,
                    LirItem::Inst(_) => return Some(i),
                    _ => return None,
                }
            }
            None
        };

        // Entry block must start with `ld (M), bc` where `M` is private RAM.
        let Some(entry_st) = next_inst(start + 1) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let LirItem::Inst(LirInst::St16Mem {
            addr: ref slot,
            src: Reg16::BC,
        }) = lines[entry_st].item
        else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if !is_private_ram(slot) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Collect all other touches of `slot` — all must be `ld hl, (slot)`.
        let mut slot_reads: Vec<usize> = Vec::new();
        let mut bad_slot = false;
        for (k, lk) in lines.iter().enumerate().take(end).skip(start + 1) {
            if k == entry_st || !line_touches_word_slot(lk, slot) {
                continue;
            }
            if matches!(
                &lk.item,
                LirItem::Inst(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr
                }) if addr == slot
            ) {
                slot_reads.push(k);
            } else {
                bad_slot = true;
                break;
            }
        }
        if bad_slot || slot_reads.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Find the first `slot_read` (`join_ld`) immediately followed by `ld d, b; ld e, c`
        // (copying `BC` into `DE` so `BC` can be popped and restored to `M`).
        let join_ld = slot_reads[0];
        let Some(i_db) = next_inst(join_ld + 1) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let Some(i_ec) = next_inst(i_db + 1) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let is_copy_bc_to_de = matches!(
            lines[i_db].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::B)
            })
        ) && matches!(
            lines[i_ec].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::C)
            })
        );
        if !is_copy_bc_to_de {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Build CFG reachability over basic-block start indices to classify `post_join`
        // (reachable from `i_ec`) vs `pre_join` (reachable from `entry_st` without passing `join_ld`).
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut reachable_pre: HashSet<usize> = HashSet::new();
        let mut work = vec![entry_st + 1];
        let mut cfg_ok = true;
        while let Some(mut cur) = work.pop() {
            while cur < end {
                if cur == join_ld || !reachable_pre.insert(cur) {
                    break;
                }
                if let LirItem::Inst(inst) = &lines[cur].item {
                    match inst {
                        LirInst::Ret(None) => break,
                        LirInst::Ret(Some(_)) => {
                            cfg_ok = false;
                            break;
                        }
                        LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work.push(tp);
                            break;
                        }
                        LirInst::Jp {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Jr {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Djnz(target) => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work.push(tp);
                        }
                        _ => {}
                    }
                }
                cur += 1;
            }
        }
        let mut reachable_post: HashSet<usize> = HashSet::new();
        let mut work_post = vec![i_ec + 1];
        while let Some(mut cur) = work_post.pop() {
            while cur < end {
                if !reachable_post.insert(cur) {
                    break;
                }
                if cur == join_ld || cur <= entry_st {
                    cfg_ok = false;
                    break;
                }
                if let LirItem::Inst(inst) = &lines[cur].item {
                    match inst {
                        LirInst::Ret(None) => break,
                        LirInst::Ret(Some(_)) => {
                            cfg_ok = false;
                            break;
                        }
                        LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work_post.push(tp);
                            break;
                        }
                        LirInst::Jp {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Jr {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Djnz(target) => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work_post.push(tp);
                        }
                        _ => {}
                    }
                }
                cur += 1;
            }
        }

        // Pre-join and post-join must be disjoint (so stack depth is unambiguous at every PC).
        if !cfg_ok || reachable_pre.iter().any(|k| reachable_post.contains(k)) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        // Every other `slot_read` must be in `reachable_post`.
        if !slot_reads[1..].iter().all(|k| reachable_post.contains(k)) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // In `reachable_post`: `DE` must not be written, `BC` must not be written, and any read
        // of `BC` must be `ld h, b; ld l, c; ret` (rewritable to `ex de, hl; ret`).
        let mut post_sorted: Vec<usize> = reachable_post.iter().copied().collect();
        post_sorted.sort_unstable();
        let mut bc_ret_rewrites: HashMap<usize, usize> = HashMap::new();
        let mut post_ok = true;
        for k in post_sorted {
            if let LirItem::Inst(inst) = &lines[k].item {
                let eff = inst.effects();
                if eff.writes.intersects(de_mask | bc_mask) {
                    post_ok = false;
                    break;
                }
                if eff.reads.intersects(bc_mask) {
                    if matches!(
                        inst,
                        LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Reg(Reg8::B)
                        }
                    ) && let Some(k1) = next_inst(k + 1)
                        && matches!(
                            lines[k1].item,
                            LirItem::Inst(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(Reg8::C)
                            })
                        )
                        && let Some(k2) = next_inst(k1 + 1)
                        && matches!(lines[k2].item, LirItem::Inst(LirInst::Ret(None)))
                    {
                        bc_ret_rewrites.insert(k, k1);
                    } else if bc_ret_rewrites.values().any(|&v| v == k) {
                        // Second half (`ld l, c`) of a matched pair.
                    } else {
                        post_ok = false;
                        break;
                    }
                }
            }
        }
        if !post_ok {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let extra_reads: HashSet<usize> = slot_reads[1..].iter().copied().collect();
        let skip_lc: HashSet<usize> = bc_ret_rewrites.values().copied().collect();
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if idx == entry_st {
                out.push(LirLine::from(LirInst::Push(Reg16::BC)));
            } else if idx == join_ld {
                // Defer `pop bc; ld h, b; ld l, c` until after `ld d, b; ld e, c`.
                continue;
            } else if idx == i_ec {
                out.push(line.clone());
                out.push(LirLine::from(LirInst::Pop(Reg16::BC)));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }));
            } else if extra_reads.contains(&idx) {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }));
            } else if bc_ret_rewrites.contains_key(&idx) {
                out.push(LirLine::from(LirInst::ExDeHl));
            } else if skip_lc.contains(&idx) {
                continue;
            } else if reachable_pre.contains(&idx)
                && matches!(line.item, LirItem::Inst(LirInst::Ret(None)))
            {
                out.push(LirLine::from(LirInst::Pop(Reg16::BC)));
                out.push(line.clone());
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
