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
