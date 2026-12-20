//! Multi-block promotion for 16-bit entry parameter spills (`ld (M), bc/de` ... `ld hl, (M)`)
//! (#602):
//! 1. When `HL` is completely free on all paths from the entry store to its `ld hl, (M)`
//!    reload(s) (and dead on any early `ret`/tail-`jp` before a reload), replace `ld (M), bc/de`
//!    with `ld h, b; ld l, c` (or `ld h, d; ld l, e`) and delete `ld hl, (M)` (-5 B / -28 T).
//! 2. Otherwise, when a single `ld r16, (M)` post-dominates the entry store with balanced `SP`
//!    (no early exits, no intervening `SP` manipulation, and `load` not inside a loop), replace
//!    `ld (M), bc/de` with `push bc/de` and `ld dst, (M)` with `pop dst` (-5 B / -15 T).

use std::collections::{HashMap, HashSet};

use super::*;
use crate::lir::{ControlFlow, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet};

fn reg16_hi_lo(r: Reg16) -> Option<(Reg8, Reg8)> {
    match r {
        Reg16::BC => Some((Reg8::B, Reg8::C)),
        Reg16::DE => Some((Reg8::D, Reg8::E)),
        _ => None,
    }
}

fn addr_in_any_range(
    addr: MemAddr,
    uchiguri_base: Option<u16>,
    sz: u16,
    ranges: &[(u16, u16)],
) -> Option<(u16, u16)> {
    ranges
        .iter()
        .copied()
        .find(|&(lo, hi)| addr_in_sb(addr, uchiguri_base, sz, lo, hi))
}

/// Promotes entry-block 16-bit `BC`/`DE` private RAM spills to free `HL` (multi-block) or
/// balanced `push`/`pop` (single-exit multi-block) (#602).
pub(in crate::peephole) fn promote_entry_16bit_spills_to_hl_or_stack(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> (LineBuffer, bool) {
    if fn_private_ranges.is_empty() {
        return (lines.to_vec().into(), false);
    }
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);
    let hl_mask = RegSet::r16(Reg16::HL);
    let sp_mask = RegSet::r16(Reg16::SP);

    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let mut any_changed = false;

    for (start, end, priv_opt) in fn_spans {
        let Some(priv_ranges) = priv_opt else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Collect label positions within this function.
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (i, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + i);
            }
        }

        // Reject any private range whose address is taken as an immediate anywhere in the function.
        let mut imm_taken_ranges: HashSet<(u16, u16)> = HashSet::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { ops, .. } = kind {
                for op in ops {
                    let abs_imm = if uchiguri_base.is_none() {
                        immediate_value(op)
                    } else {
                        uchiguri_base.and_then(|base| {
                            uchiguri_immediate(op).map(|off| base.wrapping_add(off))
                        })
                    };
                    if let Some(imm) = abs_imm {
                        for &(rlo, rhi) in priv_ranges {
                            if imm >= rlo && imm < rhi {
                                imm_taken_ranges.insert((rlo, rhi));
                            }
                        }
                    }
                }
            }
        }

        // Find entry-block 16-bit spill candidates (before any label/branch/call/barrier).
        let mut entry_candidates: Vec<(usize, MemAddr, Reg16)> = Vec::new();
        let mut entry_insts: Vec<usize> = Vec::new();
        for i in (start + 1)..end {
            if lines[i].is_barrier() {
                break;
            }
            match &kinds[i] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Label(_) | RuleKind::Directive => break,
                RuleKind::Inst { mnemonic, inst, .. } => {
                    if matches!(
                        mnemonic.as_str(),
                        "jp" | "jr" | "djnz" | "call" | "rst" | "ret" | "reti" | "retn"
                    ) || matches!(inst, LirInst::Raw(_))
                    {
                        break;
                    }
                    entry_insts.push(i);
                    if let LirItem::Inst(LirInst::St16Mem {
                        addr,
                        src: src @ (Reg16::BC | Reg16::DE | Reg16::HL),
                    }) = &lines[i].item
                        && let Some(maddr) = sym_to_mem_addr(addr)
                        && let Some(range) = addr_in_any_range(maddr, uchiguri_base, 2, priv_ranges)
                        && !imm_taken_ranges.contains(&range)
                    {
                        entry_candidates.push((i, maddr, *src));
                    }
                }
            }
        }

        if entry_candidates.is_empty() && entry_insts.len() < 2 {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut replace: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut hl_claimed = false;
        let mut stack_claimed = false;

        // Case 0D (#678): Eliminate no-op `ld h, d; ld l, e; ...; ex de, hl` round-trips
        // where `HL` and `DE` are untouched in between, `HL` is dead after `ex de, hl`,
        // and `ex de, hl` is not inside a loop. Deleting this exposes `HL` as untouched
        // for Case 0B (`ld (M), hl` ... `ld hl, (M)`).
        for win in entry_insts.windows(2) {
            let (i1, i2) = (win[0], win[1]);
            if replace.contains_key(&i1) || replace.contains_key(&i2) {
                continue;
            }
            let is_hl_from_de = matches!(
                (&lines[i1].item, &lines[i2].item),
                (
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Reg(Reg8::D)
                    }),
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::E)
                    })
                ) | (
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::E)
                    }),
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Reg(Reg8::D)
                    })
                )
            );
            if !is_hl_from_de {
                continue;
            }
            if let Some(ex_indices) =
                find_noop_ex_de_hl_roundtrip(lines, &kinds, &label_pos, end, i2 + 1, &[i1, i2])
            {
                replace.insert(i1, Vec::new());
                replace.insert(i2, Vec::new());
                for ex_i in ex_indices {
                    replace.insert(ex_i, Vec::new());
                }
                any_changed = true;
            }
        }

        // Case 0A (#678): Eliminate paired entry `HL`/`DE` spills
        //   `ld (M1), hl; ex de, hl; ld (M2), hl`
        // when `M1` is only reloaded into `HL`, `M2` is only reloaded into `DE`,
        // and neither `HL` nor `DE` is touched on any path from after the pair
        // until those reloads (and both are dead on any early `ret`).
        for win in entry_insts.windows(3) {
            let (i1, i2, i3) = (win[0], win[1], win[2]);
            if replace.contains_key(&i1) || replace.contains_key(&i2) || replace.contains_key(&i3) {
                continue;
            }
            let LirItem::Inst(LirInst::St16Mem {
                addr: a1,
                src: Reg16::HL,
            }) = &lines[i1].item
            else {
                continue;
            };
            if !matches!(&lines[i2].item, LirItem::Inst(LirInst::ExDeHl)) {
                continue;
            }
            let LirItem::Inst(LirInst::St16Mem {
                addr: a2,
                src: Reg16::HL,
            }) = &lines[i3].item
            else {
                continue;
            };
            let (Some(m1), Some(m2)) = (sym_to_mem_addr(a1), sym_to_mem_addr(a2)) else {
                continue;
            };
            if m1 == m2 {
                continue;
            }
            let (Some(r1), Some(r2)) = (
                addr_in_any_range(m1, uchiguri_base, 2, priv_ranges),
                addr_in_any_range(m2, uchiguri_base, 2, priv_ranges),
            ) else {
                continue;
            };
            if imm_taken_ranges.contains(&r1) || imm_taken_ranges.contains(&r2) {
                continue;
            }
            let Some(loads_hl) =
                collect_only_reg_loads(&lines[..end], &kinds[..end], start, end, i1, m1, Reg16::HL)
            else {
                continue;
            };
            let Some(loads_de) =
                collect_only_reg_loads(&lines[..end], &kinds[..end], start, end, i3, m2, Reg16::DE)
            else {
                continue;
            };
            let hl_set: HashSet<usize> = loads_hl.iter().copied().collect();
            let de_set: HashSet<usize> = loads_de.iter().copied().collect();
            if reg_untouched_until_loads(
                lines,
                &kinds,
                &label_pos,
                end,
                i3 + 1,
                Reg16::HL,
                &hl_set,
                &de_set,
                &[i1, i2, i3],
                false,
            ) && reg_untouched_until_loads(
                lines,
                &kinds,
                &label_pos,
                end,
                i3 + 1,
                Reg16::DE,
                &de_set,
                &hl_set,
                &[i1, i2, i3],
                false,
            ) {
                replace.insert(i1, Vec::new());
                replace.insert(i2, Vec::new());
                replace.insert(i3, Vec::new());
                for idx in loads_hl.into_iter().chain(loads_de) {
                    replace.insert(idx, Vec::new());
                }
                hl_claimed = true;
                any_changed = true;
            }
        }

        // Sort `DE` before `HL` so eliminating `ld (M_de), de` + `ld hl, (M_de); ex de, hl`
        // exposes `HL` as untouched for a subsequent `ld (M_hl), hl` + `ld hl, (M_hl)` (#678).
        entry_candidates.sort_by_key(|&(idx, _, r)| (if r == Reg16::DE { 0u8 } else { 1u8 }, idx));

        for (store_idx, slot_addr, src_pair) in entry_candidates {
            if replace.contains_key(&store_idx) {
                continue;
            }
            // Case 0B (#678): Eliminate single entry `ld (M), hl` / `ld (M), de` when
            // `M` is only reloaded into the same register (including `ld hl, (M); ex de, hl`
            // for `DE`) and that register is untouched on all paths from `store_idx + 1` to
            // the reload(s) (and no reload is inside a loop).
            if matches!(src_pair, Reg16::HL | Reg16::DE) {
                if let Some((same_loads, extra_del)) = collect_only_reg_loads_with_ex(
                    &lines[..end],
                    &kinds[..end],
                    start,
                    end,
                    store_idx,
                    slot_addr,
                    src_pair,
                ) {
                    let lset: HashSet<usize> = same_loads.iter().copied().collect();
                    let already_deleted: HashSet<usize> = replace
                        .iter()
                        .filter(|(_, v)| v.is_empty())
                        .map(|(&k, _)| k)
                        .collect();
                    if reg_untouched_until_loads(
                        lines,
                        &kinds,
                        &label_pos,
                        end,
                        store_idx + 1,
                        src_pair,
                        &lset,
                        &already_deleted,
                        &[store_idx],
                        true,
                    ) {
                        replace.insert(store_idx, Vec::new());
                        for idx in same_loads.into_iter().chain(extra_del) {
                            replace.insert(idx, Vec::new());
                        }
                        if src_pair == Reg16::HL {
                            hl_claimed = true;
                        }
                        any_changed = true;
                        continue;
                    }
                }
                if src_pair == Reg16::HL {
                    continue;
                }
            }
            // Scan entire function for all touches of `[slot_addr, slot_addr + 2)`.
            let mut loads: Vec<(usize, Reg16)> = Vec::new();
            let mut slot_clean = true;
            for i in (start + 1)..end {
                if i == store_idx {
                    continue;
                }
                if !inst_touches_mem_range_sz(&kinds[i], slot_addr, 2) {
                    continue;
                }
                if let LirItem::Inst(LirInst::Ld16Mem { dst, addr }) = &lines[i].item
                    && sym_to_mem_addr(addr) == Some(slot_addr)
                    && matches!(
                        dst,
                        Reg16::HL | Reg16::BC | Reg16::DE | Reg16::IX | Reg16::IY
                    )
                {
                    loads.push((i, *dst));
                } else {
                    slot_clean = false;
                    break;
                }
            }
            if !slot_clean || loads.is_empty() {
                continue;
            }

            // Subcase 1A: All loads target `HL` and `HL` is free across all paths before loads
            // and never clobbered on any path reaching a load.
            if !hl_claimed
                && loads.iter().all(|&(_, dst)| dst == Reg16::HL)
                && let Some((hi, lo)) = reg16_hi_lo(src_pair)
            {
                let load_set: HashSet<usize> = loads.iter().map(|&(idx, _)| idx).collect();
                let mut hl_ok = true;

                // Forward DFS from `store_idx + 1`, NOT stepping past a `load` in `load_set`.
                // Verifies `pre_load_region` never reads/writes `HL` and has `HL` dead on exits.
                let mut pre_visited: HashSet<usize> = HashSet::new();
                let mut work: Vec<usize> = vec![store_idx + 1];
                while let Some(mut cur) = work.pop() {
                    while cur < end {
                        if load_set.contains(&cur) {
                            break;
                        }
                        if !pre_visited.insert(cur) {
                            break;
                        }
                        if cur == store_idx || pre_visited.len() > 512 || lines[cur].is_barrier() {
                            hl_ok = false;
                            break;
                        }
                        match &kinds[cur] {
                            RuleKind::EmptyOrComment | RuleKind::Label(_) => {
                                cur += 1;
                            }
                            RuleKind::Directive => {
                                hl_ok = false;
                                break;
                            }
                            RuleKind::Inst {
                                mnemonic,
                                ops,
                                inst,
                            } => {
                                if matches!(inst, LirInst::Raw(_))
                                    || matches!(
                                        mnemonic.as_str(),
                                        "call" | "rst" | "reti" | "retn" | "exx"
                                    )
                                {
                                    hl_ok = false;
                                    break;
                                }
                                if mnemonic == "ret" {
                                    if lines[cur].annotations.live.as_ref().is_none_or(|regs| {
                                        regs.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                    }) {
                                        hl_ok = false;
                                        break;
                                    }
                                    if ops.is_empty() {
                                        break;
                                    }
                                    cur += 1;
                                    continue;
                                }
                                let eff = inst.effects();
                                if eff.reads.intersects(hl_mask)
                                    || eff.writes.intersects(hl_mask)
                                    || matches!(
                                        eff.flow,
                                        ControlFlow::Unknown | ControlFlow::Indirect { .. }
                                    )
                                {
                                    hl_ok = false;
                                    break;
                                }
                                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                                    let is_uncond =
                                        matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                                    if let Some(tgt) = ops.last() {
                                        if let Some(&tp) = label_pos.get(tgt.trim()) {
                                            work.push(tp);
                                            if is_uncond {
                                                break;
                                            }
                                            cur += 1;
                                            continue;
                                        }
                                        if is_uncond
                                            && mnemonic == "jp"
                                            && let Some(uses) = &lines[cur].annotations.uses
                                            && !uses.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                        {
                                            break;
                                        }
                                    }
                                    hl_ok = false;
                                    break;
                                }
                                cur += 1;
                            }
                        }
                    }
                    if !hl_ok {
                        break;
                    }
                }

                // Also verify that no path starting AFTER any `load` can reach ANY `load` again
                // (e.g. a loop containing `load` that modifies `HL` after `load`).
                if hl_ok {
                    let mut post_visited: HashSet<usize> = HashSet::new();
                    let mut post_work: Vec<usize> = loads
                        .iter()
                        .filter_map(|&(idx, _)| (idx + 1 < end).then_some(idx + 1))
                        .collect();
                    while let Some(mut cur) = post_work.pop() {
                        while cur < end {
                            if load_set.contains(&cur) {
                                hl_ok = false;
                                break;
                            }
                            if !post_visited.insert(cur) {
                                break;
                            }
                            if post_visited.len() > 512 {
                                hl_ok = false;
                                break;
                            }
                            match &kinds[cur] {
                                RuleKind::EmptyOrComment | RuleKind::Label(_) => cur += 1,
                                RuleKind::Directive => break,
                                RuleKind::Inst { mnemonic, ops, .. } => {
                                    if mnemonic == "ret" && ops.is_empty() {
                                        break;
                                    }
                                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr")
                                            && ops.len() == 1;
                                        if let Some(tgt) = ops.last()
                                            && let Some(&tp) = label_pos.get(tgt.trim())
                                        {
                                            post_work.push(tp);
                                        }
                                        if is_uncond {
                                            break;
                                        }
                                    }
                                    cur += 1;
                                }
                            }
                        }
                        if !hl_ok {
                            break;
                        }
                    }
                }

                if hl_ok {
                    replace.insert(
                        store_idx,
                        vec![
                            LirLine::from(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Reg(hi),
                            }),
                            LirLine::from(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(lo),
                            }),
                        ],
                    );
                    for &(load_idx, _) in &loads {
                        replace.insert(load_idx, Vec::new());
                    }
                    hl_claimed = true;
                    any_changed = true;
                    continue;
                }
            }

            // Subcase 1B: Unique `load` that post-dominates `store_idx` with balanced `SP`
            // (no early exits, no intervening SP manipulation or calls, and `load` not in a loop).
            if !stack_claimed && loads.len() == 1 {
                let (load_idx, dst_pair) = loads[0];
                let mut stack_ok = true;
                let mut reached_load = false;

                // Forward DFS from `store_idx + 1`, stopping at `load_idx`. Every path must
                // reach `load_idx` without hitting any exit or SP-mutating instruction.
                let mut visited: HashSet<usize> = HashSet::new();
                let mut work: Vec<usize> = vec![store_idx + 1];
                while let Some(mut cur) = work.pop() {
                    while cur < end {
                        if cur == load_idx {
                            reached_load = true;
                            break;
                        }
                        if !visited.insert(cur) {
                            break;
                        }
                        if cur == store_idx || visited.len() > 512 || lines[cur].is_barrier() {
                            stack_ok = false;
                            break;
                        }
                        match &kinds[cur] {
                            RuleKind::EmptyOrComment | RuleKind::Label(_) => cur += 1,
                            RuleKind::Directive => {
                                stack_ok = false;
                                break;
                            }
                            RuleKind::Inst {
                                mnemonic,
                                ops,
                                inst,
                            } => {
                                if matches!(inst, LirInst::Raw(_))
                                    || matches!(
                                        mnemonic.as_str(),
                                        "ret" | "reti" | "retn" | "halt" | "call" | "rst"
                                    )
                                {
                                    stack_ok = false;
                                    break;
                                }
                                let eff = inst.effects();
                                if eff.reads.intersects(sp_mask)
                                    || eff.writes.intersects(sp_mask)
                                    || matches!(
                                        eff.flow,
                                        ControlFlow::Unknown | ControlFlow::Indirect { .. }
                                    )
                                {
                                    stack_ok = false;
                                    break;
                                }
                                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                                    let is_uncond =
                                        matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                                    if let Some(tgt) = ops.last()
                                        && let Some(&tp) = label_pos.get(tgt.trim())
                                    {
                                        work.push(tp);
                                        if is_uncond {
                                            break;
                                        }
                                        cur += 1;
                                        continue;
                                    }
                                    stack_ok = false;
                                    break;
                                }
                                cur += 1;
                            }
                        }
                        if cur >= end {
                            // Fell off end of function without reaching `load_idx`.
                            stack_ok = false;
                            break;
                        }
                    }
                    if !stack_ok {
                        break;
                    }
                }

                // Verify `load_idx` cannot reach itself (not inside a loop).
                if stack_ok && reached_load {
                    let mut post_visited: HashSet<usize> = HashSet::new();
                    let mut post_work: Vec<usize> = if load_idx + 1 < end {
                        vec![load_idx + 1]
                    } else {
                        Vec::new()
                    };
                    while let Some(mut cur) = post_work.pop() {
                        while cur < end {
                            if cur == load_idx {
                                stack_ok = false;
                                break;
                            }
                            if !post_visited.insert(cur) {
                                break;
                            }
                            if post_visited.len() > 512 {
                                stack_ok = false;
                                break;
                            }
                            match &kinds[cur] {
                                RuleKind::EmptyOrComment | RuleKind::Label(_) => cur += 1,
                                RuleKind::Directive => break,
                                RuleKind::Inst { mnemonic, ops, .. } => {
                                    if mnemonic == "ret" && ops.is_empty() {
                                        break;
                                    }
                                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr")
                                            && ops.len() == 1;
                                        if let Some(tgt) = ops.last()
                                            && let Some(&tp) = label_pos.get(tgt.trim())
                                        {
                                            post_work.push(tp);
                                        }
                                        if is_uncond {
                                            break;
                                        }
                                    }
                                    cur += 1;
                                }
                            }
                        }
                        if !stack_ok {
                            break;
                        }
                    }
                }

                if stack_ok && reached_load {
                    replace.insert(store_idx, vec![LirLine::from(LirInst::Push(src_pair))]);
                    replace.insert(load_idx, vec![LirLine::from(LirInst::Pop(dst_pair))]);
                    stack_claimed = true;
                    any_changed = true;
                }
            }
        }

        // Case 0C (#678): Eliminate entry 1-byte spill `ld a, r8; ld (M), a` when `M` is
        // only reloaded as `ld a, (M); ld r8, a` (with `A` dead after `ld r8, a`), `r8` is
        // untouched between store and reload, and the reload is not inside a loop.
        for win in entry_insts.windows(2) {
            let (i_ld, i_st) = (win[0], win[1]);
            if replace.contains_key(&i_ld) || replace.contains_key(&i_st) {
                continue;
            }
            let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(src_r8 @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
            }) = &lines[i_ld].item
            else {
                continue;
            };
            let LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A }) = &lines[i_st].item else {
                continue;
            };
            let Some(maddr) = sym_to_mem_addr(addr) else {
                continue;
            };
            let Some(range) = addr_in_any_range(maddr, uchiguri_base, 1, priv_ranges) else {
                continue;
            };
            if imm_taken_ranges.contains(&range) {
                continue;
            }
            let mut reload_pairs: Vec<(usize, usize)> = Vec::new();
            let mut clean = true;
            for i in (start + 1)..end {
                if i == i_st {
                    continue;
                }
                if !inst_touches_mem_range_sz(&kinds[i], maddr, 1) {
                    continue;
                }
                if let LirItem::Inst(LirInst::LdMem8 {
                    addr: la,
                    dst: Reg8::A,
                }) = &lines[i].item
                    && sym_to_mem_addr(la) == Some(maddr)
                    && let Some(nxt) = next_real_inst(lines, &kinds, i + 1, end)
                    && matches!(
                        &lines[nxt].item,
                        LirItem::Inst(LirInst::Ld8 {
                            dst: dr,
                            src: Op8::Reg(Reg8::A),
                        }) if dr == src_r8
                    )
                    && reg_dead_after_inst(
                        lines,
                        &kinds,
                        &label_pos,
                        end,
                        nxt + 1,
                        RegSet::r8(Reg8::A),
                    )
                {
                    reload_pairs.push((i, nxt));
                } else {
                    clean = false;
                    break;
                }
            }
            if !clean || reload_pairs.is_empty() {
                continue;
            }
            let lset: HashSet<usize> = reload_pairs.iter().map(|&(i, _)| i).collect();
            let already_deleted: HashSet<usize> = replace
                .iter()
                .filter(|(_, v)| v.is_empty())
                .map(|(&k, _)| k)
                .collect();
            if reg_mask_untouched_until_loads(
                lines,
                &kinds,
                &label_pos,
                end,
                i_st + 1,
                RegSet::r8(*src_r8),
                &lset,
                &already_deleted,
                &[i_st],
                true,
            ) {
                replace.insert(i_st, Vec::new());
                for (i_r, i_mv) in reload_pairs {
                    replace.insert(i_r, Vec::new());
                    replace.insert(i_mv, Vec::new());
                }
                any_changed = true;
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(repl) = replace.get(&i) {
                for r in repl {
                    out.push(r.clone());
                }
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, any_changed)
}

fn sym_to_mem_addr(sym: &crate::lir::SymExpr) -> Option<MemAddr> {
    match sym {
        crate::lir::SymExpr::Addr(a) => Some(MemAddr::Fixed(*a)),
        crate::lir::SymExpr::SymOffset(name, offset) if name == "__aun_ram" && *offset >= 0 => {
            Some(MemAddr::Uchiguri(*offset as u16))
        }
        crate::lir::SymExpr::Sym(name) if name == "__aun_ram" => Some(MemAddr::Uchiguri(0)),
        _ => None,
    }
}

fn find_noop_ex_de_hl_roundtrip(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    entry_idx: usize,
    forbidden: &[usize],
) -> Option<Vec<usize>> {
    let hlde_mask = RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE);
    let hl_mask = RegSet::r16(Reg16::HL);
    let mut visited: HashSet<usize> = HashSet::new();
    let mut ex_set: HashSet<usize> = HashSet::new();
    let mut work = vec![entry_idx];
    while let Some(mut cur) = work.pop() {
        while cur < end {
            if matches!(&lines[cur].item, LirItem::Inst(LirInst::ExDeHl)) {
                ex_set.insert(cur);
                break;
            }
            if !visited.insert(cur) {
                break;
            }
            if forbidden.contains(&cur) || visited.len() > 256 || lines[cur].is_barrier() {
                return None;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment | RuleKind::Label(_) => cur += 1,
                RuleKind::Directive => return None,
                RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } => {
                    if matches!(inst, LirInst::Raw(_))
                        || matches!(mnemonic.as_str(), "call" | "rst" | "reti" | "retn" | "exx")
                    {
                        return None;
                    }
                    if mnemonic == "ret" {
                        let live_hl = lines[cur].annotations.live.as_ref().is_none_or(|regs| {
                            regs.iter().any(|&r| RegSet::r8(r).intersects(hl_mask))
                        });
                        if live_hl {
                            return None;
                        }
                        if ops.is_empty() {
                            break;
                        }
                        cur += 1;
                        continue;
                    }
                    let eff = inst.effects();
                    if eff.reads.intersects(hlde_mask)
                        || eff.writes.intersects(hlde_mask)
                        || matches!(
                            eff.flow,
                            ControlFlow::Unknown | ControlFlow::Indirect { .. }
                        )
                    {
                        return None;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                        if let Some(tgt) = ops.last() {
                            if let Some(&tp) = label_pos.get(tgt.trim()) {
                                work.push(tp);
                                if is_uncond {
                                    break;
                                }
                            } else {
                                return None;
                            }
                        } else {
                            return None;
                        }
                    }
                    cur += 1;
                }
            }
        }
    }
    if ex_set.is_empty() || any_load_reachable_from_after_load(kinds, label_pos, end, &ex_set) {
        return None;
    }
    for &ex_i in &ex_set {
        if !reg_dead_after_inst(lines, kinds, label_pos, end, ex_i + 1, hl_mask) {
            return None;
        }
    }
    Some(ex_set.into_iter().collect())
}

fn next_real_inst(lines: &[LirLine], kinds: &[RuleKind], from: usize, end: usize) -> Option<usize> {
    for i in from..end {
        if lines[i].is_barrier() {
            return None;
        }
        match &kinds[i] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Inst { .. } => return Some(i),
            RuleKind::Label(_) | RuleKind::Directive => return None,
        }
    }
    None
}

fn collect_only_reg_loads_with_ex(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    store_idx: usize,
    slot_addr: MemAddr,
    target_reg: Reg16,
) -> Option<(Vec<usize>, Vec<usize>)> {
    let mut loads = Vec::new();
    let mut extra = Vec::new();
    for i in (start + 1)..end {
        if i == store_idx {
            continue;
        }
        if !inst_touches_mem_range_sz(&kinds[i], slot_addr, 2) {
            continue;
        }
        if let LirItem::Inst(LirInst::Ld16Mem { dst, addr }) = &lines[i].item
            && sym_to_mem_addr(addr) == Some(slot_addr)
        {
            if *dst == target_reg {
                loads.push(i);
            } else if target_reg == Reg16::DE
                && *dst == Reg16::HL
                && let Some(nxt) = next_real_inst(lines, kinds, i + 1, end)
                && matches!(&lines[nxt].item, LirItem::Inst(LirInst::ExDeHl))
            {
                loads.push(i);
                extra.push(nxt);
            } else {
                return None;
            }
        } else {
            return None;
        }
    }
    if loads.is_empty() {
        None
    } else {
        Some((loads, extra))
    }
}

fn collect_only_reg_loads(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    store_idx: usize,
    slot_addr: MemAddr,
    target_reg: Reg16,
) -> Option<Vec<usize>> {
    let mut loads = Vec::new();
    for i in (start + 1)..end {
        if i == store_idx {
            continue;
        }
        if !inst_touches_mem_range_sz(&kinds[i], slot_addr, 2) {
            continue;
        }
        if let LirItem::Inst(LirInst::Ld16Mem { dst, addr }) = &lines[i].item
            && *dst == target_reg
            && sym_to_mem_addr(addr) == Some(slot_addr)
        {
            loads.push(i);
        } else {
            return None;
        }
    }
    if loads.is_empty() { None } else { Some(loads) }
}

fn reg_dead_after_inst(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    from: usize,
    mask: RegSet,
) -> bool {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work = vec![from];
    while let Some(mut cur) = work.pop() {
        while cur < end {
            if !visited.insert(cur) {
                break;
            }
            if visited.len() > 256 {
                return false;
            }
            if lines[cur].is_barrier() {
                // Allow stepping over `; @aun:asm_begin` / `; @aun:asm_end` when checking
                // deadness of `A` around a straight-line `ldir` block transfer (#678).
                if matches!(
                    lines[cur].annotations.region,
                    Some(crate::lir::LirRegion::AsmBegin | crate::lir::LirRegion::AsmEnd)
                ) {
                    cur += 1;
                    continue;
                }
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment | RuleKind::Label(_) => cur += 1,
                RuleKind::Directive => return false,
                RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } => {
                    if let LirInst::Raw(s) = inst
                        && s.trim().eq_ignore_ascii_case("ldir")
                    {
                        let ldir_reads = RegSet::r16(Reg16::HL)
                            | RegSet::r16(Reg16::DE)
                            | RegSet::r16(Reg16::BC);
                        if ldir_reads.intersects(mask) {
                            return false;
                        }
                        cur += 1;
                        continue;
                    }
                    if matches!(inst, LirInst::Raw(_))
                        || matches!(mnemonic.as_str(), "call" | "rst" | "reti" | "retn")
                    {
                        return false;
                    }
                    if mnemonic == "ret" {
                        let live = lines[cur].annotations.live.as_ref().is_none_or(|regs| {
                            regs.iter().any(|&r| RegSet::r8(r).intersects(mask))
                        });
                        if live {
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
                    if matches!(
                        eff.flow,
                        ControlFlow::Unknown | ControlFlow::Indirect { .. }
                    ) {
                        return false;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                        if let Some(tgt) = ops.last() {
                            if let Some(&tp) = label_pos.get(tgt.trim()) {
                                work.push(tp);
                                if is_uncond {
                                    break;
                                }
                            } else {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    cur += 1;
                }
            }
        }
    }
    true
}

fn any_load_reachable_from_after_load(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    load_set: &HashSet<usize>,
) -> bool {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: Vec<usize> = load_set.iter().map(|&i| i + 1).collect();
    while let Some(mut cur) = work.pop() {
        while cur < end {
            if load_set.contains(&cur) {
                return true;
            }
            if !visited.insert(cur) {
                break;
            }
            if visited.len() > 512 {
                return true;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment | RuleKind::Label(_) => cur += 1,
                RuleKind::Directive => break,
                RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } => {
                    if matches!(inst, LirInst::Raw(s) if s.trim().eq_ignore_ascii_case("ldir")) {
                        cur += 1;
                        continue;
                    }
                    if matches!(inst, LirInst::Raw(_)) {
                        return true;
                    }
                    if matches!(mnemonic.as_str(), "ret" | "reti" | "retn") && ops.is_empty() {
                        break;
                    }
                    if matches!(
                        inst.effects().flow,
                        ControlFlow::Unknown | ControlFlow::Indirect { .. }
                    ) {
                        return true;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                        if let Some(tgt) = ops.last() {
                            if let Some(&tp) = label_pos.get(tgt.trim()) {
                                work.push(tp);
                                if is_uncond {
                                    break;
                                }
                            } else {
                                return true;
                            }
                        } else {
                            return true;
                        }
                    }
                    cur += 1;
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn reg_untouched_until_loads(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    entry_idx: usize,
    reg: Reg16,
    load_set: &HashSet<usize>,
    skip_set: &HashSet<usize>,
    forbidden: &[usize],
    allow_reads: bool,
) -> bool {
    reg_mask_untouched_until_loads(
        lines,
        kinds,
        label_pos,
        end,
        entry_idx,
        RegSet::r16(reg),
        load_set,
        skip_set,
        forbidden,
        allow_reads,
    )
}

#[allow(clippy::too_many_arguments)]
fn reg_mask_untouched_until_loads(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    end: usize,
    entry_idx: usize,
    reg_mask: RegSet,
    load_set: &HashSet<usize>,
    skip_set: &HashSet<usize>,
    forbidden: &[usize],
    allow_reads: bool,
) -> bool {
    // Reject if any reload is inside a loop (reachable from after a reload),
    // because the register may be overwritten after the first reload (#680).
    if any_load_reachable_from_after_load(kinds, label_pos, end, load_set) {
        return false;
    }
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: Vec<usize> = vec![entry_idx];
    while let Some(mut cur) = work.pop() {
        while cur < end {
            if load_set.contains(&cur) {
                break;
            }
            if !visited.insert(cur) {
                break;
            }
            if forbidden.contains(&cur) || visited.len() > 512 || lines[cur].is_barrier() {
                return false;
            }
            if skip_set.contains(&cur) {
                cur += 1;
                continue;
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
                        let live_reg = lines[cur].annotations.live.as_ref().is_none_or(|regs| {
                            regs.iter().any(|&r| RegSet::r8(r).intersects(reg_mask))
                        });
                        if live_reg {
                            return false;
                        }
                        if ops.is_empty() {
                            break;
                        }
                        cur += 1;
                        continue;
                    }
                    let eff = inst.effects();
                    if (!allow_reads && eff.reads.intersects(reg_mask))
                        || eff.writes.intersects(reg_mask)
                        || matches!(
                            eff.flow,
                            ControlFlow::Unknown | ControlFlow::Indirect { .. }
                        )
                    {
                        return false;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                        if let Some(tgt) = ops.last() {
                            if let Some(&tp) = label_pos.get(tgt.trim()) {
                                work.push(tp);
                                if is_uncond {
                                    break;
                                }
                            } else {
                                return false;
                            }
                        } else {
                            return false;
                        }
                    }
                    cur += 1;
                }
            }
        }
    }
    true
}

/// #808: Sinks a private 2-byte `ld (addr), hl` store across a non-`HL`-clobbering branch
/// (`cp N; jr cc, target`) into `target:` when `addr` has only 2 references in the function
/// (that store and a single read inside `target:`'s basic block) and `target:` has only that
/// single branch as its predecessor. This eliminates the store on the non-taken arm and lets
/// `promote_single_block_spills_to_regs` promote the spill in `target:` directly to `DE`/`BC`.
pub(super) fn sink_private_hl_spill_to_single_pred_target(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> (LineBuffer, bool) {
    if fn_private_ranges.is_empty() {
        return (lines.to_vec().into(), false);
    }
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);
    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        let mut label_jump_refs: HashMap<&str, usize> = HashMap::new();
        let mut ref_count: HashMap<MemAddr, usize> = HashMap::new();
        let mut mem_refs_at: HashMap<MemAddr, Vec<usize>> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            let abs = start + idx;
            match kind {
                RuleKind::Label(l) => {
                    label_pos.insert(l.as_str(), abs);
                }
                RuleKind::Inst { mnemonic, ops, .. } => {
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz" | "call")
                        && let Some(tgt) = ops.last()
                    {
                        *label_jump_refs.entry(tgt.as_str()).or_insert(0) += 1;
                    }
                    if mnemonic == "ld" && ops.len() == 2 {
                        for op in ops {
                            if let Some(a) = memory_address(op) {
                                *ref_count.entry(a).or_insert(0) += 1;
                                mem_refs_at.entry(a).or_default().push(abs);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        let mut remove_idx: HashSet<usize> = HashSet::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut in_guarded = false;
        for i in start..end {
            if matches!(kinds[i], RuleKind::EmptyOrComment) {
                match lines[i].annotations.region {
                    Some(LirRegion::VolatileBegin | LirRegion::AsmBegin) => in_guarded = true,
                    Some(LirRegion::VolatileEnd | LirRegion::AsmEnd) => in_guarded = false,
                    _ => {}
                }
                continue;
            }
            if in_guarded || remove_idx.contains(&i) {
                continue;
            }
            let RuleKind::Inst { mnemonic, ops, .. } = &kinds[i] else {
                continue;
            };
            if mnemonic != "ld" || ops.len() != 2 || !ops[1].eq_ignore_ascii_case("hl") {
                continue;
            }
            let Some(addr) = memory_address(&ops[0]) else {
                continue;
            };
            if !in_private_ranges(addr, uchiguri_base, ranges)
                || ref_count.get(&addr).copied() != Some(2)
                || ref_count.get(&addr.add(1)).copied().unwrap_or(0) != 0
                || addr
                    .sub_one()
                    .is_some_and(|p| ref_count.get(&p).copied().unwrap_or(0) != 0)
            {
                continue;
            }
            let Some(refs) = mem_refs_at.get(&addr) else {
                continue;
            };
            let Some(&read_idx) = refs.iter().find(|&&r| r != i) else {
                continue;
            };
            // Scan forward in the same basic block for a conditional branch `jr/jp cc, tgt`
            // without modifying H or L.
            let mut branch_tgt: Option<&str> = None;
            for j in (i + 1)..end {
                match &kinds[j] {
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::EmptyOrComment => {
                        if lines[j].is_barrier() {
                            break;
                        }
                    }
                    RuleKind::Inst {
                        mnemonic: m2,
                        ops: o2,
                        ..
                    } => {
                        if matches!(m2.as_str(), "jr" | "jp") && o2.len() == 2 {
                            branch_tgt = Some(o2[1].as_str());
                            break;
                        }
                        if matches!(
                            m2.as_str(),
                            "call"
                                | "rst"
                                | "jp"
                                | "jr"
                                | "djnz"
                                | "ret"
                                | "reti"
                                | "retn"
                                | "halt"
                                | "exx"
                        ) || inst_reads_writes_reg8(&kinds[j], 'h').1
                            || inst_reads_writes_reg8(&kinds[j], 'l').1
                            || inst_touches_mem_range_sz(&kinds[j], addr, 2)
                        {
                            break;
                        }
                    }
                }
            }
            let Some(tgt) = branch_tgt else {
                continue;
            };
            if label_jump_refs.get(tgt).copied() != Some(1) {
                continue;
            }
            let Some(&tgt_pos) = label_pos.get(tgt) else {
                continue;
            };
            // Verify there is no fallthrough into `tgt_pos` (previous real instruction must be
            // an unconditional terminator).
            let mut prev = tgt_pos;
            let mut no_fallthrough = false;
            while prev > start {
                prev -= 1;
                match &kinds[prev] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Inst {
                        mnemonic: pm,
                        ops: po,
                        ..
                    } => {
                        no_fallthrough = matches!(pm.as_str(), "ret" | "reti" | "retn" | "halt")
                            && po.is_empty()
                            || (matches!(pm.as_str(), "jp" | "jr") && po.len() == 1);
                        break;
                    }
                    _ => break,
                }
            }
            if !no_fallthrough {
                continue;
            }
            // Verify the unique read `read_idx` is inside `tgt_pos`'s basic block (after `tgt_pos`
            // and before any subsequent label/directive).
            if read_idx <= tgt_pos
                || kinds[(tgt_pos + 1)..read_idx]
                    .iter()
                    .any(|k| matches!(k, RuleKind::Label(_) | RuleKind::Directive))
            {
                continue;
            }
            remove_idx.insert(i);
            insert_after
                .entry(tgt_pos)
                .or_default()
                .push(lines[i].clone());
            changed = true;
        }
        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if !remove_idx.contains(&i) {
                out.push(line.clone());
            }
            if let Some(sunk) = insert_after.remove(&i) {
                for l in sunk {
                    out.push(l);
                }
            }
        }
    }
    let (out2, ch2) = promote_hl_spill_before_ex_de_hl_add(&out, fn_private_ranges);
    (out2, changed || ch2)
}

/// #808: Promotes `ld (priv), hl; <DE-free ops>; ex de, hl; ld hl, (priv); add hl, de`
/// (when `priv` has only these 2 refs and `DE` is dead after `add hl, de`) into
/// `ld d, h; ld e, l; <DE-free ops>; add hl, de` (replaces 7 B of RAM store/ex/reload with 2 B).
fn promote_hl_spill_before_ex_de_hl_add(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> (LineBuffer, bool) {
    if fn_private_ranges.is_empty() {
        return (lines.to_vec().into(), false);
    }
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);
    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let mut ref_count: HashMap<MemAddr, usize> = HashMap::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && mnemonic == "ld"
                && ops.len() == 2
            {
                for op in ops {
                    if let Some(a) = memory_address(op) {
                        *ref_count.entry(a).or_insert(0) += 1;
                    }
                }
            }
        }
        let mut replace: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut in_guarded = false;
        let mut i = start;
        while i < end {
            if matches!(kinds[i], RuleKind::EmptyOrComment) {
                match lines[i].annotations.region {
                    Some(LirRegion::VolatileBegin | LirRegion::AsmBegin) => in_guarded = true,
                    Some(LirRegion::VolatileEnd | LirRegion::AsmEnd) => in_guarded = false,
                    _ => {}
                }
                i += 1;
                continue;
            }
            if in_guarded {
                i += 1;
                continue;
            }
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[i]
                && mnemonic == "ld"
                && ops.len() == 2
                && ops[1].eq_ignore_ascii_case("hl")
                && let Some(addr) = memory_address(&ops[0])
                && in_private_ranges(addr, uchiguri_base, ranges)
                && ref_count.get(&addr).copied() == Some(2)
                && ref_count.get(&addr.add(1)).copied().unwrap_or(0) == 0
                && addr
                    .sub_one()
                    .is_none_or(|p| ref_count.get(&p).copied().unwrap_or(0) == 0)
            {
                let mut ex_idx: Option<usize> = None;
                for j in (i + 1)..end {
                    match &kinds[j] {
                        RuleKind::Label(_) | RuleKind::Directive => break,
                        RuleKind::EmptyOrComment => {
                            if lines[j].is_barrier() {
                                break;
                            }
                        }
                        RuleKind::Inst {
                            mnemonic: m2,
                            ops: o2,
                            ..
                        } => {
                            if m2 == "ex"
                                && o2.len() == 2
                                && o2[0].eq_ignore_ascii_case("de")
                                && o2[1].eq_ignore_ascii_case("hl")
                            {
                                ex_idx = Some(j);
                                break;
                            }
                            if matches!(
                                m2.as_str(),
                                "call"
                                    | "rst"
                                    | "jp"
                                    | "jr"
                                    | "djnz"
                                    | "ret"
                                    | "reti"
                                    | "retn"
                                    | "halt"
                                    | "exx"
                            ) || inst_reads_writes_reg8(&kinds[j], 'd') != (false, false)
                                || inst_reads_writes_reg8(&kinds[j], 'e') != (false, false)
                                || inst_touches_mem_range_sz(&kinds[j], addr, 2)
                            {
                                break;
                            }
                        }
                    }
                }
                if let Some(ex_j) = ex_idx {
                    let next_real = |mut k: usize| {
                        while k < end && matches!(kinds[k], RuleKind::EmptyOrComment) {
                            if lines[k].is_barrier() {
                                return None;
                            }
                            k += 1;
                        }
                        (k < end).then_some(k)
                    };
                    if let Some(ld_k) = next_real(ex_j + 1)
                        && let RuleKind::Inst {
                            mnemonic: ml,
                            ops: ol,
                            ..
                        } = &kinds[ld_k]
                        && ml == "ld"
                        && ol.len() == 2
                        && ol[0].eq_ignore_ascii_case("hl")
                        && memory_address(&ol[1]) == Some(addr)
                        && let Some(add_k) = next_real(ld_k + 1)
                        && let RuleKind::Inst {
                            mnemonic: ma,
                            ops: oa,
                            ..
                        } = &kinds[add_k]
                        && ma == "add"
                        && oa.len() == 2
                        && oa[0].eq_ignore_ascii_case("hl")
                        && oa[1].eq_ignore_ascii_case("de")
                        && reg_pair_dead_after(lines, start, end, add_k + 1, 'd', 'e')
                    {
                        replace.insert(
                            i,
                            vec![
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::D),
                                        b::Arg::R8(crate::lir::Reg8::H),
                                    ],
                                )),
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::E),
                                        b::Arg::R8(crate::lir::Reg8::L),
                                    ],
                                )),
                            ],
                        );
                        replace.insert(ex_j, Vec::new());
                        replace.insert(ld_k, Vec::new());
                        changed = true;
                        i = add_k + 1;
                        continue;
                    }
                }
            }
            i += 1;
        }
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(repl) = replace.remove(&idx) {
                for l in repl {
                    out.push(l);
                }
            } else {
                out.push(line.clone());
            }
        }
    }
    (out, changed)
}
