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

        // Find entry-block `ld (M), bc` / `ld (M), de` candidates (before any label/branch/call/barrier).
        let mut entry_candidates: Vec<(usize, MemAddr, Reg16)> = Vec::new();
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
                    if let LirItem::Inst(LirInst::St16Mem {
                        addr,
                        src: src @ (Reg16::BC | Reg16::DE),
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

        if entry_candidates.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut replace: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut hl_claimed = false;
        let mut stack_claimed = false;

        for (store_idx, slot_addr, src_pair) in entry_candidates {
            if replace.contains_key(&store_idx) {
                continue;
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
