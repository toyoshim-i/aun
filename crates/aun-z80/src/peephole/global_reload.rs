//! Eliminates redundant reloads of unmodified static/global bytes (#603):
//! 1. `hoist_branch_arm_ld_a_mem`: hoists identical non-volatile `ld a, (ADDR)` from the
//!    start of both arms of a conditional branch `jr/jp cc, L` (when `L` has a single
//!    predecessor and no fallthrough) to right before the branch (`ld a, (nn)` preserves all
//!    CPU flags).
//! 2. `cache_duplicate_ld_a_mem`: caches a non-volatile `ld a, (ADDR)` in a free GP register
//!    across a dominated forward-only window without aliasing writes, eliminating duplicate
//!    `ld a, (ADDR)` reloads (and folding `ld a, (ADDR); ld r, a` into a single hoisted
//!    `ld r, a`, saving up to 3 B / 13 T per reload).

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, detect_uchiguri_base, rule_view};
use crate::lir::{
    AluOp8, ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, MemoryAddress,
    MemoryKind, MemorySize, Op8, Reg8, Reg16, RegSet, SymExpr,
};
use std::collections::VecDeque;

fn compute_protected_mask(lines: &[LirLine], start: usize, end: usize) -> Vec<bool> {
    let mut protected = vec![false; end - start];
    let mut in_asm = false;
    let mut in_vol = false;
    for (off, line) in lines[start..end].iter().enumerate() {
        match line.annotations.region {
            Some(LirRegion::AsmBegin) => in_asm = true,
            Some(LirRegion::AsmEnd) => {
                protected[off] = true;
                in_asm = false;
                continue;
            }
            Some(LirRegion::VolatileBegin) => in_vol = true,
            Some(LirRegion::VolatileEnd) => {
                protected[off] = true;
                in_vol = false;
                continue;
            }
            None => {}
        }
        if in_asm || in_vol || line.inline_asm || line.is_barrier() {
            protected[off] = true;
        }
    }
    protected
}

fn next_code_in_block(kinds: &[RuleKind], from: usize, end: usize) -> Option<usize> {
    let mut i = from;
    while i < end {
        match &kinds[i] {
            RuleKind::EmptyOrComment => i += 1,
            RuleKind::Inst { .. } => return Some(i),
            _ => return None,
        }
    }
    None
}

fn prev_is_uncond_transfer(kinds: &[RuleKind], start: usize, pos: usize) -> bool {
    let mut i = pos;
    while i > start {
        i -= 1;
        match &kinds[i] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Inst { mnemonic, ops, .. } => {
                return (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1)
                    || (matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                        && ops.is_empty());
            }
            _ => return false,
        }
    }
    false
}

/// Pass A (#603): Hoists identical non-volatile `ld a, (ADDR)` from both arms of a conditional
/// branch `jr/jp cc, L` to immediately before the branch.
fn hoist_branch_arm_ld_a_mem(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let protected = compute_protected_mask(lines, start, end);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (i, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + i);
            }
        }
        let mut target_counts: HashMap<usize, usize> = HashMap::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                && let Some(tgt) = ops.last()
                && let Some(&tp) = label_pos.get(tgt.trim())
            {
                *target_counts.entry(tp).or_insert(0) += 1;
            }
        }

        let mut insert_before: HashMap<usize, LirLine> = HashMap::new();
        let mut delete: HashSet<usize> = HashSet::new();

        for i in start..end {
            if protected[i - start] || delete.contains(&i) {
                continue;
            }
            let RuleKind::Inst { mnemonic, ops, .. } = &kinds[i] else {
                continue;
            };
            if !matches!(mnemonic.as_str(), "jr" | "jp") || ops.len() != 2 {
                continue;
            }
            let Some(&tgt_lbl_idx) = label_pos.get(ops[1].trim()) else {
                continue;
            };
            if target_counts.get(&tgt_lbl_idx).copied() != Some(1) {
                continue;
            }
            if !prev_is_uncond_transfer(&kinds, start, tgt_lbl_idx) {
                continue;
            }
            let Some(fall_idx) = next_code_in_block(&kinds, i + 1, end) else {
                continue;
            };
            let Some(taken_idx) = next_code_in_block(&kinds, tgt_lbl_idx + 1, end) else {
                continue;
            };
            if fall_idx == taken_idx
                || protected[fall_idx - start]
                || protected[taken_idx - start]
                || delete.contains(&fall_idx)
                || delete.contains(&taken_idx)
            {
                continue;
            }
            if let (
                LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: a1,
                }),
                LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: a2,
                }),
            ) = (&lines[fall_idx].item, &lines[taken_idx].item)
                && a1 == a2
            {
                insert_before.insert(
                    i,
                    LirLine::from(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: a1.clone(),
                    }),
                );
                delete.insert(fall_idx);
                delete.insert(taken_idx);
                changed = true;
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(ins) = insert_before.get(&i) {
                out.push(ins.clone());
            }
            if delete.contains(&i) {
                continue;
            }
            out.push(line.clone());
        }
    }

    (out, changed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ResolvedByteAddr {
    Fixed(u16),
    Uchiguri(u16),
}

fn resolve_sym_addr(sym: &SymExpr, uchiguri_base: Option<u16>) -> Option<ResolvedByteAddr> {
    match sym {
        SymExpr::Addr(a) => Some(ResolvedByteAddr::Fixed(*a)),
        SymExpr::Sym(name) if name == "__aun_ram" => Some(match uchiguri_base {
            Some(base) => ResolvedByteAddr::Fixed(base),
            None => ResolvedByteAddr::Uchiguri(0),
        }),
        SymExpr::SymOffset(name, off) if name == "__aun_ram" && *off >= 0 => {
            Some(match uchiguri_base {
                Some(base) => ResolvedByteAddr::Fixed(base.wrapping_add(*off as u16)),
                None => ResolvedByteAddr::Uchiguri(*off as u16),
            })
        }
        _ => None,
    }
}

fn write_may_alias_byte(
    write_sym: &SymExpr,
    write_sz: MemorySize,
    load_sym: &SymExpr,
    uchiguri_base: Option<u16>,
) -> bool {
    let width = match write_sz {
        MemorySize::Bytes(w) => u32::from(w.max(1)),
        _ => return true,
    };
    let (Some(wa), Some(la)) = (
        resolve_sym_addr(write_sym, uchiguri_base),
        resolve_sym_addr(load_sym, uchiguri_base),
    ) else {
        // Different named symbols or symbolic expressions: conservatively assume possible alias.
        return true;
    };
    match (wa, la) {
        (ResolvedByteAddr::Fixed(w), ResolvedByteAddr::Fixed(l))
        | (ResolvedByteAddr::Uchiguri(w), ResolvedByteAddr::Uchiguri(l)) => {
            let w0 = u32::from(w);
            let l0 = u32::from(l);
            l0 >= w0 && l0 < w0 + width
        }
        // Without a known uchiguri base, `__aun_ram + off` and a fixed hex address might alias.
        _ => true,
    }
}

/// Pass B (#603): Eliminates duplicate non-volatile `ld a, (ADDR)` reloads within a dominated
/// forward-only window by caching the first load in a free GP register.
fn cache_duplicate_ld_a_mem(lines: &[LirLine], no_bc_fns: &HashSet<String>) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let mut changed = false;

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let forbid_bc = no_bc_fns.contains(fn_name);
        let protected = compute_protected_mask(lines, start, end);

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (i, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + i);
            }
        }
        // Map each label position to all incoming branch/jump source positions in this function.
        let mut incoming_edges: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                && let Some(tgt) = ops.last()
                && let Some(&tp) = label_pos.get(tgt.trim())
            {
                incoming_edges.entry(tp).or_default().push(i);
            }
        }

        let mut insert_after: HashMap<usize, LirLine> = HashMap::new();
        let mut replace: HashMap<usize, LirLine> = HashMap::new();
        let mut delete: HashSet<usize> = HashSet::new();
        let mut min_next_idx = start;

        for i in start..end {
            if i < min_next_idx || protected[i - start] {
                continue;
            }
            let LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: ref load_addr,
            }) = lines[i].item
            else {
                continue;
            };
            // Only optimize fixed/symbol non-uchiguri-scratch or resolved addresses.
            // (Skip if `load_addr` is not resolvable? Named symbols with zero writes in window
            // are still safe because ANY memory write stops the window when unresolvable!)

            let mut touched_regs = RegSet::NONE;
            let mut side_exit_targets: Vec<usize> = Vec::new();
            let mut side_exit_rets: Vec<usize> = Vec::new();
            let mut side_exit_ext_jps: Vec<usize> = Vec::new();
            let mut steps = 0usize;
            let mut matched_end: Option<usize> = None;

            for j in (i + 1)..end {
                if protected[j - start] {
                    break;
                }
                match &kinds[j] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Directive => break,
                    RuleKind::Label(_) => {
                        // Label `j` is dominated by `i` iff every incoming branch comes from
                        // strictly within `(i + 1)..j` (including pure fallthrough labels).
                        let preds = incoming_edges.get(&j).map(Vec::as_slice).unwrap_or(&[]);
                        if (preds.is_empty() && prev_is_uncond_transfer(&kinds, start, j))
                            || preds.iter().any(|&src| src <= i || src >= j)
                        {
                            break;
                        }
                        continue;
                    }
                    RuleKind::Inst {
                        mnemonic,
                        ops,
                        inst,
                    } => {
                        if matches!(inst, LirInst::Raw(_))
                            || matches!(
                                mnemonic.as_str(),
                                "call" | "rst" | "reti" | "retn" | "exx" | "halt"
                            )
                        {
                            break;
                        }

                        // Check for duplicate `ld a, (load_addr)`!
                        if let LirInst::LdMem8 {
                            dst: Reg8::A,
                            addr: addr2,
                        } = inst
                            && addr2 == load_addr
                        {
                            // Helper checking if register `r` is safe to clobber across `(i+1)..j`
                            // and dead at all side exits encountered before `j`.
                            let reg_safe_across_window = |r: Reg8| -> bool {
                                if forbid_bc && matches!(r, Reg8::B | Reg8::C) {
                                    return false;
                                }
                                if touched_regs.intersects(RegSet::r8(r)) {
                                    return false;
                                }
                                for &ret_idx in &side_exit_rets {
                                    if lines[ret_idx]
                                        .annotations
                                        .live
                                        .as_ref()
                                        .is_none_or(|regs| regs.contains(&r))
                                    {
                                        return false;
                                    }
                                }
                                for &jp_idx in &side_exit_ext_jps {
                                    if lines[jp_idx]
                                        .annotations
                                        .uses
                                        .as_ref()
                                        .is_none_or(|regs| regs.contains(&r))
                                    {
                                        return false;
                                    }
                                }
                                for &tgt_idx in &side_exit_targets {
                                    // Branches targeting inside `(i+1)..=j` are internal diamond edges.
                                    if tgt_idx > i && tgt_idx <= j {
                                        continue;
                                    }
                                    if !is_dead_at(
                                        lines,
                                        &kinds,
                                        end,
                                        &label_pos,
                                        tgt_idx,
                                        RegSet::r8(r),
                                        FlagSet::NONE,
                                    ) {
                                        return false;
                                    }
                                }
                                true
                            };

                            // Priority 1: `ld a, (ADDR); ld r_dst, a` -> hoist `ld r_dst, a` to `i`!
                            if let Some(j_next) = next_code_in_block(&kinds, j + 1, end)
                                && !protected[j_next - start]
                                && let LirItem::Inst(LirInst::Ld8 {
                                    dst: r_dst,
                                    src: Op8::Reg(Reg8::A),
                                }) = &lines[j_next].item
                                && *r_dst != Reg8::A
                                && reg_safe_across_window(*r_dst)
                            {
                                let a_dead_after = is_dead_at(
                                    lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    j_next + 1,
                                    RegSet::r8(Reg8::A),
                                    FlagSet::NONE,
                                );
                                insert_after.insert(
                                    i,
                                    LirLine::from(LirInst::Ld8 {
                                        dst: *r_dst,
                                        src: Op8::Reg(Reg8::A),
                                    }),
                                );
                                if a_dead_after {
                                    delete.insert(j);
                                    delete.insert(j_next);
                                } else {
                                    replace.insert(
                                        j,
                                        LirLine::from(LirInst::Ld8 {
                                            dst: Reg8::A,
                                            src: Op8::Reg(*r_dst),
                                        }),
                                    );
                                    delete.insert(j_next);
                                }
                                matched_end = Some(j_next);
                                changed = true;
                                break;
                            }

                            // Priority 2: Pick any free GP register `r` dead after `j`.
                            let mut chosen: Option<Reg8> = None;
                            for r in [Reg8::E, Reg8::D, Reg8::C, Reg8::B, Reg8::L, Reg8::H] {
                                if reg_safe_across_window(r)
                                    && is_dead_at(
                                        lines,
                                        &kinds,
                                        end,
                                        &label_pos,
                                        j + 1,
                                        RegSet::r8(r),
                                        FlagSet::NONE,
                                    )
                                {
                                    chosen = Some(r);
                                    break;
                                }
                            }
                            if let Some(r) = chosen {
                                insert_after.insert(
                                    i,
                                    LirLine::from(LirInst::Ld8 {
                                        dst: r,
                                        src: Op8::Reg(Reg8::A),
                                    }),
                                );
                                replace.insert(
                                    j,
                                    LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::A,
                                        src: Op8::Reg(r),
                                    }),
                                );
                                matched_end = Some(j);
                                changed = true;
                                break;
                            }
                        }

                        // Check effects and aliasing of instruction `j` before advancing window.
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.io
                            || eff.changes_interrupts
                            || matches!(
                                eff.flow,
                                ControlFlow::Unknown | ControlFlow::Indirect { .. }
                            )
                        {
                            break;
                        }
                        let mut aliases_write = false;
                        for ma in eff.memory.into_iter().flatten() {
                            if matches!(ma.kind, MemoryKind::Write | MemoryKind::ReadWrite) {
                                match ma.address {
                                    MemoryAddress::Fixed(wsym) => {
                                        if write_may_alias_byte(
                                            wsym,
                                            ma.size,
                                            load_addr,
                                            uchiguri_base,
                                        ) {
                                            aliases_write = true;
                                            break;
                                        }
                                    }
                                    _ => {
                                        aliases_write = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if aliases_write {
                            break;
                        }

                        if mnemonic == "ret" {
                            if ops.is_empty() {
                                break;
                            }
                            side_exit_rets.push(j);
                        } else if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                            let is_uncond =
                                matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                            if let Some(tgt) = ops.last() {
                                if let Some(&tp) = label_pos.get(tgt.trim()) {
                                    if tp <= i {
                                        // Backward branch out of window -> stop.
                                        break;
                                    }
                                    side_exit_targets.push(tp);
                                    if is_uncond {
                                        // Unconditional forward jump inside diamond is only valid
                                        // if the next non-comment line is a dominated label.
                                        let mut nxt = j + 1;
                                        while nxt < end
                                            && matches!(kinds[nxt], RuleKind::EmptyOrComment)
                                        {
                                            nxt += 1;
                                        }
                                        if nxt >= end || !matches!(kinds[nxt], RuleKind::Label(_)) {
                                            break;
                                        }
                                    }
                                } else if is_uncond && mnemonic == "jp" {
                                    side_exit_ext_jps.push(j);
                                    let mut nxt = j + 1;
                                    while nxt < end
                                        && matches!(kinds[nxt], RuleKind::EmptyOrComment)
                                    {
                                        nxt += 1;
                                    }
                                    if nxt >= end || !matches!(kinds[nxt], RuleKind::Label(_)) {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }

                        touched_regs |= eff.reads | eff.writes;
                        steps += 1;
                        if steps > 24 {
                            break;
                        }
                    }
                }
            }

            if let Some(end_j) = matched_end {
                min_next_idx = end_j + 1;
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if delete.contains(&i) {
                continue;
            }
            if let Some(rep) = replace.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
            if let Some(ins) = insert_after.get(&i) {
                out.push(ins.clone());
            }
        }
    }

    (out, changed)
}

/// Pass C (#605): CSEs duplicate reverse-IV computations (`ld a, N; sub r_src; ...; ld a, N;
/// sub r_src`, e.g. `djnz` `N - b` or `N - d`) within a dominated forward-only window where
/// `r_src` is unmodified and flags are dead after the second `sub r_src`.
fn cse_djnz_reverse_iv(lines: &[LirLine], no_bc_fns: &HashSet<String>) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let mut changed = false;

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let forbid_bc = no_bc_fns.contains(fn_name);
        let protected = compute_protected_mask(lines, start, end);

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (i, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + i);
            }
        }
        let mut incoming_edges: HashMap<usize, Vec<usize>> = HashMap::new();
        for (i, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                && let Some(tgt) = ops.last()
                && let Some(&tp) = label_pos.get(tgt.trim())
            {
                incoming_edges.entry(tp).or_default().push(i);
            }
        }

        let mut insert_after: HashMap<usize, LirLine> = HashMap::new();
        let mut replace: HashMap<usize, LirLine> = HashMap::new();
        let mut delete: HashSet<usize> = HashSet::new();
        let mut min_next_idx = start;

        for i in start..end {
            if i < min_next_idx || protected[i - start] {
                continue;
            }
            let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Imm(imm_n),
            }) = lines[i].item
            else {
                continue;
            };
            let Some(i_sub) = next_code_in_block(&kinds, i + 1, end) else {
                continue;
            };
            if protected[i_sub - start] {
                continue;
            }
            let LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Sub,
                src: Op8::Reg(src_reg),
            }) = lines[i_sub].item
            else {
                continue;
            };
            if src_reg == Reg8::A {
                continue;
            }
            let src_mask = RegSet::r8(src_reg);
            // If immediately preceded by `ld src_reg, orig_reg` (e.g. `ld d, b` before
            // `ld a, N; sub d`), allow redundant `ld src_reg, orig_reg` reloads in the window
            // as long as `orig_reg` is not modified (#605).
            let mut alias_orig: Option<Reg8> = {
                let mut p = i;
                let mut found = None;
                while p > start {
                    p -= 1;
                    match &kinds[p] {
                        RuleKind::EmptyOrComment => continue,
                        RuleKind::Inst { .. } if !protected[p - start] => {
                            if let LirItem::Inst(LirInst::Ld8 {
                                dst,
                                src: Op8::Reg(orig),
                            }) = lines[p].item
                                && dst == src_reg
                                && orig != src_reg
                            {
                                found = Some(orig);
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                found
            };

            let mut touched_regs = RegSet::NONE;
            let mut side_exit_targets: Vec<usize> = Vec::new();
            let mut side_exit_rets: Vec<usize> = Vec::new();
            let mut side_exit_ext_jps: Vec<usize> = Vec::new();
            let mut steps = 0usize;
            let mut matched_end: Option<usize> = None;

            for j in (i_sub + 1)..end {
                if protected[j - start] {
                    break;
                }
                match &kinds[j] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Directive => break,
                    RuleKind::Label(_) => {
                        let preds = incoming_edges.get(&j).map(Vec::as_slice).unwrap_or(&[]);
                        if (preds.is_empty() && prev_is_uncond_transfer(&kinds, start, j))
                            || preds.iter().any(|&src| src <= i_sub || src >= j)
                        {
                            break;
                        }
                        continue;
                    }
                    RuleKind::Inst {
                        mnemonic,
                        ops,
                        inst,
                    } => {
                        if matches!(inst, LirInst::Raw(_))
                            || matches!(
                                mnemonic.as_str(),
                                "call" | "rst" | "reti" | "retn" | "exx" | "halt"
                            )
                        {
                            break;
                        }
                        // Match second `ld a, imm_n; sub src_reg` with flags dead after `sub`!
                        if let LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Imm(imm2),
                        } = inst
                            && *imm2 == imm_n
                            && let Some(j_sub) = next_code_in_block(&kinds, j + 1, end)
                            && !protected[j_sub - start]
                            && matches!(
                                lines[j_sub].item,
                                LirItem::Inst(LirInst::Alu8 {
                                    op: AluOp8::Sub,
                                    src: Op8::Reg(sr2),
                                }) if sr2 == src_reg
                            )
                            && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                j_sub + 1,
                                RegSet::NONE,
                                FlagSet::ALL,
                            )
                        {
                            let reg_safe = |r: Reg8| -> bool {
                                if r == src_reg || (forbid_bc && matches!(r, Reg8::B | Reg8::C)) {
                                    return false;
                                }
                                if touched_regs.intersects(RegSet::r8(r)) {
                                    return false;
                                }
                                for &ret_idx in &side_exit_rets {
                                    if lines[ret_idx]
                                        .annotations
                                        .live
                                        .as_ref()
                                        .is_none_or(|regs| regs.contains(&r))
                                    {
                                        return false;
                                    }
                                }
                                for &jp_idx in &side_exit_ext_jps {
                                    if lines[jp_idx]
                                        .annotations
                                        .uses
                                        .as_ref()
                                        .is_none_or(|regs| regs.contains(&r))
                                    {
                                        return false;
                                    }
                                }
                                for &tgt_idx in &side_exit_targets {
                                    if tgt_idx > i_sub && tgt_idx <= j {
                                        continue;
                                    }
                                    if !is_dead_at(
                                        lines,
                                        &kinds,
                                        end,
                                        &label_pos,
                                        tgt_idx,
                                        RegSet::r8(r),
                                        FlagSet::NONE,
                                    ) {
                                        return false;
                                    }
                                }
                                true
                            };

                            // Priority 1: `ld a, N; sub b; ld r_dst, a` -> hoist `ld r_dst, a`!
                            if let Some(j_next) = next_code_in_block(&kinds, j_sub + 1, end)
                                && !protected[j_next - start]
                                && let LirItem::Inst(LirInst::Ld8 {
                                    dst: r_dst,
                                    src: Op8::Reg(Reg8::A),
                                }) = &lines[j_next].item
                                && *r_dst != Reg8::A
                                && reg_safe(*r_dst)
                            {
                                let a_dead = is_dead_at(
                                    lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    j_next + 1,
                                    RegSet::r8(Reg8::A),
                                    FlagSet::NONE,
                                );
                                insert_after.insert(
                                    i_sub,
                                    LirLine::from(LirInst::Ld8 {
                                        dst: *r_dst,
                                        src: Op8::Reg(Reg8::A),
                                    }),
                                );
                                if a_dead {
                                    delete.insert(j);
                                    delete.insert(j_sub);
                                    delete.insert(j_next);
                                } else {
                                    replace.insert(
                                        j,
                                        LirLine::from(LirInst::Ld8 {
                                            dst: Reg8::A,
                                            src: Op8::Reg(*r_dst),
                                        }),
                                    );
                                    delete.insert(j_sub);
                                    delete.insert(j_next);
                                }
                                matched_end = Some(j_next);
                                changed = true;
                                break;
                            }

                            // Priority 2: Cache into any free GP register `r` dead after `j_sub`.
                            let mut chosen = None;
                            for r in [Reg8::E, Reg8::D, Reg8::C, Reg8::L, Reg8::H] {
                                if reg_safe(r)
                                    && is_dead_at(
                                        lines,
                                        &kinds,
                                        end,
                                        &label_pos,
                                        j_sub + 1,
                                        RegSet::r8(r),
                                        FlagSet::NONE,
                                    )
                                {
                                    chosen = Some(r);
                                    break;
                                }
                            }
                            if let Some(r) = chosen {
                                insert_after.insert(
                                    i_sub,
                                    LirLine::from(LirInst::Ld8 {
                                        dst: r,
                                        src: Op8::Reg(Reg8::A),
                                    }),
                                );
                                replace.insert(
                                    j,
                                    LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::A,
                                        src: Op8::Reg(r),
                                    }),
                                );
                                delete.insert(j_sub);
                                matched_end = Some(j_sub);
                                changed = true;
                                break;
                            }
                        }

                        let eff = inst.effects();
                        if eff.unknown
                            || matches!(
                                eff.flow,
                                ControlFlow::Unknown | ControlFlow::Indirect { .. }
                            )
                        {
                            break;
                        }
                        if let Some(orig) = alias_orig
                            && eff.writes.intersects(RegSet::r8(orig))
                        {
                            alias_orig = None;
                        }
                        if eff.writes.intersects(src_mask) {
                            let is_same_reload = matches!(
                                inst,
                                LirInst::Ld8 { dst, src: Op8::Reg(orig) }
                                    if *dst == src_reg && alias_orig == Some(*orig)
                            );
                            if !is_same_reload {
                                break;
                            }
                        }
                        if mnemonic == "ret" {
                            if ops.is_empty() {
                                break;
                            }
                            side_exit_rets.push(j);
                        } else if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                            let is_uncond =
                                matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                            if let Some(tgt) = ops.last() {
                                if let Some(&tp) = label_pos.get(tgt.trim()) {
                                    if tp <= i_sub {
                                        break;
                                    }
                                    side_exit_targets.push(tp);
                                    if is_uncond {
                                        let mut nxt = j + 1;
                                        while nxt < end
                                            && matches!(kinds[nxt], RuleKind::EmptyOrComment)
                                        {
                                            nxt += 1;
                                        }
                                        if nxt >= end || !matches!(kinds[nxt], RuleKind::Label(_)) {
                                            break;
                                        }
                                    }
                                } else if is_uncond && mnemonic == "jp" {
                                    side_exit_ext_jps.push(j);
                                    let mut nxt = j + 1;
                                    while nxt < end
                                        && matches!(kinds[nxt], RuleKind::EmptyOrComment)
                                    {
                                        nxt += 1;
                                    }
                                    if nxt >= end || !matches!(kinds[nxt], RuleKind::Label(_)) {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }

                        touched_regs |= eff.reads | eff.writes;
                        steps += 1;
                        if steps > 24 {
                            break;
                        }
                    }
                }
            }

            if let Some(end_j) = matched_end {
                min_next_idx = end_j + 1;
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if delete.contains(&i) {
                continue;
            }
            if let Some(rep) = replace.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
            if let Some(ins) = insert_after.get(&i) {
                out.push(ins.clone());
            }
        }
    }

    (out, changed)
}

/// Runs `#603` global-reload peephole passes (branch-arm hoisting + duplicate caching)
/// and `#605` `djnz` reverse-IV (`ld a, N; sub b`) CSE.
pub(super) fn optimize_global_reloads(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
) -> (LineBuffer, bool) {
    let (s1, c1) = hoist_branch_arm_ld_a_mem(lines);
    let (s2, c2) = cache_duplicate_ld_a_mem(&s1, no_bc_fns);
    let (s3, c3) = cse_djnz_reverse_iv(&s2, no_bc_fns);
    (s3, c1 || c2 || c3)
}

#[derive(Clone, Debug)]
enum RematU8Src {
    Indexed(IndexReg, i8),
    Static(SymExpr),
}

fn remat_sym_abs_ram(expr: &SymExpr, uchiguri_base: Option<u16>) -> Option<u16> {
    match (expr, uchiguri_base) {
        (SymExpr::Sym(s), Some(base)) if s == "__aun_ram" => Some(base),
        (SymExpr::SymOffset(s, off), Some(base)) if s == "__aun_ram" && *off >= 0 => {
            Some(base.wrapping_add(*off as u16))
        }
        (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
        (SymExpr::SymOffset(s, off), None) if s == "__aun_ram" && *off >= 0 => Some(*off as u16),
        (SymExpr::Addr(a), None) => Some(*a),
        _ => None,
    }
}

fn remat_is_aun_ram_sym(expr: &SymExpr) -> bool {
    matches!(
        expr,
        SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s == "__aun_ram"
    )
}

fn remat_in_sb_or_priv(
    abs: u16,
    sb_range: Option<(u16, u16)>,
    priv_ranges: Option<&[(u16, u16)]>,
    allow_priv: bool,
) -> bool {
    if let Some((s, e)) = sb_range
        && abs >= s
        && abs < e
    {
        return true;
    }
    allow_priv && priv_ranges.is_some_and(|rs| rs.iter().any(|&(s, e)| abs >= s && abs < e))
}

fn remat_fixed_disjoint(a: &SymExpr, a_sz: u16, b: &SymExpr, b_sz: u16) -> bool {
    match (a, b) {
        (SymExpr::Addr(a0), SymExpr::Addr(b0)) => {
            let a_end = u32::from(*a0) + u32::from(a_sz);
            let b_end = u32::from(*b0) + u32::from(b_sz);
            a_end <= u32::from(*b0) || b_end <= u32::from(*a0)
        }
        (SymExpr::Sym(sa), SymExpr::Sym(sb)) => sa != sb,
        (SymExpr::Sym(sa), SymExpr::SymOffset(sb, bo)) => {
            sa != sb || i32::from(*bo) >= i32::from(a_sz) || (i32::from(*bo) + i32::from(b_sz)) <= 0
        }
        (SymExpr::SymOffset(sa, ao), SymExpr::Sym(sb)) => {
            sa != sb || i32::from(*ao) >= i32::from(b_sz) || (i32::from(*ao) + i32::from(a_sz)) <= 0
        }
        (SymExpr::SymOffset(sa, ao), SymExpr::SymOffset(sb, bo)) => {
            if sa != sb {
                return true;
            }
            let a0 = i32::from(*ao);
            let a1 = a0 + i32::from(a_sz);
            let b0 = i32::from(*bo);
            let b1 = b0 + i32::from(b_sz);
            a1 <= b0 || b1 <= a0
        }
        _ => false,
    }
}

/// #619: Rematerialize single-def 1-byte `__aun_ram` private/sb spill slots initialized from
/// an unmodified `(ix + d)` / `(iy + d)` field or static `u8` address (`ld a, (0xXXXX)`).
/// Verifies exact CFG domination and immutability along every path from def to every use,
/// rewrites `ld a, (slot); ld r, a` directly into `ld r, (ix + d)` when `A` is dead after,
/// and eliminates the dead spill store (and feeding load when `A` is dead after the store).
pub(super) fn rematerialize_u8_indexed_and_static_spills(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => Some(lbl.strip_suffix("__ix").unwrap_or(lbl.as_str())),
            _ => None,
        };
        let sb_range = fn_name.and_then(|f| fn_sb_ranges.get(f).copied());
        let priv_ranges = fn_name.and_then(|f| fn_private_ranges.get(f).map(Vec::as_slice));
        if sb_range.is_none() && priv_ranges.is_none() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let has_indirect_or_table = lines[start..end].iter().any(|l| {
            matches!(
                &l.item,
                LirItem::Inst(LirInst::JpInd(_)) | LirItem::DataWords(_)
            )
        });
        if has_indirect_or_table {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let protected = compute_protected_mask(lines, start, end);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut ix_loads_ram = false;
        let mut iy_loads_ram = false;
        for line in &lines[start..end] {
            if let LirItem::Inst(LirInst::Ld16Imm { dst, val }) = &line.item
                && remat_sym_abs_ram(val, uchiguri_base).is_some()
            {
                if *dst == Reg16::IX {
                    ix_loads_ram = true;
                } else if *dst == Reg16::IY {
                    iy_loads_ram = true;
                }
            }
        }

        // Build CFG basic blocks within `start..end`.
        let mut block_starts: Vec<usize> = vec![start];
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            match kind {
                RuleKind::Label(_) if idx > start => block_starts.push(idx),
                RuleKind::Inst { mnemonic, ops, .. } => {
                    let is_term = matches!(
                        mnemonic.as_str(),
                        "ret" | "reti" | "retn" | "halt" | "jp" | "jr" | "djnz"
                    ) || (mnemonic == "jp" && ops.len() == 1);
                    if is_term && idx + 1 < end {
                        block_starts.push(idx + 1);
                    }
                }
                _ => {}
            }
        }
        block_starts.sort_unstable();
        block_starts.dedup();
        let nb = block_starts.len();
        let mut pos_to_bb: HashMap<usize, usize> = HashMap::with_capacity(nb);
        for (bi, &bs) in block_starts.iter().enumerate() {
            pos_to_bb.insert(bs, bi);
        }
        let bb_end = |bi: usize| -> usize {
            if bi + 1 < nb {
                block_starts[bi + 1]
            } else {
                end
            }
        };
        let mut idx_to_bb = vec![0usize; end - start];
        for (bi, &bs) in block_starts.iter().enumerate() {
            for p in bs..bb_end(bi) {
                idx_to_bb[p - start] = bi;
            }
        }
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for bi in 0..nb {
            let b_start = block_starts[bi];
            let b_end = bb_end(bi);
            let last_inst = (b_start..b_end)
                .rev()
                .find(|&k| matches!(kinds[k], RuleKind::Inst { .. }));
            let mut falls_through = true;
            if let Some(li) = last_inst
                && let RuleKind::Inst { mnemonic, ops, .. } = &kinds[li]
            {
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                    && let Some(t) = ops.last()
                    && let Some(&tp) = label_pos.get(t.as_str())
                    && let Some(&tbb) = pos_to_bb.get(&tp)
                    && !preds[tbb].contains(&bi)
                {
                    preds[tbb].push(bi);
                }
                falls_through = !(matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                    || (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1));
            }
            if falls_through && bi + 1 < nb && !preds[bi + 1].contains(&bi) {
                preds[bi + 1].push(bi);
            }
        }

        // Collect all 1-byte private/sb slot accesses and disqualified slots.
        let mut slot_writes: HashMap<u16, Vec<usize>> = HashMap::new();
        let mut slot_reads: HashMap<u16, Vec<usize>> = HashMap::new();
        let mut disqualified: HashSet<u16> = HashSet::new();

        for idx in start..end {
            let LirItem::Inst(ref inst) = lines[idx].item else {
                continue;
            };
            match inst {
                LirInst::StMem8 { addr, src } => {
                    if let Some(abs) = remat_sym_abs_ram(addr, uchiguri_base)
                        && remat_in_sb_or_priv(abs, sb_range, priv_ranges, true)
                    {
                        if protected[idx - start] || *src != Reg8::A {
                            disqualified.insert(abs);
                        } else {
                            slot_writes.entry(abs).or_default().push(idx);
                        }
                    }
                }
                LirInst::LdMem8 { dst, addr } => {
                    if let Some(abs) = remat_sym_abs_ram(addr, uchiguri_base)
                        && remat_in_sb_or_priv(abs, sb_range, priv_ranges, true)
                    {
                        if protected[idx - start] || *dst != Reg8::A {
                            disqualified.insert(abs);
                        } else {
                            slot_reads.entry(abs).or_default().push(idx);
                        }
                    }
                }
                LirInst::St16Mem { addr, .. } | LirInst::Ld16Mem { addr, .. } => {
                    if let Some(abs) = remat_sym_abs_ram(addr, uchiguri_base) {
                        disqualified.insert(abs);
                        disqualified.insert(abs.wrapping_add(1));
                    }
                }
                LirInst::Ld16Imm { val, .. } => {
                    if let Some(abs) = remat_sym_abs_ram(val, uchiguri_base) {
                        if let Some((s, e)) = sb_range
                            && abs >= s
                            && abs < e
                        {
                            for a in s..e {
                                disqualified.insert(a);
                            }
                        }
                        if let Some(rs) = priv_ranges {
                            for &(s, e) in rs {
                                if abs >= s && abs < e {
                                    for a in s..e {
                                        disqualified.insert(a);
                                    }
                                }
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        let mut delete: HashSet<usize> = HashSet::new();
        let mut replace: HashMap<usize, LirLine> = HashMap::new();
        let mut touched: HashSet<usize> = HashSet::new();

        let mut cand_slots: Vec<u16> = slot_writes.keys().copied().collect();
        cand_slots.sort_unstable();

        for abs in cand_slots {
            if disqualified.contains(&abs) {
                continue;
            }
            let writes = &slot_writes[&abs];
            if writes.len() != 1 {
                continue;
            }
            let Some(reads) = slot_reads.get(&abs) else {
                continue;
            };
            if reads.is_empty() {
                continue;
            }
            let def_st_idx = writes[0];
            if touched.contains(&def_st_idx) {
                continue;
            }
            let def_bb = idx_to_bb[def_st_idx - start];
            let def_bb_start = block_starts[def_bb];
            let Some(def_ld_idx) = (def_bb_start..def_st_idx)
                .rev()
                .find(|&k| !matches!(kinds[k], RuleKind::EmptyOrComment))
            else {
                continue;
            };
            if !matches!(kinds[def_ld_idx], RuleKind::Inst { .. })
                || protected[def_ld_idx - start]
                || touched.contains(&def_ld_idx)
            {
                continue;
            }
            let src = match &lines[def_ld_idx].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Indexed(idx_reg, disp),
                }) => RematU8Src::Indexed(*idx_reg, *disp),
                LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: src_sym,
                }) if !remat_is_aun_ram_sym(src_sym) => RematU8Src::Static(src_sym.clone()),
                _ => continue,
            };

            let inst_invalidates = |k: usize| -> bool {
                if protected[k - start] {
                    return true;
                }
                let LirItem::Inst(ref inst) = lines[k].item else {
                    return !matches!(
                        lines[k].item,
                        LirItem::Blank | LirItem::Comment(_) | LirItem::Label(_)
                    );
                };
                let eff = inst.effects();
                if matches!(
                    eff.flow,
                    ControlFlow::Call { .. } | ControlFlow::Indirect { .. } | ControlFlow::Unknown
                ) || eff.unknown
                    || eff.io
                    || eff.changes_interrupts
                {
                    return true;
                }
                match &src {
                    RematU8Src::Indexed(idx_reg, disp) => {
                        let (idx_r16, allow_priv) = match idx_reg {
                            IndexReg::IX => (Reg16::IX, !ix_loads_ram),
                            IndexReg::IY => (Reg16::IY, !iy_loads_ram),
                        };
                        if eff.writes.intersects(RegSet::r16(idx_r16)) {
                            return true;
                        }
                        for mem in eff.memory.iter().flatten() {
                            if matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite) {
                                let safe = match mem.address {
                                    MemoryAddress::Indirect {
                                        base: Reg16::SP, ..
                                    } => true,
                                    MemoryAddress::Indirect { base, displacement }
                                        if base == idx_r16
                                            && displacement != i16::from(*disp)
                                            && mem.size == MemorySize::Bytes(1) =>
                                    {
                                        true
                                    }
                                    MemoryAddress::Fixed(sym) => {
                                        remat_sym_abs_ram(sym, uchiguri_base).is_some_and(|a| {
                                            remat_in_sb_or_priv(
                                                a,
                                                sb_range,
                                                priv_ranges,
                                                allow_priv,
                                            )
                                        })
                                    }
                                    _ => false,
                                };
                                if !safe {
                                    return true;
                                }
                            }
                        }
                        false
                    }
                    RematU8Src::Static(src_sym) => {
                        for mem in eff.memory.iter().flatten() {
                            if matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite) {
                                let safe = match mem.address {
                                    MemoryAddress::Indirect {
                                        base: Reg16::SP, ..
                                    } => true,
                                    MemoryAddress::Fixed(sym2) => {
                                        let sz2 = match mem.size {
                                            MemorySize::Bytes(b) => b,
                                            _ => u16::MAX,
                                        };
                                        sz2 != u16::MAX
                                            && (remat_fixed_disjoint(src_sym, 1, sym2, sz2)
                                                || remat_sym_abs_ram(sym2, uchiguri_base)
                                                    .is_some_and(|a| {
                                                        remat_in_sb_or_priv(
                                                            a,
                                                            sb_range,
                                                            priv_ranges,
                                                            true,
                                                        )
                                                    }))
                                    }
                                    _ => false,
                                };
                                if !safe {
                                    return true;
                                }
                            }
                        }
                        false
                    }
                }
            };

            // Verify domination + immutability along ALL backward paths from every read to `def_st_idx`.
            let mut path_ok = true;
            let mut visited_pred = vec![false; nb];
            let mut queue: VecDeque<usize> = VecDeque::new();
            for &r_idx in reads {
                if touched.contains(&r_idx) {
                    path_ok = false;
                    break;
                }
                let r_bb = idx_to_bb[r_idx - start];
                if r_bb == def_bb && r_idx > def_st_idx {
                    if ((def_st_idx + 1)..r_idx).any(&inst_invalidates) {
                        path_ok = false;
                        break;
                    }
                } else {
                    if r_bb == 0 && (r_bb != def_bb || r_idx <= def_st_idx) {
                        path_ok = false;
                        break;
                    }
                    if (block_starts[r_bb]..r_idx).any(&inst_invalidates) {
                        path_ok = false;
                        break;
                    }
                    if preds[r_bb].is_empty() {
                        path_ok = false;
                        break;
                    }
                    for &pbi in &preds[r_bb] {
                        if !visited_pred[pbi] {
                            visited_pred[pbi] = true;
                            queue.push_back(pbi);
                        }
                    }
                }
            }
            while path_ok && let Some(pbi) = queue.pop_front() {
                if pbi == def_bb {
                    if ((def_st_idx + 1)..bb_end(def_bb)).any(&inst_invalidates) {
                        path_ok = false;
                        break;
                    }
                    continue;
                }
                if pbi == 0 || (block_starts[pbi]..bb_end(pbi)).any(&inst_invalidates) {
                    path_ok = false;
                    break;
                }
                if preds[pbi].is_empty() {
                    path_ok = false;
                    break;
                }
                for &ppbi in &preds[pbi] {
                    if !visited_pred[ppbi] {
                        visited_pred[ppbi] = true;
                        queue.push_back(ppbi);
                    }
                }
            }
            if !path_ok {
                continue;
            }

            // Rewrite every read and eliminate the dead spill store (and dead feeding load).
            changed = true;
            delete.insert(def_st_idx);
            touched.insert(def_st_idx);
            if is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                def_st_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                delete.insert(def_ld_idx);
                touched.insert(def_ld_idx);
            }

            for &r_idx in reads {
                touched.insert(r_idx);
                match &src {
                    RematU8Src::Indexed(idx_reg, disp) => {
                        let r_bb_end = bb_end(idx_to_bb[r_idx - start]);
                        if let Some(next_i) = next_code_in_block(&kinds, r_idx + 1, r_bb_end)
                            && !protected[next_i - start]
                            && !touched.contains(&next_i)
                            && let LirItem::Inst(LirInst::Ld8 {
                                dst: r_dst,
                                src: Op8::Reg(Reg8::A),
                            }) = &lines[next_i].item
                            && *r_dst != Reg8::A
                            && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                next_i + 1,
                                RegSet::r8(Reg8::A),
                                FlagSet::NONE,
                            )
                        {
                            replace.insert(
                                r_idx,
                                LirLine::from(LirInst::Ld8 {
                                    dst: *r_dst,
                                    src: Op8::Indexed(*idx_reg, *disp),
                                }),
                            );
                            delete.insert(next_i);
                            touched.insert(next_i);
                        } else {
                            replace.insert(
                                r_idx,
                                LirLine::from(LirInst::Ld8 {
                                    dst: Reg8::A,
                                    src: Op8::Indexed(*idx_reg, *disp),
                                }),
                            );
                        }
                    }
                    RematU8Src::Static(src_sym) => {
                        replace.insert(
                            r_idx,
                            LirLine::from(LirInst::LdMem8 {
                                dst: Reg8::A,
                                addr: src_sym.clone(),
                            }),
                        );
                    }
                }
            }
        }

        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if delete.contains(&idx) {
                continue;
            }
            if let Some(rep) = replace.get(&idx) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
        }
    }
    (out, changed)
}

#[cfg(test)]
mod issue619_tests {
    use super::*;

    #[test]
    fn issue619_rematerializes_indexed_and_static_u8_spills_and_respects_mutations() {
        // Example 1: `(ix + 4)` and `(ix + 5)` spilled across branches, reloaded into `e` and `a`.
        let ex1 = "\
__aun_ram = 0xC000
render_vfx:
    ld a, (ix + 4)
    ld (__aun_ram + 566), a
    ld a, (ix + 5)
    ld (__aun_ram + 568), a
    ld a, (ix + 0)
    or a
    jr z, render_vfx_bb2
render_vfx_bb1:
    ld a, (__aun_ram + 568)
    ld e, a
    ld a, (__aun_ram + 566)
    ld (0xC010), a
    ld a, e
    ld (0xC011), a
    ret ; @live=-
render_vfx_bb2:
    ld a, (__aun_ram + 566)
    ld (0xC012), a
    ret ; @live=-
";
        let mut priv_r = HashMap::new();
        priv_r.insert(
            "render_vfx".to_string(),
            vec![(0xC000 + 566u16, 0xC000 + 570u16)],
        );
        let lines =
            LirLine::parse_legacy_lines(&ex1.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) =
            rematerialize_u8_indexed_and_static_spills(&lines, &priv_r, &HashMap::new());
        assert!(changed);
        let got = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got.contains("ld e, (ix + 5)")
                && !got.contains("__aun_ram + 566")
                && !got.contains("__aun_ram + 568"),
            "issue #619 Example 1: expected (ix + 4)/(ix + 5) rematerialized and spills dropped:\n{got}"
        );

        // Soundness: if `IX` is modified between def and use, MUST NOT rematerialize!
        let ix_mod = ex1.replace("    ld a, (ix + 0)", "    inc ix\n    ld a, (ix + 0)");
        let lines_ix =
            LirLine::parse_legacy_lines(&ix_mod.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_ix) =
            rematerialize_u8_indexed_and_static_spills(&lines_ix, &priv_r, &HashMap::new());
        assert!(!changed_ix);

        // Example 2: static `u8` `(0xEF62)` rematerialized across branches, and blocked when `(0xEF62)` is mutated.
        let ex2 = "\
__aun_ram = 0xC000
render_boss:
    ld a, (0xEF62)
    ld (__aun_ram + 787), a
    ld a, (0xEF63)
    or a
    jr z, render_boss_bb2
render_boss_bb1:
    ld a, (__aun_ram + 787)
    ld (0xC020), a
render_boss_bb2:
    ret ; @live=-
";
        let mut priv2 = HashMap::new();
        priv2.insert(
            "render_boss".to_string(),
            vec![(0xC000 + 787u16, 0xC000 + 788u16)],
        );
        let lines2 =
            LirLine::parse_legacy_lines(&ex2.lines().map(str::to_string).collect::<Vec<_>>());
        let (out2, changed2) =
            rematerialize_u8_indexed_and_static_spills(&lines2, &priv2, &HashMap::new());
        assert!(changed2);
        let got2 = out2.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            !got2.contains("__aun_ram + 787")
                && got2.contains("ld a, (0xEF62)\n    ld (0xC020), a"),
            "issue #619 Example 2: expected static 0xEF62 rematerialized:\n{got2}"
        );

        let mutated = ex2.replace("    or a", "    ld (0xEF62), a\n    or a");
        let lines_m =
            LirLine::parse_legacy_lines(&mutated.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_m) =
            rematerialize_u8_indexed_and_static_spills(&lines_m, &priv2, &HashMap::new());
        assert!(!changed_m);
    }
}
