//! Bresenham-style inner loop optimizations (#838):
//! 1. `cse_cmp_sub_carry_branch`: CSE `if a < b { (a -% b) +% c ... } else { a -% b }` from
//!    `cp d; jr c, L_lt; sub d; ld r, a; jr L_join` + recomputed `sub d` in `L_lt` into a single
//!    `sub d; ld r, a; jr nc, L_join` reusing both Carry and `r = a -% b`.
//! 2. `keep_multiblock_djnz_cursor_in_hl`: Keep a private 16-bit cursor (`M_off`) in `HL`
//!    across multi-block `djnz` loops when `HL` is exclusively used for `M_off`.
//! 3. `avoid_post_rot_mask_spill_via_push_de`: Replace post-rotate `ld (M_mask), a ...
//!    ld a, (M_mask); ld e, a` with `ld e, a` by bracketing cold `ld de, (M_sy); add hl, de`
//!    with `push de / pop de`, and hoist loop-invariant `ld a, (M_dy); ld d, a` out of the loop.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::context::{
    has_external_entry, has_fallthrough_into, is_non_volatile_barrier, is_private_aun_ram,
    next_code_in_block, sym_overlaps_word,
};
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::loop_hl::is_regpair_dead_from;
use super::{RuleKind, rule_view};
use crate::lir::{ControlFlow, FlagSet, LirInst, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};

/// Pass 2: Keep a private 16-bit cursor (`M_off`) in `HL` across multi-block `djnz` loops when
/// every `HL` use in the loop belongs to `M_off` (#838).
pub(super) fn keep_multiblock_djnz_cursor_in_hl(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    match_dec_b_nz: bool,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let hl_mask = RegSet::r16(Reg16::HL);

    for (start, end) in fn_spans {
        let priv_ranges = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice),
            _ => None,
        };
        let Some(priv_ranges) = priv_ranges else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let (target, body_end) = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(target),
                    ..
                } => (target.as_str(), be),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(crate::lir::Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(crate::lir::Cond::NZ),
                            target,
                        },
                    ..
                } if match_dec_b_nz => {
                    let prev = (start..be)
                        .rev()
                        .find(|&k| !matches!(&kinds[k], RuleKind::EmptyOrComment));
                    if prev.is_some_and(|k| {
                        matches!(
                            &kinds[k],
                            RuleKind::Inst {
                                inst: LirInst::Dec8(Op8::Reg(Reg8::B)),
                                ..
                            }
                        )
                    }) {
                        (target.as_str(), prev.unwrap())
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            let Some(&hdr) = label_pos.get(target) else {
                continue;
            };
            if hdr >= body_end {
                continue;
            }
            // Reject external jumps into `hdr..=be`.
            let ext_entry = kinds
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
                });
            if ext_entry {
                continue;
            }

            // Scan `(hdr + 1)..be` to find candidate `m_sym` loaded into `HL` and verify every
            // `HL` operation in the loop is strictly operating on `m_sym`.
            let mut m_sym: Option<SymExpr> = None;
            let mut load_idxs: Vec<usize> = Vec::new();
            let mut store_idxs: Vec<usize> = Vec::new();
            let mut early_exit_targets: Vec<usize> = Vec::new();
            let mut body_ok = true;

            for idx in (hdr + 1)..body_end {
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
                        match inst {
                            LirInst::Call { .. }
                            | LirInst::Ret(_)
                            | LirInst::Reti
                            | LirInst::Retn
                            | LirInst::JpInd(_) => {
                                body_ok = false;
                                break;
                            }
                            LirInst::Jr { target: t, .. }
                            | LirInst::Jp { target: t, .. }
                            | LirInst::Djnz(t) => {
                                // Internal branch stays within `(hdr..=be)`, or forward early exit
                                // out of the loop (#875, validated below).
                                if let Some(&tp) = label_pos.get(t.as_str()) {
                                    if tp > be {
                                        early_exit_targets.push(tp);
                                    } else if tp < hdr {
                                        body_ok = false;
                                        break;
                                    }
                                } else {
                                    body_ok = false;
                                    break;
                                }
                                continue;
                            }
                            LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr,
                            } => {
                                if !is_private_aun_ram(addr, uchiguri_base, priv_ranges) {
                                    body_ok = false;
                                    break;
                                }
                                if let Some(ref existing) = m_sym {
                                    if existing != addr {
                                        body_ok = false;
                                        break;
                                    }
                                } else {
                                    m_sym = Some(addr.clone());
                                }
                                load_idxs.push(idx);
                                continue;
                            }
                            LirInst::St16Mem {
                                addr,
                                src: Reg16::HL,
                            } => {
                                if m_sym.as_ref() != Some(addr) {
                                    body_ok = false;
                                    break;
                                }
                                store_idxs.push(idx);
                                continue;
                            }
                            // Pure uses of `HL` as pointer: `(hl)` read/write.
                            LirInst::StHlInd8 { .. }
                            | LirInst::Ld8 {
                                src: Op8::HlInd, ..
                            }
                            | LirInst::Alu8 {
                                src: Op8::HlInd, ..
                            } => {
                                continue;
                            }
                            // In-place updates to `HL`: must be immediately followed by `ld (m_sym), hl`!
                            LirInst::Inc16(Reg16::HL)
                            | LirInst::Dec16(Reg16::HL)
                            | LirInst::Add16 { dst: Reg16::HL, .. } => {
                                let Some(next_i) =
                                    next_code_in_block(&kinds, idx + 1, body_end - 1)
                                else {
                                    body_ok = false;
                                    break;
                                };
                                if !matches!(
                                    &kinds[next_i],
                                    RuleKind::Inst {
                                        inst: LirInst::St16Mem {
                                            addr,
                                            src: Reg16::HL,
                                        },
                                        ..
                                    } if m_sym.as_ref() == Some(addr)
                                ) {
                                    body_ok = false;
                                    break;
                                }
                                continue;
                            }
                            _ => {
                                let eff = inst.effects();
                                if eff.is_reg_opaque()
                                    || eff.reads.intersects(hl_mask)
                                    || eff.writes.intersects(hl_mask)
                                {
                                    body_ok = false;
                                    break;
                                }
                                if let Some(ref sym) = m_sym
                                    && sym_overlaps_word(&lines[idx], sym)
                                {
                                    body_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            let Some(m_sym) = m_sym else {
                continue;
            };
            if !body_ok || load_idxs.is_empty() || store_idxs.is_empty() {
                continue;
            }
            // Reject if `m_sym`'s address is taken as an immediate anywhere in the function.
            let addr_taken = kinds[start..end].iter().any(|k| {
                matches!(
                    k,
                    RuleKind::Inst {
                        inst: LirInst::Ld16Imm { val, .. },
                        ..
                    } if val == &m_sym
                )
            });
            if addr_taken {
                continue;
            }
            let mut all_exits: Vec<usize> = Vec::new();
            if be + 1 < end {
                all_exits.push(be + 1);
            }
            all_exits.extend_from_slice(&early_exit_targets);
            if !all_exits.is_empty()
                && !is_regpair_dead_from(lines, &kinds, &label_pos, end, &all_exits, Reg16::HL)
            {
                continue;
            }
            let reachable_from_exits =
                collect_reachable_from(&kinds, &label_pos, start, end, &all_exits);
            let m_read_after = reachable_from_exits
                .iter()
                .enumerate()
                .any(|(rel, &reach)| {
                    reach
                        && (sym_overlaps_word(&lines[start + rel], &m_sym)
                            || matches!(
                                &kinds[start + rel],
                                RuleKind::Inst {
                                    inst: LirInst::JpInd(_),
                                    ..
                                }
                            ))
                });
            if m_read_after && !early_exit_targets.is_empty() {
                continue;
            }

            for i in load_idxs {
                delete_indices.insert(i);
            }
            for i in store_idxs {
                delete_indices.insert(i);
            }
            insert_before
                .entry(hdr)
                .or_default()
                .push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr: m_sym.clone(),
                }));
            if m_read_after {
                insert_after
                    .entry(be)
                    .or_default()
                    .push(LirLine::from(LirInst::St16Mem {
                        addr: m_sym,
                        src: Reg16::HL,
                    }));
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(pre) = insert_before.get(&i) {
                out.extend_from_slice(pre);
            }
            if !delete_indices.contains(&i) {
                out.push(line.clone());
            }
            if let Some(post) = insert_after.get(&i) {
                out.extend_from_slice(post);
            }
        }
    }

    out
}

/// Hoists loop-carried spilled `HL` pointers and loop-invariant `DE` strides out of small inner
/// loops.
pub(super) fn hoist_loop_carried_hl_ptr_and_de_stride(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let stage1 = hoist_general_loop_hl_cursor(lines, fn_private_ranges);
    super::loop_bresenham_ix::hoist_invariant_de_stride_in_loop(&stage1, fn_private_ranges)
}

/// Sub-pass 5a (#932): Generalize `keep_multiblock_djnz_cursor_in_hl` to any single-entry loop
/// (`djnz`, conditional `jr`/`jp`, or unconditional `jr`/`jp` with conditional `ret` exits)
/// where `HL` exclusively holds a private `__aun_ram` pointer.
fn hoist_general_loop_hl_cursor(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let hl_mask = RegSet::r16(Reg16::HL);

    for (start, end) in fn_spans {
        let priv_ranges = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice),
            _ => None,
        };
        let Some(priv_ranges) = priv_ranges else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let (target, be_is_uncond) = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(target),
                    ..
                } => (target.as_str(), false),
                RuleKind::Inst {
                    inst: LirInst::Jr { cond, target } | LirInst::Jp { cond, target },
                    ..
                } => (target.as_str(), cond.is_none()),
                _ => continue,
            };
            let Some(&hdr) = label_pos.get(target) else {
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

            let mut m_sym: Option<SymExpr> = None;
            let mut load_idxs: Vec<usize> = Vec::new();
            let mut store_idxs: Vec<usize> = Vec::new();
            let mut early_exit_targets: Vec<usize> = Vec::new();
            let mut hl_loaded_in_bb = false;
            let mut body_ok = true;

            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) => {
                        hl_loaded_in_bb = false;
                        continue;
                    }
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => match inst {
                        LirInst::Call { .. }
                        | LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::JpInd(_)
                        | LirInst::Raw(_) => {
                            body_ok = false;
                            break;
                        }
                        LirInst::Ret(Some(_)) => {
                            let hl_live_on_ret =
                                lines[idx].annotations.live.as_ref().is_none_or(|regs| {
                                    regs.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                            if hl_live_on_ret {
                                body_ok = false;
                                break;
                            }
                        }
                        LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. }
                        | LirInst::Djnz(t) => {
                            if let Some(&tp) = label_pos.get(t.as_str()) {
                                if tp > be {
                                    early_exit_targets.push(tp);
                                } else if tp < hdr {
                                    body_ok = false;
                                    break;
                                }
                            } else {
                                body_ok = false;
                                break;
                            }
                        }
                        LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr,
                        } => {
                            if !is_private_aun_ram(addr, uchiguri_base, priv_ranges) {
                                body_ok = false;
                                break;
                            }
                            if let Some(ref existing) = m_sym {
                                if existing != addr {
                                    body_ok = false;
                                    break;
                                }
                            } else {
                                m_sym = Some(addr.clone());
                            }
                            load_idxs.push(idx);
                            hl_loaded_in_bb = true;
                        }
                        LirInst::St16Mem {
                            addr,
                            src: Reg16::HL,
                        } => {
                            if m_sym.as_ref() != Some(addr) || !hl_loaded_in_bb {
                                body_ok = false;
                                break;
                            }
                            store_idxs.push(idx);
                        }
                        LirInst::StHlInd8 { .. }
                        | LirInst::Ld8 {
                            src: Op8::HlInd, ..
                        }
                        | LirInst::Alu8 {
                            src: Op8::HlInd, ..
                        } => {
                            if !hl_loaded_in_bb {
                                body_ok = false;
                                break;
                            }
                        }
                        LirInst::Inc16(Reg16::HL)
                        | LirInst::Dec16(Reg16::HL)
                        | LirInst::Add16 { dst: Reg16::HL, .. } => {
                            if !hl_loaded_in_bb {
                                body_ok = false;
                                break;
                            }
                            let Some(next_i) = next_code_in_block(&kinds, idx + 1, be - 1) else {
                                body_ok = false;
                                break;
                            };
                            if !matches!(
                                &kinds[next_i],
                                RuleKind::Inst {
                                    inst: LirInst::St16Mem {
                                        addr,
                                        src: Reg16::HL,
                                    },
                                    ..
                                } if m_sym.as_ref() == Some(addr)
                            ) {
                                body_ok = false;
                                break;
                            }
                        }
                        _ => {
                            let eff = inst.effects();
                            if eff.is_reg_opaque()
                                || eff.reads.intersects(hl_mask)
                                || eff.writes.intersects(hl_mask)
                            {
                                body_ok = false;
                                break;
                            }
                        }
                    },
                }
            }

            let Some(m_sym) = m_sym else {
                continue;
            };
            if !body_ok || load_idxs.is_empty() || store_idxs.is_empty() {
                continue;
            }
            // Verify no other instruction in `(hdr + 1)..be` overlaps `m_sym`.
            let other_mem_overlap = ((hdr + 1)..be).any(|idx| {
                !load_idxs.contains(&idx)
                    && !store_idxs.contains(&idx)
                    && sym_overlaps_word(&lines[idx], &m_sym)
            });
            if other_mem_overlap {
                continue;
            }
            // Reject if `m_sym`'s address is taken as an immediate on any path that can reach
            // the loop header (including the loop body itself), ignoring pure non-escaping local
            // `HL` pointer walks outside the loop (e.g. `walk_ram_arg_loads_via_hl` in a prior BB
            // where `HL` is only dereferenced/stepped and dies immediately after, #932).
            let is_non_escaping_local_hl_walk = |imm_idx: usize| -> bool {
                if imm_idx >= hdr && imm_idx <= be {
                    return false;
                }
                if !matches!(
                    &kinds[imm_idx],
                    RuleKind::Inst {
                        inst: LirInst::Ld16Imm { dst: Reg16::HL, .. },
                        ..
                    }
                ) {
                    return false;
                }
                let mut scan = imm_idx + 1;
                let mut walk_end = imm_idx;
                let mut steps = 0usize;
                while scan < end && steps < 20 {
                    if is_non_volatile_barrier(&lines[scan]) || lines[scan].inline_asm {
                        break;
                    }
                    match &kinds[scan] {
                        RuleKind::EmptyOrComment => {
                            scan += 1;
                            continue;
                        }
                        RuleKind::Label(_) | RuleKind::Directive => break,
                        RuleKind::Inst { inst, .. } => {
                            if is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                scan,
                                hl_mask,
                                FlagSet::NONE,
                            ) {
                                return true;
                            }
                            let is_safe_hl_walk_op = match inst {
                                LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL) => true,
                                LirInst::Ld8 {
                                    dst,
                                    src: Op8::HlInd,
                                } if !matches!(dst, Reg8::H | Reg8::L) => true,
                                LirInst::StHlInd8 { src }
                                    if !matches!(src, Op8::Reg(Reg8::H | Reg8::L)) =>
                                {
                                    true
                                }
                                LirInst::Inc8(Op8::HlInd)
                                | LirInst::Dec8(Op8::HlInd)
                                | LirInst::Alu8 {
                                    src: Op8::HlInd, ..
                                } => true,
                                _ => {
                                    let eff = inst.effects();
                                    !eff.is_reg_opaque()
                                        && eff.flow == ControlFlow::Next
                                        && !eff.reads.intersects(hl_mask)
                                        && !eff.writes.intersects(hl_mask)
                                }
                            };
                            if !is_safe_hl_walk_op {
                                return false;
                            }
                            walk_end = scan;
                            steps += 1;
                            scan += 1;
                        }
                    }
                }
                is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    walk_end + 1,
                    hl_mask,
                    FlagSet::NONE,
                )
            };
            let can_reach_hdr = collect_can_reach(&kinds, &label_pos, start, end, hdr);
            let addr_taken = can_reach_hdr.iter().enumerate().any(|(rel, &reaches)| {
                let idx = start + rel;
                reaches
                    && matches!(
                        &kinds[idx],
                        RuleKind::Inst {
                            inst: LirInst::Ld16Imm { .. },
                            ..
                        }
                    )
                    && sym_overlaps_word(&lines[idx], &m_sym)
                    && !is_non_escaping_local_hl_walk(idx)
            });
            if addr_taken {
                continue;
            }

            let mut all_exits: Vec<usize> = Vec::new();
            if !be_is_uncond && be + 1 < end {
                all_exits.push(be + 1);
            }
            all_exits.extend_from_slice(&early_exit_targets);
            // At a bottom-tested exit (`be + 1`) when `hl_loaded_in_bb` is true, the original
            // loop already left `HL == m_sym`, so `HL` may stay live into `be + 1` (e.g. `bb31`
            // directly dereferencing `(hl)` right after `bb29`, #932).
            let exits_needing_dead_hl: Vec<usize> = if !be_is_uncond && hl_loaded_in_bb {
                early_exit_targets.clone()
            } else {
                all_exits.clone()
            };
            if !exits_needing_dead_hl.is_empty()
                && !is_regpair_dead_from(
                    lines,
                    &kinds,
                    &label_pos,
                    end,
                    &exits_needing_dead_hl,
                    Reg16::HL,
                )
            {
                continue;
            }
            let reachable_from_exits =
                collect_reachable_from(&kinds, &label_pos, start, end, &all_exits);
            let m_read_after = reachable_from_exits
                .iter()
                .enumerate()
                .any(|(rel, &reach)| {
                    reach
                        && (sym_overlaps_word(&lines[start + rel], &m_sym)
                            || matches!(
                                &kinds[start + rel],
                                RuleKind::Inst {
                                    inst: LirInst::JpInd(_),
                                    ..
                                }
                            ))
                });
            if m_read_after && (be_is_uncond || !early_exit_targets.is_empty()) {
                continue;
            }

            // Walk backward in the straight-line fallthrough preheader before `hdr`: if `HL` was
            // stored to `m_sym` and untouched since, `HL` already holds `m_sym` on entry so no
            // preheader reload is needed (#932). If `m_sym` is also unread on every path reachable
            // from `st_p + 1` once the loop's loads/stores are removed, delete the dead store too.
            let prev_store_idx = {
                let mut found = None;
                for p in (start..hdr).rev() {
                    match &kinds[p] {
                        RuleKind::EmptyOrComment => continue,
                        RuleKind::Label(_) | RuleKind::Directive => break,
                        RuleKind::Inst { inst, .. } => {
                            if matches!(
                                inst,
                                LirInst::St16Mem {
                                    addr,
                                    src: Reg16::HL,
                                } if addr == &m_sym
                            ) {
                                found = Some(p);
                                break;
                            }
                            if matches!(
                                inst,
                                LirInst::Call { .. }
                                    | LirInst::Ret(None)
                                    | LirInst::Reti
                                    | LirInst::Retn
                                    | LirInst::Jp { cond: None, .. }
                                    | LirInst::Jr { cond: None, .. }
                                    | LirInst::JpInd(_)
                                    | LirInst::Raw(_)
                            ) || sym_overlaps_word(&lines[p], &m_sym)
                            {
                                break;
                            }
                            let eff = inst.effects();
                            if eff.is_reg_opaque() || eff.writes.intersects(hl_mask) {
                                break;
                            }
                        }
                    }
                }
                found
            };

            claimed.push((hdr, be));
            for &i in &load_idxs {
                delete_indices.insert(i);
            }
            for &i in &store_idxs {
                delete_indices.insert(i);
            }
            if let Some(st_p) = prev_store_idx {
                if !m_read_after {
                    let reachable_from_st =
                        collect_reachable_from(&kinds, &label_pos, start, end, &[st_p + 1]);
                    let st_used = reachable_from_st.iter().enumerate().any(|(rel, &reach)| {
                        let idx = start + rel;
                        reach
                            && idx != st_p
                            && !load_idxs.contains(&idx)
                            && !store_idxs.contains(&idx)
                            && sym_overlaps_word(&lines[idx], &m_sym)
                    });
                    if !st_used {
                        delete_indices.insert(st_p);
                    }
                }
            } else {
                insert_before
                    .entry(hdr)
                    .or_default()
                    .push(LirLine::from(LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr: m_sym.clone(),
                    }));
            }
            if m_read_after {
                insert_after
                    .entry(be)
                    .or_default()
                    .push(LirLine::from(LirInst::St16Mem {
                        addr: m_sym,
                        src: Reg16::HL,
                    }));
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(pre) = insert_before.get(&i) {
                out.extend_from_slice(pre);
            }
            if !delete_indices.contains(&i) {
                out.push(line.clone());
            }
            if let Some(post) = insert_after.get(&i) {
                out.extend_from_slice(post);
            }
        }
    }

    out
}

/// Computes CFG successors of `idx` within `start..end`.
fn cfg_succs(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    start: usize,
    end: usize,
    idx: usize,
) -> (Option<usize>, Option<usize>) {
    let fall = (idx + 1 < end).then_some(idx + 1);
    match &kinds[idx] {
        RuleKind::Inst { inst, .. } => match inst {
            LirInst::Ret(None) | LirInst::Reti | LirInst::Retn | LirInst::JpInd(_) => (None, None),
            LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target } => (
                label_pos
                    .get(target.as_str())
                    .copied()
                    .filter(|&p| p >= start && p < end),
                None,
            ),
            LirInst::Jr {
                cond: Some(_),
                target,
            }
            | LirInst::Jp {
                cond: Some(_),
                target,
            }
            | LirInst::Djnz(target) => (
                fall,
                label_pos
                    .get(target.as_str())
                    .copied()
                    .filter(|&p| p >= start && p < end),
            ),
            _ => (fall, None),
        },
        _ => (fall, None),
    }
}

/// Forward CFG reachability within `start..end` from `seeds`.
fn collect_reachable_from(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    start: usize,
    end: usize,
    seeds: &[usize],
) -> Vec<bool> {
    let n = end - start;
    let mut vis = vec![false; n];
    let mut stack: Vec<usize> = Vec::new();
    for &s in seeds {
        if s >= start && s < end && !vis[s - start] {
            vis[s - start] = true;
            stack.push(s);
        }
    }
    while let Some(u) = stack.pop() {
        let (s1, s2) = cfg_succs(kinds, label_pos, start, end, u);
        for v in [s1, s2].into_iter().flatten() {
            if !vis[v - start] {
                vis[v - start] = true;
                stack.push(v);
            }
        }
    }
    vis
}

/// Backward CFG reachability within `start..end` to `target`.
fn collect_can_reach(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    start: usize,
    end: usize,
    target: usize,
) -> Vec<bool> {
    let n = end - start;
    let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n];
    for u in start..end {
        let (s1, s2) = cfg_succs(kinds, label_pos, start, end, u);
        for v in [s1, s2].into_iter().flatten() {
            rev[v - start].push(u);
        }
    }
    let mut vis = vec![false; n];
    let mut stack = Vec::new();
    if target >= start && target < end {
        vis[target - start] = true;
        stack.push(target);
    }
    while let Some(v) = stack.pop() {
        for &u in &rev[v - start] {
            if !vis[u - start] {
                vis[u - start] = true;
                stack.push(u);
            }
        }
    }
    vis
}

#[cfg(test)]
#[path = "loop_bresenham_tests.rs"]
mod tests;
