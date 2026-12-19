//! Inner-loop 8-bit private RAM spill promotion for Z80 (#779).
//!
//! Promotes private 1-byte `__aun_ram` slots accessed inside a single-entry straight-line
//! `djnz` / conditional back-edge loop (via `ld a, (M)` / `ld (M), a` or `ld hl, M` + `(hl)`
//! ops) into free 8-bit registers (`D`, `E`, `C`, `H`, `L`) across the loop body, loading on
//! loop entry and writing back on loop exit when needed.

use std::collections::{BTreeSet, HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16, RegSet,
    SymExpr,
};

/// Returns true if all CPU flags are guaranteed dead at `from_idx` along straight-line code
/// (seeing through `VolatileBegin`..`VolatileEnd` regions whose instructions don't read flags).
fn all_flags_dead_at(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
) -> bool {
    if is_dead_at(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        RegSet::NONE,
        FlagSet::ALL,
    ) {
        return true;
    }
    let mut rem_flags = FlagSet::ALL;
    let mut cur = from_idx;
    let mut steps = 0usize;
    while cur < end && steps < 64 {
        steps += 1;
        match &kinds[cur] {
            RuleKind::EmptyOrComment => {
                if lines[cur].annotations.region == Some(LirRegion::AsmBegin) {
                    return false;
                }
                cur += 1;
            }
            RuleKind::Label(_) => {
                cur += 1;
            }
            RuleKind::Directive => return false,
            RuleKind::Inst { inst, .. } => {
                let eff = inst.effects();
                if eff.unknown || eff.flags_read.intersects(rem_flags) {
                    return false;
                }
                rem_flags = rem_flags.without(eff.flags_written);
                if rem_flags == FlagSet::NONE {
                    return true;
                }
                match eff.flow {
                    ControlFlow::Next => cur += 1,
                    _ => return false,
                }
            }
        }
    }
    false
}

fn sym_to_abs(addr: &SymExpr, uchiguri_base: u16) -> Option<u16> {
    match addr {
        SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
        SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
            Some(uchiguri_base.wrapping_add(*off as u16))
        }
        _ => None,
    }
}

fn abs_to_sym(abs: u16, uchiguri_base: u16) -> SymExpr {
    let off = abs.wrapping_sub(uchiguri_base) as i16;
    if off == 0 {
        SymExpr::Sym("__aun_ram".to_string())
    } else {
        SymExpr::SymOffset("__aun_ram".to_string(), off)
    }
}

fn is_in_ranges(abs: u16, ranges: &[(u16, u16)]) -> bool {
    ranges.iter().any(|&(lo, hi)| abs >= lo && abs < hi)
}

fn rewrite_hl_ind_to_reg(inst: &LirInst, reg: Reg8) -> Option<LirInst> {
    match inst {
        LirInst::Ld8 {
            dst,
            src: Op8::HlInd,
        } if !matches!(dst, Reg8::H | Reg8::L) => Some(LirInst::Ld8 {
            dst: *dst,
            src: Op8::Reg(reg),
        }),
        LirInst::StHlInd8 { src } => match src {
            Op8::Reg(r) if !matches!(r, Reg8::H | Reg8::L) => Some(LirInst::Ld8 {
                dst: reg,
                src: Op8::Reg(*r),
            }),
            Op8::Imm(v) => Some(LirInst::Ld8 {
                dst: reg,
                src: Op8::Imm(*v),
            }),
            _ => None,
        },
        LirInst::Inc8(Op8::HlInd) => Some(LirInst::Inc8(Op8::Reg(reg))),
        LirInst::Dec8(Op8::HlInd) => Some(LirInst::Dec8(Op8::Reg(reg))),
        LirInst::Alu8 {
            op,
            src: Op8::HlInd,
        } => Some(LirInst::Alu8 {
            op: *op,
            src: Op8::Reg(reg),
        }),
        _ => None,
    }
}

/// Promotes 1-byte private RAM slots accessed inside a single-entry straight-line `djnz` /
/// conditional back-edge loop into free 8-bit registers (`D`, `E`, `C`, `H`, `L`) (#779).
pub(super) fn promote_djnz_u8_spills_to_regs(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 16);
    let hl_mask = RegSet::r16(Reg16::HL);

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => {
                out.extend_from_slice(&lines[start..end]);
                continue;
            }
        };
        let Some(priv_ranges) = fn_private_ranges.get(fn_name).map(Vec::as_slice) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let forbid_bc = no_bc_fns.contains(fn_name);

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // Reject any private address accessed as a 16-bit word anywhere in the function.
        let mut bad_addrs: HashSet<u16> = HashSet::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { inst, .. } = kind
                && let LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } = inst
                && let Some(abs) = sym_to_abs(addr, uchiguri_base)
            {
                bad_addrs.insert(abs);
                bad_addrs.insert(abs.wrapping_add(1));
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();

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
            // Reject any external jump into `hdr..=be` other than `be`.
            let ext_entry = kinds
                .iter()
                .enumerate()
                .take(end)
                .skip(start)
                .any(|(idx, k)| {
                    if idx == be {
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
            // Entry load uses `A` (clobbering `A` and `F`? `ld a, (M); ld r, a` does NOT touch F,
            // only `A`), and exit writeback uses `A`. Require `A` dead at both `hdr` and `be + 1`.
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                hdr + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) || !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                continue;
            }

            let mut body_ok = true;
            let mut cur_hl_priv: Option<u16> = None;
            let mut hl_non_priv_used = false;
            let mut hl_setup_idxs: Vec<(usize, u16)> = Vec::new();
            let mut hl_ind_ops: Vec<(usize, u16)> = Vec::new();
            let mut direct_ops: Vec<(usize, u16, bool)> = Vec::new(); // (idx, abs, is_store)
            let mut cand_addrs: BTreeSet<u16> = BTreeSet::new();
            let mut body_touched = RegSet::NONE;
            let mut b_touch_idxs: Vec<usize> = Vec::new();

            for idx in (hdr + 1)..be {
                if lines[idx].is_barrier() || lines[idx].inline_asm {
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
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Jp { .. }
                                | LirInst::Jr { .. }
                                | LirInst::Djnz(_)
                                | LirInst::JpInd(_)
                                | LirInst::Ret(_)
                                | LirInst::Reti
                                | LirInst::Retn
                        ) {
                            body_ok = false;
                            break;
                        }
                        match inst {
                            LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val,
                            } => {
                                if let Some(abs) = sym_to_abs(val, uchiguri_base)
                                    && is_in_ranges(abs, priv_ranges)
                                    && !bad_addrs.contains(&abs)
                                {
                                    cur_hl_priv = Some(abs);
                                    hl_setup_idxs.push((idx, abs));
                                } else {
                                    cur_hl_priv = None;
                                    hl_non_priv_used = true;
                                }
                                continue;
                            }
                            LirInst::Inc16(Reg16::HL) if cur_hl_priv.is_some() => {
                                let next = cur_hl_priv.unwrap().wrapping_add(1);
                                if is_in_ranges(next, priv_ranges) && !bad_addrs.contains(&next) {
                                    cur_hl_priv = Some(next);
                                    hl_setup_idxs.push((idx, next));
                                    continue;
                                }
                                cur_hl_priv = None;
                                hl_non_priv_used = true;
                                continue;
                            }
                            LirInst::Dec16(Reg16::HL) if cur_hl_priv.is_some() => {
                                let next = cur_hl_priv.unwrap().wrapping_sub(1);
                                if is_in_ranges(next, priv_ranges) && !bad_addrs.contains(&next) {
                                    cur_hl_priv = Some(next);
                                    hl_setup_idxs.push((idx, next));
                                    continue;
                                }
                                cur_hl_priv = None;
                                hl_non_priv_used = true;
                                continue;
                            }
                            LirInst::LdMem8 { dst: Reg8::A, addr } => {
                                if let Some(abs) = sym_to_abs(addr, uchiguri_base)
                                    && is_in_ranges(abs, priv_ranges)
                                    && !bad_addrs.contains(&abs)
                                {
                                    direct_ops.push((idx, abs, false));
                                    cand_addrs.insert(abs);
                                    continue;
                                }
                            }
                            LirInst::StMem8 { addr, src: Reg8::A } => {
                                if let Some(abs) = sym_to_abs(addr, uchiguri_base)
                                    && is_in_ranges(abs, priv_ranges)
                                    && !bad_addrs.contains(&abs)
                                {
                                    direct_ops.push((idx, abs, true));
                                    cand_addrs.insert(abs);
                                    continue;
                                }
                            }
                            _ => {}
                        }
                        if let Some(abs) = cur_hl_priv
                            && rewrite_hl_ind_to_reg(inst, Reg8::D).is_some()
                        {
                            hl_ind_ops.push((idx, abs));
                            cand_addrs.insert(abs);
                            // Track non-HL registers touched by this op (e.g. `ld r, (hl)`).
                            let eff = inst.effects();
                            let non_hl = (eff.reads | eff.writes).without(hl_mask);
                            if non_hl.intersects(RegSet::r8(Reg8::B)) {
                                b_touch_idxs.push(idx);
                            }
                            body_touched |= non_hl;
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.unknown {
                            body_ok = false;
                            break;
                        }
                        if (eff.reads | eff.writes).intersects(hl_mask) {
                            hl_non_priv_used = true;
                            cur_hl_priv = None;
                        }
                        if (eff.reads | eff.writes).intersects(RegSet::r8(Reg8::B)) {
                            b_touch_idxs.push(idx);
                        }
                        body_touched |= eff.reads | eff.writes;
                    }
                }
            }
            if !body_ok || cand_addrs.is_empty() {
                continue;
            }
            // Check if this is a constant-trip `djnz` loop (`ld b, N` before `hdr`, `B` untouched
            // in body) so inc-only private slots (`k = k +% 1`) can be hoisted out as `k += N`
            // after `djnz`, freeing a register inside the loop (#779).
            let is_b_countdown = (matches!(inst, LirInst::Djnz(_)) && b_touch_idxs.is_empty())
                || (matches!(
                    inst,
                    LirInst::Jr {
                        cond: Some(Cond::NZ),
                        ..
                    } | LirInst::Jp {
                        cond: Some(Cond::NZ),
                        ..
                    }
                ) && b_touch_idxs.len() == 1
                    && matches!(
                        lines[b_touch_idxs[0]].item,
                        LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::B)))
                    )
                    && ((b_touch_idxs[0] + 1)..be).all(|k| match &kinds[k] {
                        RuleKind::EmptyOrComment => true,
                        RuleKind::Inst { inst: ki, .. } => {
                            !ki.effects().flags_written.intersects(FlagSet::Z)
                        }
                        _ => false,
                    }));
            let const_djnz_n: Option<u8> =
                if is_b_countdown && all_flags_dead_at(lines, &kinds, end, &label_pos, be + 1) {
                    let mut found = None;
                    let mut p = hdr;
                    while p > start {
                        p -= 1;
                        match &kinds[p] {
                            RuleKind::EmptyOrComment => continue,
                            RuleKind::Label(_) | RuleKind::Directive => break,
                            RuleKind::Inst { inst: pi, .. } => {
                                if let LirInst::Ld8 {
                                    dst: Reg8::B,
                                    src: Op8::Imm(n),
                                } = pi
                                {
                                    if *n >= 1 {
                                        found = Some(*n);
                                    }
                                    break;
                                }
                                if matches!(
                                    pi,
                                    LirInst::Call { .. }
                                        | LirInst::Jp { .. }
                                        | LirInst::Jr { .. }
                                        | LirInst::Djnz(_)
                                        | LirInst::JpInd(_)
                                        | LirInst::Ret(_)
                                ) || pi.effects().writes.intersects(RegSet::r8(Reg8::B))
                                {
                                    break;
                                }
                            }
                        }
                    }
                    found
                } else {
                    None
                };

            // Identify inc-only private slots eligible for post-loop `add a, N` hoisting.
            let mut hoisted_inc_addrs: HashMap<u16, u8> = HashMap::new();
            if let Some(n_trips) = const_djnz_n {
                for &abs in &cand_addrs {
                    let has_direct = direct_ops.iter().any(|&(_, a, _)| a == abs);
                    if has_direct {
                        continue;
                    }
                    let mut inc_cnt = 0u16;
                    let mut only_inc = true;
                    for &(idx, a) in &hl_ind_ops {
                        if a != abs {
                            continue;
                        }
                        if matches!(lines[idx].item, LirItem::Inst(LirInst::Inc8(Op8::HlInd))) {
                            inc_cnt += 1;
                        } else {
                            only_inc = false;
                            break;
                        }
                    }
                    if only_inc && inc_cnt > 0 {
                        let delta = (inc_cnt.wrapping_mul(u16::from(n_trips)) & 0xFF) as u8;
                        hoisted_inc_addrs.insert(abs, delta);
                    }
                }
            }

            // Include backedge's register touches (e.g. `djnz` touches `B`).
            let be_eff = inst.effects();
            body_touched |= be_eff.reads | be_eff.writes;

            // Collect free 8-bit GPRs untouched in `(hdr + 1)..=be` and dead on exit at `be + 1`.
            let mut free_non_hl: Vec<Reg8> = Vec::new();
            for r in [Reg8::D, Reg8::E, Reg8::C] {
                if forbid_bc && r == Reg8::C {
                    continue;
                }
                let rm = RegSet::r8(r);
                if !body_touched.intersects(rm)
                    && is_dead_at(lines, &kinds, end, &label_pos, be + 1, rm, FlagSet::NONE)
                {
                    free_non_hl.push(r);
                }
            }
            let hl_can_be_freed = !hl_non_priv_used
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be + 1,
                    hl_mask,
                    FlagSet::NONE,
                );

            let hl_addrs: BTreeSet<u16> = hl_ind_ops
                .iter()
                .map(|&(_, a)| a)
                .filter(|a| !hoisted_inc_addrs.contains_key(a))
                .collect();
            let direct_only: Vec<u16> = cand_addrs
                .iter()
                .copied()
                .filter(|a| !hl_addrs.contains(a) && !hoisted_inc_addrs.contains_key(a))
                .collect();

            let mut free_regs = free_non_hl.clone();
            let has_hl_work = !hl_addrs.is_empty() || !hoisted_inc_addrs.is_empty();
            let promote_hl_addrs =
                hl_can_be_freed && has_hl_work && hl_addrs.len() <= free_regs.len() + 2;
            if promote_hl_addrs || (hl_can_be_freed && !has_hl_work) {
                free_regs.push(Reg8::H);
                free_regs.push(Reg8::L);
            }

            let mut promoted: HashMap<u16, Reg8> = HashMap::new();
            let mut next_r = 0usize;
            if promote_hl_addrs {
                for &a in &hl_addrs {
                    promoted.insert(a, free_regs[next_r]);
                    next_r += 1;
                }
            }
            for a in direct_only {
                if next_r >= free_regs.len() {
                    break;
                }
                promoted.insert(a, free_regs[next_r]);
                next_r += 1;
            }
            if promoted.is_empty() && (!promote_hl_addrs || hoisted_inc_addrs.is_empty()) {
                continue;
            }

            // Rewrite loop body instructions.
            if promote_hl_addrs {
                for &(idx, _) in &hl_setup_idxs {
                    delete_indices.insert(idx);
                }
                for &(idx, abs) in &hl_ind_ops {
                    if hoisted_inc_addrs.contains_key(&abs) {
                        delete_indices.insert(idx);
                        continue;
                    }
                    let reg = promoted[&abs];
                    if let LirItem::Inst(ref orig) = lines[idx].item
                        && let Some(rewritten) = rewrite_hl_ind_to_reg(orig, reg)
                    {
                        replace_line.insert(idx, LirLine::from(rewritten));
                    }
                }
            }
            for &(idx, abs, is_store) in &direct_ops {
                let Some(&reg) = promoted.get(&abs) else {
                    continue;
                };
                let new_inst = if is_store {
                    LirInst::Ld8 {
                        dst: reg,
                        src: Op8::Reg(Reg8::A),
                    }
                } else {
                    LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(reg),
                    }
                };
                replace_line.insert(idx, LirLine::from(new_inst));
            }

            // If a free register remains, cache any repeated `ld a, (ix+d)` / `(iy+d)` load
            // that has no intervening memory writes or index-register modifications (#779).
            if next_r < free_regs.len() {
                let mut idx_loads: HashMap<(crate::lir::IndexReg, i8), Vec<usize>> = HashMap::new();
                for (idx, line) in lines.iter().enumerate().take(be).skip(hdr + 1) {
                    if delete_indices.contains(&idx) || replace_line.contains_key(&idx) {
                        continue;
                    }
                    if let LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Indexed(ir, disp),
                    }) = line.item
                    {
                        idx_loads.entry((ir, disp)).or_default().push(idx);
                    }
                }
                let mut best: Option<(crate::lir::IndexReg, i8, Vec<usize>)> = None;
                for ((ir, disp), sites) in idx_loads {
                    if sites.len() < 2 {
                        continue;
                    }
                    let first = sites[0];
                    let last = *sites.last().unwrap();
                    let ir_mask = RegSet::r16(match ir {
                        crate::lir::IndexReg::IX => Reg16::IX,
                        crate::lir::IndexReg::IY => Reg16::IY,
                    });
                    let safe = ((first + 1)..last).all(|k| {
                        if delete_indices.contains(&k) || replace_line.contains_key(&k) {
                            return true;
                        }
                        match &kinds[k] {
                            RuleKind::EmptyOrComment => true,
                            RuleKind::Inst { inst: ki, .. } => {
                                let eff = ki.effects();
                                !eff.unknown
                                    && !eff.memory.iter().flatten().any(|m| {
                                        matches!(
                                            m.kind,
                                            crate::lir::MemoryKind::Write
                                                | crate::lir::MemoryKind::ReadWrite
                                        )
                                    })
                                    && !eff.writes.intersects(ir_mask)
                            }
                            _ => false,
                        }
                    });
                    if safe && best.as_ref().is_none_or(|b| sites.len() > b.2.len()) {
                        best = Some((ir, disp, sites));
                    }
                }
                if let Some((_, _, sites)) = best {
                    let cache_r = free_regs[next_r];
                    insert_after
                        .entry(sites[0])
                        .or_default()
                        .push(LirLine::from(LirInst::Ld8 {
                            dst: cache_r,
                            src: Op8::Reg(Reg8::A),
                        }));
                    for &s_idx in &sites[1..] {
                        replace_line.insert(
                            s_idx,
                            LirLine::from(LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(cache_r),
                            }),
                        );
                    }
                }
            }

            // Emit post-loop updates for hoisted inc-only slots (`k += delta`).
            if promote_hl_addrs && !hoisted_inc_addrs.is_empty() {
                let mut sorted_inc: Vec<(u16, u8)> = hoisted_inc_addrs.into_iter().collect();
                sorted_inc.sort_unstable_by_key(|&(a, _)| a);
                for (abs, delta) in sorted_inc {
                    if delta == 0 {
                        continue;
                    }
                    let sym = abs_to_sym(abs, uchiguri_base);
                    let live_outside = kinds[start..hdr]
                        .iter()
                        .chain(kinds[(be + 1)..end].iter())
                        .any(|k| {
                            let RuleKind::Inst { inst, .. } = k else {
                                return false;
                            };
                            match inst {
                                LirInst::LdMem8 { addr, .. }
                                | LirInst::Ld16Imm { val: addr, .. } => {
                                    sym_to_abs(addr, uchiguri_base) == Some(abs)
                                }
                                _ => false,
                            }
                        });
                    if live_outside {
                        let post = insert_after.entry(be).or_default();
                        post.push(LirLine::from(LirInst::LdMem8 {
                            dst: Reg8::A,
                            addr: sym.clone(),
                        }));
                        post.push(LirLine::from(LirInst::Alu8 {
                            op: crate::lir::AluOp8::Add,
                            src: Op8::Imm(delta),
                        }));
                        post.push(LirLine::from(LirInst::StMem8 {
                            addr: sym,
                            src: Reg8::A,
                        }));
                    }
                }
            }

            // Emit entry loads before `hdr` and exit writebacks after `be` (in deterministic order).
            let mut sorted_prom: Vec<(u16, Reg8)> = promoted.into_iter().collect();
            sorted_prom.sort_unstable_by_key(|&(a, _)| a);
            for (abs, reg) in sorted_prom {
                let sym = abs_to_sym(abs, uchiguri_base);
                let pre = insert_before.entry(hdr).or_default();
                pre.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: sym.clone(),
                }));
                pre.push(LirLine::from(LirInst::Ld8 {
                    dst: reg,
                    src: Op8::Reg(Reg8::A),
                }));

                // Write back on exit if `sym` is referenced anywhere outside `(hdr + 1)..be`.
                let live_outside = kinds[start..hdr]
                    .iter()
                    .chain(kinds[(be + 1)..end].iter())
                    .any(|k| {
                        let RuleKind::Inst { inst, .. } = k else {
                            return false;
                        };
                        match inst {
                            LirInst::LdMem8 { addr, .. } | LirInst::Ld16Imm { val: addr, .. } => {
                                sym_to_abs(addr, uchiguri_base) == Some(abs)
                            }
                            _ => false,
                        }
                    });
                if live_outside {
                    let post = insert_after.entry(be).or_default();
                    post.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(reg),
                    }));
                    post.push(LirLine::from(LirInst::StMem8 {
                        addr: sym,
                        src: Reg8::A,
                    }));
                }
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(pre) = insert_before.get(&i) {
                out.extend_from_slice(pre);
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
                out.extend_from_slice(post);
            }
        }
    }

    out
}
