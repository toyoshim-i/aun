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
use crate::lir::{Cond, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};

pub(super) fn sym_to_abs(addr: &SymExpr, uchiguri_base: u16) -> Option<u16> {
    match addr {
        SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
        SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
            Some(uchiguri_base.wrapping_add(*off as u16))
        }
        _ => None,
    }
}

pub(super) fn abs_to_sym(abs: u16, uchiguri_base: u16) -> SymExpr {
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

fn is_priv_abs_live_outside(
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    hdr: usize,
    be: usize,
    uchiguri_base: u16,
    abs: u16,
) -> bool {
    let masks = [
        RegSet::r16(Reg16::HL),
        RegSet::r16(Reg16::IX),
        RegSet::r16(Reg16::IY),
    ];
    for range in [start..hdr, (be + 1)..end] {
        // Track known `__aun_ram` pointers in `[HL, IX, IY]` across straight-line code.
        let mut cur: [Option<u16>; 3] = [None; 3];
        for kind in &kinds[range] {
            match kind {
                RuleKind::Label(_) => cur = [None; 3],
                RuleKind::Inst { inst, .. } => {
                    match inst {
                        LirInst::LdMem8 { addr, .. } => {
                            if sym_to_abs(addr, uchiguri_base) == Some(abs) {
                                return true;
                            }
                        }
                        LirInst::Ld16Mem { addr, .. } => {
                            if let Some(a) = sym_to_abs(addr, uchiguri_base)
                                && (a == abs || a.wrapping_add(1) == abs)
                            {
                                return true;
                            }
                        }
                        LirInst::Ld16Imm { dst, val } => {
                            let target = sym_to_abs(val, uchiguri_base);
                            if target == Some(abs) {
                                return true;
                            }
                            match dst {
                                Reg16::HL => cur[0] = target,
                                Reg16::IX => cur[1] = target,
                                Reg16::IY => cur[2] = target,
                                _ => {}
                            }
                            continue;
                        }
                        LirInst::Inc16(r @ (Reg16::HL | Reg16::IX | Reg16::IY))
                        | LirInst::Dec16(r @ (Reg16::HL | Reg16::IX | Reg16::IY)) => {
                            let idx = match r {
                                Reg16::HL => 0,
                                Reg16::IX => 1,
                                _ => 2,
                            };
                            if let Some(a) = cur[idx] {
                                let na = if matches!(inst, LirInst::Inc16(_)) {
                                    a.wrapping_add(1)
                                } else {
                                    a.wrapping_sub(1)
                                };
                                cur[idx] = Some(na);
                                if na == abs {
                                    return true;
                                }
                            }
                            continue;
                        }
                        LirInst::Ld8 {
                            src: Op8::Indexed(ir, disp),
                            ..
                        }
                        | LirInst::Alu8 {
                            src: Op8::Indexed(ir, disp),
                            ..
                        }
                        | LirInst::Bit {
                            target: Op8::Indexed(ir, disp),
                            ..
                        } => {
                            let base = match ir {
                                crate::lir::IndexReg::IX => cur[1],
                                crate::lir::IndexReg::IY => cur[2],
                            };
                            if let Some(b) = base
                                && b.wrapping_add(*disp as i16 as u16) == abs
                            {
                                return true;
                            }
                        }
                        LirInst::Add16 { dst: Reg16::HL, .. } if cur[0].is_some() => return true,
                        _ => {}
                    }
                    let eff = inst.effects();
                    for i in 0..3 {
                        if eff.writes.intersects(masks[i]) || eff.is_reg_opaque() {
                            cur[i] = None;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    false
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
                        if eff.is_reg_opaque() {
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
            let const_djnz_n: Option<u8> = if is_b_countdown
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be + 1,
                    RegSet::NONE,
                    FlagSet::ALL,
                ) {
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
            let hl_dead_on_exit = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                hl_mask,
                FlagSet::NONE,
            );
            let hl_exit_restore = if !hl_dead_on_exit { cur_hl_priv } else { None };
            let hl_can_be_freed =
                !hl_non_priv_used && (hl_dead_on_exit || hl_exit_restore.is_some());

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
                                !eff.is_reg_opaque()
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
                    let live_outside =
                        is_priv_abs_live_outside(&kinds, start, end, hdr, be, uchiguri_base, abs);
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
                let live_outside =
                    is_priv_abs_live_outside(&kinds, start, end, hdr, be, uchiguri_base, abs);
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
            if promote_hl_addrs && let Some(exit_hl) = hl_exit_restore {
                insert_after
                    .entry(be)
                    .or_default()
                    .push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: abs_to_sym(exit_hl, uchiguri_base),
                    }));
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

/// Per-function $O(1)$/$O(\log L)$ label and `djnz`/`jr nz`/`jp nz` index built once per
/// function (and rebuilt only after an actual splice/removal hit).
struct FnLabelIndex {
    first_label: HashMap<String, usize>,
    dup_labels: HashMap<String, Vec<usize>>,
    all_label_idxs: Vec<usize>,
    first_nz_branch: HashMap<String, usize>,
}

impl FnLabelIndex {
    fn build(fn_lines: &[LirLine]) -> Self {
        let mut first_label: HashMap<String, usize> = HashMap::new();
        let mut dup_labels: HashMap<String, Vec<usize>> = HashMap::new();
        let mut all_label_idxs: Vec<usize> = Vec::new();
        let mut first_nz_branch: HashMap<String, usize> = HashMap::new();
        for (idx, line) in fn_lines.iter().enumerate() {
            match &line.item {
                LirItem::Label(lbl) => {
                    all_label_idxs.push(idx);
                    match first_label.entry(lbl.clone()) {
                        std::collections::hash_map::Entry::Vacant(e) => {
                            e.insert(idx);
                        }
                        std::collections::hash_map::Entry::Occupied(e) => {
                            let first = *e.get();
                            dup_labels
                                .entry(lbl.clone())
                                .or_insert_with(|| vec![first])
                                .push(idx);
                        }
                    }
                }
                LirItem::Inst(
                    LirInst::Djnz(t)
                    | LirInst::Jr {
                        cond: Some(Cond::NZ),
                        target: t,
                    }
                    | LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target: t,
                    },
                ) => {
                    first_nz_branch.entry(t.clone()).or_insert(idx);
                }
                _ => {}
            }
        }
        Self {
            first_label,
            dup_labels,
            all_label_idxs,
            first_nz_branch,
        }
    }

    fn first_label(&self, name: &str) -> Option<usize> {
        self.first_label.get(name).copied()
    }

    fn label_before(&self, name: &str, limit: usize) -> Option<usize> {
        if let Some(list) = self.dup_labels.get(name) {
            list.iter().rev().copied().find(|&p| p < limit)
        } else {
            self.first_label.get(name).copied().filter(|&p| p < limit)
        }
    }

    fn first_nz_branch(&self, target: &str) -> Option<usize> {
        self.first_nz_branch.get(target).copied()
    }

    fn prev_label_before(&self, limit: usize) -> Option<usize> {
        let pos = self.all_label_idxs.partition_point(|&p| p < limit);
        pos.checked_sub(1).map(|i| self.all_label_idxs[i])
    }
}

/// Rewrites straight-line `djnz` 3-accumulator 2-bit field deinterleave loops (#784):
/// - Promotes the sequential `(ix+0)`/`(iy+0)` + `inc ix/iy` token cursor to `hl` (`ld a, (hl); inc hl`),
/// - Remaps the third accumulator from `h` to `e` (freeing `hl`),
/// - Feeds adjacent 2-bit fields through carry (`rlca` + `rl d`/`rl e`, and `rl c` when masked),
/// - Folds immediate post-loop `ld a, d/e; ld (S), a ... ld a, (S); ld (ix/iy+d), a` into
///   direct `ld (ix/iy+d), d/e` stores when the private slots are dead outside.
pub(super) fn optimize_djnz_2bit_deinterleave_and_hl_cursor(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    use crate::lir::{AluOp8, IndexReg, ShiftOp};
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => {
                out.extend_from_slice(&lines[start..end]);
                continue;
            }
        };
        if fn_private_ranges.get(fn_name).is_none_or(|r| r.is_empty()) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut fn_index: Option<FnLabelIndex> = None;

        let mut i = 0usize;
        while i < fn_lines.len() {
            let (tgt, body_end) = match &fn_lines[i].item {
                LirItem::Inst(LirInst::Djnz(t)) => (t.clone(), i),
                LirItem::Inst(
                    LirInst::Jr {
                        cond: Some(crate::lir::Cond::NZ),
                        target: t,
                    }
                    | LirInst::Jp {
                        cond: Some(crate::lir::Cond::NZ),
                        target: t,
                    },
                ) => {
                    let prev = (0..i).rev().find(|&k| {
                        !matches!(fn_lines[k].item, LirItem::Blank | LirItem::Comment(_))
                    });
                    if prev.is_some_and(|k| {
                        fn_lines[k].item == LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::B)))
                    }) {
                        (t.clone(), prev.unwrap())
                    } else {
                        i += 1;
                        continue;
                    }
                }
                _ => {
                    i += 1;
                    continue;
                }
            };
            let idx_view = fn_index.get_or_insert_with(|| FnLabelIndex::build(&fn_lines));
            let Some(hdr) = idx_view.label_before(&tgt, body_end) else {
                i += 1;
                continue;
            };
            // Collect non-comment instructions in `(hdr + 1)..body_end`.
            let body_idxs: Vec<usize> = ((hdr + 1)..body_end)
                .filter(|&k| !matches!(fn_lines[k].item, LirItem::Blank | LirItem::Comment(_)))
                .collect();
            // Parse the 3-stage shift/mask/or deinterleave body (either plain token or swapped
            // token `((t & 0x2A) >> 1) | ((t & 0x15) << 1)` from #786).
            let Some(DeinterleaveBody {
                idx_reg,
                acc_b,
                acc_r,
                acc_g,
                b_mask,
                scr_written,
                swapped,
            }) = parse_2bit_deinterleave_body(&body_idxs, &fn_lines)
            else {
                i += 1;
                continue;
            };
            let idx_r16 = match idx_reg {
                IndexReg::IX => Reg16::IX,
                IndexReg::IY => Reg16::IY,
            };
            if acc_b != Reg8::C || acc_r == acc_g || acc_r == Reg8::C || acc_g == Reg8::C {
                i += 1;
                continue;
            }
            // Verify `idx_reg` is dead on exit after `i`. For `D` and `E`: `E` is already
            // unconditionally overwritten inside the loop (`ld e, a`), and `D` is either `acc_r`
            // or already overwritten if `scr_written == Some(Reg8::D)`; only require `is_dead_at`
            // for `D` if it was NOT written in the loop, and ensure neither `D` nor `E` is read
            // in the straight-line tail after `i` before being overwritten.
            let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
            let fn_lpos: HashMap<&str, usize> = fn_kinds
                .iter()
                .enumerate()
                .filter_map(|(k, rk)| match rk {
                    RuleKind::Label(lbl) => Some((lbl.as_str(), k)),
                    _ => None,
                })
                .collect();
            let idx_mask = RegSet::r16(idx_r16);
            let idx_dead_outside = is_dead_at(
                &fn_lines,
                &fn_kinds,
                fn_lines.len(),
                &fn_lpos,
                i + 1,
                idx_mask,
                FlagSet::NONE,
            ) || fn_lines.iter().enumerate().all(|(k, l)| {
                if k > hdr && k <= i {
                    return true;
                }
                match &l.item {
                    LirItem::Inst(LirInst::Push(r)) if *r == idx_r16 && k < hdr => true,
                    LirItem::Inst(LirInst::Ret(_)) => true,
                    LirItem::Inst(LirInst::Call { target, .. }) => {
                        idx_r16 == Reg16::IY || !target.ends_with("__ix")
                    }
                    LirItem::Inst(ki) => !ki.effects().reads.intersects(idx_mask),
                    _ => true,
                }
            });
            let d_ok = acc_r == Reg8::D
                || scr_written == Some(Reg8::D)
                || is_dead_at(
                    &fn_lines,
                    &fn_kinds,
                    fn_lines.len(),
                    &fn_lpos,
                    i + 1,
                    RegSet::r8(Reg8::D),
                    FlagSet::NONE,
                );
            if !idx_dead_outside || !d_ok {
                i += 1;
                continue;
            }
            // Ensure `E` (and `D` if `acc_r != D`) are not read in the straight-line block after `i`.
            let tail_reads = |r: Reg8| -> bool {
                let rm = RegSet::r8(r);
                for l in &fn_lines[(i + 1)..] {
                    match &l.item {
                        LirItem::Blank | LirItem::Comment(_) => continue,
                        LirItem::Label(_) => break,
                        LirItem::Inst(ki) => {
                            let eff = ki.effects();
                            if eff.reads.intersects(rm) {
                                return true;
                            }
                            if eff.writes.intersects(rm)
                                || matches!(
                                    ki,
                                    LirInst::Jp { .. }
                                        | LirInst::Jr { .. }
                                        | LirInst::Djnz(_)
                                        | LirInst::Ret(_)
                                )
                            {
                                break;
                            }
                        }
                        _ => return true,
                    }
                }
                false
            };
            if tail_reads(Reg8::E) || (acc_r != Reg8::D && tail_reads(Reg8::D)) {
                i += 1;
                continue;
            }
            // Find pre-loop `ld acc_r, a` / `ld acc_g, a` and post-loop `ld a, acc_r` / `ld a, acc_g`.
            let find_pre = |r: Reg8| {
                (hdr.saturating_sub(8)..hdr).rev().find(|&k| {
                    matches!(
                        fn_lines[k].item,
                        LirItem::Inst(LirInst::Ld8 {
                            dst,
                            src: Op8::Reg(Reg8::A),
                        }) if dst == r
                    )
                })
            };
            let find_post = |r: Reg8| {
                ((i + 1)..(i + 14).min(fn_lines.len())).find(|&k| {
                    matches!(
                        fn_lines[k].item,
                        LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(s),
                        }) if s == r
                    )
                })
            };
            let (Some(pre_r_idx), Some(post_r_idx)) = (find_pre(acc_r), find_post(acc_r)) else {
                i += 1;
                continue;
            };
            let (Some(pre_g_idx), Some(post_g_idx)) = (find_pre(acc_g), find_post(acc_g)) else {
                i += 1;
                continue;
            };
            // Check if `push hl; pop idx_reg` precedes `ld b, N` right before `hdr` (ignoring the
            // `ld acc_r/acc_g, a` loads we are about to remap to `d`/`e`!).
            let mut del_push_pop: Option<(usize, usize)> = None;
            let mut hl_clobbered_before_hdr = false;
            for k in (hdr.saturating_sub(12)..hdr).rev() {
                if k == pre_r_idx || k == pre_g_idx {
                    continue;
                }
                if let LirItem::Inst(ref ki) = fn_lines[k].item {
                    if *ki == LirInst::Pop(idx_r16)
                        && k > 0
                        && fn_lines[k - 1].item == LirItem::Inst(LirInst::Push(Reg16::HL))
                        && !hl_clobbered_before_hdr
                    {
                        del_push_pop = Some((k - 1, k));
                        break;
                    }
                    if ki.effects().writes.intersects(RegSet::r16(Reg16::HL)) {
                        hl_clobbered_before_hdr = true;
                    }
                }
            }

            // Remap `acc_r` -> `D` and `acc_g` -> `E`.
            fn_lines[pre_r_idx] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::A),
            });
            fn_lines[post_r_idx] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::D),
            });
            fn_lines[pre_g_idx] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A),
            });
            fn_lines[post_g_idx] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::E),
            });

            // Build the new carry-rotated `hl`-cursor loop body.
            let mut new_body: Vec<LirLine> = Vec::with_capacity(24);
            new_body.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            }));
            new_body.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
            if swapped {
                // #786: Adjacent 2-bit pair swap `((t & 0x2A) >> 1) | ((t & 0x15) << 1)` puts
                // `(g0, g1, r0, r1, b0, b1)` in LSB-first order and clears bits 7..6, so 6x
                // `rrca` + `rl e/e/d/d/c/c` performs swap + deinterleave in 98 T/token.
                for reg in [Reg8::E, Reg8::D, Reg8::C] {
                    for _ in 0..2 {
                        new_body.push(LirLine::from(LirInst::Rrca));
                        new_body.push(LirLine::from(LirInst::Shift8 {
                            op: ShiftOp::Rl,
                            target: Op8::Reg(reg),
                        }));
                    }
                }
            } else if b_mask == 0x03 {
                for _ in 0..3 {
                    new_body.push(LirLine::from(LirInst::Rlca));
                }
                new_body.push(LirLine::from(LirInst::Shift8 {
                    op: ShiftOp::Rl,
                    target: Op8::Reg(Reg8::C),
                }));
                new_body.push(LirLine::from(LirInst::Rlca));
                new_body.push(LirLine::from(LirInst::Shift8 {
                    op: ShiftOp::Rl,
                    target: Op8::Reg(Reg8::C),
                }));
                for reg in [Reg8::D, Reg8::E] {
                    for _ in 0..2 {
                        new_body.push(LirLine::from(LirInst::Rlca));
                        new_body.push(LirLine::from(LirInst::Shift8 {
                            op: ShiftOp::Rl,
                            target: Op8::Reg(reg),
                        }));
                    }
                }
            } else {
                for _ in 0..4 {
                    new_body.push(LirLine::from(LirInst::Rlca));
                }
                for reg in [Reg8::D, Reg8::E] {
                    for _ in 0..2 {
                        new_body.push(LirLine::from(LirInst::Rlca));
                        new_body.push(LirLine::from(LirInst::Shift8 {
                            op: ShiftOp::Rl,
                            target: Op8::Reg(reg),
                        }));
                    }
                }
                for _ in 0..4 {
                    new_body.push(LirLine::from(LirInst::Rrca));
                }
                new_body.push(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::And,
                    src: Op8::Imm(0x0F),
                }));
                new_body.push(LirLine::from(LirInst::Shift8 {
                    op: ShiftOp::Sla,
                    target: Op8::Reg(Reg8::C),
                }));
                new_body.push(LirLine::from(LirInst::Shift8 {
                    op: ShiftOp::Sla,
                    target: Op8::Reg(Reg8::C),
                }));
                new_body.push(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::C),
                }));
                new_body.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::A),
                }));
            }

            fn_lines.splice((hdr + 1)..body_end, new_body);
            if let Some((p_idx, pop_idx)) = del_push_pop {
                fn_lines.remove(pop_idx);
                fn_lines.remove(p_idx);
            } else {
                fn_lines.insert(hdr, LirLine::from(LirInst::Pop(Reg16::HL)));
                fn_lines.insert(hdr, LirLine::from(LirInst::Push(idx_r16)));
            }

            // Fold outer-loop private spill round-trips for `D` and `E`:
            // - Post-loop: `ld a, d/e; ld (S), a ... ld a, (S); ld (idx2 + off), a` -> `ld (idx2 + off), d/e`
            // - Pre-loop:  `xor a; ld (S1), a; ld (S2), a ... ld a, (S1); ld d, a; ld a, (S2); ld e, a` -> `ld d, 0; ld e, 0`
            // only when `S` has no other references in `fn_lines`.
            let count_sym_refs = |ls: &[LirLine], sym: &SymExpr| -> usize {
                ls.iter()
                    .filter(|l| match &l.item {
                        LirItem::Inst(
                            LirInst::LdMem8 { addr, .. }
                            | LirInst::StMem8 { addr, .. }
                            | LirInst::Ld16Imm { val: addr, .. },
                        ) => addr == sym,
                        _ => false,
                    })
                    .count()
            };
            let mut post_index = FnLabelIndex::build(&fn_lines);
            if let Some(new_djnz) = post_index.first_nz_branch(&tgt) {
                let mut to_remove: Vec<usize> = Vec::new();
                let mut xor_candidates: Vec<usize> = Vec::new();
                for reg in [Reg8::D, Reg8::E] {
                    let post_st =
                        ((new_djnz + 1)..(new_djnz + 14).min(fn_lines.len())).find(|&k| {
                            k + 1 < fn_lines.len()
                                && fn_lines[k].item
                                    == LirItem::Inst(LirInst::Ld8 {
                                        dst: Reg8::A,
                                        src: Op8::Reg(reg),
                                    })
                                && matches!(
                                    fn_lines[k + 1].item,
                                    LirItem::Inst(LirInst::StMem8 { src: Reg8::A, .. })
                                )
                        });
                    let Some(st_i) = post_st else { continue };
                    let LirItem::Inst(LirInst::StMem8 { addr: sym, .. }) =
                        fn_lines[st_i + 1].item.clone()
                    else {
                        continue;
                    };
                    // Find matching post-loop `ld a, (sym); ld (idx2 + d), a` with `reg` untouched.
                    let post_ld = ((st_i + 2)..(st_i + 14).min(fn_lines.len())).find(|&k| {
                        k + 1 < fn_lines.len()
                            && fn_lines[k].item
                                == LirItem::Inst(LirInst::LdMem8 {
                                    dst: Reg8::A,
                                    addr: sym.clone(),
                                })
                            && matches!(
                                fn_lines[k + 1].item,
                                LirItem::Inst(LirInst::LdInd8 {
                                    src: Op8::Reg(Reg8::A),
                                    ..
                                })
                            )
                    });
                    let Some(ld_i) = post_ld else { continue };
                    let reg_untouched = ((st_i + 2)..ld_i).all(|k| match &fn_lines[k].item {
                        LirItem::Inst(ki) => !ki.effects().writes.intersects(RegSet::r8(reg)),
                        _ => true,
                    });
                    if !reg_untouched {
                        continue;
                    }
                    // Also check pre-loop `ld a, (sym); ld reg, a` initialized from `xor a; ld (sym), a`.
                    let new_hdr = post_index.label_before(&tgt, new_djnz).unwrap_or(0);
                    let pre_ld = (new_hdr.saturating_sub(8)..new_hdr).rev().find(|&k| {
                        k + 1 < new_hdr
                            && fn_lines[k].item
                                == LirItem::Inst(LirInst::LdMem8 {
                                    dst: Reg8::A,
                                    addr: sym.clone(),
                                })
                            && fn_lines[k + 1].item
                                == LirItem::Inst(LirInst::Ld8 {
                                    dst: reg,
                                    src: Op8::Reg(Reg8::A),
                                })
                    });
                    let pre_init = (new_hdr.saturating_sub(24)..new_hdr).rev().find(|&k| {
                        fn_lines[k].item
                            == LirItem::Inst(LirInst::StMem8 {
                                addr: sym.clone(),
                                src: Reg8::A,
                            })
                    });
                    let total_refs = count_sym_refs(&fn_lines, &sym);
                    if let (Some(pl_i), Some(pi_i)) = (pre_ld, pre_init)
                        && total_refs == 4
                    {
                        // Verify `pi_i` is preceded by `xor a` (with only `StMem8(_, A)` in between).
                        let xor_idx = (pi_i.saturating_sub(4)..pi_i).rev().find(|&k| {
                            fn_lines[k].item
                                == LirItem::Inst(LirInst::Alu8 {
                                    op: AluOp8::Xor,
                                    src: Op8::Reg(Reg8::A),
                                })
                                && ((k + 1)..pi_i).all(|m| {
                                    matches!(
                                        fn_lines[m].item,
                                        LirItem::Inst(LirInst::StMem8 { src: Reg8::A, .. })
                                    )
                                })
                        });
                        if let Some(xi) = xor_idx
                            && let LirItem::Inst(LirInst::LdInd8 {
                                reg: dst_idx,
                                disp: dst_disp,
                                ..
                            }) = fn_lines[ld_i + 1].item
                        {
                            fn_lines[ld_i + 1] = LirLine::from(LirInst::LdInd8 {
                                reg: dst_idx,
                                disp: dst_disp,
                                src: Op8::Reg(reg),
                            });
                            fn_lines[pl_i + 1] = LirLine::from(LirInst::Ld8 {
                                dst: reg,
                                src: Op8::Imm(0),
                            });
                            to_remove.extend([pi_i, pl_i, st_i, st_i + 1, ld_i]);
                            xor_candidates.push(xi);
                        }
                    }
                }
                // Drop `xor a` if every immediately-following `StMem8(_, A)` was removed and the
                // next instruction overwrites `A` without reading `A` or flags.
                xor_candidates.sort_unstable();
                xor_candidates.dedup();
                for xi in xor_candidates {
                    let mut next = xi + 1;
                    while next < fn_lines.len()
                        && matches!(
                            fn_lines[next].item,
                            LirItem::Inst(LirInst::StMem8 { src: Reg8::A, .. })
                        )
                        && to_remove.contains(&next)
                    {
                        next += 1;
                    }
                    if next < fn_lines.len()
                        && matches!(
                            fn_lines[next].item,
                            LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, .. })
                        )
                    {
                        to_remove.push(xi);
                    }
                }
                to_remove.sort_unstable();
                to_remove.dedup();
                let had_removals = !to_remove.is_empty();
                for idx in to_remove.into_iter().rev() {
                    fn_lines.remove(idx);
                }
                if had_removals {
                    post_index = FnLabelIndex::build(&fn_lines);
                }
            }
            keep_outer_hl_cursor_across_columns(&mut fn_lines, &tgt, &post_index);
            break;
        }
        out.extend(fn_lines);
    }
    out
}

struct DeinterleaveBody {
    idx_reg: crate::lir::IndexReg,
    acc_b: Reg8,
    acc_r: Reg8,
    acc_g: Reg8,
    b_mask: u8,
    scr_written: Option<Reg8>,
    swapped: bool,
}

/// Parses either a plain 3-stage 2-bit deinterleave body (#784) or an inlined pixel-swapped
/// 3-stage 2-bit deinterleave body (`((t & 0x2A) >> 1) | ((t & 0x15) << 1)`, #786).
fn parse_2bit_deinterleave_body(
    body_idxs: &[usize],
    fn_lines: &[LirLine],
) -> Option<DeinterleaveBody> {
    use crate::lir::{AluOp8, IndexReg, ShiftOp};
    let inst_at = |pos: usize| -> Option<&LirInst> {
        body_idxs.get(pos).and_then(|&k| match &fn_lines[k].item {
            LirItem::Inst(inst) => Some(inst),
            _ => None,
        })
    };

    // Case 1: Swapped-token body (#786):
    //   Prefix: ld a,(idx+0); and 0x2A; srl a; ld tok,a; ld a,(idx+0); and 0x15; add a,a; or tok; ld tok,a
    //           (or symmetric 0x15/add a,a first, then 0x2A/srl a)
    //   Stage0: rlca*4; and 0x0F|0x03; ld tmp,a; ld a,acc_b; add a,a; add a,a; [ld _,a]; or tmp; ld acc_b,a
    //   Stage1: ld a,tok; rrca; rra|rrca; [and 0x3F]; and 0x03; ld tmp,a; ld a,acc_r; add a,a; add a,a; [ld _,a]; or tmp; ld acc_r,a
    //   Stage2: ld a,tok; and 0x03; ld tmp,a; ld a,acc_g; add a,a; add a,a; [ld _,a]; or tmp; ld acc_g,a
    //   End:    inc idx
    if let Some(&LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Indexed(idx_reg, 0),
    }) = inst_at(0)
    {
        let idx_r16 = match idx_reg {
            IndexReg::IX => Reg16::IX,
            IndexReg::IY => Reg16::IY,
        };
        let swap_ok = |p0: usize| -> Option<(Reg8, usize)> {
            let half_a_first = matches!(
                (inst_at(p0 + 1), inst_at(p0 + 2)),
                (
                    Some(LirInst::Alu8 {
                        op: AluOp8::And,
                        src: Op8::Imm(0x2A)
                    }),
                    Some(LirInst::Shift8 {
                        op: ShiftOp::Srl,
                        target: Op8::Reg(Reg8::A)
                    }),
                )
            );
            let half_b_first = matches!(
                (inst_at(p0 + 1), inst_at(p0 + 2)),
                (
                    Some(LirInst::Alu8 {
                        op: AluOp8::And,
                        src: Op8::Imm(0x15)
                    }),
                    Some(LirInst::Alu8 {
                        op: AluOp8::Add,
                        src: Op8::Reg(Reg8::A)
                    }),
                )
            );
            if !half_a_first && !half_b_first {
                return None;
            }
            let &LirInst::Ld8 {
                dst: tok_reg,
                src: Op8::Reg(Reg8::A),
            } = inst_at(p0 + 3)?
            else {
                return None;
            };
            if inst_at(p0 + 4)
                != Some(&LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Indexed(idx_reg, 0),
                })
            {
                return None;
            }
            let second_ok = if half_a_first {
                matches!(
                    (inst_at(p0 + 5), inst_at(p0 + 6)),
                    (
                        Some(LirInst::Alu8 {
                            op: AluOp8::And,
                            src: Op8::Imm(0x15)
                        }),
                        Some(LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Reg(Reg8::A)
                        }),
                    )
                )
            } else {
                matches!(
                    (inst_at(p0 + 5), inst_at(p0 + 6)),
                    (
                        Some(LirInst::Alu8 {
                            op: AluOp8::And,
                            src: Op8::Imm(0x2A)
                        }),
                        Some(LirInst::Shift8 {
                            op: ShiftOp::Srl,
                            target: Op8::Reg(Reg8::A)
                        }),
                    )
                )
            };
            if !second_ok
                || inst_at(p0 + 7)
                    != Some(&LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(tok_reg),
                    })
                || inst_at(p0 + 8)
                    != Some(&LirInst::Ld8 {
                        dst: tok_reg,
                        src: Op8::Reg(Reg8::A),
                    })
            {
                return None;
            }
            Some((tok_reg, p0 + 9))
        };
        if let Some((tok_reg, mut p)) = swap_ok(0) {
            let parse_acc_merge = |pos: usize| -> Option<(Reg8, Reg8, usize)> {
                let &LirInst::Ld8 {
                    dst: tmp,
                    src: Op8::Reg(Reg8::A),
                } = inst_at(pos)?
                else {
                    return None;
                };
                let &LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(acc),
                } = inst_at(pos + 1)?
                else {
                    return None;
                };
                if !matches!(
                    (inst_at(pos + 2), inst_at(pos + 3)),
                    (
                        Some(LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Reg(Reg8::A)
                        }),
                        Some(LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Reg(Reg8::A)
                        }),
                    )
                ) {
                    return None;
                }
                let mut q = pos + 4;
                let mut or_reg = tmp;
                if let Some(&LirInst::Ld8 {
                    dst: shifted,
                    src: Op8::Reg(Reg8::A),
                }) = inst_at(q)
                {
                    q += 1;
                    if inst_at(q)
                        == Some(&LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(tmp),
                        })
                    {
                        q += 1;
                        if inst_at(q)
                            == Some(&LirInst::Ld8 {
                                dst: tmp,
                                src: Op8::Reg(Reg8::A),
                            })
                        {
                            q += 1;
                        }
                        or_reg = shifted;
                    }
                }
                if inst_at(q)
                    != Some(&LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(or_reg),
                    })
                    || inst_at(q + 1)
                        != Some(&LirInst::Ld8 {
                            dst: acc,
                            src: Op8::Reg(Reg8::A),
                        })
                {
                    return None;
                }
                Some((acc, tmp, q + 2))
            };
            // Stage 0 (b):
            if matches!(
                (inst_at(p), inst_at(p + 1), inst_at(p + 2), inst_at(p + 3)),
                (
                    Some(LirInst::Rlca),
                    Some(LirInst::Rlca),
                    Some(LirInst::Rlca),
                    Some(LirInst::Rlca),
                )
            ) && matches!(
                inst_at(p + 4),
                Some(LirInst::Alu8 {
                    op: AluOp8::And,
                    src: Op8::Imm(0x03 | 0x0F),
                })
            ) {
                p += 5;
                if let Some((acc_b, tmp_b, p1)) = parse_acc_merge(p) {
                    p = p1;
                    // Stage 1 (r):
                    if inst_at(p)
                        == Some(&LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(tok_reg),
                        })
                        && matches!(
                            (inst_at(p + 1), inst_at(p + 2)),
                            (Some(LirInst::Rrca), Some(LirInst::Rra | LirInst::Rrca))
                        )
                    {
                        p += 3;
                        if inst_at(p)
                            == Some(&LirInst::Alu8 {
                                op: AluOp8::And,
                                src: Op8::Imm(0x3F),
                            })
                        {
                            p += 1;
                        }
                        if inst_at(p)
                            == Some(&LirInst::Alu8 {
                                op: AluOp8::And,
                                src: Op8::Imm(0x03),
                            })
                            && let Some((acc_r, _, p2)) = parse_acc_merge(p + 1)
                        {
                            p = p2;
                            // Stage 2 (g):
                            if inst_at(p)
                                == Some(&LirInst::Ld8 {
                                    dst: Reg8::A,
                                    src: Op8::Reg(tok_reg),
                                })
                                && inst_at(p + 1)
                                    == Some(&LirInst::Alu8 {
                                        op: AluOp8::And,
                                        src: Op8::Imm(0x03),
                                    })
                                && let Some((acc_g, _, p3)) = parse_acc_merge(p + 2)
                                && inst_at(p3) == Some(&LirInst::Inc16(idx_r16))
                                && p3 + 1 == body_idxs.len()
                            {
                                return Some(DeinterleaveBody {
                                    idx_reg,
                                    acc_b,
                                    acc_r,
                                    acc_g,
                                    b_mask: 0x03,
                                    scr_written: Some(tmp_b),
                                    swapped: true,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    // Case 2: Plain-token body (#784):
    let mut p = 0usize;
    let &LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Reg(acc_b),
    } = inst_at(p)?
    else {
        return None;
    };
    if !matches!(
        (inst_at(p + 1), inst_at(p + 2), inst_at(p + 3)),
        (
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A)
            }),
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A)
            }),
            Some(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A)
            }),
        )
    ) {
        return None;
    }
    p += 4;
    let &LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Indexed(idx_reg, 0),
    } = inst_at(p)?
    else {
        return None;
    };
    let idx_r16 = match idx_reg {
        IndexReg::IX => Reg16::IX,
        IndexReg::IY => Reg16::IY,
    };
    p += 1;
    let cache_reg = if let Some(&LirInst::Ld8 {
        dst: r,
        src: Op8::Reg(Reg8::A),
    }) = inst_at(p)
    {
        p += 1;
        Some(r)
    } else {
        None
    };
    if !matches!(
        (inst_at(p), inst_at(p + 1), inst_at(p + 2), inst_at(p + 3)),
        (
            Some(LirInst::Rlca),
            Some(LirInst::Rlca),
            Some(LirInst::Rlca),
            Some(LirInst::Rlca),
        )
    ) {
        return None;
    }
    p += 4;
    let &LirInst::Alu8 {
        op: AluOp8::And,
        src: Op8::Imm(b_mask @ (0x03 | 0x0F)),
    } = inst_at(p)?
    else {
        return None;
    };
    if inst_at(p + 1)
        != Some(&LirInst::Alu8 {
            op: AluOp8::Or,
            src: Op8::Reg(Reg8::E),
        })
        || inst_at(p + 2)
            != Some(&LirInst::Ld8 {
                dst: acc_b,
                src: Op8::Reg(Reg8::A),
            })
    {
        return None;
    }
    p += 3;
    // Stage 1 (r):
    let &LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Reg(acc_r),
    } = inst_at(p)?
    else {
        return None;
    };
    if !matches!(
        (inst_at(p + 1), inst_at(p + 2), inst_at(p + 3)),
        (
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A)
            }),
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A)
            }),
            Some(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A)
            }),
        )
    ) {
        return None;
    }
    p += 4;
    let tok_ok = |inst: Option<&LirInst>| -> bool {
        match (inst, cache_reg) {
            (
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r),
                }),
                Some(cr),
            ) => *r == cr,
            (
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Indexed(ir, 0),
                }),
                None,
            ) => *ir == idx_reg,
            _ => false,
        }
    };
    if !tok_ok(inst_at(p)) {
        return None;
    }
    p += 1;
    if matches!(
        (inst_at(p), inst_at(p + 1)),
        (Some(LirInst::Rrca), Some(LirInst::Rra | LirInst::Rrca))
    ) {
        p += 2;
    } else {
        return None;
    }
    if inst_at(p)
        == Some(&LirInst::Alu8 {
            op: AluOp8::And,
            src: Op8::Imm(0x3F),
        })
    {
        p += 1;
    }
    if !matches!(
        (inst_at(p), inst_at(p + 1), inst_at(p + 2)),
        (
            Some(LirInst::Alu8 { op: AluOp8::And, src: Op8::Imm(0x03) }),
            Some(LirInst::Alu8 { op: AluOp8::Or, src: Op8::Reg(Reg8::E) }),
            Some(LirInst::Ld8 { dst: r, src: Op8::Reg(Reg8::A) }),
        ) if *r == acc_r
    ) {
        return None;
    }
    p += 3;
    // Stage 2 (g):
    let &LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Reg(acc_g),
    } = inst_at(p)?
    else {
        return None;
    };
    if !matches!(
        (inst_at(p + 1), inst_at(p + 2), inst_at(p + 3)),
        (
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A)
            }),
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A)
            }),
            Some(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A)
            }),
        )
    ) {
        return None;
    }
    p += 4;
    if !tok_ok(inst_at(p))
        || inst_at(p + 1)
            != Some(&LirInst::Alu8 {
                op: AluOp8::And,
                src: Op8::Imm(0x03),
            })
    {
        return None;
    }
    p += 2;
    let mut scr_written: Option<Reg8> = None;
    if let Some(&LirInst::Ld8 {
        dst: scr,
        src: Op8::Reg(Reg8::A),
    }) = inst_at(p)
        && scr != Reg8::E
        && scr != acc_b
        && scr != acc_r
        && scr != acc_g
    {
        scr_written = Some(scr);
        p += 1;
    }
    if inst_at(p)
        != Some(&LirInst::Alu8 {
            op: AluOp8::Or,
            src: Op8::Reg(Reg8::E),
        })
        || inst_at(p + 1)
            != Some(&LirInst::Ld8 {
                dst: acc_g,
                src: Op8::Reg(Reg8::A),
            })
        || inst_at(p + 2) != Some(&LirInst::Inc16(idx_r16))
        || p + 3 != body_idxs.len()
    {
        return None;
    }
    Some(DeinterleaveBody {
        idx_reg,
        acc_b,
        acc_r,
        acc_g,
        b_mask,
        scr_written,
        swapped: false,
    })
}

/// Eliminates per-column `k` reload + `hl = line + k` rebuild around a carry-rotated `hl`-cursor
/// inner loop (#786): initializes `hl = *line_ptr` once before the outer loop, lets `hl` carry
/// directly from column `c` to `c + 1`, and decrements the outer countdown slot directly via `A`.
fn keep_outer_hl_cursor_across_columns(
    fn_lines: &mut Vec<LirLine>,
    inner_lbl: &str,
    fn_index: &FnLabelIndex,
) {
    use crate::lir::AluOp8;
    let Some(inner_hdr) = fn_index.first_label(inner_lbl) else {
        return;
    };
    let Some(inner_be) = fn_index.first_nz_branch(inner_lbl) else {
        return;
    };
    // Find `ld b, N` right before `inner_hdr`.
    let Some(ld_b_idx) = (inner_hdr.saturating_sub(6)..inner_hdr).rev().find(|&k| {
        matches!(
            fn_lines[k].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Imm(_),
            })
        )
    }) else {
        return;
    };
    let LirItem::Inst(LirInst::Ld8 {
        src: Op8::Imm(inner_count),
        ..
    }) = fn_lines[ld_b_idx].item
    else {
        return;
    };
    // Match `ld a, (K); ld l, a; ld h, 0; ex de, hl; ld hl, (LINE_PTR); add hl, de` right before `ld_b_idx`.
    if ld_b_idx < 6 {
        return;
    }
    let rb0 = ld_b_idx - 6;
    let LirItem::Inst(LirInst::LdMem8 {
        dst: Reg8::A,
        addr: k_sym,
    }) = fn_lines[rb0].item.clone()
    else {
        return;
    };
    let SymExpr::SymOffset(ref k_base, k_off) = k_sym else {
        return;
    };
    let cnt_sym = SymExpr::SymOffset(k_base.clone(), k_off.wrapping_add(1));
    if fn_lines[rb0 + 1].item
        != LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A),
        })
        || fn_lines[rb0 + 2].item
            != LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(0),
            })
        || fn_lines[rb0 + 3].item != LirItem::Inst(LirInst::ExDeHl)
        || fn_lines[rb0 + 5].item
            != LirItem::Inst(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE,
            })
    {
        return;
    }
    let LirItem::Inst(LirInst::Ld16Mem {
        dst: Reg16::HL,
        addr: line_sym,
    }) = fn_lines[rb0 + 4].item.clone()
    else {
        return;
    };
    // Find enclosing outer header label right before `rb0`.
    let Some(outer_hdr) = fn_index.prev_label_before(rb0) else {
        return;
    };
    let LirItem::Label(outer_lbl) = fn_lines[outer_hdr].item.clone() else {
        return;
    };
    // Find `xor a; ld (K), a` before `outer_hdr`.
    let Some(init_st) = (0..outer_hdr).rev().find(|&k| {
        fn_lines[k].item
            == LirItem::Inst(LirInst::StMem8 {
                addr: k_sym.clone(),
                src: Reg8::A,
            })
    }) else {
        return;
    };
    if init_st == 0
        || fn_lines[init_st - 1].item
            != LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            })
    {
        return;
    }
    // Find `ld a, (K); add a, inner_count; ld (K), a` right after `inner_be`,
    // followed later by countdown address setup and `dec (hl); jr/jp nz, outer_lbl`.
    let st0 = inner_be + 1;
    if st0 + 4 >= fn_lines.len()
        || fn_lines[st0].item
            != LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: k_sym.clone(),
            })
        || fn_lines[st0 + 1].item
            != LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Imm(inner_count),
            })
        || fn_lines[st0 + 2].item
            != LirItem::Inst(LirInst::StMem8 {
                addr: k_sym.clone(),
                src: Reg8::A,
            })
    {
        return;
    }
    // The countdown address may be materialized directly at the decrement
    // or derived from the already loaded index address by incrementing HL.
    let shared_base = fn_lines[st0 + 3].item
        == LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: k_sym.clone(),
        });
    let update_end = st0 + 3 + usize::from(shared_base);
    let counter_setup = if shared_base {
        LirInst::Inc16(Reg16::HL)
    } else {
        LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: cnt_sym.clone(),
        }
    };
    let Some(outer_be) = ((st0 + 4)..(st0 + 14).min(fn_lines.len())).find(|&k| {
        matches!(
            &fn_lines[k].item,
            LirItem::Inst(
                LirInst::Jr {
                    cond: Some(Cond::NZ),
                    target: t,
                } | LirInst::Jp {
                    cond: Some(Cond::NZ),
                    target: t,
                }
            ) if t == &outer_lbl
        )
    }) else {
        return;
    };
    if outer_be < update_end + 2
        || fn_lines[outer_be - 2].item != LirItem::Inst(counter_setup)
        || fn_lines[outer_be - 1].item != LirItem::Inst(LirInst::Dec8(Op8::HlInd))
    {
        return;
    }
    // Ensure `K` has no other references in `fn_lines` (four direct references and an optional base load).
    let k_refs = fn_lines
        .iter()
        .filter(|l| match &l.item {
            LirItem::Inst(
                LirInst::LdMem8 { addr, .. }
                | LirInst::StMem8 { addr, .. }
                | LirInst::Ld16Imm { val: addr, .. },
            ) => addr == &k_sym,
            _ => false,
        })
        .count();
    if k_refs != 4 + usize::from(shared_base) {
        return;
    }
    // Ensure `HL` is not clobbered between `outer_hdr` and `rb0`, between `rb0 + 6` and `inner_hdr`,
    // or between `update_end` and `outer_be - 2`, and `LINE_PTR` is not written inside the outer loop.
    let writes_hl = |k: usize| -> bool {
        matches!(
            &fn_lines[k].item,
            LirItem::Inst(ki) if ki.effects().writes.intersects(RegSet::r16(Reg16::HL))
        )
    };
    if ((outer_hdr + 1)..rb0).any(writes_hl)
        || ((rb0 + 6)..inner_hdr).any(writes_hl)
        || (update_end..(outer_be - 2)).any(writes_hl)
    {
        return;
    }
    if ((outer_hdr + 1)..=outer_be).any(|k| {
        matches!(
            &fn_lines[k].item,
            LirItem::Inst(LirInst::St16Mem { addr, .. } | LirInst::StMem8 { addr, .. })
                if addr == &line_sym
        )
    }) {
        return;
    }
    // Apply rewrite (from highest index to lowest so indices stay valid):
    // 1. Replace the countdown setup and `dec (hl)` with `ld a, (K+1); dec a; ld (K+1), a`.
    fn_lines.splice(
        (outer_be - 2)..outer_be,
        [
            LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: cnt_sym.clone(),
            }),
            LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::A))),
            LirLine::from(LirInst::StMem8 {
                addr: cnt_sym,
                src: Reg8::A,
            }),
        ],
    );
    // 2. Remove the index update and optional base load.
    fn_lines.drain(st0..update_end);
    // 3. Remove `ld a,(K); ld l,a; ld h,0; ex de,hl; ld hl,(LINE_PTR); add hl,de`.
    fn_lines.drain(rb0..(rb0 + 6));
    // 4. Insert `ld hl, (LINE_PTR)` right before `outer_hdr`.
    fn_lines.insert(
        outer_hdr,
        LirLine::from(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: line_sym,
        }),
    );
    // 5. Remove `ld (K), a` (and `xor a` if next instruction overwrites `A` without reading `A`/flags).
    fn_lines.remove(init_st);
    if init_st > 0
        && init_st < fn_lines.len()
        && matches!(
            fn_lines[init_st].item,
            LirItem::Inst(
                LirInst::Ld8 {
                    dst: Reg8::H | Reg8::L,
                    ..
                } | LirInst::LdMem8 { dst: Reg8::A, .. }
            )
        )
    {
        // Only drop `xor a` if `A` is dead at `init_st` (overwritten before read in straight-line block).
        let a_dead = fn_lines[init_st..].iter().find_map(|l| match &l.item {
            LirItem::Inst(ki) => {
                let eff = ki.effects();
                if eff.reads.intersects(RegSet::r8(Reg8::A)) {
                    Some(false)
                } else if eff.writes.intersects(RegSet::r8(Reg8::A)) {
                    Some(true)
                } else {
                    None
                }
            }
            LirItem::Label(_) => Some(false),
            _ => None,
        }) == Some(true);
        if a_dead {
            fn_lines.remove(init_st - 1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{AluOp8, IndexReg, ShiftOp};

    #[test]
    fn issue784_masked_b_2bit_deinterleave_uses_hl_and_full_carry_rotate() {
        let s15 = SymExpr::SymOffset("__aun_ram".into(), 15);
        let s17 = SymExpr::SymOffset("__aun_ram".into(), 17);
        let s18 = SymExpr::SymOffset("__aun_ram".into(), 18);
        let lines = vec![
            LirLine::from("f:"),
            LirLine::from(LirInst::Push(Reg16::IY)),
            LirLine::from("f_bb2:"),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Imm(0),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::StMem8 {
                addr: s17.clone(),
                src: Reg8::A,
            }),
            LirLine::from(LirInst::StMem8 {
                addr: s18.clone(),
                src: Reg8::A,
            }),
            LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: s15.clone(),
            }),
            LirLine::from(LirInst::Push(Reg16::HL)),
            LirLine::from(LirInst::Pop(Reg16::IY)),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Imm(4),
            }),
            LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: s17.clone(),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: s18.clone(),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from("f_bb6:"),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::C),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Indexed(IndexReg::IY, 0),
            }),
            LirLine::from(LirInst::Rlca),
            LirLine::from(LirInst::Rlca),
            LirLine::from(LirInst::Rlca),
            LirLine::from(LirInst::Rlca),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::And,
                src: Op8::Imm(0x03),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::E),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::H),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Indexed(IndexReg::IY, 0),
            }),
            LirLine::from(LirInst::Rrca),
            LirLine::from(LirInst::Rra),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::And,
                src: Op8::Imm(0x03),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::E),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::L),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Indexed(IndexReg::IY, 0),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::And,
                src: Op8::Imm(0x03),
            }),
            LirLine::from(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::E),
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Inc16(Reg16::IY)),
            LirLine::from(LirInst::Djnz("f_bb6".into())),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::H),
            }),
            LirLine::from(LirInst::StMem8 {
                addr: s17.clone(),
                src: Reg8::A,
            }),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::L),
            }),
            LirLine::from(LirInst::StMem8 {
                addr: s18.clone(),
                src: Reg8::A,
            }),
            LirLine::from(LirInst::LdInd8 {
                reg: IndexReg::IX,
                disp: 0,
                src: Op8::Reg(Reg8::C),
            }),
            LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: s17,
            }),
            LirLine::from(LirInst::LdInd8 {
                reg: IndexReg::IX,
                disp: 44,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: s18,
            }),
            LirLine::from(LirInst::LdInd8 {
                reg: IndexReg::IX,
                disp: 88,
                src: Op8::Reg(Reg8::A),
            }),
            LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(0),
            }),
            LirLine::from(LirInst::Pop(Reg16::IY)),
            LirLine::from(LirInst::Ret(None)),
        ];
        let mut privs = HashMap::new();
        privs.insert("f".to_string(), vec![(15, 19)]);
        let out = optimize_djnz_2bit_deinterleave_and_hl_cursor(&lines, &privs);
        let has = |inst: LirInst| out.iter().any(|l| l.item == LirItem::Inst(inst.clone()));
        assert!(has(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::HlInd
        }));
        assert!(has(LirInst::Shift8 {
            op: ShiftOp::Rl,
            target: Op8::Reg(Reg8::C)
        }));
        assert!(has(LirInst::Shift8 {
            op: ShiftOp::Rl,
            target: Op8::Reg(Reg8::D)
        }));
        assert!(has(LirInst::Shift8 {
            op: ShiftOp::Rl,
            target: Op8::Reg(Reg8::E)
        }));
        assert!(has(LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Imm(0)
        }));
        assert!(has(LirInst::Ld8 {
            dst: Reg8::E,
            src: Op8::Imm(0)
        }));
        assert!(has(LirInst::LdInd8 {
            reg: IndexReg::IX,
            disp: 44,
            src: Op8::Reg(Reg8::D)
        }));
        assert!(has(LirInst::LdInd8 {
            reg: IndexReg::IX,
            disp: 88,
            src: Op8::Reg(Reg8::E)
        }));
        assert!(!has(LirInst::Alu8 {
            op: AluOp8::Xor,
            src: Op8::Reg(Reg8::A)
        }));
    }

    #[test]
    fn promote_djnz_u8_spills_preserves_writeback_for_hl_walked_post_loop_read() {
        let s10 = SymExpr::SymOffset("__aun_ram".to_string(), 10);
        let s12 = SymExpr::SymOffset("__aun_ram".to_string(), 12);
        let lines = vec![
            LirLine::label("f"),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Imm(4),
            }),
            LirLine::label("f_bb1"),
            LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: s12.clone(),
            }),
            LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::A))),
            LirLine::from(LirInst::StMem8 {
                addr: s12.clone(),
                src: Reg8::A,
            }),
            LirLine::from(LirInst::Djnz("f_bb1".to_string())),
            // Post-loop read of `__aun_ram + 12` via `HL` walk from `__aun_ram + 10`:
            LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: s10,
            }),
            LirLine::from(LirInst::Inc16(Reg16::HL)),
            LirLine::from(LirInst::Inc16(Reg16::HL)),
            LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            }),
            LirLine::from(LirInst::Ret(None)),
        ];
        let mut privs = HashMap::new();
        privs.insert("f".to_string(), vec![(10, 14)]);
        let out = promote_djnz_u8_spills_to_regs(&lines, &privs, &HashSet::new());
        let djnz_pos = out
            .iter()
            .position(|l| matches!(l.item, LirItem::Inst(LirInst::Djnz(_))))
            .unwrap();
        assert!(
            out[(djnz_pos + 1)..].iter().any(|l| l.item
                == LirItem::Inst(LirInst::StMem8 {
                    addr: s12.clone(),
                    src: Reg8::A
                })),
            "promoted slot read via post-loop HL walk must be written back after djnz: {out:?}"
        );
    }
}
