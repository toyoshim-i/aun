//! Hoists private 16-bit loop cursors (`ld hl, (M)` .. `ld (M), hl`) out of
//! single-block `djnz`/`jr cc`/`jp cc` loops so the cursor stays in `HL`.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::collect_fn_spans;
use super::loop_hl::is_regpair_dead_from;
use super::{RuleKind, rule_view};
use crate::lir::{ControlFlow, LirInst, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};

pub(super) fn keep_djnz_cursor_in_hl(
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
        let is_own_priv = |addr: &SymExpr| -> bool {
            let abs = match addr {
                SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
                SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
                    Some(uchiguri_base.wrapping_add(*off as u16))
                }
                _ => None,
            };
            abs.is_some_and(|a| priv_ranges.iter().any(|&(lo, hi)| a >= lo && a < hi))
        };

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
            // First instruction in body must be `ld hl, (M)` for a private RAM slot `M`,
            // and there must be a matching `ld (M), hl` with no subsequent `HL` write before `be`.
            let mut load_i: Option<(usize, SymExpr)> = None;
            let mut store_i: Option<usize> = None;
            let mut body_ok = true;
            for idx in (hdr + 1)..be {
                let is_vol = matches!(
                    lines[idx].annotations.region,
                    Some(crate::lir::LirRegion::VolatileBegin | crate::lir::LirRegion::VolatileEnd)
                );
                if (lines[idx].is_barrier() && !is_vol) || lines[idx].inline_asm {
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
                        if load_i.is_none() {
                            if let LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr,
                            } = inst
                                && is_own_priv(addr)
                            {
                                load_i = Some((idx, addr.clone()));
                                continue;
                            }
                            body_ok = false;
                            break;
                        }
                        let m_sym = &load_i.as_ref().unwrap().1;
                        if store_i.is_none() {
                            if let LirInst::St16Mem {
                                addr,
                                src: Reg16::HL,
                            } = inst
                                && addr == m_sym
                            {
                                store_i = Some(idx);
                                continue;
                            }
                            // Reject any other direct reference to `m_sym` inside the body.
                            let touches_m = match inst {
                                LirInst::Ld16Mem { addr, .. }
                                | LirInst::St16Mem { addr, .. }
                                | LirInst::LdMem8 { addr, .. }
                                | LirInst::StMem8 { addr, .. }
                                | LirInst::Ld16Imm { val: addr, .. } => addr == m_sym,
                                _ => false,
                            };
                            if touches_m {
                                body_ok = false;
                                break;
                            }
                        } else {
                            let eff = inst.effects();
                            if eff.unknown || eff.writes.intersects(hl_mask) {
                                body_ok = false;
                                break;
                            }
                        }
                    }
                }
            }
            let (Some((load_idx, m_sym)), Some(store_idx)) = (load_i, store_i) else {
                continue;
            };
            if !body_ok {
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
            if !is_regpair_dead_from(lines, &kinds, &label_pos, end, &[be + 1], Reg16::HL) {
                continue;
            }
            // Check whether `m_sym` is read anywhere outside `(hdr + 1)..be` after `be`
            // (or in any other block of the function besides the pre-loop store).
            let m_read_after = kinds[(be + 1)..end].iter().any(|k| {
                matches!(
                    k,
                    RuleKind::Inst {
                        inst: LirInst::Ld16Mem { addr, .. }
                            | LirInst::LdMem8 { addr, .. },
                        ..
                    } if addr == &m_sym
                )
            });

            delete_indices.insert(load_idx);
            delete_indices.insert(store_idx);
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

pub(super) enum PostLdirSink {
    Mem(SymExpr),
    Bc,
}

pub(super) type SharedPostLdirMatch = (usize, Vec<(bool, PostLdirSink)>, bool, bool);

/// #869: Checks whether `DE` and all flags are dead from `from_idx` onward, treating
/// `ex de, hl` immediately followed by a full `HL` overwrite (e.g. `ld hl, (m)`) as killing `DE`.
pub(super) fn is_de_and_flags_dead_after_ldir(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
) -> bool {
    use super::index_copy::is_dead_at;
    use crate::lir::FlagSet;
    if is_dead_at(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        RegSet::r16(Reg16::DE),
        FlagSet::ALL,
    ) {
        return true;
    }
    if !is_dead_at(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        RegSet::NONE,
        FlagSet::ALL,
    ) {
        return false;
    }
    let hl_mask = RegSet::r16(Reg16::HL);
    let mut visited: HashSet<(usize, u16)> = HashSet::new();
    let mut work: Vec<(usize, RegSet)> = vec![(from_idx, RegSet::r16(Reg16::DE))];
    while let Some((mut cur, mut rem)) = work.pop() {
        while cur < end {
            if rem == RegSet::NONE {
                break;
            }
            if !visited.insert((cur, rem.bits())) {
                break;
            }
            if visited.len() > 256 {
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment | RuleKind::Label(_) => cur += 1,
                RuleKind::Directive => return false,
                RuleKind::Inst { inst, .. } => {
                    if matches!(inst, LirInst::ExDeHl) {
                        let mut nxt = cur + 1;
                        while nxt < end && matches!(kinds[nxt], RuleKind::EmptyOrComment) {
                            nxt += 1;
                        }
                        if nxt < end
                            && let RuleKind::Inst { inst: ninst, .. } = &kinds[nxt]
                            && !ninst.effects().reads.intersects(hl_mask)
                            && ninst.effects().writes.contains(hl_mask)
                        {
                            break;
                        }
                        return false;
                    }
                    if matches!(
                        inst,
                        LirInst::Call {
                            cond: None,
                            target,
                        } if target.starts_with("__aun_bank_exit_")
                    ) {
                        // `__aun_bank_exit_*` only touches AF/IO/EI, never reads DE or flags.
                        cur += 1;
                        continue;
                    }
                    let eff = inst.effects();
                    if eff.unknown
                        || matches!(
                            eff.flow,
                            ControlFlow::Unknown | ControlFlow::Indirect { .. }
                        )
                        || eff.reads.intersects(rem)
                    {
                        return false;
                    }
                    rem = rem.without(eff.writes);
                    if rem == RegSet::NONE {
                        break;
                    }
                    match inst {
                        LirInst::Ret(None) => {
                            let live_set = lines[cur].annotations.live.as_ref().map(|l| {
                                l.iter().fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r))
                            });
                            if live_set.is_none_or(|ls| ls.intersects(rem)) {
                                return false;
                            }
                            break;
                        }
                        LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                            if let Some(&tp) = label_pos.get(target.as_str()) {
                                work.push((tp, rem));
                                break;
                            }
                            if target.starts_with("__aun_bank_exit_")
                                && lines[cur]
                                    .annotations
                                    .uses
                                    .as_ref()
                                    .or(lines[cur].annotations.live.as_ref())
                                    .is_some_and(|u| {
                                        let us = u
                                            .iter()
                                            .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                                        !us.intersects(rem)
                                    })
                            {
                                break;
                            }
                            return false;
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
                                return false;
                            };
                            work.push((tp, rem));
                            cur += 1;
                        }
                        LirInst::Call { .. } => return false,
                        _ => cur += 1,
                    }
                }
            }
        }
    }
    true
}

/// #869: Finds a `push hl; ex de, hl` pre-`ldir` destination save in the same basic block
/// with no intervening `SP` or `DE` modifications before `ldir_pos`.
pub(super) fn find_pushed_dst_before_ldir(
    kinds: &[RuleKind],
    start: usize,
    ldir_pos: usize,
) -> Option<usize> {
    let de_mask = RegSet::r16(Reg16::DE);
    let mut i = ldir_pos;
    while i > start {
        i -= 1;
        match &kinds[i] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Label(_) | RuleKind::Directive => return None,
            RuleKind::Inst { inst, .. } => {
                let eff = inst.effects();
                if eff.flow != ControlFlow::Next || eff.unknown {
                    return None;
                }
                if matches!(inst, LirInst::ExDeHl) {
                    let mut p = i;
                    while p > start {
                        p -= 1;
                        match &kinds[p] {
                            RuleKind::EmptyOrComment => continue,
                            RuleKind::Inst {
                                inst: LirInst::Push(Reg16::HL),
                                ..
                            } => return Some(p),
                            _ => return None,
                        }
                    }
                    return None;
                }
                if matches!(inst, LirInst::Push(_) | LirInst::Pop(_))
                    || eff.writes.intersects(de_mask)
                {
                    return None;
                }
            }
        }
    }
    None
}

/// #862/#869: Matches `DE = zext(m_w)` followed by 1-2 `ld hl, (m_src|m_dst) | pop hl;
/// add hl, de; <sink>` updates after a 1D `ldir`, where `<sink>` is `ld (m_out), hl` or
/// `ld b, h; ld c, l`.
#[allow(clippy::too_many_arguments)]
pub(super) fn match_shared_post_ldir_sinks(
    kinds: &[RuleKind],
    end: usize,
    start_pos: usize,
    m_w: &SymExpr,
    src_mem: Option<&SymExpr>,
    dst_mem: Option<&SymExpr>,
    has_dst_push: bool,
    a_holds_cnt: bool,
) -> Option<SharedPostLdirMatch> {
    let next_code = |mut q: usize| -> Option<usize> {
        while q < end {
            match &kinds[q] {
                RuleKind::EmptyOrComment => q += 1,
                RuleKind::Inst { .. } => return Some(q),
                _ => return None,
            }
        }
        None
    };
    let mut pos = next_code(start_pos)?;
    let mut touches_a = false;
    let mut has_a_w = a_holds_cnt;
    if let RuleKind::Inst {
        inst: LirInst::LdMem8 { dst: Reg8::A, addr },
        ..
    } = &kinds[pos]
        && addr == m_w
    {
        touches_a = true;
        has_a_w = true;
        pos = next_code(pos + 1)?;
    }
    if !has_a_w {
        return None;
    }
    let i0 = match &kinds[pos] {
        RuleKind::Inst { inst, .. } => inst,
        _ => return None,
    };
    let p1 = next_code(pos + 1)?;
    let i1 = match &kinds[p1] {
        RuleKind::Inst { inst, .. } => inst,
        _ => return None,
    };
    pos = if (matches!(
        i0,
        LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A)
        }
    ) && matches!(
        i1,
        LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Imm(0)
        }
    )) || (matches!(
        i0,
        LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Imm(0)
        }
    ) && matches!(
        i1,
        LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A)
        }
    )) {
        let p2 = next_code(p1 + 1)?;
        if !matches!(
            kinds[p2],
            RuleKind::Inst {
                inst: LirInst::ExDeHl,
                ..
            }
        ) {
            return None;
        }
        p2 + 1
    } else if (matches!(
        i0,
        LirInst::Ld8 {
            dst: Reg8::E,
            src: Op8::Reg(Reg8::A)
        }
    ) && matches!(
        i1,
        LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Imm(0)
        }
    )) || (matches!(
        i0,
        LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Imm(0)
        }
    ) && matches!(
        i1,
        LirInst::Ld8 {
            dst: Reg8::E,
            src: Op8::Reg(Reg8::A)
        }
    )) {
        p1 + 1
    } else {
        return None;
    };

    let mut sinks: Vec<(bool, PostLdirSink)> = Vec::new();
    let mut used_dst_push = false;
    for _ in 0..2 {
        let Some(ld_i) = next_code(pos) else { break };
        let is_src = match &kinds[ld_i] {
            RuleKind::Inst {
                inst:
                    LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    },
                ..
            } => {
                if src_mem == Some(addr) && !sinks.iter().any(|(s, _)| *s) {
                    true
                } else if dst_mem == Some(addr) && !sinks.iter().any(|(s, _)| !*s) {
                    false
                } else {
                    break;
                }
            }
            RuleKind::Inst {
                inst: LirInst::Pop(Reg16::HL),
                ..
            } if has_dst_push && !sinks.iter().any(|(s, _)| !*s) => {
                used_dst_push = true;
                false
            }
            _ => break,
        };
        let Some(add_i) = next_code(ld_i + 1) else {
            break;
        };
        if !matches!(
            kinds[add_i],
            RuleKind::Inst {
                inst: LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE,
                },
                ..
            }
        ) {
            break;
        }
        let Some(st_i) = next_code(add_i + 1) else {
            break;
        };
        match &kinds[st_i] {
            RuleKind::Inst {
                inst:
                    LirInst::St16Mem {
                        addr: out_addr,
                        src: Reg16::HL,
                    },
                ..
            } => {
                sinks.push((is_src, PostLdirSink::Mem(out_addr.clone())));
                pos = st_i + 1;
            }
            RuleKind::Inst {
                inst:
                    LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Reg(Reg8::H),
                    },
                ..
            } => {
                let Some(st2_i) = next_code(st_i + 1) else {
                    break;
                };
                if !matches!(
                    kinds[st2_i],
                    RuleKind::Inst {
                        inst: LirInst::Ld8 {
                            dst: Reg8::C,
                            src: Op8::Reg(Reg8::L),
                        },
                        ..
                    }
                ) {
                    break;
                }
                sinks.push((is_src, PostLdirSink::Bc));
                pos = st2_i + 1;
            }
            _ => break,
        }
    }
    if sinks.is_empty() {
        None
    } else {
        Some((pos, sinks, touches_a, used_dst_push))
    }
}

/// #863: Whole-function demotion of displacement-0 `IX` cursors to `HL`.
///
/// When every in-function `IX` access is `(ix + 0)` / `inc ix` / `dec ix` / `add ix, r16`
/// initialized via `push hl; pop ix`, `ld ix, imm`, or `ld ix, (addr)`, and `HL` never
/// interferes with `IX`'s live ranges (nor is a live `HL` clobbered by any `IX` update),
/// demotes all `IX` operations in the function to `HL` and strips the unused `push ix`/`pop ix`
/// prologue/epilogue. Handles multi-loop functions (e.g. `fill` followed by `trail` sharing a
/// cursor) that single-loop demotion cannot transform one loop at a time.
pub(super) fn demote_whole_fn_disp0_ix_to_hl(lines: &[LirLine]) -> LineBuffer {
    use super::loop_hl::{
        is_non_volatile_barrier, rewrite_ix_loop_inst, strip_unused_index_save_restore,
    };

    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let hl_mask = RegSet::r16(Reg16::HL);
    let ix_mask = RegSet::r16(Reg16::IX);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let len = end - start;
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx - start);
            }
        }

        // Classify every line in `start..end` for IX usage.
        #[derive(Clone)]
        enum IxAction {
            ProloguePush,
            EpiloguePop,
            PushHlOfInit,
            PopIxOfInit,
            Rewrite { new_inst: LirInst, writes_ix: bool },
        }

        let mut actions: Vec<Option<IxAction>> = vec![None; len];
        let mut saw_disp0 = false;
        let mut saw_init = false;
        let mut fn_ok = true;

        // Helper: find previous non-empty index within `start..end` (relative to `start`).
        let prev_code = |from: usize| -> Option<usize> {
            let mut q = from;
            while q > 0 {
                q -= 1;
                if matches!(kinds[start + q], RuleKind::EmptyOrComment) {
                    if is_non_volatile_barrier(&lines[start + q]) {
                        return None;
                    }
                    continue;
                }
                if is_non_volatile_barrier(&lines[start + q]) || lines[start + q].inline_asm {
                    return None;
                }
                return matches!(kinds[start + q], RuleKind::Inst { .. }).then_some(q);
            }
            None
        };
        let next_code = |from: usize| -> Option<usize> {
            let mut q = from + 1;
            while q < len {
                if matches!(kinds[start + q], RuleKind::EmptyOrComment) {
                    if is_non_volatile_barrier(&lines[start + q]) {
                        return None;
                    }
                    q += 1;
                    continue;
                }
                if is_non_volatile_barrier(&lines[start + q]) || lines[start + q].inline_asm {
                    return None;
                }
                return matches!(kinds[start + q], RuleKind::Inst { .. }).then_some(q);
            }
            None
        };

        // Mark prologue `push ix` (must appear right after the function entry label, before
        // any non-push instruction or internal branch target label).
        let mut seen_entry_label = matches!(kinds[start], RuleKind::Label(_));
        let mut seen_non_prologue = false;
        for rel in 1..len {
            let idx = start + rel;
            if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                seen_non_prologue = true;
                continue;
            }
            match &kinds[idx] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Label(_) => {
                    if !seen_entry_label {
                        seen_entry_label = true;
                    } else {
                        seen_non_prologue = true;
                    }
                    continue;
                }
                RuleKind::Directive => {
                    if seen_entry_label {
                        seen_non_prologue = true;
                    }
                    continue;
                }
                RuleKind::Inst { inst, .. } => {
                    let eff = inst.effects();
                    if !seen_non_prologue && matches!(inst, LirInst::Push(Reg16::IX)) {
                        actions[rel] = Some(IxAction::ProloguePush);
                        continue;
                    }
                    if !matches!(inst, LirInst::Push(Reg16::IY)) {
                        seen_non_prologue = true;
                    }
                    if !eff.reads.intersects(ix_mask) && !eff.writes.intersects(ix_mask) {
                        continue;
                    }
                    if matches!(inst, LirInst::Pop(Reg16::IX)) {
                        // Case 1: `push hl; pop ix` init.
                        if let Some(prev_r) = prev_code(rel)
                            && actions[prev_r].is_none()
                            && matches!(
                                kinds[start + prev_r],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            actions[prev_r] = Some(IxAction::PushHlOfInit);
                            actions[rel] = Some(IxAction::PopIxOfInit);
                            saw_init = true;
                            continue;
                        }
                        // Case 2: epilogue `pop ix; [pop iy]; [ei]; ret` or
                        // `pop ix; [pop iy]; jp <tail>` (e.g. `jp __aun_bank_exit_*`, #870).
                        let mut nxt = next_code(rel);
                        if let Some(nr) = nxt
                            && matches!(
                                kinds[start + nr],
                                RuleKind::Inst {
                                    inst: LirInst::Pop(Reg16::IY),
                                    ..
                                }
                            )
                        {
                            nxt = next_code(nr);
                        }
                        if let Some(nr) = nxt
                            && matches!(
                                kinds[start + nr],
                                RuleKind::Inst {
                                    inst: LirInst::Ei,
                                    ..
                                }
                            )
                        {
                            nxt = next_code(nr);
                        }
                        if let Some(nr) = nxt
                            && matches!(
                                kinds[start + nr],
                                RuleKind::Inst {
                                    inst: LirInst::Ret(None) | LirInst::Jp { cond: None, .. },
                                    ..
                                }
                            )
                        {
                            actions[rel] = Some(IxAction::EpiloguePop);
                            continue;
                        }
                        fn_ok = false;
                        break;
                    }
                    if let LirInst::Ld16Imm {
                        dst: Reg16::IX,
                        val,
                    } = inst
                    {
                        actions[rel] = Some(IxAction::Rewrite {
                            new_inst: LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val: val.clone(),
                            },
                            writes_ix: true,
                        });
                        saw_init = true;
                        continue;
                    }
                    if let LirInst::Ld16Mem {
                        dst: Reg16::IX,
                        addr,
                    } = inst
                    {
                        actions[rel] = Some(IxAction::Rewrite {
                            new_inst: LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr: addr.clone(),
                            },
                            writes_ix: true,
                        });
                        saw_init = true;
                        continue;
                    }
                    if let Some((new_inst, disp_opt)) = rewrite_ix_loop_inst(inst)
                        && matches!(disp_opt, None | Some(0))
                    {
                        if disp_opt == Some(0) {
                            saw_disp0 = true;
                        }
                        actions[rel] = Some(IxAction::Rewrite {
                            new_inst,
                            writes_ix: eff.writes.intersects(ix_mask),
                        });
                        continue;
                    }
                    fn_ok = false;
                    break;
                }
            }
        }

        if !fn_ok || !saw_disp0 || !saw_init {
            for line in &lines[start..end] {
                out.push(line.clone());
            }
            continue;
        }

        // Backward liveness fixpoint for `ix_live` and `hl_live`.
        let mut ix_in = vec![false; len + 1];
        let mut ix_out = vec![false; len];
        let mut hl_in = vec![false; len + 1];
        let mut hl_out = vec![false; len];

        let mut changed = true;
        while changed {
            changed = false;
            for rel in (0..len).rev() {
                let idx = start + rel;
                let (i_out, h_out) =
                    match &kinds[idx] {
                        RuleKind::Inst { inst, .. } => match inst {
                            LirInst::Ret(None) => (
                                false,
                                lines[idx].annotations.live.as_ref().is_none_or(|l| {
                                    l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                }),
                            ),
                            LirInst::Ret(Some(_)) => {
                                let ret_hl = lines[idx].annotations.live.as_ref().is_none_or(|l| {
                                    l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                                (ix_in[rel + 1], hl_in[rel + 1] || ret_hl)
                            }
                            LirInst::Jp { cond: None, target }
                            | LirInst::Jr { cond: None, target } => {
                                if let Some(&tp) = label_pos.get(target.as_str()) {
                                    (ix_in[tp], hl_in[tp])
                                } else {
                                    // External tail jump: conservatively assume IX dead (callee-saved)
                                    // unless unknown, and check `@uses` for HL.
                                    (
                                        false,
                                        lines[idx].annotations.uses.as_ref().is_none_or(|u| {
                                            u.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                        }),
                                    )
                                }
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
                                if let Some(&tp) = label_pos.get(target.as_str()) {
                                    (ix_in[rel + 1] || ix_in[tp], hl_in[rel + 1] || hl_in[tp])
                                } else {
                                    (true, true)
                                }
                            }
                            _ => {
                                let eff = inst.effects();
                                if matches!(
                                    eff.flow,
                                    ControlFlow::Unknown | ControlFlow::Indirect { .. }
                                ) {
                                    (true, true)
                                } else {
                                    (ix_in[rel + 1], hl_in[rel + 1])
                                }
                            }
                        },
                        _ => (ix_in[rel + 1], hl_in[rel + 1]),
                    };

                let (i_in, h_in) = match &actions[rel] {
                    Some(IxAction::ProloguePush) => (i_out, h_out),
                    Some(IxAction::EpiloguePop) => (false, h_out),
                    Some(IxAction::PushHlOfInit) => (i_out, h_out),
                    Some(IxAction::PopIxOfInit) => (false, h_out),
                    Some(IxAction::Rewrite { .. }) => {
                        let is_pure_def = matches!(
                            kinds[idx],
                            RuleKind::Inst {
                                inst: LirInst::Ld16Imm { .. } | LirInst::Ld16Mem { .. },
                                ..
                            }
                        );
                        let new_i = !is_pure_def;
                        (new_i, h_out)
                    }
                    None => {
                        if is_non_volatile_barrier(&lines[idx])
                            || lines[idx].inline_asm
                            || matches!(kinds[idx], RuleKind::Directive)
                        {
                            (true, true)
                        } else if let RuleKind::Inst { inst, .. } = &kinds[idx] {
                            match inst {
                                LirInst::Call { .. } => {
                                    let uses_hl =
                                        lines[idx].annotations.uses.as_ref().is_none_or(|u| {
                                            u.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                        });
                                    (i_out, h_out || uses_hl)
                                }
                                _ => {
                                    let eff = inst.effects();
                                    let reads_hl = eff.reads.intersects(hl_mask);
                                    let writes_full_hl = eff.writes.contains(hl_mask);
                                    (i_out, (h_out && !writes_full_hl) || reads_hl)
                                }
                            }
                        } else {
                            (i_out, h_out)
                        }
                    }
                };

                if i_out != ix_out[rel]
                    || h_out != hl_out[rel]
                    || i_in != ix_in[rel]
                    || h_in != hl_in[rel]
                {
                    ix_out[rel] = i_out;
                    hl_out[rel] = h_out;
                    ix_in[rel] = i_in;
                    hl_in[rel] = h_in;
                    changed = true;
                }
            }
        }

        // Verify soundness:
        // 1. IX must not be live at function entry (rejects `__ix` ABI params).
        let mut safe = !ix_in[0];
        if safe {
            for rel in 1..len {
                let idx = start + rel;
                // 2. While IX is live, no non-rewritten instruction may clobber HL or be a barrier/call.
                if ix_out[rel] && actions[rel].is_none() {
                    if is_non_volatile_barrier(&lines[idx])
                        || lines[idx].inline_asm
                        || matches!(kinds[idx], RuleKind::Directive)
                    {
                        safe = false;
                        break;
                    }
                    if let RuleKind::Inst { inst, .. } = &kinds[idx] {
                        let eff = inst.effects();
                        if matches!(inst, LirInst::Call { .. })
                            || eff.unknown
                            || !matches!(eff.flow, ControlFlow::Next | ControlFlow::Branch { .. })
                            || eff.writes.intersects(hl_mask)
                        {
                            safe = false;
                            break;
                        }
                    }
                }
                // 3. Rewritten IX-writing instructions must not clobber a live HL.
                if let Some(IxAction::Rewrite {
                    writes_ix: true, ..
                }) = &actions[rel]
                    && hl_out[rel]
                {
                    safe = false;
                    break;
                }
            }
        }

        if !safe {
            for line in &lines[start..end] {
                out.push(line.clone());
            }
            continue;
        }

        let mut fn_lines: Vec<LirLine> = Vec::with_capacity(len);
        for (rel, act) in actions.into_iter().enumerate() {
            match act {
                Some(IxAction::PushHlOfInit | IxAction::PopIxOfInit) => {}
                Some(IxAction::Rewrite { new_inst, .. }) => {
                    fn_lines.push(LirLine::from(new_inst));
                }
                _ => fn_lines.push(lines[start + rel].clone()),
            }
        }
        strip_unused_index_save_restore(&mut fn_lines, Reg16::IX, &|t, _| {
            t.starts_with("__aun_bank_")
        });
        for line in fn_lines {
            out.push(line);
        }
    }

    out
}

/// #885: Lowers 2D `djnz` `LDIR` loops (`hdr: push bc; ld b, 0x00; ldir; ...; pop bc; djnz hdr`)
/// into `#873`'s hoisted computed-entry 8x `ldi` + `jp pe` Duff's device slide (16 T/byte instead
/// of 21 T/byte), running *after* `keep_2d_ldir_ptrs_in_hl_de` (#859) and `reuse_post_ldir_ptrs`
/// (#869) so both pointer-reuse passes remain intact.
///
/// Break-even gating (#885 reopen):
/// - Non-hoisted / outer-loop `ldir` (e.g. `gfx_blit_mask_alu_bb22`'s `1..=15` runs) is NOT
///   lowered to the 131 T `IY` Duff's device (break-even requires `n >= 28` bytes).
/// - Dynamic-width `u8` 2D `djnz` `LDIR` (e.g. `copy_rect_2d_ldir` on narrow `w = 2..4` rects)
///   is only lowered when an explicit `#[unroll]` hint is present on a loop in the function,
///   avoiding narrow-rect regressions (`w < 5`) and code-size bloat on plain `#[hot]` functions.
///
/// Respects `target.reserved_regs` (`IY`) and preserves `IY` with `push iy / pop iy` whenever any
/// transitive caller in `program` uses `IY` and the function itself does not already save `IY`.
pub(crate) fn expand_hot_ldir_to_ldi8(
    asm: crate::lir::LirEmission,
    program: &aun_ir::IrProgram,
    analysis: &crate::analysis::ProgramAnalysis,
) -> crate::lir::LirEmission {
    use crate::lir::{AluOp8, Cond, FlagSet, LirEmission, LirItem, LirRegion};

    if program
        .target
        .as_ref()
        .is_some_and(|t| t.reserved_regs.iter().any(|r| r.eq_ignore_ascii_case("iy")))
    {
        return asm;
    }

    let mut hot_fn_ids: HashMap<String, usize> = HashMap::new();
    for (idx, f) in program.functions.iter().enumerate() {
        if f.unroll_hints.values().any(|&p| p > 0) {
            hot_fn_ids.insert(crate::analysis::z80_sym(&f.name), idx);
        }
    }
    if hot_fn_ids.is_empty() {
        return asm;
    }

    // Build reverse call graph to detect whether any transitive caller holds a live `IY`.
    let n_fns = program.functions.len();
    let mut callers: Vec<Vec<usize>> = vec![Vec::new(); n_fns];
    let mut any_indirect_caller_uses_iy = false;
    for (caller_idx, f) in program.functions.iter().enumerate() {
        let caller_uses_iy = analysis
            .fns
            .get(caller_idx)
            .is_some_and(crate::analysis::FnAnalysis::uses_iy);
        for bb in &f.blocks {
            for inst in &bb.insts {
                match inst {
                    aun_ir::IrInst::Call { func: callee, .. } => {
                        if let Some(ci) = usize::try_from(*callee).ok().filter(|&c| c < n_fns) {
                            callers[ci].push(caller_idx);
                        }
                    }
                    aun_ir::IrInst::CallIndirect { .. } => {
                        if caller_uses_iy {
                            any_indirect_caller_uses_iy = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    let ancestor_uses_iy = |target_idx: usize| -> bool {
        if any_indirect_caller_uses_iy {
            return true;
        }
        let mut visited = vec![false; n_fns];
        let mut stack = vec![target_idx];
        visited[target_idx] = true;
        while let Some(cur) = stack.pop() {
            for &c in &callers[cur] {
                if !visited[c] {
                    if analysis
                        .fns
                        .get(c)
                        .is_some_and(crate::analysis::FnAnalysis::uses_iy)
                    {
                        return true;
                    }
                    visited[c] = true;
                    stack.push(c);
                }
            }
        }
        false
    };

    let lines: Vec<LirLine> = asm.lines().to_vec();
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let spans = collect_fn_spans(&lines, &kinds);

    let is_ldir_line = |l: &LirLine| -> bool {
        match &l.item {
            LirItem::Inst(LirInst::Ldir) => true,
            LirItem::Inst(LirInst::Raw(s)) => s.trim().eq_ignore_ascii_case("ldir"),
            _ => false,
        }
    };

    // Expand an `ldir` index to include a tightly wrapping `AsmBegin .. AsmEnd` pair if present.
    let ldir_replace_span = |idx: usize, start: usize, end: usize| -> (usize, usize) {
        let mut s = idx;
        let mut e = idx + 1;
        let mut p = idx;
        let mut found_begin = None;
        while p > start {
            p -= 1;
            match &lines[p].item {
                LirItem::Blank | LirItem::Comment(_) => {}
                LirItem::Region(LirRegion::AsmBegin) => {
                    found_begin = Some(p);
                    break;
                }
                _ => break,
            }
        }
        let mut q = idx + 1;
        let mut found_end = None;
        while q < end {
            match &lines[q].item {
                LirItem::Blank | LirItem::Comment(_) => q += 1,
                LirItem::Region(LirRegion::AsmEnd) => {
                    found_end = Some(q + 1);
                    break;
                }
                _ => break,
            }
        }
        if let (Some(bs), Some(be)) = (found_begin, found_end) {
            s = bs;
            e = be;
        }
        (s, e)
    };

    let emit_iy_setup = |em: &mut LirEmission, lbl: &str, preserve_af: bool| {
        if preserve_af {
            em.emit_instruction(LirInst::Push(Reg16::AF)).unwrap();
        }
        em.emit_instruction(LirInst::Push(Reg16::DE)).unwrap();
        em.emit_instruction(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(Reg8::C),
        })
        .unwrap();
        em.emit_instruction(LirInst::Neg).unwrap();
        em.emit_instruction(LirInst::Alu8 {
            op: AluOp8::And,
            src: Op8::Imm(7),
        })
        .unwrap();
        em.emit_instruction(LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Reg(Reg8::A),
        })
        .unwrap();
        em.emit_instruction(LirInst::Ld8 {
            dst: Reg8::E,
            src: Op8::Reg(Reg8::A),
        })
        .unwrap();
        em.emit_instruction(LirInst::Ld8 {
            dst: Reg8::D,
            src: Op8::Imm(0),
        })
        .unwrap();
        em.emit_instruction(LirInst::Ld16Imm {
            dst: Reg16::IY,
            val: SymExpr::Sym(lbl.to_string()),
        })
        .unwrap();
        em.emit_instruction(LirInst::Add16 {
            dst: Reg16::IY,
            src: Reg16::DE,
        })
        .unwrap();
        em.emit_instruction(LirInst::Pop(Reg16::DE)).unwrap();
        if preserve_af {
            em.emit_instruction(LirInst::Pop(Reg16::AF)).unwrap();
        }
    };

    let emit_ldi8_body = |em: &mut LirEmission, lbl: &str| {
        em.emit_region(LirRegion::AsmBegin).unwrap();
        em.emit_instruction(LirInst::JpInd(Reg16::IY)).unwrap();
        em.emit_item(LirItem::Label(lbl.to_string())).unwrap();
        for _ in 0..8 {
            em.emit_instruction(LirInst::Raw("ldi".into())).unwrap();
        }
        em.emit_instruction(LirInst::Jp {
            cond: Some(Cond::PE),
            target: lbl.to_string(),
        })
        .unwrap();
        em.emit_region(LirRegion::AsmEnd).unwrap();
    };

    let iy_mask = RegSet::r16(Reg16::IY);
    let mut uid: usize = 0;
    let mut all_edits: Vec<(usize, usize, Vec<LirLine>)> = Vec::new();
    let mut any_changed = false;

    for &(start, end) in &spans {
        let LirItem::Label(ref fn_name) = lines[start].item else {
            continue;
        };
        let Some(&fn_idx) = hot_fn_ids.get(fn_name) else {
            continue;
        };
        let fn_saves_iy = analysis
            .fns
            .get(fn_idx)
            .is_some_and(crate::analysis::FnAnalysis::uses_iy);
        let save_iy = !fn_saves_iy && ancestor_uses_iy(fn_idx);
        let fn_uses_iy_in_lir = lines[start..end].iter().any(|l| match &l.item {
            LirItem::Inst(LirInst::Raw(s)) => s.to_ascii_lowercase().contains("iy"),
            LirItem::Inst(inst) => {
                let eff = inst.effects();
                eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask)
            }
            _ => false,
        });

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // 2D `djnz` `LDIR` loop (`hdr: push bc; ld b, 0x00; ldir; ...; pop bc; djnz hdr`).
        for be in start..end {
            let RuleKind::Inst {
                inst: LirInst::Djnz(ref hdr_lbl),
                ..
            } = kinds[be]
            else {
                continue;
            };
            let Some(&hdr) = label_pos.get(hdr_lbl.as_str()) else {
                continue;
            };
            if hdr < start || hdr >= be {
                continue;
            }
            // Require single fallthrough entry into `hdr`: no other branch targets `hdr_lbl`,
            // and the preceding real instruction is not an unconditional jump/return.
            let mut other_target = false;
            for (k, line) in lines.iter().enumerate().take(end).skip(start) {
                if k == be {
                    continue;
                }
                if let LirItem::Inst(inst) = &line.item
                    && let ControlFlow::Branch { target, .. } = inst.effects().flow
                    && target == hdr_lbl
                {
                    other_target = true;
                    break;
                }
            }
            if other_target {
                continue;
            }
            let mut prev_real = None;
            let mut p = hdr;
            while p > start {
                p -= 1;
                if let LirItem::Inst(inst) = &lines[p].item {
                    prev_real = Some(inst);
                    break;
                }
            }
            if prev_real.is_some_and(|inst| {
                matches!(
                    inst.effects().flow,
                    ControlFlow::Branch {
                        conditional: false,
                        ..
                    } | ControlFlow::Return { conditional: false }
                        | ControlFlow::Indirect { .. }
                )
            }) {
                continue;
            }

            // Locate the single `ldir` inside `(hdr + 1)..be`.
            let mut ldir_indices = Vec::new();
            for (k, line) in lines.iter().enumerate().take(be).skip(hdr + 1) {
                if is_ldir_line(line) {
                    ldir_indices.push(k);
                }
            }
            if ldir_indices.len() != 1 {
                continue;
            }
            let ldir_idx = ldir_indices[0];
            let (ls, le) = ldir_replace_span(ldir_idx, hdr + 1, be);

            // Check `(hdr + 1)..ls` only contains `push bc` (once) and `ld b, 0x00` (once).
            let mut saw_push_bc = false;
            let mut saw_ld_b_0 = false;
            let mut prefix_ok = true;
            for line in lines.iter().take(ls).skip(hdr + 1) {
                match &line.item {
                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {}
                    LirItem::Inst(LirInst::Push(Reg16::BC)) if !saw_push_bc => {
                        saw_push_bc = true;
                    }
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Imm(0),
                    }) if !saw_ld_b_0 => {
                        saw_ld_b_0 = true;
                    }
                    _ => {
                        prefix_ok = false;
                        break;
                    }
                }
            }
            if !prefix_ok || !saw_push_bc || !saw_ld_b_0 {
                continue;
            }

            // Check `le..be`: must have `pop bc` matching `push bc`, no `C` write after `pop bc`,
            // no `IY` reads/writes, no calls/returns/indirect jumps/exx, and no branches leaving
            // `hdr..=be`.
            let mut saw_pop_bc = false;
            let mut body_ok = true;
            for line in lines.iter().take(be).skip(le) {
                if line.inline_asm {
                    body_ok = false;
                    break;
                }
                match &line.item {
                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {}
                    LirItem::Label(_) => {
                        body_ok = false;
                        break;
                    }
                    LirItem::Inst(inst) => {
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Ret(_)
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::JpInd(_)
                                | LirInst::Exx
                        ) {
                            body_ok = false;
                            break;
                        }
                        let eff = inst.effects();
                        if let ControlFlow::Branch { target, .. } = eff.flow
                            && label_pos.get(target).is_none_or(|&t| t < hdr || t > be)
                        {
                            body_ok = false;
                            break;
                        }
                        if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                            body_ok = false;
                            break;
                        }
                        if matches!(inst, LirInst::Pop(Reg16::BC)) && !saw_pop_bc {
                            saw_pop_bc = true;
                            continue;
                        }
                        if saw_pop_bc && eff.writes.intersects(RegSet::r8(Reg8::C)) {
                            body_ok = false;
                            break;
                        }
                    }
                    _ => {
                        body_ok = false;
                        break;
                    }
                }
            }
            if !body_ok || !saw_pop_bc {
                continue;
            }

            if fn_uses_iy_in_lir
                && !super::index_copy::is_dead_at(
                    &lines,
                    &kinds,
                    end,
                    &label_pos,
                    be + 1,
                    iy_mask,
                    FlagSet::NONE,
                )
            {
                continue;
            }

            let af_dead = super::index_copy::is_dead_at(
                &lines,
                &kinds,
                end,
                &label_pos,
                hdr + 1,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            );
            let lbl = format!("__aun_ldi8_2d_{fn_idx}_{uid}");
            uid += 1;

            let mut pre_em = LirEmission::new();
            if save_iy {
                pre_em.emit_instruction(LirInst::Push(Reg16::IY)).unwrap();
            }
            emit_iy_setup(&mut pre_em, &lbl, !af_dead);
            all_edits.push((hdr, hdr, pre_em.into_lines()));

            let mut body_em = LirEmission::new();
            emit_ldi8_body(&mut body_em, &lbl);
            all_edits.push((ls, le, body_em.into_lines()));

            if save_iy {
                let mut post_em = LirEmission::new();
                post_em.emit_instruction(LirInst::Pop(Reg16::IY)).unwrap();
                all_edits.push((be + 1, be + 1, post_em.into_lines()));
            }

            any_changed = true;
        }
    }

    if !any_changed {
        return asm;
    }

    all_edits.sort_by_key(|(s, e, _)| (*s, *e));
    let mut new_lines = Vec::with_capacity(lines.len() + 32);
    let mut cursor = 0usize;
    for (s, e, repl) in all_edits {
        new_lines.extend_from_slice(&lines[cursor..s]);
        new_lines.extend(repl);
        cursor = e;
    }
    new_lines.extend_from_slice(&lines[cursor..]);
    LirEmission::from_lines(new_lines)
}

/// #889 Part 2: When a function defines an invariant private byte `m2 = m1 + 1` via
/// `ld a, (m1); inc a; ld (m2), a` (with neither `m1` nor `m2` modified afterward and no
/// intervening calls), fold reloads of `m2` into `C` while `C` already holds `(m1)`
/// (`ld a, (m2); ld c, a` or `inc hl` x k; `ld a, (hl); ld c, a`) into `inc c`.
pub(super) fn fold_port_plus_one_reload_to_inc_c(lines: &[LirLine]) -> LineBuffer {
    use super::index_copy::is_dead_at;
    use crate::lir::{FlagSet, LirItem};

    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let inc_flags = FlagSet::S | FlagSet::Z | FlagSet::H | FlagSet::PV | FlagSet::N;

    let aun_ram_off = |sym: &SymExpr| -> Option<i32> {
        match sym {
            SymExpr::Sym(s) if s == "__aun_ram" => Some(0),
            SymExpr::SymOffset(s, off) if s == "__aun_ram" => Some(i32::from(*off)),
            _ => None,
        }
    };

    for (fn_s, fn_e) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut cand: Option<(usize, i32, i32)> = None;
        for idx in fn_s..fn_e.saturating_sub(2) {
            if lines[idx].inline_asm || lines[idx + 1].inline_asm || lines[idx + 2].inline_asm {
                continue;
            }
            if let LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: m1,
            }) = &lines[idx].item
                && let Some(off1) = aun_ram_off(m1)
                && matches!(
                    &lines[idx + 1].item,
                    LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A)))
                )
                && let LirItem::Inst(LirInst::StMem8 {
                    addr: m2,
                    src: Reg8::A,
                }) = &lines[idx + 2].item
                && let Some(off2) = aun_ram_off(m2)
                && off1 != off2
            {
                cand = Some((idx + 2, off1, off2));
                break;
            }
        }

        let Some((def_idx, off1, off2)) = cand else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };

        let mut valid = true;
        let mut hl_is_ram = false;
        for (k, line) in lines.iter().enumerate().take(fn_e).skip(fn_s) {
            match &line.item {
                LirItem::Label(_) => hl_is_ram = false,
                LirItem::Inst(inst) => {
                    if let LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val,
                    } = inst
                    {
                        hl_is_ram = aun_ram_off(val).is_some();
                    } else if inst.effects().writes.intersects(RegSet::r16(Reg16::HL))
                        && !matches!(inst, LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL))
                    {
                        hl_is_ram = false;
                    }
                    if k > def_idx && matches!(inst, LirInst::Call { .. }) {
                        valid = false;
                        break;
                    }
                    if k > def_idx && hl_is_ram && matches!(inst, LirInst::StHlInd8 { .. }) {
                        valid = false;
                        break;
                    }
                    match inst {
                        LirInst::StMem8 { addr, .. } => {
                            if let Some(o) = aun_ram_off(addr)
                                && ((o == off2 && k != def_idx) || (o == off1 && k > def_idx))
                            {
                                valid = false;
                                break;
                            }
                        }
                        LirInst::St16Mem { addr, .. } => {
                            if let Some(o) = aun_ram_off(addr)
                                && (o == off2
                                    || o + 1 == off2
                                    || (k > def_idx && (o == off1 || o + 1 == off1)))
                            {
                                valid = false;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
        }
        if !valid {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        }

        let mut i = fn_s;
        let mut hl_off: Option<i32> = None;
        let mut c_holds_m1 = false;
        while i < fn_e {
            if i <= def_idx {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            if lines[i].inline_asm || lines[i].is_barrier() {
                hl_off = None;
                c_holds_m1 = false;
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            match &lines[i].item {
                LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => {
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                LirItem::Label(_) => {
                    hl_off = None;
                    c_holds_m1 = false;
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
                LirItem::Inst(_) => {}
                _ => {
                    hl_off = None;
                    c_holds_m1 = false;
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
            }

            if c_holds_m1
                && i + 1 < fn_e
                && !lines[i + 1].inline_asm
                && !lines[i + 1].is_barrier()
                && let LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) = &lines[i].item
                && aun_ram_off(addr) == Some(off2)
                && matches!(
                    &lines[i + 1].item,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A)
                    })
                )
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i + 2,
                    RegSet::r8(Reg8::A),
                    inc_flags,
                )
            {
                out.push(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::C))));
                c_holds_m1 = false;
                i += 2;
                continue;
            }

            if c_holds_m1 && let Some(base_off) = hl_off {
                let mut scan = i;
                let mut inc_cnt = 0i32;
                while scan < fn_e
                    && !lines[scan].inline_asm
                    && !lines[scan].is_barrier()
                    && matches!(&lines[scan].item, LirItem::Inst(LirInst::Inc16(Reg16::HL)))
                {
                    inc_cnt += 1;
                    scan += 1;
                }
                if base_off + inc_cnt == off2
                    && scan + 1 < fn_e
                    && !lines[scan].inline_asm
                    && !lines[scan].is_barrier()
                    && !lines[scan + 1].inline_asm
                    && !lines[scan + 1].is_barrier()
                    && matches!(
                        &lines[scan].item,
                        LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::HlInd
                        })
                    )
                    && matches!(
                        &lines[scan + 1].item,
                        LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::C,
                            src: Op8::Reg(Reg8::A)
                        })
                    )
                {
                    let dead_regs = if inc_cnt > 0 {
                        RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL)
                    } else {
                        RegSet::r8(Reg8::A)
                    };
                    if is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        scan + 2,
                        dead_regs,
                        inc_flags,
                    ) {
                        out.push(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::C))));
                        c_holds_m1 = false;
                        i = scan + 2;
                        continue;
                    }
                }
            }

            if let LirItem::Inst(inst) = &lines[i].item {
                let eff = inst.effects();
                match inst {
                    LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val,
                    } => {
                        hl_off = aun_ram_off(val);
                    }
                    LirInst::Inc16(Reg16::HL) => {
                        hl_off = hl_off.map(|o| o + 1);
                    }
                    LirInst::Dec16(Reg16::HL) => {
                        hl_off = hl_off.map(|o| o - 1);
                    }
                    _ if eff.writes.intersects(RegSet::r16(Reg16::HL)) => {
                        hl_off = None;
                    }
                    _ => {}
                }
                match inst {
                    LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::HlInd,
                    } if hl_off == Some(off1) => {
                        c_holds_m1 = true;
                    }
                    _ if eff.writes.intersects(RegSet::r8(Reg8::C)) => {
                        c_holds_m1 = false;
                    }
                    _ => {}
                }
                if !matches!(eff.flow, ControlFlow::Next) {
                    hl_off = None;
                    c_holds_m1 = false;
                }
            }
            out.push(lines[i].clone());
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::fold_port_plus_one_reload_to_inc_c;
    use crate::lir::{LirLine, format_zilog_lir};
    use crate::peephole::loop_ldir::reuse_post_ldir_ptrs;

    #[test]
    fn issue889_fold_port_plus_one_reload_to_inc_c_and_2byte_ix_to_hl() {
        let asm_port = "\
kanji_draw:
    ld a, (__aun_ram + 1121)
    inc a
    ld (__aun_ram + 1123), a
kanji_draw_bb37:
    ld hl, __aun_ram + 1121
    ld c, (hl)
    inc hl
    ld a, (hl)
    out (c), a
    in a, (c)
    ld b, a
    ld a, (__aun_ram + 1123)
    ld c, a
    in a, (c)
    ld e, a
kanji_draw_bb40:
    ld a, c
    ld hl, __aun_ram + 1121
    ld c, (hl)
    out (c), a
    in a, (c)
    ld d, a
    or b
    ld b, a
    inc hl
    inc hl
    ld a, (hl)
    ld c, a
    in a, (c)
    ret ; @live=a
";
        let lines: Vec<LirLine> = asm_port.lines().map(LirLine::from).collect();
        let out = fold_port_plus_one_reload_to_inc_c(&lines);
        let got = format_zilog_lir(&out.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
        assert_eq!(
            got.matches("inc c").count(),
            2,
            "issue #889: both bb37 and bb40 port+1 reloads must fold to `inc c`:\n{got}"
        );
        assert!(
            !got.contains("ld a, (__aun_ram + 1123)"),
            "issue #889: bb37 RAM reload of port_hi must be eliminated:\n{got}"
        );

        let asm_ix = "\
kanji_clear:
    ld hl, (__aun_ram + 1119)
    ld a, h
    add a, 0xC0
    ld h, a
    push hl
    pop ix
    ld a, (__aun_ram + 1110)
    ld b, a
    or a
    jr z, kanji_clear_bb35
    ld de, 0x0050
kanji_clear_bb33:
; @aun:volatile_begin
    ld (ix + 0), 0xFF
; @aun:volatile_end
; @aun:volatile_begin
    ld (ix + 1), 0xFF
; @aun:volatile_end
    add ix, de
    djnz kanji_clear_bb33
kanji_clear_bb35:
    ret ; @live=
";
        let lines2: Vec<LirLine> = asm_ix.lines().map(LirLine::from).collect();
        let out2 = super::super::loop_hl::demote_single_field_ix_loop_to_biased_hl(&lines2);
        let got2 = format_zilog_lir(&out2.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
        assert!(
            got2.contains("ld de, 0x004F")
                && got2.contains("ld (hl), 0xFF\n    inc hl")
                && got2.contains("add hl, de")
                && !got2.contains("push hl")
                && !got2.contains("add ix, de"),
            "issue #889: 2-byte strided volatile IX clear must demote to HL with stride 0x004F:\n{got2}"
        );
    }

    #[test]
    fn issue869_reuse_post_ldir_ptrs_with_stack_pushed_dst() {
        let asm = "\
gfx_blit_mask_alu:
gfx_blit_mask_alu_bb22:
    ld hl, (__aun_ram + 43)
    add hl, de
    push hl
    ex de, hl
    ld a, (__aun_ram + 45)
    ld c, a
    ld b, 0x00
    ld hl, (__aun_ram + 46)
; @aun:asm_begin
    ldir
; @aun:asm_end
    ld a, (__aun_ram + 45)
    ld l, a
    ld h, 0x00
    ex de, hl
    pop hl
    add hl, de
    ld (__aun_ram + 43), hl
    ld hl, (__aun_ram + 46)
    add hl, de
    ld b, h
    ld c, l
    jr gfx_blit_mask_alu_bb22
gfx_blit_mask_alu_bb7:
    jp __aun_bank_exit_HighWindow_ei_d0 ; @uses=b @live=b
";
        let mut lines: Vec<LirLine> = asm.lines().map(LirLine::from).collect();
        // Insert the real bb22 loop header that branches to bb7 (leaving D live into bb7).
        let hdr_lines: Vec<LirLine> = "\
    ld h, b
    ld l, c
    ld e, (hl)
    ld a, e
    and 0x0F
    ld (__aun_ram + 45), a
    jp z, gfx_blit_mask_alu_bb7
    ld d, 0x00
"
        .lines()
        .map(LirLine::from)
        .collect();
        lines.splice(2..2, hdr_lines);
        let out = reuse_post_ldir_ptrs(&lines);
        let got = format_zilog_lir(&out.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
        assert!(
            !got.contains("push hl") && !got.contains("pop hl"),
            "issue #869: push hl / pop hl around ldir must be eliminated:\n{got}"
        );
        assert!(
            got.contains("ld (__aun_ram + 43), de") && got.contains("ld b, h\n    ld c, l"),
            "issue #869: must reuse post-ldir DE and HL directly:\n{got}"
        );
    }

    #[test]
    fn issue869_reuse_post_ldir_ptrs_through_unfused_bank_exit_call() {
        let asm = "\
gfx_blit_mask_alu:
gfx_blit_mask_alu_bb22:
    ld h, b
    ld l, c
    ld e, (hl)
    ld a, e
    and 0x0F
    ld (__aun_ram + 45), a
    jp z, gfx_blit_mask_alu_bb7
    inc hl
    ld (__aun_ram + 46), hl
    ld a, e
    rlca
    rlca
    rlca
    rlca
    and 0x0F
    add a, 0x48
    ld l, a
    ld h, 0x00
    ex de, hl
    ld hl, (__aun_ram + 43)
    add hl, de
    push hl
    ex de, hl
    ld a, (__aun_ram + 45)
    ld c, a
    ld b, 0x00
    ld hl, (__aun_ram + 46)
; @aun:asm_begin
    ldir
; @aun:asm_end
    ld a, (__aun_ram + 45)
    ld l, a
    ld h, 0x00
    ex de, hl
    pop hl
    add hl, de
    ld (__aun_ram + 43), hl
    ld hl, (__aun_ram + 46)
    add hl, de
    ld b, h
    ld c, l
    jr gfx_blit_mask_alu_bb22
gfx_blit_mask_alu_bb7:
    call __aun_bank_exit_HighWindow_ei_d0
    ret ; @live=b
";
        let lines: Vec<LirLine> = asm.lines().map(LirLine::from).collect();
        let out = reuse_post_ldir_ptrs(&lines);
        let got = format_zilog_lir(&out.iter().map(|l| l.item.clone()).collect::<Vec<_>>());
        assert!(
            !got.contains("push hl") && !got.contains("pop hl"),
            "issue #869: producer `ld (__aun_ram + 46), hl` before `ld hl, (__aun_ram + 46)` must not invalidate src_mem:\n{got}"
        );
        assert!(
            got.contains("ld (__aun_ram + 43), de") && got.contains("ld b, h\n    ld c, l"),
            "issue #869: must reuse post-ldir DE and HL directly:\n{got}"
        );
    }
}
