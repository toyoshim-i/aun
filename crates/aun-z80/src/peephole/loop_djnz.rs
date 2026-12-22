//! Hoists private 16-bit loop cursors (`ld hl, (M)` .. `ld (M), hl`) out of
//! single-block `djnz`/`jr cc`/`jp cc` loops so the cursor stays in `HL`.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::collect_fn_spans;
use super::loop_hl::is_regpair_dead_from;
use super::{RuleKind, rule_view};
use crate::lir::{LirInst, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};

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

pub(super) type SharedPostLdirMatch = (usize, Vec<(bool, PostLdirSink)>, bool);

/// #862: Matches `DE = zext(m_w)` followed by 1-2 `ld hl, (m_src|m_dst); add hl, de; <sink>`
/// updates after a 1D `ldir`, where `<sink>` is `ld (m_out), hl` or `ld b, h; ld c, l`.
pub(super) fn match_shared_post_ldir_sinks(
    kinds: &[RuleKind],
    end: usize,
    start_pos: usize,
    m_w: &SymExpr,
    src_mem: Option<&SymExpr>,
    dst_mem: Option<&SymExpr>,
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
    for _ in 0..2 {
        let Some(ld_i) = next_code(pos) else { break };
        let RuleKind::Inst {
            inst:
                LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr,
                },
            ..
        } = &kinds[ld_i]
        else {
            break;
        };
        let is_src = if src_mem == Some(addr) && !sinks.iter().any(|(s, _)| *s) {
            true
        } else if dst_mem == Some(addr) && !sinks.iter().any(|(s, _)| !*s) {
            false
        } else {
            break;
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
        Some((pos, sinks, touches_a))
    }
}
