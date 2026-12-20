//! Hoists private 16-bit loop cursors (`ld hl, (M)` .. `ld (M), hl`) out of
//! single-block `djnz`/`jr cc`/`jp cc` loops so the cursor stays in `HL`.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::collect_fn_spans;
use super::loop_hl::is_regpair_dead_from;
use super::{RuleKind, rule_view};
use crate::lir::{LirInst, LirLine, Reg16, RegSet, SymExpr};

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
