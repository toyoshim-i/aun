//! Unified 17-byte Bresenham X-major & Y-major `djnz` loop promotion (#839):
//! Keeps `HL = off`, `DE = sy` (hoisted loop-invariant 16-bit stride), `C = mask` (`rrc c; jr nc`),
//! `B = cnt` (`djnz`), `A = err`, and `IX = &M_dy/&M_dx` (`sub (ix+0); jr nc; add a, (ix+delta)`),
//! eliminating all `push/pop de`, `sy`/`off`/`mask` RAM traffic, and redundant branches.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::context::{
    has_external_entry, is_non_volatile_barrier, is_private_aun_ram, sym_overlaps_word,
};
use super::index_copy::collect_fn_spans;
use super::loop_hl::is_regpair_dead_from;
use super::{RuleKind, rule_view};
use crate::lir::{LirInst, LirLine, Reg8, Reg16, RegSet, SymExpr};

/// Sub-pass 5a2 (#932): Hoist a loop-invariant `ld de, (__aun_ram + k)` (e.g. `sy` in vertical
/// dashed `bb45`/`bb50`) out of any single-entry loop when `DE` is only written by that load,
/// never read before it in its BB, and dead on all exits (including void `ret cc`).
pub(super) fn hoist_invariant_de_stride_in_loop(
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
    let de_mask = RegSet::r16(Reg16::DE);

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
            if !(start < hdr && hdr < be) || claimed.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }
            let has_fallthrough = {
                let mut prev = hdr;
                let mut ok = false;
                while prev > start {
                    prev -= 1;
                    match &kinds[prev] {
                        RuleKind::EmptyOrComment => continue,
                        RuleKind::Label(_) => {
                            ok = true;
                            break;
                        }
                        RuleKind::Directive => break,
                        RuleKind::Inst { inst, .. } => {
                            ok = !matches!(
                                inst,
                                LirInst::Jr { cond: None, .. }
                                    | LirInst::Jp { cond: None, .. }
                                    | LirInst::JpInd(_)
                                    | LirInst::Ret(None)
                                    | LirInst::Reti
                                    | LirInst::Retn
                                    | LirInst::Halt
                            );
                            break;
                        }
                    }
                }
                ok
            };
            if !has_fallthrough || has_external_entry(&kinds, &label_pos, start, end, hdr, be) {
                continue;
            }

            let mut stride_sym: Option<SymExpr> = None;
            let mut load_idxs: Vec<usize> = Vec::new();
            let mut early_exit_targets: Vec<usize> = Vec::new();
            let mut de_loaded_in_bb = false;
            let mut body_ok = true;

            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) => {
                        de_loaded_in_bb = false;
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
                            let de_live_on_ret =
                                lines[idx].annotations.live.as_ref().is_none_or(|regs| {
                                    regs.iter().any(|r| matches!(r, Reg8::D | Reg8::E))
                                });
                            if de_live_on_ret {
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
                            dst: Reg16::DE,
                            addr,
                        } => {
                            if !is_private_aun_ram(addr, uchiguri_base, priv_ranges) {
                                body_ok = false;
                                break;
                            }
                            if let Some(ref existing) = stride_sym {
                                if existing != addr {
                                    body_ok = false;
                                    break;
                                }
                            } else {
                                stride_sym = Some(addr.clone());
                            }
                            load_idxs.push(idx);
                            de_loaded_in_bb = true;
                        }
                        _ => {
                            let eff = inst.effects();
                            if eff.is_reg_opaque() || eff.writes.intersects(de_mask) {
                                body_ok = false;
                                break;
                            }
                            if eff.reads.intersects(de_mask) && !de_loaded_in_bb {
                                body_ok = false;
                                break;
                            }
                        }
                    },
                }
            }

            let Some(stride_sym) = stride_sym else {
                continue;
            };
            if !body_ok || load_idxs.is_empty() {
                continue;
            }
            let overlap = ((hdr + 1)..be).any(|idx| {
                !load_idxs.contains(&idx) && sym_overlaps_word(&lines[idx], &stride_sym)
            });
            let addr_taken = kinds[start..end].iter().any(|k| {
                matches!(
                    k,
                    RuleKind::Inst {
                        inst: LirInst::Ld16Imm { val, .. },
                        ..
                    } if val == &stride_sym
                )
            });
            if overlap || addr_taken {
                continue;
            }

            let mut all_exits: Vec<usize> = Vec::new();
            if !be_is_uncond && be + 1 < end {
                all_exits.push(be + 1);
            }
            all_exits.extend_from_slice(&early_exit_targets);
            if !all_exits.is_empty()
                && !is_regpair_dead_from(lines, &kinds, &label_pos, end, &all_exits, Reg16::DE)
            {
                continue;
            }

            claimed.push((hdr, be));
            for i in load_idxs {
                delete_indices.insert(i);
            }
            insert_before
                .entry(hdr)
                .or_default()
                .push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::DE,
                    addr: stride_sym,
                }));
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(pre) = insert_before.get(&i) {
                out.extend_from_slice(pre);
            }
            if !delete_indices.contains(&i) {
                out.push(line.clone());
            }
        }
    }

    out
}
