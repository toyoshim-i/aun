//! Shared helpers for repeated countdown-to-zero sequences.

use super::lir_query::is_or_a;
use super::lir_query::touches_reg8_or_calls;
use super::slot_buf::{next_slot, top_level_fn_spans};
use crate::lir::{AluOp8, Cond, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, SymExpr};
use crate::peephole::liveness::{OptBufLiveness, find_span_index};
use crate::peephole::size_peep::{cond_jump_lir, is_reg8_dead_lir};
use std::collections::HashMap;

fn is_hl_zero_test(first: Option<&LirLine>, second: Option<&LirLine>) -> bool {
    matches!(
        (first.map(|l| &l.item), second.map(|l| &l.item),),
        (
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::H),
            })),
            Some(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::L),
            })),
        ) | (
            Some(LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::L),
            })),
            Some(LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::H),
            })),
        )
    )
}

/// #430: Outlines repeated 16-bit and 8-bit countdown-to-zero idioms
/// (`if t != 0 { t -= 1; if t == 0 { ... } }`) to shared `__aun_dec16_z` (15 B) and
/// `__aun_dec8_z` (8 B) helpers when net code size strictly decreases.
pub(super) fn outline_countdown_to_zero_helpers(
    out: &mut [Option<LirLine>],
    appended_helpers: &mut Vec<LirLine>,
    live: &mut OptBufLiveness,
    label_idx: &HashMap<&str, usize>,
    has_ext_dec16: bool,
    has_ext_dec8: bool,
) -> bool {
    let has_dec16 = has_ext_dec16
        || label_idx
            .get("__aun_dec16_z")
            .is_some_and(|&k| out[k].is_some());
    let has_dec8 = has_ext_dec8
        || label_idx
            .get("__aun_dec8_z")
            .is_some_and(|&k| out[k].is_some());

    let fn_spans = top_level_fn_spans(out);
    let de_dead_in_enclosing_fn = |pos: usize| -> bool {
        find_span_index(&fn_spans, pos).is_some_and(|fi| {
            let (s, e) = fn_spans[fi];
            !out[s..e].iter().any(|slot| {
                slot.as_ref().is_some_and(|l| {
                    touches_reg8_or_calls(l, Reg8::D) || touches_reg8_or_calls(l, Reg8::E)
                })
            })
        })
    };

    // 1. Find all 16-bit countdown sites.
    let mut dec16_sites: Vec<([usize; 9], SymExpr, LirLine)> = Vec::new();
    let mut i = 0usize;
    while i < out.len() {
        if let Some(LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: mem,
        })) = out[i].as_ref().map(|l| &l.item)
            && let Some(i1) = next_slot(out, i + 1)
            && let Some(i2) = next_slot(out, i1 + 1)
            && is_hl_zero_test(out[i1].as_ref(), out[i2].as_ref())
            && let Some(i3) = next_slot(out, i2 + 1)
            && let Some(br_kind) = match out[i3].as_ref().map(|l| &l.item) {
                Some(LirItem::Inst(
                    LirInst::Jr {
                        cond: Some(Cond::Z),
                        target,
                    }
                    | LirInst::Jp {
                        cond: Some(Cond::Z),
                        target,
                    },
                )) => Some(Some(target.clone())),
                Some(LirItem::Inst(LirInst::Ret(Some(Cond::Z)))) => Some(None),
                _ => None,
            }
            && let Some(i4) = next_slot(out, i3 + 1)
            && matches!(
                out[i4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Dec16(Reg16::HL)))
            )
            && let Some(i5) = next_slot(out, i4 + 1)
            && matches!(
                out[i5].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::St16Mem { addr, src: Reg16::HL })) if addr == mem
            )
            && let Some(i6) = next_slot(out, i5 + 1)
            && let Some(i7) = next_slot(out, i6 + 1)
            && is_hl_zero_test(out[i6].as_ref(), out[i7].as_ref())
            && let Some(i8) = next_slot(out, i7 + 1)
            && (match &br_kind {
                Some(lbl1) => matches!(
                    out[i8].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target,
                        }
                    )) if target == lbl1
                ),
                None => matches!(
                    out[i8].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ret(Some(Cond::NZ))))
                ),
            })
            && (de_dead_in_enclosing_fn(i)
                || (is_reg8_dead_lir(live, out, i8 + 1, Reg8::D, true)
                    && is_reg8_dead_lir(live, out, i8 + 1, Reg8::E, true)
                    && match br_kind.as_deref() {
                        Some(lbl1) => label_idx
                            .get(lbl1)
                            .copied()
                            .filter(|&k| out[k].is_some())
                            .is_some_and(|tidx| {
                                is_reg8_dead_lir(live, out, tidx + 1, Reg8::D, true)
                                    && is_reg8_dead_lir(live, out, tidx + 1, Reg8::E, true)
                            }),
                        None => [i3, i8].into_iter().all(|ridx| {
                            out[ridx].as_ref().is_some_and(|l| {
                                !touches_reg8_or_calls(l, Reg8::D)
                                    && !touches_reg8_or_calls(l, Reg8::E)
                            })
                        }),
                    }))
        {
            let tail_inst = match br_kind {
                Some(lbl1) => LirLine::from(LirInst::Jp {
                    cond: Some(Cond::NZ),
                    target: lbl1,
                }),
                None => out[i8]
                    .clone()
                    .unwrap_or_else(|| LirLine::from(LirInst::Ret(Some(Cond::NZ)))),
            };
            dec16_sites.push(([i, i1, i2, i3, i4, i5, i6, i7, i8], mem.clone(), tail_inst));
            i = i8 + 1;
            continue;
        }
        i += 1;
    }

    // 2. Find all 8-bit countdown sites.
    let mut dec8_sites: Vec<(Vec<usize>, SymExpr, String, usize)> = Vec::new();
    let mut j = 0usize;
    while j < out.len() {
        if let Some(LirItem::Inst(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: mem,
        })) = out[j].as_ref().map(|l| &l.item)
            && let Some(j1) = next_slot(out, j + 1)
            && out[j1].as_ref().is_some_and(is_or_a)
            && let Some(j2) = next_slot(out, j1 + 1)
            && let Some((Cond::Z, lbl1)) = out[j2].as_ref().and_then(cond_jump_lir)
            && let Some(j3) = next_slot(out, j2 + 1)
            && matches!(
                out[j3].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::A))))
            )
            && let Some(j4) = next_slot(out, j3 + 1)
            && matches!(
                out[j4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A })) if addr == mem
            )
            && let Some(j5) = next_slot(out, j4 + 1)
            && let Some((Cond::NZ, lbl2)) = out[j5].as_ref().and_then(cond_jump_lir)
            && lbl1 == lbl2
            && is_reg8_dead_lir(live, out, j5 + 1, Reg8::H, true)
            && is_reg8_dead_lir(live, out, j5 + 1, Reg8::L, true)
            && label_idx
                .get(lbl1)
                .copied()
                .filter(|&k| out[k].is_some())
                .is_some_and(|tidx| {
                    is_reg8_dead_lir(live, out, tidx + 1, Reg8::H, true)
                        && is_reg8_dead_lir(live, out, tidx + 1, Reg8::L, true)
                })
        {
            dec8_sites.push((
                vec![j, j1, j2, j3, j4, j5],
                mem.clone(),
                lbl1.to_string(),
                4,
            ));
            j = j5 + 1;
            continue;
        }
        if let Some(LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: addr_expr,
        })) = out[j].as_ref().map(|l| &l.item)
            && let Some(j1) = next_slot(out, j + 1)
            && matches!(
                out[j1].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd,
                }))
            )
            && let Some(j2) = next_slot(out, j1 + 1)
            && out[j2].as_ref().is_some_and(is_or_a)
            && let Some(j3) = next_slot(out, j2 + 1)
            && let Some((Cond::Z, lbl1)) = out[j3].as_ref().and_then(cond_jump_lir)
            && let Some(j4) = next_slot(out, j3 + 1)
            && matches!(
                out[j4].as_ref().map(|l| &l.item),
                Some(LirItem::Inst(LirInst::Dec8(Op8::HlInd)))
            )
            && let Some(j5) = next_slot(out, j4 + 1)
            && let Some((Cond::NZ, lbl2)) = out[j5].as_ref().and_then(cond_jump_lir)
            && lbl1 == lbl2
        {
            dec8_sites.push((
                vec![j, j1, j2, j3, j4, j5],
                addr_expr.clone(),
                lbl1.to_string(),
                2,
            ));
            j = j5 + 1;
            continue;
        }
        j += 1;
    }

    let mut changed = false;
    if dec16_sites.len() >= if has_dec16 { 1 } else { 3 } {
        for (idxs, addr, tail_inst) in dec16_sites {
            out[idxs[0]] = Some(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr,
            }));
            out[idxs[1]] = Some(LirLine::from(LirInst::Call {
                cond: None,
                target: "__aun_dec16_z".to_string(),
            }));
            out[idxs[2]] = Some(tail_inst);
            for &k in &idxs[3..] {
                out[k] = None;
            }
        }
        if !has_dec16 {
            appended_helpers.extend([
                LirLine::blank(),
                LirLine::label("__aun_dec16_z"),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::HlInd,
                }),
                LirLine::from(LirInst::Inc16(Reg16::HL)),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::HlInd,
                }),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::D),
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::E),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::Z),
                    target: "__aun_dec16_nz".to_string(),
                }),
                LirLine::from(LirInst::Dec16(Reg16::DE)),
                LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::D),
                }),
                LirLine::from(LirInst::Dec16(Reg16::HL)),
                LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::E),
                }),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::D),
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::E),
                }),
                LirLine::from(LirInst::Ret(None)),
                LirLine::label("__aun_dec16_nz"),
                LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::A))),
                LirLine::from(LirInst::Ret(None)),
            ]);
        }
        changed = true;
    }

    let dec8_savings: usize = dec8_sites.iter().map(|s| s.3).sum();
    if (!has_dec8 && dec8_savings > 8) || (has_dec8 && !dec8_sites.is_empty()) {
        for (idxs, addr, lbl, _) in dec8_sites {
            out[idxs[0]] = Some(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr,
            }));
            out[idxs[1]] = Some(LirLine::from(LirInst::Call {
                cond: None,
                target: "__aun_dec8_z".to_string(),
            }));
            out[idxs[2]] = Some(LirLine::from(LirInst::Jp {
                cond: Some(Cond::NZ),
                target: lbl,
            }));
            for &k in &idxs[3..] {
                out[k] = None;
            }
        }
        if !has_dec8 {
            appended_helpers.extend([
                LirLine::blank(),
                LirLine::label("__aun_dec8_z"),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd,
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::Z),
                    target: "__aun_dec8_nz".to_string(),
                }),
                LirLine::from(LirInst::Dec8(Op8::HlInd)),
                LirLine::from(LirInst::Ret(None)),
                LirLine::label("__aun_dec8_nz"),
                LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::A))),
                LirLine::from(LirInst::Ret(None)),
            ]);
        }
        changed = true;
    }

    changed
}
