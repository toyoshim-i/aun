//! MSB/LSB shift-test fusion (`sla/srl r; jr nc`) and dual-pointer IX-strided RMW loop
//! promotion (`HL` = strided RMW pointer, `DE` = hoisted constant stride, `IX` = secondary
//! conditional walking pointer, zero RAM spills) (#837).

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8,
    Reg16, RegSet, ShiftOp, SymExpr,
};

fn is_non_volatile_barrier(line: &LirLine) -> bool {
    line.is_barrier()
        && !matches!(
            line.annotations.region,
            Some(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
        )
}

fn next_code_in_block(kinds: &[RuleKind], from: usize, end_incl: usize) -> Option<usize> {
    let mut i = from;
    while i <= end_incl {
        match &kinds[i] {
            RuleKind::EmptyOrComment => i += 1,
            RuleKind::Inst { .. } => return Some(i),
            _ => return None,
        }
    }
    None
}

/// Fuses `ld a, r; and 0x80; jr/jp z|nz, L_merge; ...; L_merge: ...; sla r` (and `and 0x01` +
/// `srl r`) into `sla r; jr/jp nc|c, L_merge` (or `srl r; jr/jp nc|c, L_merge`) when `r` is
/// untouched between the branch and the shift and `A`/flags are dead (#837).
pub(super) fn fuse_msb_lsb_test_and_shift(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_idxs: HashSet<usize> = HashSet::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();

        for i in start..end {
            if delete_idxs.contains(&i) || replace_line.contains_key(&i) {
                continue;
            }
            // Match `ld a, r` (r != A).
            let RuleKind::Inst {
                inst:
                    LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r),
                    },
                ..
            } = &kinds[i]
            else {
                continue;
            };
            let r = *r;
            if r == Reg8::A {
                continue;
            }
            let Some(and_idx) = next_code_in_block(&kinds, i + 1, end - 1) else {
                continue;
            };
            let shift_op = match &kinds[and_idx] {
                RuleKind::Inst {
                    inst:
                        LirInst::Alu8 {
                            op: AluOp8::And,
                            src: Op8::Imm(0x80),
                        },
                    ..
                } => ShiftOp::Sla,
                RuleKind::Inst {
                    inst:
                        LirInst::Alu8 {
                            op: AluOp8::And,
                            src: Op8::Imm(0x01),
                        },
                    ..
                } => ShiftOp::Srl,
                _ => continue,
            };
            let Some(br_idx) = next_code_in_block(&kinds, and_idx + 1, end - 1) else {
                continue;
            };
            let (is_jr, new_cond, target) = match &kinds[br_idx] {
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::Z),
                            target,
                        },
                    ..
                } => (true, Cond::NC, target.clone()),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target,
                        },
                    ..
                } => (true, Cond::C, target.clone()),
                RuleKind::Inst {
                    inst:
                        LirInst::Jp {
                            cond: Some(Cond::Z),
                            target,
                        },
                    ..
                } => (false, Cond::NC, target.clone()),
                RuleKind::Inst {
                    inst:
                        LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target,
                        },
                    ..
                } => (false, Cond::C, target.clone()),
                _ => continue,
            };
            let Some(&merge_idx) = label_pos.get(target.as_str()) else {
                continue;
            };
            if merge_idx <= br_idx {
                continue;
            }

            // Verify `L_merge` has no other incoming jumps from outside `(br_idx..merge_idx)`.
            let other_entry_to_merge =
                kinds
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .any(|(idx, k)| {
                        if idx == br_idx {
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
                        tgt == Some(target.as_str())
                    });
            if other_entry_to_merge {
                continue;
            }

            let r_mask = RegSet::r8(r);

            // Verify the `then` path `(br_idx + 1)..merge_idx` has no calls/exits/external jumps
            // and never reads or writes `r`.
            let mut then_ok = true;
            for k in (br_idx + 1)..merge_idx {
                if is_non_volatile_barrier(&lines[k]) {
                    then_ok = false;
                    break;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => {
                        then_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(r_mask)
                            || eff.writes.intersects(r_mask)
                        {
                            then_ok = false;
                            break;
                        }
                    }
                }
            }
            if !then_ok {
                continue;
            }

            // Scan forward in `L_merge` to find `sla r` / `srl r` (or pre-superopt
            // `ld a, r; add a, a; ld r, a` / `ld a, r; srl a; ld r, a`) before any other
            // read/write of `r` or non-sequential control flow.
            let mut shift_idxs: Option<Vec<usize>> = None;
            let mut shift_kills_a = false;
            for k in (merge_idx + 1)..end {
                if is_non_volatile_barrier(&lines[k]) {
                    break;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Shift8 {
                                op,
                                target: Op8::Reg(tr),
                            } if *op == shift_op && *tr == r
                        ) {
                            shift_idxs = Some(vec![k]);
                            break;
                        }
                        if matches!(
                            inst,
                            LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(sr),
                            } if *sr == r
                        ) && let Some(op_idx) = next_code_in_block(&kinds, k + 1, end - 1)
                            && let Some(st_idx) = next_code_in_block(&kinds, op_idx + 1, end - 1)
                            && matches!(
                                &kinds[st_idx],
                                RuleKind::Inst {
                                    inst: LirInst::Ld8 {
                                        dst: dr,
                                        src: Op8::Reg(Reg8::A),
                                    },
                                    ..
                                } if *dr == r
                            )
                            && ((shift_op == ShiftOp::Sla
                                && matches!(
                                    &kinds[op_idx],
                                    RuleKind::Inst {
                                        inst: LirInst::Alu8 {
                                            op: AluOp8::Add,
                                            src: Op8::Reg(Reg8::A),
                                        },
                                        ..
                                    }
                                ))
                                || (shift_op == ShiftOp::Srl
                                    && matches!(
                                        &kinds[op_idx],
                                        RuleKind::Inst {
                                            inst: LirInst::Shift8 {
                                                op: ShiftOp::Srl,
                                                target: Op8::Reg(Reg8::A),
                                            },
                                            ..
                                        }
                                    )))
                        {
                            shift_idxs = Some(vec![k, op_idx, st_idx]);
                            shift_kills_a = true;
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(r_mask)
                            || eff.writes.intersects(r_mask)
                        {
                            break;
                        }
                    }
                }
            }
            let Some(shift_idxs) = shift_idxs else {
                continue;
            };
            if shift_idxs
                .iter()
                .any(|k| delete_idxs.contains(k) || replace_line.contains_key(k))
            {
                continue;
            }
            let shift_end = *shift_idxs.last().unwrap();

            let a_flags_dead_then = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                br_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            );
            let a_flags_dead_merge = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                merge_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            );
            let after_shift_regs = if shift_kills_a {
                RegSet::r8(Reg8::A)
            } else {
                RegSet::NONE
            };
            let dead_after_shift = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                shift_end + 1,
                after_shift_regs,
                FlagSet::ALL,
            );
            if !a_flags_dead_then || !a_flags_dead_merge || !dead_after_shift {
                continue;
            }

            delete_idxs.insert(i);
            for k in shift_idxs {
                delete_idxs.insert(k);
            }
            replace_line.insert(
                and_idx,
                LirLine::from(LirInst::Shift8 {
                    op: shift_op,
                    target: Op8::Reg(r),
                }),
            );
            let new_br = if is_jr {
                LirInst::Jr {
                    cond: Some(new_cond),
                    target,
                }
            } else {
                LirInst::Jp {
                    cond: Some(new_cond),
                    target,
                }
            };
            replace_line.insert(br_idx, LirLine::from(new_br));
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if delete_idxs.contains(&i) {
                continue;
            }
            if let Some(rep) = replace_line.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
        }
    }

    out
}

/// Promotes a dual-pointer strided `djnz` loop where the unconditionally strided RMW pointer
/// lives in `IX` (`(ix + 0)` + `ld de, K; add ix, de`) and a conditional walking pointer is
/// spilled to RAM (`ld hl, (M_p); ld d, (hl); ld a, (ix + 0); xor d; ld (ix + 0), a; inc hl;
/// ld (M_p), hl`) so the strided pointer stays in `HL`, the constant stride `K` is hoisted
/// into `DE`, and the secondary pointer stays in `IX` with zero RAM spills (#837).
pub(super) fn promote_ix_strided_rmw_and_spill_ptr_loop(lines: &[LirLine]) -> LineBuffer {
    let mut cur = LineBuffer::from(lines.to_vec());
    for _ in 0..8 {
        let (next, changed) = promote_ix_strided_rmw_and_spill_ptr_loop_once(&cur);
        cur = next;
        if !changed {
            break;
        }
    }
    cur
}

fn promote_ix_strided_rmw_and_spill_ptr_loop_once(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut any_applied = false;

    let is_private_aun_ram = |sym: &SymExpr| matches!(sym, SymExpr::SymOffset(s, _) | SymExpr::Sym(s) if s == "__aun_ram");
    let sym_overlaps_word = |line: &LirLine, sym: &SymExpr| -> bool {
        let LirItem::Inst(inst) = &line.item else {
            return false;
        };
        let exact = sym.format_zilog();
        if line.contains(&exact) {
            return true;
        }
        if let SymExpr::SymOffset(s, off) = sym {
            let plus1 = SymExpr::SymOffset(s.clone(), off + 1).format_zilog();
            if line.contains(&plus1) {
                return true;
            }
            if *off > 0 && matches!(inst, LirInst::Ld16Mem { .. } | LirInst::St16Mem { .. }) {
                let minus1 = SymExpr::SymOffset(s.clone(), off - 1).format_zilog();
                if line.contains(&minus1) {
                    return true;
                }
            }
        }
        false
    };

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut applied = false;

        for (be_abs, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if applied {
                break;
            }
            let (target, latch_start_abs) = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(t),
                    ..
                } => (t.as_str(), be_abs),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target: t,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target: t,
                        },
                    ..
                } => {
                    let mut q = be_abs;
                    let mut dec_b = None;
                    while q > start {
                        q -= 1;
                        if matches!(kinds[q], RuleKind::EmptyOrComment) {
                            continue;
                        }
                        if matches!(
                            kinds[q],
                            RuleKind::Inst {
                                inst: LirInst::Dec8(Op8::Reg(Reg8::B)),
                                ..
                            }
                        ) {
                            dec_b = Some(q);
                        }
                        break;
                    }
                    let Some(db) = dec_b else {
                        continue;
                    };
                    (t.as_str(), db)
                }
                _ => continue,
            };
            let Some(&hdr_abs) = label_pos.get(target) else {
                continue;
            };
            if hdr_abs >= latch_start_abs {
                continue;
            }

            // Reject external jumps into `[hdr_abs..=be_abs]` or outer loops wrapping `hdr_abs`.
            let bad_cfg = kinds
                .iter()
                .enumerate()
                .take(end)
                .skip(start)
                .any(|(idx, k)| {
                    if idx >= hdr_abs && idx <= be_abs {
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
                    let Some(&tp) = tgt.and_then(|t| label_pos.get(t)) else {
                        return false;
                    };
                    (tp >= hdr_abs && tp <= be_abs) || (idx > be_abs && tp <= hdr_abs)
                });
            if bad_cfg {
                continue;
            }

            let hl_de_ix = RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::IX);
            let mut br_idx = None;
            let mut merge_target: Option<String> = None;
            let mut scan_ok = true;
            for idx in (hdr_abs + 1)..latch_start_abs {
                if is_non_volatile_barrier(&lines[idx]) {
                    scan_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => {
                        scan_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if let LirInst::Jr {
                            cond: Some(_),
                            target: t,
                        }
                        | LirInst::Jp {
                            cond: Some(_),
                            target: t,
                        } = inst
                        {
                            br_idx = Some(idx);
                            merge_target = Some(t.clone());
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown || eff.flow != ControlFlow::Next {
                            scan_ok = false;
                            break;
                        }
                        if eff.reads.intersects(hl_de_ix) || eff.writes.intersects(hl_de_ix) {
                            // May be an unconditional single-block RMW loop (#872) starting at `idx`.
                            break;
                        }
                    }
                }
            }
            if !scan_ok {
                continue;
            }

            let (rmw_span, merge_span, m_p, alu_op, stride_k) =
                if let (Some(br_idx), Some(merge_lbl)) = (br_idx, merge_target) {
                    let Some(&merge_idx) = label_pos.get(merge_lbl.as_str()) else {
                        continue;
                    };
                    if merge_idx <= br_idx || merge_idx >= latch_start_abs {
                        continue;
                    }
                    let body_insts: Vec<usize> = ((br_idx + 1)..merge_idx)
                        .filter(|&k| matches!(kinds[k], RuleKind::Inst { .. }))
                        .collect();
                    if body_insts.len() != 7
                        || ((br_idx + 1)..merge_idx).any(|k| {
                            matches!(kinds[k], RuleKind::Label(_) | RuleKind::Directive)
                                || is_non_volatile_barrier(&lines[k])
                        })
                    {
                        continue;
                    }
                    let RuleKind::Inst {
                        inst:
                            LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr: m_p,
                            },
                        ..
                    } = &kinds[body_insts[0]]
                    else {
                        continue;
                    };
                    if !is_private_aun_ram(m_p) {
                        continue;
                    }
                    let RuleKind::Inst {
                        inst:
                            LirInst::Ld8 {
                                dst: tmp_r,
                                src: Op8::HlInd,
                            },
                        ..
                    } = &kinds[body_insts[1]]
                    else {
                        continue;
                    };
                    if !matches!(tmp_r, Reg8::D | Reg8::E) {
                        continue;
                    }
                    if !matches!(
                        &kinds[body_insts[2]],
                        RuleKind::Inst {
                            inst: LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Indexed(IndexReg::IX, 0),
                            },
                            ..
                        }
                    ) {
                        continue;
                    }
                    let RuleKind::Inst {
                        inst:
                            LirInst::Alu8 {
                                op: alu_op,
                                src: Op8::Reg(op_r),
                            },
                        ..
                    } = &kinds[body_insts[3]]
                    else {
                        continue;
                    };
                    if op_r != tmp_r
                        || !matches!(
                            alu_op,
                            AluOp8::Xor | AluOp8::Or | AluOp8::And | AluOp8::Add | AluOp8::Sub
                        )
                    {
                        continue;
                    }
                    if !matches!(
                        &kinds[body_insts[4]],
                        RuleKind::Inst {
                            inst: LirInst::LdInd8 {
                                reg: IndexReg::IX,
                                disp: 0,
                                src: Op8::Reg(Reg8::A),
                            },
                            ..
                        }
                    ) || !matches!(
                        &kinds[body_insts[5]],
                        RuleKind::Inst {
                            inst: LirInst::Inc16(Reg16::HL),
                            ..
                        }
                    ) || !matches!(
                        &kinds[body_insts[6]],
                        RuleKind::Inst {
                            inst: LirInst::St16Mem {
                                addr,
                                src: Reg16::HL,
                            },
                            ..
                        } if addr == m_p
                    ) {
                        continue;
                    }

                    let merge_insts: Vec<usize> = ((merge_idx + 1)..latch_start_abs)
                        .filter(|&k| matches!(kinds[k], RuleKind::Inst { .. }))
                        .collect();
                    if merge_insts.len() < 2
                        || ((merge_idx + 1)..latch_start_abs).any(|k| {
                            matches!(kinds[k], RuleKind::Label(_) | RuleKind::Directive)
                                || is_non_volatile_barrier(&lines[k])
                        })
                    {
                        continue;
                    }
                    let RuleKind::Inst {
                        inst:
                            LirInst::Ld16Imm {
                                dst: Reg16::DE,
                                val: SymExpr::Addr(stride_k),
                            },
                        ..
                    } = &kinds[merge_insts[0]]
                    else {
                        continue;
                    };
                    if !matches!(
                        &kinds[merge_insts[1]],
                        RuleKind::Inst {
                            inst: LirInst::Add16 {
                                dst: Reg16::IX,
                                src: Reg16::DE,
                            },
                            ..
                        }
                    ) {
                        continue;
                    }
                    let tail_ok = merge_insts[2..].iter().all(|&k| {
                        let RuleKind::Inst { inst, .. } = &kinds[k] else {
                            return false;
                        };
                        let eff = inst.effects();
                        !eff.unknown
                            && eff.flow == ControlFlow::Next
                            && !eff.reads.intersects(hl_de_ix)
                            && !eff.writes.intersects(hl_de_ix)
                    });
                    if !tail_ok {
                        continue;
                    }
                    (
                        (body_insts[0], *body_insts.last().unwrap()),
                        Some((merge_insts[0], merge_insts[1])),
                        m_p,
                        *alu_op,
                        *stride_k,
                    )
                } else {
                    // #872: Unconditional single-block 2-pointer strided RMW loop:
                    //   ld hl, (m_p); ld d/e, (hl); ld a, (ix+0); <op> d/e; ld (ix+0), a;
                    //   (ld de, K; add ix, de; inc hl; ld (m_p), hl)
                    //   OR (inc hl; ld (m_p), hl; ld de, K; add ix, de)
                    if ((hdr_abs + 1)..latch_start_abs).any(|k| {
                        matches!(kinds[k], RuleKind::Label(_) | RuleKind::Directive)
                            || is_non_volatile_barrier(&lines[k])
                    }) {
                        continue;
                    }
                    let all_insts: Vec<usize> = ((hdr_abs + 1)..latch_start_abs)
                        .filter(|&k| matches!(kinds[k], RuleKind::Inst { .. }))
                        .collect();
                    if all_insts.len() < 9 {
                        continue;
                    }
                    let RuleKind::Inst {
                        inst:
                            LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr: m_p,
                            },
                        ..
                    } = &kinds[all_insts[0]]
                    else {
                        continue;
                    };
                    if !is_private_aun_ram(m_p) {
                        continue;
                    }
                    let RuleKind::Inst {
                        inst:
                            LirInst::Ld8 {
                                dst: tmp_r,
                                src: Op8::HlInd,
                            },
                        ..
                    } = &kinds[all_insts[1]]
                    else {
                        continue;
                    };
                    if !matches!(tmp_r, Reg8::D | Reg8::E) {
                        continue;
                    }
                    if !matches!(
                        &kinds[all_insts[2]],
                        RuleKind::Inst {
                            inst: LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Indexed(IndexReg::IX, 0),
                            },
                            ..
                        }
                    ) {
                        continue;
                    }
                    let RuleKind::Inst {
                        inst:
                            LirInst::Alu8 {
                                op: alu_op,
                                src: Op8::Reg(op_r),
                            },
                        ..
                    } = &kinds[all_insts[3]]
                    else {
                        continue;
                    };
                    if op_r != tmp_r
                        || !matches!(
                            alu_op,
                            AluOp8::Xor | AluOp8::Or | AluOp8::And | AluOp8::Add | AluOp8::Sub
                        )
                    {
                        continue;
                    }
                    if !matches!(
                        &kinds[all_insts[4]],
                        RuleKind::Inst {
                            inst: LirInst::LdInd8 {
                                reg: IndexReg::IX,
                                disp: 0,
                                src: Op8::Reg(Reg8::A),
                            },
                            ..
                        }
                    ) {
                        continue;
                    }
                    let is_stride = |k0: usize, k1: usize| -> Option<u16> {
                        if let RuleKind::Inst {
                            inst:
                                LirInst::Ld16Imm {
                                    dst: Reg16::DE,
                                    val: SymExpr::Addr(k),
                                },
                            ..
                        } = &kinds[k0]
                            && matches!(
                                &kinds[k1],
                                RuleKind::Inst {
                                    inst: LirInst::Add16 {
                                        dst: Reg16::IX,
                                        src: Reg16::DE,
                                    },
                                    ..
                                }
                            )
                        {
                            Some(*k)
                        } else {
                            None
                        }
                    };
                    let is_inc_store = |k0: usize, k1: usize| -> bool {
                        matches!(
                            &kinds[k0],
                            RuleKind::Inst {
                                inst: LirInst::Inc16(Reg16::HL),
                                ..
                            }
                        ) && matches!(
                            &kinds[k1],
                            RuleKind::Inst {
                                inst: LirInst::St16Mem {
                                    addr,
                                    src: Reg16::HL,
                                },
                                ..
                            } if addr == m_p
                        )
                    };
                    let stride_k = if let Some(k) = is_stride(all_insts[5], all_insts[6])
                        && is_inc_store(all_insts[7], all_insts[8])
                    {
                        k
                    } else if is_inc_store(all_insts[5], all_insts[6])
                        && let Some(k) = is_stride(all_insts[7], all_insts[8])
                    {
                        k
                    } else {
                        continue;
                    };
                    let tail_ok = all_insts[9..].iter().all(|&k| {
                        let RuleKind::Inst { inst, .. } = &kinds[k] else {
                            return false;
                        };
                        let eff = inst.effects();
                        !eff.unknown
                            && eff.flow == ControlFlow::Next
                            && !eff.reads.intersects(hl_de_ix)
                            && !eff.writes.intersects(hl_de_ix)
                    });
                    if !tail_ok {
                        continue;
                    }
                    ((all_insts[0], all_insts[8]), None, m_p, *alu_op, stride_k)
                };

            let post_hl_live = !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be_abs + 1,
                RegSet::r16(Reg16::HL),
                FlagSet::NONE,
            );
            // For conditional RMW loops, `HL` must be dead at loop exit; for unconditional
            // single-block loops (#872), `HL` always held the final `p` value on exit, so if
            // `HL` is live on exit we restore it from `IX` via `push ix; pop hl`.
            let exit_dead_mask = if merge_span.is_some() {
                hl_de_ix | RegSet::r8(Reg8::A)
            } else {
                RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::IX) | RegSet::r8(Reg8::A)
            };
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be_abs + 1,
                exit_dead_mask,
                FlagSet::ALL,
            ) {
                continue;
            }

            let mut pre_push_hl_pop_ix: Option<(usize, usize)> = None;
            let mut pre_st_de_mp: Option<usize> = None;
            let mut pre_st_hl_mp: Option<(usize, usize, SymExpr)> = None;
            let mut q = hdr_abs;
            let mut hl_clob = false;
            let mut hl_read = false;
            let mut de_clob = false;
            let mut ix_clob = false;
            while q > start {
                q -= 1;
                match &kinds[q] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        if !ix_clob
                            && !hl_clob
                            && pre_push_hl_pop_ix.is_none()
                            && matches!(inst, LirInst::Pop(Reg16::IX))
                        {
                            let mut r = q;
                            while r > start && matches!(kinds[r - 1], RuleKind::EmptyOrComment) {
                                r -= 1;
                            }
                            if r > start
                                && matches!(
                                    &kinds[r - 1],
                                    RuleKind::Inst {
                                        inst: LirInst::Push(Reg16::HL),
                                        ..
                                    }
                                )
                            {
                                pre_push_hl_pop_ix = Some((r - 1, q));
                                q = r - 1;
                                continue;
                            }
                        }
                        if !de_clob
                            && pre_st_de_mp.is_none()
                            && pre_st_hl_mp.is_none()
                            && matches!(
                                inst,
                                LirInst::St16Mem {
                                    addr,
                                    src: Reg16::DE,
                                } if addr == m_p
                            )
                        {
                            pre_st_de_mp = Some(q);
                            continue;
                        }
                        // #872: Also recognize `ld hl, (m_src); ld (m_p), hl` in the preheader
                        // when `HL` is not read between `ld (m_p), hl` and `hdr_abs`.
                        if !hl_clob
                            && !hl_read
                            && pre_st_de_mp.is_none()
                            && pre_st_hl_mp.is_none()
                            && matches!(
                                inst,
                                LirInst::St16Mem {
                                    addr,
                                    src: Reg16::HL,
                                } if addr == m_p
                            )
                        {
                            let mut r = q;
                            while r > start && matches!(kinds[r - 1], RuleKind::EmptyOrComment) {
                                r -= 1;
                            }
                            if r > start
                                && let RuleKind::Inst {
                                    inst:
                                        LirInst::Ld16Mem {
                                            dst: Reg16::HL,
                                            addr: m_src,
                                        },
                                    ..
                                } = &kinds[r - 1]
                                && m_src != m_p
                            {
                                pre_st_hl_mp = Some((r - 1, q, m_src.clone()));
                                q = r - 1;
                                continue;
                            }
                        }
                        let eff = inst.effects();
                        if eff.unknown || eff.flow != ControlFlow::Next {
                            break;
                        }
                        if eff.reads.intersects(RegSet::r16(Reg16::HL)) {
                            hl_read = true;
                        }
                        if eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                            hl_clob = true;
                        }
                        if eff.writes.intersects(RegSet::r16(Reg16::DE)) {
                            de_clob = true;
                        }
                        if eff.writes.intersects(RegSet::r16(Reg16::IX)) {
                            ix_clob = true;
                        }
                        if hl_clob && de_clob && ix_clob {
                            break;
                        }
                    }
                }
            }

            let post_ld_hl_mp = next_code_in_block(&kinds, be_abs + 1, end - 1).filter(|&idx| {
                matches!(
                    &kinds[idx],
                    RuleKind::Inst {
                        inst: LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr,
                        },
                        ..
                    } if addr == m_p
                )
            });

            let mp_other_refs = (start..end).any(|k| {
                if k >= hdr_abs && k <= be_abs {
                    return false;
                }
                if Some(k) == pre_st_de_mp
                    || pre_st_hl_mp.as_ref().is_some_and(|&(_, st_k, _)| k == st_k)
                    || Some(k) == post_ld_hl_mp
                {
                    return false;
                }
                sym_overlaps_word(&lines[k], m_p)
            });
            let mp_read_after = ((be_abs + 1)..end)
                .any(|k| Some(k) != post_ld_hl_mp && sym_overlaps_word(&lines[k], m_p));

            let fold_mp_hl_entry = pre_st_hl_mp.is_some() && !mp_other_refs;
            // If `pre_st_hl_mp` was found between `pre_push_hl_pop_ix` and `hdr_abs` but cannot
            // be folded, `ld hl, (m_src)` still clobbers `HL`, so we cannot elide `push hl; pop ix`.
            let can_elide_push_hl_pop_ix =
                pre_push_hl_pop_ix.is_some() && (pre_st_hl_mp.is_none() || fold_mp_hl_entry);

            let mut del_abs: HashSet<usize> = HashSet::new();
            if can_elide_push_hl_pop_ix && let Some((ph, pi)) = pre_push_hl_pop_ix {
                del_abs.insert(ph);
                del_abs.insert(pi);
            }
            let fold_mp_entry = pre_st_de_mp.is_some() && !mp_other_refs;
            if fold_mp_entry {
                del_abs.insert(pre_st_de_mp.unwrap());
            }
            if fold_mp_hl_entry && let Some((ld_k, st_k, _)) = &pre_st_hl_mp {
                del_abs.insert(*ld_k);
                del_abs.insert(*st_k);
            }

            let mut pre_insert: Vec<LirLine> = Vec::new();
            if !can_elide_push_hl_pop_ix {
                pre_insert.push(LirLine::from(LirInst::Push(Reg16::IX)));
                pre_insert.push(LirLine::from(LirInst::Pop(Reg16::HL)));
            }
            if fold_mp_entry {
                pre_insert.push(LirLine::from(LirInst::Push(Reg16::DE)));
                pre_insert.push(LirLine::from(LirInst::Pop(Reg16::IX)));
            } else if fold_mp_hl_entry && let Some((_, _, m_src)) = &pre_st_hl_mp {
                pre_insert.push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::IX,
                    addr: m_src.clone(),
                }));
            } else {
                pre_insert.push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::IX,
                    addr: m_p.clone(),
                }));
            }
            pre_insert.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(stride_k),
            }));

            let new_rmw: Vec<LirLine> = if alu_op == AluOp8::Sub {
                vec![
                    LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::HlInd,
                    }),
                    LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Sub,
                        src: Op8::Indexed(IndexReg::IX, 0),
                    }),
                    LirLine::from(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A),
                    }),
                    LirLine::from(LirInst::Inc16(Reg16::IX)),
                ]
            } else {
                vec![
                    LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Indexed(IndexReg::IX, 0),
                    }),
                    LirLine::from(LirInst::Inc16(Reg16::IX)),
                    LirLine::from(LirInst::Alu8 {
                        op: alu_op,
                        src: Op8::HlInd,
                    }),
                    LirLine::from(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A),
                    }),
                ]
            };

            let mut post_insert: Vec<LirLine> = Vec::new();
            if mp_read_after {
                post_insert.push(LirLine::from(LirInst::St16Mem {
                    addr: m_p.clone(),
                    src: Reg16::IX,
                }));
            }
            if let Some(pl) = post_ld_hl_mp {
                del_abs.insert(pl);
                post_insert.push(LirLine::from(LirInst::Push(Reg16::IX)));
                post_insert.push(LirLine::from(LirInst::Pop(Reg16::HL)));
            } else if post_hl_live && merge_span.is_none() {
                post_insert.push(LirLine::from(LirInst::Push(Reg16::IX)));
                post_insert.push(LirLine::from(LirInst::Pop(Reg16::HL)));
            }

            let mut new_fn = Vec::with_capacity(fn_lines.len());
            let mut idx = start;
            while idx < end {
                if idx == hdr_abs {
                    new_fn.extend(pre_insert.iter().cloned());
                    new_fn.push(lines[idx].clone());
                    idx += 1;
                    continue;
                }
                if idx == rmw_span.0 {
                    new_fn.extend(new_rmw.iter().cloned());
                    if merge_span.is_none() {
                        new_fn.push(LirLine::from(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::DE,
                        }));
                    }
                    idx = rmw_span.1 + 1;
                    continue;
                }
                if let Some((ms0, ms1)) = merge_span
                    && idx == ms0
                {
                    new_fn.push(LirLine::from(LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    }));
                    idx = ms1 + 1;
                    continue;
                }
                if idx == be_abs {
                    new_fn.push(lines[idx].clone());
                    new_fn.extend(post_insert.iter().cloned());
                    idx += 1;
                    continue;
                }
                if !del_abs.contains(&idx) {
                    new_fn.push(lines[idx].clone());
                }
                idx += 1;
            }
            fn_lines = new_fn;
            applied = true;
            any_applied = true;
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    (out, any_applied)
}
