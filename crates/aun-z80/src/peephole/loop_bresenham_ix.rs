//! Unified 17-byte Bresenham X-major & Y-major `djnz` loop promotion (#839):
//! Keeps `HL = off`, `DE = sy` (hoisted loop-invariant 16-bit stride), `C = mask` (`rrc c; jr nc`),
//! `B = cnt` (`djnz`), `A = err`, and `IX = &M_dy/&M_dx` (`sub (ix+0); jr nc; add a, (ix+delta)`),
//! eliminating all `push/pop de`, `sy`/`off`/`mask` RAM traffic, and redundant branches.

use std::collections::HashMap;

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16,
    RegSet, ShiftOp, SymExpr,
};

fn is_non_volatile_barrier(line: &LirLine) -> bool {
    line.is_barrier()
        && !matches!(
            line.annotations.region,
            Some(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
        )
}

fn is_private_aun_ram(addr: &SymExpr, uchiguri_base: u16, priv_ranges: &[(u16, u16)]) -> bool {
    let abs = match addr {
        SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
        SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
            Some(uchiguri_base.wrapping_add(*off as u16))
        }
        _ => None,
    };
    abs.is_some_and(|a| priv_ranges.iter().any(|&(lo, hi)| a >= lo && a < hi))
}

fn sym_overlaps_word(line: &LirLine, sym: &SymExpr) -> bool {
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
}

fn sym_offset_delta(base: &SymExpr, other: &SymExpr) -> Option<i8> {
    fn off_of(s: &SymExpr) -> Option<(&str, i32)> {
        match s {
            SymExpr::Sym(name) => Some((name.as_str(), 0)),
            SymExpr::SymOffset(name, off) => Some((name.as_str(), i32::from(*off))),
            _ => None,
        }
    }
    let (n1, o1) = off_of(base)?;
    let (n2, o2) = off_of(other)?;
    if n1 != n2 {
        return None;
    }
    i8::try_from(o2 - o1).ok()
}

fn has_external_entry(
    kinds: &[RuleKind],
    label_pos: &HashMap<&str, usize>,
    start: usize,
    end: usize,
    hdr: usize,
    be: usize,
) -> bool {
    kinds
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
        })
}

fn volatile_begin_line() -> LirLine {
    let mut line = LirLine::from_cached_spelling("; @aun:volatile_begin".to_string(), false);
    line.annotations.region = Some(LirRegion::VolatileBegin);
    line
}

fn volatile_end_line() -> LirLine {
    let mut line = LirLine::from_cached_spelling("; @aun:volatile_end".to_string(), false);
    line.annotations.region = Some(LirRegion::VolatileEnd);
    line
}

/// Upgrade an X-major Bresenham `djnz` loop (after `loop_bresenham` Passes 1-4) from
/// `(D=dy, E=mask, push/pop de + ld de, (M_sy))` to the 17-byte `HL=off, DE=sy, C=mask, B=cnt,
/// A=err, IX=&M_dy` kernel with `rrc c; jr nc` and zero `push/pop de` (#839).
pub(super) fn optimize_xmajor_bresenham_de_sy_ix(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 16);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut applied = false;

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if applied {
                break;
            }
            let RuleKind::Inst {
                inst: LirInst::Djnz(target),
                ..
            } = kind
            else {
                continue;
            };
            let Some(&hdr) = label_pos.get(target.as_str()) else {
                continue;
            };
            if hdr >= be || has_external_entry(&kinds, &label_pos, start, end, hdr, be) {
                continue;
            }

            let mut items: Vec<usize> = Vec::new();
            let mut body_ok = true;
            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Label(_) | RuleKind::Inst { .. } => items.push(idx),
                }
            }
            if !body_ok || items.len() < 16 {
                continue;
            }

            let mut p = 0usize;
            let at = |k: usize| items.get(k).map(|&i| &kinds[i]);
            let mask_mem: Option<SymExpr> = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(Reg8::E),
                        },
                    ..
                }) => {
                    p += 1;
                    None
                }
                Some(RuleKind::Inst {
                    inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                    ..
                }) => {
                    p += 1;
                    Some(addr.clone())
                }
                _ => continue,
            };
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 1;
            if mask_mem.is_none()
                && matches!(
                    at(p),
                    Some(RuleKind::Inst {
                        inst: LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(Reg8::E)
                        },
                        ..
                    })
                )
            {
                p += 1;
            }
            let rot_op = match at(p) {
                Some(RuleKind::Inst {
                    inst: LirInst::Rrca,
                    ..
                }) => ShiftOp::Rrc,
                Some(RuleKind::Inst {
                    inst: LirInst::Rlca,
                    ..
                }) => ShiftOp::Rlc,
                _ => continue,
            };
            p += 1;
            match &mask_mem {
                None => {
                    if !matches!(
                        at(p),
                        Some(RuleKind::Inst {
                            inst: LirInst::Ld8 {
                                dst: Reg8::E,
                                src: Op8::Reg(Reg8::A)
                            },
                            ..
                        })
                    ) {
                        continue;
                    }
                }
                Some(m_mask) => {
                    if !matches!(
                        at(p),
                        Some(RuleKind::Inst {
                            inst: LirInst::StMem8 {
                                addr,
                                src: Reg8::A
                            },
                            ..
                        }) if addr == m_mask
                    ) {
                        continue;
                    }
                }
            }
            p += 1;
            let exp_mask = if rot_op == ShiftOp::Rrc { 0x80 } else { 0x01 };
            let bb5_lbl = if matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::And,
                        src: Op8::Imm(m)
                    },
                    ..
                }) if *m == exp_mask
            ) {
                p += 1;
                match at(p) {
                    Some(RuleKind::Inst {
                        inst:
                            LirInst::Jr {
                                cond: Some(Cond::Z),
                                target: t,
                            }
                            | LirInst::Jp {
                                cond: Some(Cond::Z),
                                target: t,
                            },
                        ..
                    }) => {
                        p += 1;
                        t.clone()
                    }
                    _ => continue,
                }
            } else {
                match at(p) {
                    Some(RuleKind::Inst {
                        inst:
                            LirInst::Jr {
                                cond: Some(Cond::NC),
                                target: t,
                            }
                            | LirInst::Jp {
                                cond: Some(Cond::NC),
                                target: t,
                            },
                        ..
                    }) => {
                        p += 1;
                        t.clone()
                    }
                    _ => continue,
                }
            };
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Inc16(Reg16::HL),
                    ..
                })
            ) {
                continue;
            }
            p += 1;
            if !matches!(at(p), Some(RuleKind::Label(l)) if *l == bb5_lbl) {
                continue;
            }
            let bb5_line_idx = items[p];
            p += 1;
            let mut body_m_dy: Option<SymExpr> = None;
            if let Some(RuleKind::Inst {
                inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                ..
            }) = at(p)
                && matches!(
                    at(p + 1),
                    Some(RuleKind::Inst {
                        inst: LirInst::Ld8 {
                            dst: Reg8::D,
                            src: Op8::Reg(Reg8::A)
                        },
                        ..
                    })
                )
            {
                body_m_dy = Some(addr.clone());
                p += 2;
            }
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C)
                    },
                    ..
                })
            ) || !matches!(
                at(p + 1),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Sub,
                        src: Op8::Reg(Reg8::D)
                    },
                    ..
                })
            ) || !matches!(
                at(p + 2),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 3;
            let bb8_lbl = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::NC),
                            target: t,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NC),
                            target: t,
                        },
                    ..
                }) => {
                    p += 1;
                    t.clone()
                }
                _ => continue,
            };
            if matches!(at(p), Some(RuleKind::Label(_))) {
                p += 1;
            }
            let has_push_de = matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Push(Reg16::DE),
                    ..
                })
            );
            if has_push_de {
                p += 1;
            } else if mask_mem.is_none() {
                continue;
            }
            let m_sy = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Ld16Mem {
                            dst: Reg16::DE,
                            addr,
                        },
                    ..
                }) => {
                    p += 1;
                    addr.clone()
                }
                _ => continue,
            };
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 1;
            if has_push_de {
                if !matches!(
                    at(p),
                    Some(RuleKind::Inst {
                        inst: LirInst::Pop(Reg16::DE),
                        ..
                    })
                ) {
                    continue;
                }
                p += 1;
            }
            let m_dx = match at(p) {
                Some(RuleKind::Inst {
                    inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                    ..
                }) => {
                    p += 1;
                    addr.clone()
                }
                _ => continue,
            };
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Add,
                        src: Op8::Reg(Reg8::C)
                    },
                    ..
                })
            ) || !matches!(
                at(p + 1),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 2;
            if !matches!(at(p), Some(RuleKind::Label(l)) if *l == bb8_lbl) || p + 1 != items.len() {
                continue;
            }
            let bb8_line_idx = items[p];

            let (strip_dy, m_dy) = if let Some(m_dy) = body_m_dy {
                (None, m_dy)
            } else {
                let mut pre_dy: Option<(usize, usize, SymExpr)> = None;
                let mut q = hdr;
                while q > start {
                    q -= 1;
                    match &kinds[q] {
                        RuleKind::EmptyOrComment => continue,
                        RuleKind::Label(_) | RuleKind::Directive => break,
                        RuleKind::Inst {
                            inst:
                                LirInst::Ld8 {
                                    dst: Reg8::D,
                                    src: Op8::Reg(Reg8::A),
                                },
                            ..
                        } => {
                            let mut r = q;
                            while r > start && matches!(kinds[r - 1], RuleKind::EmptyOrComment) {
                                r -= 1;
                            }
                            if r > start
                                && let RuleKind::Inst {
                                    inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                                    ..
                                } = &kinds[r - 1]
                            {
                                pre_dy = Some((r - 1, q, addr.clone()));
                            }
                            break;
                        }
                        RuleKind::Inst {
                            inst:
                                LirInst::Ld16Mem { dst: Reg16::HL, .. }
                                | LirInst::Inc8(Op8::Reg(Reg8::B)),
                            ..
                        } => continue,
                        _ => break,
                    }
                }
                let Some((ld_a_dy, ld_d_a, m_dy)) = pre_dy else {
                    continue;
                };
                (Some((ld_a_dy, ld_d_a)), m_dy)
            };
            let Some(delta_dx) = sym_offset_delta(&m_dy, &m_dx) else {
                continue;
            };
            if let Some(ref m_mask) = mask_mem {
                let mask_str = m_mask.format_zilog();
                if ((be + 1)..end).any(|k| lines[k].contains(&mask_str)) {
                    continue;
                }
            }

            let exit_regs = RegSet::r8(Reg8::A)
                | RegSet::r8(Reg8::C)
                | RegSet::r16(Reg16::DE)
                | RegSet::r16(Reg16::HL);
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                exit_regs,
                FlagSet::ALL,
            ) {
                continue;
            }

            let mut pre_ins: Vec<LirLine> = vec![
                LirLine::from(LirInst::Push(Reg16::IX)),
                LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::IX,
                    val: m_dy,
                }),
            ];
            if let Some(m_mask) = mask_mem {
                pre_ins.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: m_mask,
                }));
                pre_ins.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Reg(Reg8::A),
                }));
                pre_ins.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                }));
                pre_ins.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::D),
                }));
            } else {
                pre_ins.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                }));
                pre_ins.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::E),
                }));
            }
            pre_ins.push(LirLine::from(LirInst::Ld16Mem {
                dst: Reg16::DE,
                addr: m_sy,
            }));

            let mut new_body: Vec<LirLine> = vec![
                lines[hdr].clone(),
                volatile_begin_line(),
                LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::C),
                }),
                volatile_end_line(),
                LirLine::from(LirInst::Shift8 {
                    op: rot_op,
                    target: Op8::Reg(Reg8::C),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::NC),
                    target: bb5_lbl,
                }),
                LirLine::from(LirInst::Inc16(Reg16::HL)),
                lines[bb5_line_idx].clone(),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Sub,
                    src: Op8::Indexed(IndexReg::IX, 0),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::NC),
                    target: bb8_lbl,
                }),
                LirLine::from(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE,
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Indexed(IndexReg::IX, delta_dx),
                }),
                lines[bb8_line_idx].clone(),
                lines[be].clone(),
                LirLine::from(LirInst::Pop(Reg16::IX)),
            ];

            let mut new_fn = Vec::with_capacity(fn_lines.len());
            for (idx, line) in lines.iter().enumerate().take(hdr).skip(start) {
                if let Some((ld_a_dy, ld_d_a)) = strip_dy
                    && (idx == ld_a_dy || idx == ld_d_a)
                {
                    continue;
                }
                new_fn.push(line.clone());
            }
            new_fn.append(&mut pre_ins);
            new_fn.append(&mut new_body);
            new_fn.extend_from_slice(&lines[(be + 1)..end]);
            fn_lines = new_fn;
            applied = true;
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    out
}

/// Optimize a Y-major Bresenham `djnz` loop (`xl_ymajor_solid`) directly into the 17-byte
/// `HL=off, DE=sy, C=mask, B=cnt, A=err, IX=&M_dx` kernel with zero RAM spills (#839).
pub(super) fn optimize_ymajor_bresenham_de_sy_ix(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 16);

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

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut applied = false;

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if applied {
                break;
            }
            let RuleKind::Inst {
                inst: LirInst::Djnz(target),
                ..
            } = kind
            else {
                continue;
            };
            let Some(&hdr) = label_pos.get(target.as_str()) else {
                continue;
            };
            if hdr >= be || has_external_entry(&kinds, &label_pos, start, end, hdr, be) {
                continue;
            }

            let mut items: Vec<usize> = Vec::new();
            let mut body_ok = true;
            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Label(_) | RuleKind::Inst { .. } => items.push(idx),
                }
            }
            if !body_ok || items.len() < 20 {
                continue;
            }

            let mut p = 0usize;
            let at = |k: usize| items.get(k).map(|&i| &kinds[i]);

            let m_off: Option<SymExpr> = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr,
                        },
                    ..
                }) if is_private_aun_ram(addr, uchiguri_base, priv_ranges) => {
                    p += 1;
                    Some(addr.clone())
                }
                _ => None,
            };
            let m_mask = match at(p) {
                Some(RuleKind::Inst {
                    inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                    ..
                }) if is_private_aun_ram(addr, uchiguri_base, priv_ranges) => {
                    p += 1;
                    addr.clone()
                }
                _ => continue,
            };
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 1;
            let m_sy = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Ld16Mem {
                            dst: Reg16::DE,
                            addr,
                        },
                    ..
                }) => {
                    p += 1;
                    addr.clone()
                }
                _ => continue,
            };
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 1;

            let stored_off_early = m_off.as_ref().is_some_and(|off| {
                matches!(
                    at(p),
                    Some(RuleKind::Inst {
                        inst: LirInst::St16Mem {
                            addr,
                            src: Reg16::HL
                        },
                        ..
                    }) if addr == off
                )
            });
            if stored_off_early {
                p += 1;
            }

            let m_dx = match at(p) {
                Some(RuleKind::Inst {
                    inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                    ..
                }) => {
                    p += 1;
                    addr.clone()
                }
                _ => continue,
            };
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) || !matches!(
                at(p + 1),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C)
                    },
                    ..
                })
            ) || !matches!(
                at(p + 2),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Cp,
                        src: Op8::Reg(Reg8::D)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 3;
            let lt_lbl = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::C),
                            target: t,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::C),
                            target: t,
                        },
                    ..
                }) => {
                    p += 1;
                    t.clone()
                }
                _ => continue,
            };

            if !stored_off_early
                && m_off.as_ref().is_some_and(|off| {
                    matches!(
                        at(p),
                        Some(RuleKind::Inst {
                            inst: LirInst::St16Mem {
                                addr,
                                src: Reg16::HL
                            },
                            ..
                        }) if addr == off
                    )
                })
            {
                p += 1;
            }
            if matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C)
                    },
                    ..
                })
            ) {
                p += 1;
            }
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Sub,
                        src: Op8::Reg(Reg8::D)
                    },
                    ..
                })
            ) || !matches!(
                at(p + 1),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 2;
            let join_lbl = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: None,
                            target: t,
                        }
                        | LirInst::Jp {
                            cond: None,
                            target: t,
                        },
                    ..
                }) => {
                    p += 1;
                    t.clone()
                }
                _ => continue,
            };

            if !matches!(at(p), Some(RuleKind::Label(l)) if *l == lt_lbl) {
                continue;
            }
            p += 1;
            if matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C)
                    },
                    ..
                })
            ) {
                p += 1;
            }
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Sub,
                        src: Op8::Reg(Reg8::D)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 1;
            let tmp_r = match at(p) {
                Some(RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst,
                            src: Op8::Reg(Reg8::A),
                        },
                    ..
                }) if matches!(dst, Reg8::C | Reg8::E) => {
                    p += 1;
                    *dst
                }
                _ => continue,
            };
            let m_dy = match at(p) {
                Some(RuleKind::Inst {
                    inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                    ..
                }) => {
                    p += 1;
                    addr.clone()
                }
                _ => continue,
            };
            if matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Add,
                        src: Op8::Reg(sr)
                    },
                    ..
                }) if *sr == tmp_r
            ) {
                p += 1;
            } else if matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) && matches!(
                at(p + 1),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(sr)
                    },
                    ..
                }) if *sr == tmp_r
            ) && matches!(
                at(p + 2),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Add,
                        src: Op8::Reg(Reg8::D)
                    },
                    ..
                })
            ) {
                p += 3;
            } else {
                continue;
            }
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A)
                    },
                    ..
                })
            ) {
                continue;
            }
            p += 1;

            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr
                    },
                    ..
                }) if *addr == m_mask
            ) {
                continue;
            }
            p += 1;
            let rot_op = match at(p) {
                Some(RuleKind::Inst {
                    inst: LirInst::Rrca,
                    ..
                }) => ShiftOp::Rrc,
                Some(RuleKind::Inst {
                    inst: LirInst::Rlca,
                    ..
                }) => ShiftOp::Rlc,
                _ => continue,
            };
            p += 1;
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::StMem8 {
                        addr,
                        src: Reg8::A
                    },
                    ..
                }) if *addr == m_mask
            ) {
                continue;
            }
            p += 1;
            let exp_mask = if rot_op == ShiftOp::Rrc { 0x80 } else { 0x01 };
            let tail_lbl = if matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::And,
                        src: Op8::Imm(m)
                    },
                    ..
                }) if *m == exp_mask
            ) {
                p += 1;
                match at(p) {
                    Some(RuleKind::Inst {
                        inst:
                            LirInst::Jr {
                                cond: Some(Cond::Z),
                                target: t,
                            }
                            | LirInst::Jp {
                                cond: Some(Cond::Z),
                                target: t,
                            },
                        ..
                    }) => {
                        p += 1;
                        t.clone()
                    }
                    _ => continue,
                }
            } else {
                match at(p) {
                    Some(RuleKind::Inst {
                        inst:
                            LirInst::Jr {
                                cond: Some(Cond::NC),
                                target: t,
                            }
                            | LirInst::Jp {
                                cond: Some(Cond::NC),
                                target: t,
                            },
                        ..
                    }) => {
                        p += 1;
                        t.clone()
                    }
                    _ => continue,
                }
            };
            if m_off.as_ref().is_some_and(|off| {
                matches!(
                    at(p),
                    Some(RuleKind::Inst {
                        inst: LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr
                        },
                        ..
                    }) if addr == off
                )
            }) {
                p += 1;
            }
            if !matches!(
                at(p),
                Some(RuleKind::Inst {
                    inst: LirInst::Inc16(Reg16::HL),
                    ..
                })
            ) {
                continue;
            }
            p += 1;
            if tail_lbl != join_lbl && matches!(at(p), Some(RuleKind::Label(l)) if *l == tail_lbl) {
                p += 1;
            }
            if m_off.as_ref().is_some_and(|off| {
                matches!(
                    at(p),
                    Some(RuleKind::Inst {
                        inst: LirInst::St16Mem {
                            addr,
                            src: Reg16::HL
                        },
                        ..
                    }) if addr == off
                )
            }) {
                p += 1;
            }
            if !matches!(at(p), Some(RuleKind::Label(l)) if *l == join_lbl) || p + 1 != items.len()
            {
                continue;
            }
            let join_line_idx = items[p];

            let Some(delta_dy) = sym_offset_delta(&m_dx, &m_dy) else {
                continue;
            };
            let mask_str = m_mask.format_zilog();
            let m_off_read_after = m_off
                .as_ref()
                .is_some_and(|off| ((be + 1)..end).any(|k| sym_overlaps_word(&lines[k], off)));
            let m_mask_read_after = ((be + 1)..end).any(|k| lines[k].contains(&mask_str));
            if m_off_read_after || m_mask_read_after {
                continue;
            }

            let exit_regs = RegSet::r8(Reg8::A)
                | RegSet::r8(Reg8::C)
                | RegSet::r16(Reg16::DE)
                | RegSet::r16(Reg16::HL);
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                exit_regs,
                FlagSet::ALL,
            ) {
                continue;
            }

            let mut pre_ins: Vec<LirLine> = vec![
                LirLine::from(LirInst::Push(Reg16::IX)),
                LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::IX,
                    val: m_dx,
                }),
                LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: m_mask,
                }),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Reg(Reg8::A),
                }),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C),
                }),
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::D),
                }),
            ];
            if let Some(off) = m_off {
                pre_ins.push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr: off,
                }));
            }
            pre_ins.push(LirLine::from(LirInst::Ld16Mem {
                dst: Reg16::DE,
                addr: m_sy,
            }));

            let mut new_body: Vec<LirLine> = vec![
                lines[hdr].clone(),
                volatile_begin_line(),
                LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::C),
                }),
                volatile_end_line(),
                LirLine::from(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE,
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Sub,
                    src: Op8::Indexed(IndexReg::IX, 0),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::NC),
                    target: join_lbl.clone(),
                }),
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Indexed(IndexReg::IX, delta_dy),
                }),
                LirLine::from(LirInst::Shift8 {
                    op: rot_op,
                    target: Op8::Reg(Reg8::C),
                }),
                LirLine::from(LirInst::Jr {
                    cond: Some(Cond::NC),
                    target: join_lbl,
                }),
                LirLine::from(LirInst::Inc16(Reg16::HL)),
                lines[join_line_idx].clone(),
                lines[be].clone(),
                LirLine::from(LirInst::Pop(Reg16::IX)),
            ];

            let mut new_fn = Vec::with_capacity(fn_lines.len());
            new_fn.extend_from_slice(&lines[start..hdr]);
            new_fn.append(&mut pre_ins);
            new_fn.append(&mut new_body);
            new_fn.extend_from_slice(&lines[(be + 1)..end]);
            fn_lines = new_fn;
            applied = true;
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    out
}
