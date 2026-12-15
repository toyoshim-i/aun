//! Targeted Z80 LIR peephole optimizations (#626, #625, #620, #623).

use super::buffer::LineBuffer;
use super::index_copy::is_dead_at;
use super::{RuleKind, is_intra_fn_label, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion,
    MemoryAddress, MemoryKind, Op8, Reg8, Reg16, RegSet, StackEffect, SymExpr,
};
use std::collections::HashMap;

fn reg8_to_regset(r: Reg8) -> RegSet {
    RegSet::r8(r)
}

pub(super) fn is_barrier_comment(line: &LirLine) -> bool {
    matches!(
        line.annotations.region,
        Some(
            LirRegion::AsmBegin
                | LirRegion::AsmEnd
                | LirRegion::VolatileBegin
                | LirRegion::VolatileEnd
        )
    )
}

pub(super) fn next_inst_idx(
    lines: &[LirLine],
    kinds: &[RuleKind],
    mut idx: usize,
    end: usize,
) -> Option<usize> {
    while idx < end {
        match &kinds[idx] {
            RuleKind::EmptyOrComment => {
                if is_barrier_comment(&lines[idx]) {
                    return None;
                }
                idx += 1;
            }
            RuleKind::Inst { .. } => return Some(idx),
            _ => return None,
        }
    }
    None
}

pub(super) fn partition_fn_spans(lines: &[LirLine], kinds: &[RuleKind]) -> Vec<(usize, usize)> {
    let mut fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_fn: Option<&str> = None;
    let mut in_asm = false;
    for (idx, kind) in kinds.iter().enumerate() {
        match lines[idx].annotations.region {
            Some(LirRegion::AsmBegin) => {
                in_asm = true;
                continue;
            }
            Some(LirRegion::AsmEnd) => {
                in_asm = false;
                continue;
            }
            _ => {}
        }
        if in_asm {
            continue;
        }
        let is_new = match kind {
            RuleKind::Label(lbl) => cur_fn.is_none() || !is_intra_fn_label(lbl, cur_fn),
            RuleKind::Directive => true,
            _ => false,
        };
        if is_new {
            if idx > cur_start {
                fn_spans.push((cur_start, idx));
            }
            cur_start = idx;
            cur_fn = match kind {
                RuleKind::Label(lbl) => Some(lbl.as_str()),
                _ => None,
            };
        }
    }
    if cur_start < lines.len() {
        fn_spans.push((cur_start, lines.len()));
    }
    fn_spans
}

pub(super) fn inst_of(line: &LirLine) -> Option<&LirInst> {
    match &line.item {
        LirItem::Inst(inst) => Some(inst),
        _ => None,
    }
}

fn parse_cond_branch(inst: &LirInst) -> Option<(bool, Cond, &str)> {
    match inst {
        LirInst::Jr {
            cond: Some(c),
            target,
        } => Some((true, *c, target.as_str())),
        LirInst::Jp {
            cond: Some(c),
            target,
        } => Some((false, *c, target.as_str())),
        _ => None,
    }
}

fn make_cond_branch(is_jr: bool, cond: Cond, target: &str) -> LirLine {
    if is_jr {
        LirLine::from(LirInst::Jr {
            cond: Some(cond),
            target: target.to_string(),
        })
    } else {
        LirLine::from(LirInst::Jp {
            cond: Some(cond),
            target: target.to_string(),
        })
    }
}

/// Scans backwards within the current basic block before `before_idx` (stopping at labels,
/// directives, barriers, or writes to `A` / `r_lim`) and returns `(a_holds_rlim, rlim_nonzero)`:
/// - `a_holds_rlim`: `true` if `A == r_lim` at `before_idx` (e.g. `ld a, b; ld (0xEF6A), a`).
/// - `rlim_nonzero`: `true` if `r_lim != 0` is proven at `before_idx` via an earlier
///   `or a | and a | cp 0` + `ret z | jp z | jr z` guard on `A` while `A == r_lim` (#626).
fn scan_a_and_nonzero_before(
    lines: &[LirLine],
    kinds: &[RuleKind],
    fn_s: usize,
    before_idx: usize,
    r_lim: Reg8,
) -> (bool, bool) {
    let mut a_holds_rlim = false;
    let mut rlim_nonzero = false;
    let mut saw_z_exit = false;
    let mut saw_a_zero_test_with_exit = false;
    let mut steps = 0usize;
    let mut k = before_idx;
    while k > fn_s && steps < 16 {
        k -= 1;
        if is_barrier_comment(&lines[k]) {
            break;
        }
        match &kinds[k] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Label(_) | RuleKind::Directive => break,
            RuleKind::Inst { .. } => {}
        }
        let Some(inst) = inst_of(&lines[k]) else {
            break;
        };
        steps += 1;

        if matches!(
            inst,
            LirInst::Ret(Some(Cond::Z))
                | LirInst::Jp {
                    cond: Some(Cond::Z),
                    ..
                }
                | LirInst::Jr {
                    cond: Some(Cond::Z),
                    ..
                }
        ) {
            saw_z_exit = true;
            continue;
        }
        if saw_z_exit
            && matches!(
                inst,
                LirInst::Alu8 {
                    op: AluOp8::Or | AluOp8::And,
                    src: Op8::Reg(Reg8::A),
                } | LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Imm(0),
                }
            )
        {
            saw_z_exit = false;
            saw_a_zero_test_with_exit = true;
            if a_holds_rlim {
                rlim_nonzero = true;
                break;
            }
            continue;
        }
        saw_z_exit = false;

        if matches!(
            inst,
            LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            } if *r == r_lim
        ) || matches!(
            inst,
            LirInst::Ld8 {
                dst,
                src: Op8::Reg(Reg8::A),
            } if *dst == r_lim
        ) {
            a_holds_rlim = true;
            if saw_a_zero_test_with_exit {
                rlim_nonzero = true;
                break;
            }
            continue;
        }

        let eff = inst.effects();
        if eff.flow != ControlFlow::Next || eff.unknown {
            break;
        }
        if eff.writes.intersects(reg8_to_regset(r_lim))
            || eff.writes.intersects(RegSet::r8(Reg8::A))
        {
            break;
        }
    }
    (a_holds_rlim, rlim_nonzero)
}

/// #626: Simplify 0-initialized unsigned loop entry guard:
/// `ld r_lim, a; ld r_zero, 0x00; ld a, r_zero; cp r_lim; jp|jr nc|c, tgt`
/// -> `or a; jp|jr z, tgt; ld r_lim, a; ld r_zero, 0x00` (when `r_lim`/`r_zero` dead at `tgt`),
/// or `ld r_lim, a; ld r_zero, 0x00; or a; jp|jr z|nz, tgt` otherwise.
/// Also handles `ld r_zero, 0x00; ld a, r_zero; cp r_lim; jp|jr nc, tgt` when `r_zero` is dead
/// at `tgt` (letting `reg_cache` drop `ld a, r_lim` if `A` already holds `r_lim`).
pub(super) fn simplify_zero_init_loop_guards(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut in_asm = false;
        let mut i = fn_s;
        while i < fn_e {
            if matches!(lines[i].annotations.region, Some(LirRegion::AsmBegin)) {
                in_asm = true;
            } else if matches!(lines[i].annotations.region, Some(LirRegion::AsmEnd)) {
                in_asm = false;
            }
            if in_asm {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            // Form 1: `ld r_lim, a; (ld r_zero, 0; ld a, r_zero | xor a; ld r_zero, a); cp r_lim; jp|jr nc|c, tgt`
            if let Some(&LirInst::Ld8 {
                dst: r_lim,
                src: Op8::Reg(Reg8::A),
            }) = inst_of(&lines[i])
                && r_lim != Reg8::A
                && let Some(i1) = next_inst_idx(lines, &kinds, i + 1, fn_e)
                && let Some(i2) = next_inst_idx(lines, &kinds, i1 + 1, fn_e)
                && let Some(i3) = next_inst_idx(lines, &kinds, i2 + 1, fn_e)
                && let Some(i4) = next_inst_idx(lines, &kinds, i3 + 1, fn_e)
            {
                let zero_r = match (inst_of(&lines[i1]), inst_of(&lines[i2])) {
                    (
                        Some(&LirInst::Ld8 {
                            dst: rz,
                            src: Op8::Imm(0),
                        }),
                        Some(&LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(rz2),
                        }),
                    ) if rz != Reg8::A && rz != r_lim && rz == rz2 => Some(rz),
                    (
                        Some(&LirInst::Alu8 {
                            op: AluOp8::Xor,
                            src: Op8::Reg(Reg8::A),
                        }),
                        Some(&LirInst::Ld8 {
                            dst: rz,
                            src: Op8::Reg(Reg8::A),
                        }),
                    ) if rz != Reg8::A && rz != r_lim => Some(rz),
                    _ => None,
                };
                if let Some(r_zero) = zero_r
                    && matches!(
                        inst_of(&lines[i3]),
                        Some(&LirInst::Alu8 {
                            op: AluOp8::Cp,
                            src: Op8::Reg(r),
                        }) if r == r_lim
                    )
                    && let Some((is_jr, cond, tgt)) =
                        inst_of(&lines[i4]).and_then(parse_cond_branch)
                    && matches!(cond, Cond::NC | Cond::C)
                    && let Some(&tgt_pos) = label_pos.get(tgt)
                {
                    let is_nc = cond == Cond::NC;
                    let new_cond = if is_nc { Cond::Z } else { Cond::NZ };
                    let (z_pos, nz_pos) = if is_nc {
                        (tgt_pos, i4 + 1)
                    } else {
                        (i4 + 1, tgt_pos)
                    };
                    if is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        nz_pos,
                        RegSet::r8(Reg8::A),
                        FlagSet::ALL,
                    ) && is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        z_pos,
                        RegSet::NONE,
                        FlagSet::ALL,
                    ) {
                        let r_zero_dead_at_exit = is_nc
                            && is_dead_at(
                                lines,
                                &kinds,
                                fn_e,
                                &label_pos,
                                tgt_pos,
                                reg8_to_regset(r_zero),
                                FlagSet::NONE,
                            );
                        let r_lim_dead_at_exit = r_zero_dead_at_exit
                            && is_dead_at(
                                lines,
                                &kinds,
                                fn_e,
                                &label_pos,
                                tgt_pos,
                                reg8_to_regset(r_lim),
                                FlagSet::NONE,
                            );
                        let ld_lim = LirLine::from(LirInst::Ld8 {
                            dst: r_lim,
                            src: Op8::Reg(Reg8::A),
                        });
                        let ld_zero = LirLine::from(LirInst::Ld8 {
                            dst: r_zero,
                            src: Op8::Imm(0),
                        });
                        let or_a = LirLine::from(LirInst::Alu8 {
                            op: AluOp8::Or,
                            src: Op8::Reg(Reg8::A),
                        });
                        let br = make_cond_branch(is_jr, new_cond, tgt);
                        if r_lim_dead_at_exit {
                            out.push(or_a);
                            out.push(br);
                            out.push(ld_lim);
                            out.push(ld_zero);
                        } else if r_zero_dead_at_exit {
                            out.push(ld_lim);
                            out.push(or_a);
                            out.push(br);
                            out.push(ld_zero);
                        } else {
                            out.push(ld_lim);
                            out.push(ld_zero);
                            out.push(or_a);
                            out.push(br);
                        }
                        changed = true;
                        i = i4 + 1;
                        continue;
                    }
                }
            }

            // Form 2: `ld r_zero, 0x00; ld a, r_zero; cp r_lim; jp|jr nc|c, tgt`
            // (and `xor a; ld r_zero, a; cp r_lim; jp|jr nc|c, tgt`).
            if let Some(i1) = next_inst_idx(lines, &kinds, i + 1, fn_e)
                && let Some(i2) = next_inst_idx(lines, &kinds, i1 + 1, fn_e)
                && let Some(i3) = next_inst_idx(lines, &kinds, i2 + 1, fn_e)
                && let Some(r_zero) = match (inst_of(&lines[i]), inst_of(&lines[i1])) {
                    (
                        Some(&LirInst::Ld8 {
                            dst: rz,
                            src: Op8::Imm(0),
                        }),
                        Some(&LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(rz2),
                        }),
                    ) if rz != Reg8::A && rz == rz2 => Some(rz),
                    (
                        Some(&LirInst::Alu8 {
                            op: AluOp8::Xor,
                            src: Op8::Reg(Reg8::A),
                        }),
                        Some(&LirInst::Ld8 {
                            dst: rz,
                            src: Op8::Reg(Reg8::A),
                        }),
                    ) if rz != Reg8::A => Some(rz),
                    _ => None,
                }
                && let Some(&LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Reg(r_lim),
                }) = inst_of(&lines[i2])
                && r_lim != Reg8::A
                && r_lim != r_zero
                && let Some((is_jr, cond, tgt)) = inst_of(&lines[i3]).and_then(parse_cond_branch)
                && matches!(cond, Cond::NC | Cond::C)
                && let Some(&tgt_pos) = label_pos.get(tgt)
            {
                let (a_holds_rlim, rlim_nonzero) =
                    scan_a_and_nonzero_before(lines, &kinds, fn_s, i, r_lim);
                let is_nc = cond == Cond::NC;
                let (z_pos, nz_pos) = if is_nc {
                    (tgt_pos, i3 + 1)
                } else {
                    (i3 + 1, tgt_pos)
                };
                if rlim_nonzero
                    && is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        nz_pos,
                        RegSet::r8(Reg8::A),
                        FlagSet::ALL,
                    )
                {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: r_zero,
                        src: Op8::Imm(0),
                    }));
                    if !is_nc {
                        out.push(if is_jr {
                            LirLine::from(LirInst::Jr {
                                cond: None,
                                target: tgt.to_string(),
                            })
                        } else {
                            LirLine::from(LirInst::Jp {
                                cond: None,
                                target: tgt.to_string(),
                            })
                        });
                    }
                    changed = true;
                    i = i3 + 1;
                    continue;
                }
                let a_dead_nz = is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    nz_pos,
                    RegSet::r8(Reg8::A),
                    FlagSet::ALL,
                );
                let flags_dead_z = is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    z_pos,
                    RegSet::NONE,
                    FlagSet::ALL,
                );
                let r_zero_dead_at_exit = is_nc
                    && is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        tgt_pos,
                        reg8_to_regset(r_zero),
                        FlagSet::NONE,
                    );
                if a_holds_rlim && a_dead_nz && flags_dead_z {
                    let new_cond = if is_nc { Cond::Z } else { Cond::NZ };
                    let ld_zero = LirLine::from(LirInst::Ld8 {
                        dst: r_zero,
                        src: Op8::Imm(0),
                    });
                    let or_a = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    });
                    let br = make_cond_branch(is_jr, new_cond, tgt);
                    if r_zero_dead_at_exit {
                        out.push(or_a);
                        out.push(br);
                        out.push(ld_zero);
                    } else {
                        out.push(ld_zero);
                        out.push(or_a);
                        out.push(br);
                    }
                    changed = true;
                    i = i3 + 1;
                    continue;
                }
                if is_nc && a_dead_nz && flags_dead_z && r_zero_dead_at_exit {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r_lim),
                    }));
                    out.push(LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    }));
                    out.push(make_cond_branch(is_jr, Cond::Z, tgt));
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: r_zero,
                        src: Op8::Imm(0),
                    }));
                    changed = true;
                    i = i3 + 1;
                    continue;
                }
            }

            out.push(lines[i].clone());
            i += 1;
        }
    }
    (out, changed)
}

fn sym_to_abs_ram_addr(expr: &SymExpr, uchiguri_base: Option<u16>) -> Option<u16> {
    match (expr, uchiguri_base) {
        (SymExpr::Sym(s), Some(base)) if s == "__aun_ram" => Some(base),
        (SymExpr::SymOffset(s, off), Some(base)) if s == "__aun_ram" && *off >= 0 => {
            Some(base.wrapping_add(*off as u16))
        }
        (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
        (SymExpr::SymOffset(s, off), None) if s == "__aun_ram" && *off >= 0 => Some(*off as u16),
        (SymExpr::Addr(a), None) => Some(*a),
        _ => None,
    }
}

fn parse_aun_ram_off(expr: &SymExpr) -> Option<u16> {
    match expr {
        SymExpr::Sym(s) if s == "__aun_ram" => Some(0),
        SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => Some(*off as u16),
        _ => None,
    }
}

fn index_reg_to_r16(reg: IndexReg) -> Reg16 {
    match reg {
        IndexReg::IX => Reg16::IX,
        IndexReg::IY => Reg16::IY,
    }
}

fn is_disjoint_private_ram(
    off: u16,
    sb_range: Option<(u16, u16)>,
    priv_ranges: Option<&[(u16, u16)]>,
    allow_priv: bool,
) -> bool {
    if let Some((s, e)) = sb_range
        && off >= s
        && off < e
    {
        return true;
    }
    if allow_priv
        && let Some(ranges) = priv_ranges
        && ranges.iter().any(|&(s, e)| off >= s && off < e)
    {
        return true;
    }
    false
}

/// #625: Eliminate dead intermediate `ld (ix + d), _` / `ld (iy + d), _` stores that are
/// unconditionally overwritten by another store to the exact same `(ix + d)` / `(iy + d)` in the
/// same basic block with no intervening read of `(ix + d)`, call, barrier, or aliasing access.
/// Also drops an immediately preceding `ld r, (hl)` / `ld r, _` that fed only the dead store.
pub(super) fn eliminate_dead_indexed_stores(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => Some(lbl.strip_suffix("__ix").unwrap_or(lbl.as_str())),
            _ => None,
        };
        let sb_range = fn_name.and_then(|f| fn_sb_ranges.get(f).copied());
        let priv_ranges = fn_name.and_then(|f| fn_private_ranges.get(f).map(Vec::as_slice));
        // If `IX` or `IY` is ever loaded with an `__aun_ram` address inside this function,
        // it might point into `fn_private_ranges`, so only `fn_sb_ranges` (non-escaped spills)
        // are provably disjoint from `(ix + d)` / `(iy + d)`.
        let mut ix_loads_ram = false;
        let mut iy_loads_ram = false;
        for line in &lines[fn_s..fn_e] {
            if let Some(LirInst::Ld16Imm { dst, val }) = inst_of(line)
                && parse_aun_ram_off(val).is_some()
            {
                if *dst == Reg16::IX {
                    ix_loads_ram = true;
                } else if *dst == Reg16::IY {
                    iy_loads_ram = true;
                }
            }
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut drop = vec![false; fn_e - fn_s];
        let mut in_asm = false;
        let mut in_volatile = false;
        let mut hl_ram_off: Option<u16> = None;
        let mut prev_inst: Option<usize> = None;

        for i in fn_s..fn_e {
            match lines[i].annotations.region {
                Some(LirRegion::AsmBegin) => in_asm = true,
                Some(LirRegion::AsmEnd) => {
                    in_asm = false;
                    hl_ram_off = None;
                    prev_inst = None;
                }
                Some(LirRegion::VolatileBegin) => in_volatile = true,
                Some(LirRegion::VolatileEnd) => {
                    in_volatile = false;
                    hl_ram_off = None;
                    prev_inst = None;
                }
                _ => {}
            }
            if in_asm || in_volatile {
                continue;
            }
            match &kinds[i] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Label(_) | RuleKind::Directive => {
                    hl_ram_off = None;
                    prev_inst = None;
                    continue;
                }
                RuleKind::Inst { .. } => {}
            }

            let Some(inst) = inst_of(&lines[i]) else {
                hl_ram_off = None;
                prev_inst = None;
                continue;
            };

            if let LirInst::LdInd8 { reg, disp, src } = *inst {
                let idx_r16 = index_reg_to_r16(reg);
                let allow_priv = match reg {
                    IndexReg::IX => !ix_loads_ram,
                    IndexReg::IY => !iy_loads_ram,
                };
                let mut scan_hl = hl_ram_off;
                let mut overwritten = false;
                for j in (i + 1)..fn_e {
                    if is_barrier_comment(&lines[j]) {
                        break;
                    }
                    match &kinds[j] {
                        RuleKind::EmptyOrComment => continue,
                        RuleKind::Label(_) | RuleKind::Directive => break,
                        RuleKind::Inst { .. } => {}
                    }
                    let Some(jinst) = inst_of(&lines[j]) else {
                        break;
                    };
                    if let LirInst::LdInd8 {
                        reg: r2, disp: d2, ..
                    } = *jinst
                        && r2 == reg
                        && d2 == disp
                    {
                        overwritten = true;
                        break;
                    }
                    let eff = jinst.effects();
                    if eff.flow != ControlFlow::Next
                        || eff.unknown
                        || eff.io
                        || eff.changes_interrupts
                        || eff.writes.intersects(RegSet::r16(idx_r16))
                    {
                        break;
                    }
                    let mut may_read_slot = false;
                    for mem in eff.memory.iter().flatten() {
                        if matches!(mem.kind, MemoryKind::Read | MemoryKind::ReadWrite) {
                            let safe = match mem.address {
                                MemoryAddress::Indirect { base, displacement }
                                    if base == idx_r16
                                        && displacement != i16::from(disp)
                                        && mem.size == crate::lir::MemorySize::Bytes(1) =>
                                {
                                    true
                                }
                                MemoryAddress::Indirect {
                                    base: Reg16::SP, ..
                                } => true,
                                MemoryAddress::Indirect {
                                    base: Reg16::HL,
                                    displacement: 0,
                                } => scan_hl.is_some_and(|off| {
                                    let abs = uchiguri_base.unwrap_or(0).wrapping_add(off);
                                    is_disjoint_private_ram(abs, sb_range, priv_ranges, allow_priv)
                                }),
                                MemoryAddress::Fixed(sym) => {
                                    sym_to_abs_ram_addr(sym, uchiguri_base).is_some_and(|abs| {
                                        is_disjoint_private_ram(
                                            abs,
                                            sb_range,
                                            priv_ranges,
                                            allow_priv,
                                        )
                                    })
                                }
                                _ => false,
                            };
                            if !safe {
                                may_read_slot = true;
                                break;
                            }
                        }
                    }
                    if may_read_slot {
                        break;
                    }
                    // Advance tracked HL `__aun_ram` pointer inside the scan window.
                    match jinst {
                        LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val,
                        } => scan_hl = parse_aun_ram_off(val),
                        LirInst::Inc16(Reg16::HL) => {
                            scan_hl = scan_hl.and_then(|o| o.checked_add(1));
                        }
                        LirInst::Dec16(Reg16::HL) => {
                            scan_hl = scan_hl.and_then(|o| o.checked_sub(1));
                        }
                        _ if eff.writes.intersects(RegSet::r16(Reg16::HL)) => scan_hl = None,
                        _ => {}
                    }
                }

                if overwritten {
                    drop[i - fn_s] = true;
                    changed = true;
                    // Also drop an immediately preceding pure load `ld r, (hl)` / `ld r, ...`
                    // feeding only the dropped store when `r` is dead right after `i`.
                    if let Op8::Reg(src_r) = src
                        && let Some(pi) = prev_inst
                        && !drop[pi - fn_s]
                        && let Some(LirInst::Ld8 { dst: pdst, .. }) = inst_of(&lines[pi])
                        && *pdst == src_r
                        && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            i + 1,
                            RegSet::r8(src_r),
                            FlagSet::NONE,
                        )
                    {
                        drop[pi - fn_s] = true;
                    }
                }
            }

            // Advance main BB HL tracking.
            let eff = inst.effects();
            if eff.flow != ControlFlow::Next || eff.unknown {
                hl_ram_off = None;
                prev_inst = None;
            } else {
                match inst {
                    LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val,
                    } => hl_ram_off = parse_aun_ram_off(val),
                    LirInst::Inc16(Reg16::HL) => {
                        hl_ram_off = hl_ram_off.and_then(|o| o.checked_add(1));
                    }
                    LirInst::Dec16(Reg16::HL) => {
                        hl_ram_off = hl_ram_off.and_then(|o| o.checked_sub(1));
                    }
                    _ if eff.writes.intersects(RegSet::r16(Reg16::HL)) => hl_ram_off = None,
                    _ => {}
                }
                prev_inst = Some(i);
            }
        }

        for idx in fn_s..fn_e {
            if !drop[idx - fn_s] {
                out.push(lines[idx].clone());
            }
        }
    }
    (out, changed)
}

/// #621: Canonicalize `u8`-indexed ROM/RAM table lookups so `ld de, SYM` precedes
/// `ld l, r; ld h, 0x00; add hl, de` (when `r` is not `D`/`E`/`H`/`L`).
/// Because `ld de, SYM` preserves `A`/`B`/`C`/`H`/`L` and flags, moving it first exposes an
/// identical 5-byte `ld l, a; ld h, 0x00; add hl, de; ld a, (hl)` suffix across distinct tables
/// for the Z80 outliner under `goal = "size"`.
pub(super) fn reorder_u8_table_idx_de_first(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let mut in_asm = false;
    let mut i = 0usize;
    let n = lines.len();

    while i < n {
        match lines[i].annotations.region {
            Some(LirRegion::AsmBegin) => in_asm = true,
            Some(LirRegion::AsmEnd) => in_asm = false,
            _ => {}
        }
        if !in_asm
            && let Some(i1) = next_inst_idx(lines, &kinds, i + 1, n)
            && let Some(i2) = next_inst_idx(lines, &kinds, i1 + 1, n)
            && let Some(i3) = next_inst_idx(lines, &kinds, i2 + 1, n)
        {
            let idx_reg = match (inst_of(&lines[i]), inst_of(&lines[i1])) {
                (
                    Some(&LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(r),
                    }),
                    Some(&LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(0),
                    }),
                )
                | (
                    Some(&LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(0),
                    }),
                    Some(&LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(r),
                    }),
                ) if matches!(r, Reg8::A | Reg8::B | Reg8::C) => Some(r),
                _ => None,
            };
            if let Some(r) = idx_reg
                && matches!(
                    inst_of(&lines[i2]),
                    Some(LirInst::Ld16Imm { dst: Reg16::DE, .. })
                )
                && matches!(
                    inst_of(&lines[i3]),
                    Some(LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    })
                )
            {
                // Preserve any non-barrier comments between i..=i3 before the reordered sequence.
                for line in &lines[i..=i3] {
                    if matches!(line.item, LirItem::Comment(_) | LirItem::Blank) {
                        out.push(line.clone());
                    }
                }
                out.push(lines[i2].clone());
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(r),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(0),
                }));
                out.push(lines[i3].clone());
                changed = true;
                i = i3 + 1;
                continue;
            }
        }
        out.push(lines[i].clone());
        i += 1;
    }
    (out, changed)
}

fn sym_expr_fixed_disjoint(a: &SymExpr, a_sz: u16, b: &SymExpr, b_sz: u16) -> bool {
    match (a, b) {
        (SymExpr::Addr(a0), SymExpr::Addr(b0)) => {
            let a_end = u32::from(*a0) + u32::from(a_sz);
            let b_end = u32::from(*b0) + u32::from(b_sz);
            a_end <= u32::from(*b0) || b_end <= u32::from(*a0)
        }
        (SymExpr::Sym(sa), SymExpr::Sym(sb)) => sa != sb,
        (SymExpr::Sym(sa), SymExpr::SymOffset(sb, bo)) => {
            sa != sb || i32::from(*bo) >= i32::from(a_sz) || (i32::from(*bo) + i32::from(b_sz)) <= 0
        }
        (SymExpr::SymOffset(sa, ao), SymExpr::Sym(sb)) => {
            sa != sb || i32::from(*ao) >= i32::from(b_sz) || (i32::from(*ao) + i32::from(a_sz)) <= 0
        }
        (SymExpr::SymOffset(sa, ao), SymExpr::SymOffset(sb, bo)) => {
            if sa != sb {
                return true;
            }
            let a0 = i32::from(*ao);
            let a1 = a0 + i32::from(a_sz);
            let b0 = i32::from(*bo);
            let b1 = b0 + i32::from(b_sz);
            a1 <= b0 || b1 <= a0
        }
        _ => false,
    }
}

fn pair_hi_lo(r: Reg16) -> Option<(Reg8, Reg8)> {
    match r {
        Reg16::BC => Some((Reg8::B, Reg8::C)),
        Reg16::DE => Some((Reg8::D, Reg8::E)),
        Reg16::HL => Some((Reg8::H, Reg8::L)),
        _ => None,
    }
}

/// #620: Eliminate 16-bit `HL/DE/BC -> __aun_ram -> BC/DE/HL` spill bounces within a basic block.
/// When `ld (addr), src_pair` is followed (with no intervening write to `src_pair` or `addr`) by
/// `ld dst_pair, (addr)`, replace the 4-byte `ED`-prefixed reload with:
/// - `ex de, hl` (1 B / 4 T) when swapping `HL <-> DE` and `src_pair` is dead after the reload,
/// - `ld hi_dst, hi_src; ld lo_dst, lo_src` (2 B / 8 T) otherwise,
/// - nothing (0 B) when `dst_pair == src_pair`.
///
/// Subsequent dead-scratch-store passes then drop `ld (addr), src_pair` if `addr` has no other
/// remaining readers.
pub(super) fn eliminate_ram_pair_bounces(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => Some(lbl.strip_suffix("__ix").unwrap_or(lbl.as_str())),
            _ => None,
        };
        let sb_range = fn_name.and_then(|f| fn_sb_ranges.get(f).copied());
        let priv_ranges = fn_name.and_then(|f| fn_private_ranges.get(f).map(Vec::as_slice));

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // Per-line replacement (None = keep original line, Some(vec) = replace with vec),
        // optional lines inserted immediately after line `i`, and claimed indices to avoid
        // overlapping rewrites in one pass.
        let mut replacements: Vec<Option<Vec<LirLine>>> = vec![None; fn_e - fn_s];
        let mut inserts_after: Vec<Vec<LirLine>> = vec![Vec::new(); fn_e - fn_s];
        let mut claimed: Vec<bool> = vec![false; fn_e - fn_s];
        let fn_takes_ram_addr = (fn_s..fn_e).any(|idx| {
            matches!(
                inst_of(&lines[idx]),
                Some(LirInst::Ld16Imm { val, .. }) if parse_aun_ram_off(val).is_some()
            )
        });
        let mut in_asm = false;
        let mut in_volatile = false;

        for i in fn_s..fn_e {
            match lines[i].annotations.region {
                Some(LirRegion::AsmBegin) => in_asm = true,
                Some(LirRegion::AsmEnd) => in_asm = false,
                Some(LirRegion::VolatileBegin) => in_volatile = true,
                Some(LirRegion::VolatileEnd) => in_volatile = false,
                _ => {}
            }
            if in_asm || in_volatile || claimed[i - fn_s] || replacements[i - fn_s].is_some() {
                continue;
            }
            let Some(LirInst::St16Mem { addr, src }) = inst_of(&lines[i]) else {
                continue;
            };
            let Some((src_hi, src_lo)) = pair_hi_lo(*src) else {
                continue;
            };
            let abs_ram = sym_to_abs_ram_addr(addr, uchiguri_base);
            let is_sb = abs_ram.is_some_and(|abs| {
                sb_range.is_some_and(|(s, e)| abs >= s && abs.saturating_add(2) <= e)
            });
            let is_priv = abs_ram.is_some_and(|abs| {
                priv_ranges.is_some_and(|rs| {
                    rs.iter()
                        .any(|&(s, e)| abs >= s && abs.saturating_add(2) <= e)
                })
            });

            // Scan backwards within the same basic block to discover known constant high/low
            // bytes of `src` (e.g. `ld h, 0x00` right before `ld (__aun_ram + 3), hl` in #620).
            let mut src_hi_const: Option<u8> = None;
            let mut src_lo_const: Option<u8> = None;
            let mut hi_done = false;
            let mut lo_done = false;
            let mut back_steps = 0usize;
            let mut bk = i;
            while bk > fn_s && back_steps < 8 && !(hi_done && lo_done) {
                bk -= 1;
                if is_barrier_comment(&lines[bk]) {
                    break;
                }
                match &kinds[bk] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { .. } => {}
                }
                let Some(binst) = inst_of(&lines[bk]) else {
                    break;
                };
                back_steps += 1;
                match binst {
                    LirInst::Ld8 {
                        dst,
                        src: Op8::Imm(imm),
                    } => {
                        if *dst == src_hi && !hi_done {
                            src_hi_const = Some(*imm);
                            hi_done = true;
                        } else if *dst == src_lo && !lo_done {
                            src_lo_const = Some(*imm);
                            lo_done = true;
                        }
                    }
                    LirInst::Ld16Imm {
                        dst,
                        val: SymExpr::Addr(a),
                    } if *dst == *src => {
                        if !hi_done {
                            src_hi_const = Some((*a >> 8) as u8);
                            hi_done = true;
                        }
                        if !lo_done {
                            src_lo_const = Some((*a & 0xFF) as u8);
                            lo_done = true;
                        }
                    }
                    _ => {
                        let beff = binst.effects();
                        if beff.flow != ControlFlow::Next || beff.unknown {
                            break;
                        }
                        if beff.writes.intersects(RegSet::r8(src_hi)) {
                            hi_done = true;
                        }
                        if beff.writes.intersects(RegSet::r8(src_lo)) {
                            lo_done = true;
                        }
                    }
                }
            }

            let mut src_clobbered = false;
            let mut touched_regs = RegSet::NONE;
            let mut noop_writes: Vec<usize> = Vec::new();
            let mut scan_insts = 0usize;

            for j in (i + 1)..fn_e {
                if is_barrier_comment(&lines[j]) {
                    break;
                }
                match &kinds[j] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { .. } => {}
                }
                if claimed[j - fn_s] || replacements[j - fn_s].is_some() {
                    break;
                }
                let Some(jinst) = inst_of(&lines[j]) else {
                    break;
                };
                scan_insts += 1;
                if scan_insts > 24 {
                    break;
                }
                if let LirInst::Ld16Mem { dst, addr: addr2 } = jinst
                    && addr2 == addr
                    && let Some((dst_hi, dst_lo)) = pair_hi_lo(*dst)
                {
                    if !src_clobbered {
                        // Drop any redundant no-op `ld h/l, same_imm` seen before this reload.
                        for &nw in &noop_writes {
                            replacements[nw - fn_s] = Some(Vec::new());
                            claimed[nw - fn_s] = true;
                        }
                        noop_writes.clear();
                        if *dst == *src {
                            replacements[j - fn_s] = Some(Vec::new());
                            claimed[j - fn_s] = true;
                            changed = true;
                            continue;
                        }
                        let can_ex = matches!(
                            (*src, *dst),
                            (Reg16::HL, Reg16::DE) | (Reg16::DE, Reg16::HL)
                        ) && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            j + 1,
                            RegSet::r16(*src),
                            FlagSet::NONE,
                        );
                        if can_ex {
                            replacements[j - fn_s] = Some(vec![LirLine::from(LirInst::ExDeHl)]);
                            claimed[j - fn_s] = true;
                            changed = true;
                            // `ex de, hl` clobbers `src`, so stop tracking `src` after `j`.
                            break;
                        }
                        replacements[j - fn_s] = Some(vec![
                            LirLine::from(LirInst::Ld8 {
                                dst: dst_hi,
                                src: Op8::Reg(src_hi),
                            }),
                            LirLine::from(LirInst::Ld8 {
                                dst: dst_lo,
                                src: Op8::Reg(src_lo),
                            }),
                        ]);
                        claimed[j - fn_s] = true;
                        changed = true;
                        continue;
                    } else if *dst != *src && !touched_regs.intersects(RegSet::r16(*dst)) {
                        // #620: `src` was clobbered in `M = [i+1..j]`, but `dst` was completely
                        // untouched in straight-line `M`! Hoist the pair copy right after `i`
                        // and delete the 4-byte `ld dst, (addr)` reload at `j`.
                        let can_ex = matches!(
                            (*src, *dst),
                            (Reg16::HL, Reg16::DE) | (Reg16::DE, Reg16::HL)
                        ) && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            i + 1,
                            RegSet::r16(*src),
                            FlagSet::NONE,
                        );
                        if can_ex {
                            inserts_after[i - fn_s].push(LirLine::from(LirInst::ExDeHl));
                        } else {
                            inserts_after[i - fn_s].push(LirLine::from(LirInst::Ld8 {
                                dst: dst_hi,
                                src: Op8::Reg(src_hi),
                            }));
                            inserts_after[i - fn_s].push(LirLine::from(LirInst::Ld8 {
                                dst: dst_lo,
                                src: Op8::Reg(src_lo),
                            }));
                        }
                        replacements[j - fn_s] = Some(Vec::new());
                        for c in &mut claimed[(i - fn_s)..=(j - fn_s)] {
                            *c = true;
                        }
                        changed = true;
                        break;
                    }
                }

                // Check for redundant no-op byte write to `src_hi`/`src_lo` (e.g. dead `ld h, 0`
                // emitted by `k as u16` right after `ld h, 0; ld (__aun_ram + N), hl`).
                if !src_clobbered
                    && let LirInst::Ld8 {
                        dst,
                        src: Op8::Imm(imm),
                    } = jinst
                    && ((*dst == src_hi && src_hi_const == Some(*imm))
                        || (*dst == src_lo && src_lo_const == Some(*imm)))
                {
                    noop_writes.push(j);
                    continue;
                }

                let eff = jinst.effects();
                if eff.flow != ControlFlow::Next || eff.unknown || eff.io || eff.changes_interrupts
                {
                    break;
                }
                if eff.writes.intersects(RegSet::r16(*src)) {
                    src_clobbered = true;
                }
                touched_regs |= eff.reads | eff.writes;

                let mut may_overwrite = false;
                for mem in eff.memory.iter().flatten() {
                    if matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite) {
                        let safe = match mem.address {
                            MemoryAddress::Indirect {
                                base: Reg16::SP, ..
                            } => true,
                            MemoryAddress::Fixed(sym2) => {
                                let sz2 = match mem.size {
                                    crate::lir::MemorySize::Bytes(b) => b,
                                    _ => u16::MAX,
                                };
                                sz2 != u16::MAX
                                    && (sym_expr_fixed_disjoint(addr, 2, sym2, sz2)
                                        || ((is_sb || is_priv) && matches!(sym2, SymExpr::Addr(_))))
                            }
                            _ => is_sb || (is_priv && !fn_takes_ram_addr),
                        };
                        if !safe {
                            may_overwrite = true;
                            break;
                        }
                    }
                }
                if may_overwrite {
                    break;
                }
            }
        }

        for idx in fn_s..fn_e {
            if let Some(repl) = &replacements[idx - fn_s] {
                for line in repl {
                    out.push(line.clone());
                }
            } else {
                out.push(lines[idx].clone());
            }
            for ins in &inserts_after[idx - fn_s] {
                out.push(ins.clone());
            }
        }
    }
    (out, changed)
}

fn regset_intersect(a: RegSet, b: RegSet) -> RegSet {
    a.without(RegSet::ALL.without(b))
}

#[derive(Default)]
pub(super) struct SliceSummary {
    pub(super) upward_reads: RegSet,
    pub(super) writes: RegSet,
    pub(super) upward_reads_flags: bool,
    pub(super) reads_mem: bool,
    pub(super) writes_mem: bool,
}

pub(super) fn summarize_straight_line_slice(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    end: usize,
) -> Option<SliceSummary> {
    let mut sum = SliceSummary::default();
    let mut written_flags = FlagSet::NONE;
    for idx in start..end {
        if is_barrier_comment(&lines[idx]) {
            return None;
        }
        match &kinds[idx] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Label(_) | RuleKind::Directive => return None,
            RuleKind::Inst { .. } => {}
        }
        let inst = inst_of(&lines[idx])?;
        let eff = inst.effects();
        if eff.flow != ControlFlow::Next
            || eff.unknown
            || eff.io
            || eff.changes_interrupts
            || eff.stack != StackEffect::Adjust(0)
        {
            return None;
        }
        // `xor a` / `sub a` produce A=0 without depending on incoming A.
        let eff_reads = match inst {
            LirInst::Alu8 {
                op: AluOp8::Xor | AluOp8::Sub,
                src: Op8::Reg(Reg8::A),
            } => eff.reads.without(RegSet::r8(Reg8::A)),
            _ => eff.reads,
        };
        sum.upward_reads |= eff_reads.without(sum.writes);
        if eff.flags_read.without(written_flags) != FlagSet::NONE {
            sum.upward_reads_flags = true;
        }
        sum.writes |= eff.writes;
        written_flags |= eff.flags_written;
        for mem in eff.memory.iter().flatten() {
            match mem.kind {
                MemoryKind::Read => sum.reads_mem = true,
                MemoryKind::Write => sum.writes_mem = true,
                MemoryKind::ReadWrite => {
                    sum.reads_mem = true;
                    sum.writes_mem = true;
                }
            }
        }
    }
    Some(sum)
}

/// #622: Eliminate `push af; <non-A arg loads M>; pop af` by sinking a pure self-contained
/// `A`-producing prefix `P` (1..=6 instructions immediately before `push af`) past `M` when
/// `P` and `M` are data- and memory-independent and flags are dead after `pop af`.
pub(super) fn sink_a_past_push_pop_af(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        // Collect all non-overlapping `(p_start, push_idx, pop_idx)` rewrites in this function.
        let mut rewrites: Vec<(usize, usize, usize)> = Vec::new();
        let mut in_asm = false;
        let mut in_volatile = false;
        let mut min_p_bound = fn_s;

        let mut i = fn_s;
        while i < fn_e {
            match lines[i].annotations.region {
                Some(LirRegion::AsmBegin) => in_asm = true,
                Some(LirRegion::AsmEnd) => {
                    in_asm = false;
                    min_p_bound = i + 1;
                }
                Some(LirRegion::VolatileBegin) => in_volatile = true,
                Some(LirRegion::VolatileEnd) => {
                    in_volatile = false;
                    min_p_bound = i + 1;
                }
                _ => {}
            }
            if in_asm || in_volatile {
                i += 1;
                continue;
            }
            if matches!(&kinds[i], RuleKind::Label(_) | RuleKind::Directive) {
                min_p_bound = i + 1;
                i += 1;
                continue;
            }
            if !matches!(inst_of(&lines[i]), Some(LirInst::Push(Reg16::AF))) {
                i += 1;
                continue;
            }
            let push_idx = i;
            // Find matching straight-line `pop af` within at most 12 instructions.
            let mut pop_idx: Option<usize> = None;
            let mut mid_insts = 0usize;
            for j in (push_idx + 1)..fn_e {
                if is_barrier_comment(&lines[j]) {
                    break;
                }
                match &kinds[j] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { .. } => {}
                }
                if matches!(inst_of(&lines[j]), Some(LirInst::Pop(Reg16::AF))) {
                    if mid_insts > 0 {
                        pop_idx = Some(j);
                    }
                    break;
                }
                mid_insts += 1;
                if mid_insts > 16 {
                    break;
                }
            }
            let Some(pop_idx) = pop_idx else {
                i += 1;
                continue;
            };
            if !is_dead_at(
                lines,
                &kinds,
                fn_e,
                &label_pos,
                pop_idx + 1,
                RegSet::NONE,
                FlagSet::ALL,
            ) {
                i = pop_idx + 1;
                continue;
            }
            let Some(m_sum) = summarize_straight_line_slice(lines, &kinds, push_idx + 1, pop_idx)
            else {
                i = pop_idx + 1;
                continue;
            };
            if m_sum.upward_reads_flags {
                i = pop_idx + 1;
                continue;
            }

            // Search backwards up to 6 instructions before `push_idx` for the shortest
            // self-contained `A`-producing prefix `P = [p_start .. push_idx]` that is
            // completely independent of `M`.
            let mut found_p: Option<usize> = None;
            let mut back_insts = 0usize;
            let mut k = push_idx;
            while k > min_p_bound && back_insts < 10 {
                k -= 1;
                if is_barrier_comment(&lines[k]) {
                    break;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { .. } => {}
                }
                back_insts += 1;
                let Some(p_sum) = summarize_straight_line_slice(lines, &kinds, k, push_idx) else {
                    break;
                };
                if p_sum.writes_mem {
                    break;
                }
                if !p_sum.writes.intersects(RegSet::r8(Reg8::A))
                    || p_sum.upward_reads.intersects(RegSet::r8(Reg8::A))
                    || p_sum.upward_reads_flags
                {
                    continue;
                }
                if p_sum.reads_mem && m_sum.writes_mem {
                    continue;
                }
                if p_sum.upward_reads.intersects(m_sum.writes)
                    || m_sum.upward_reads.intersects(p_sum.writes)
                {
                    continue;
                }
                let clobbered =
                    regset_intersect(p_sum.writes.without(RegSet::r8(Reg8::A)), m_sum.writes);
                if clobbered != RegSet::NONE
                    && !is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        pop_idx + 1,
                        clobbered,
                        FlagSet::NONE,
                    )
                {
                    continue;
                }
                found_p = Some(k);
                break;
            }

            if let Some(p_start) = found_p {
                rewrites.push((p_start, push_idx, pop_idx));
                min_p_bound = pop_idx + 1;
                i = pop_idx + 1;
            } else {
                i = pop_idx + 1;
            }
        }

        if rewrites.is_empty() {
            out.extend_from_slice(&lines[fn_s..fn_e]);
        } else {
            changed = true;
            let mut cur = fn_s;
            for (p_start, push_idx, pop_idx) in rewrites {
                out.extend_from_slice(&lines[cur..p_start]);
                out.extend_from_slice(&lines[(push_idx + 1)..pop_idx]);
                out.extend_from_slice(&lines[p_start..push_idx]);
                cur = pop_idx + 1;
            }
            out.extend_from_slice(&lines[cur..fn_e]);
        }
    }
    (out, changed)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum WalkBase {
    Addr,
    Sym(String),
}

pub(super) fn split_walk_addr(expr: &SymExpr) -> Option<(WalkBase, i32)> {
    match expr {
        SymExpr::Addr(a) => Some((WalkBase::Addr, i32::from(*a))),
        SymExpr::Sym(s) => Some((WalkBase::Sym(s.clone()), 0)),
        SymExpr::SymOffset(s, off) => Some((WalkBase::Sym(s.clone()), i32::from(*off))),
    }
}

fn make_walk_sym(base: &WalkBase, off: i32) -> Option<SymExpr> {
    match base {
        WalkBase::Addr => u16::try_from(off).ok().map(SymExpr::Addr),
        WalkBase::Sym(s) => {
            if off == 0 {
                Some(SymExpr::Sym(s.clone()))
            } else {
                i16::try_from(off)
                    .ok()
                    .map(|o| SymExpr::SymOffset(s.clone(), o))
            }
        }
    }
}

/// #623: Replace runs of `k >= 2` adjacent `ld a, (base + off_j); ld r_j, a` loads (plus an
/// optional trailing `ld a, (base + off_last)`) into distinct `{B, C, D, E}` registers with a
/// sorted `ld hl, base + min_off; ld r, (hl); inc hl; ...` walk whenever `HL` is dead after the
/// run and the HL walk is strictly smaller (`3 + loads + span < orig_bytes`).
pub(super) fn walk_ram_arg_loads_via_hl(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut in_asm = false;
        let mut in_volatile = false;
        let mut i = fn_s;
        while i < fn_e {
            match lines[i].annotations.region {
                Some(LirRegion::AsmBegin) => in_asm = true,
                Some(LirRegion::AsmEnd) => in_asm = false,
                Some(LirRegion::VolatileBegin) => in_volatile = true,
                Some(LirRegion::VolatileEnd) => in_volatile = false,
                _ => {}
            }
            if in_asm || in_volatile {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            // Collect a run starting at `i` of `ld a, (base + off); ld r, a` pairs (for `r` in
            // B/C/D/E) with optional interleaved independent non-HL/non-A moves (`ld r, r2` /
            // `ld r, imm` for `r, r2` in B/C/D/E) and an optional trailing `ld a, (base + off)`.
            if let Some(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: first_addr,
            }) = inst_of(&lines[i])
                && let Some((base, _)) = split_walk_addr(first_addr)
            {
                // Each entry: `(off, dst_reg, end_idx_excl, orig_bytes, is_pair, n_pre, n_post)`.
                let mut entries: Vec<(i32, Reg8, usize, usize, bool, usize, usize)> = Vec::new();
                let mut pre_moves: Vec<LirLine> = Vec::new();
                let mut post_moves: Vec<LirLine> = Vec::new();
                let mut loaded_regs = RegSet::NONE;
                let mut side_written_regs = RegSet::NONE;
                let mut post_written_regs = RegSet::NONE;
                let mut post_read_regs = RegSet::NONE;
                let mut side_run = 0usize;
                let mut cursor = i;
                while let Some(a_idx) = next_inst_idx(lines, &kinds, cursor, fn_e) {
                    if a_idx != cursor && cursor == i {
                        break;
                    }
                    if let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[a_idx])
                        && let Some((b2, off)) = split_walk_addr(addr)
                        && b2 == base
                    {
                        side_run = 0;
                        if let Some(r_idx) = next_inst_idx(lines, &kinds, a_idx + 1, fn_e)
                            && let Some(&LirInst::Ld8 {
                                dst: r,
                                src: Op8::Reg(Reg8::A),
                            }) = inst_of(&lines[r_idx])
                            && matches!(r, Reg8::B | Reg8::C | Reg8::D | Reg8::E)
                        {
                            let rset = RegSet::r8(r);
                            if (loaded_regs | side_written_regs | post_read_regs).intersects(rset) {
                                break;
                            }
                            loaded_regs |= rset;
                            entries.push((
                                off,
                                r,
                                r_idx + 1,
                                4,
                                true,
                                pre_moves.len(),
                                post_moves.len(),
                            ));
                            cursor = r_idx + 1;
                            continue;
                        }
                        // Optional trailing `ld a, (base + off)` as final load into A.
                        entries.push((
                            off,
                            Reg8::A,
                            a_idx + 1,
                            3,
                            false,
                            pre_moves.len(),
                            post_moves.len(),
                        ));
                        break;
                    }
                    // #623: Allow independent non-HL/non-A moves (`ld r, r2` or `ld r, imm` within
                    // `{B, C, D, E}`) between RAM loads by hoisting before or sinking after the walk.
                    if !entries.is_empty()
                        && side_run < 4
                        && let Some(&LirInst::Ld8 { dst, ref src }) = inst_of(&lines[a_idx])
                        && matches!(dst, Reg8::B | Reg8::C | Reg8::D | Reg8::E)
                    {
                        let opt_src = match *src {
                            Op8::Reg(s) if matches!(s, Reg8::B | Reg8::C | Reg8::D | Reg8::E) => {
                                Some(Some(s))
                            }
                            Op8::Imm(_) => Some(None),
                            _ => None,
                        };
                        let dset = RegSet::r8(dst);
                        if let Some(src_reg) = opt_src
                            && !(loaded_regs | side_written_regs).intersects(dset)
                        {
                            if let Some(s) = src_reg
                                && (loaded_regs | post_written_regs).intersects(RegSet::r8(s))
                            {
                                post_moves.push(lines[a_idx].clone());
                                post_written_regs |= dset;
                                post_read_regs |= RegSet::r8(s);
                            } else {
                                pre_moves.push(lines[a_idx].clone());
                            }
                            side_written_regs |= dset;
                            side_run += 1;
                            cursor = a_idx + 1;
                            continue;
                        }
                    }
                    break;
                }

                // Try prefixes of `entries` (longest first) to find the best strictly profitable
                // HL walk when `HL` is dead at the prefix end.
                struct BestWalk {
                    run_end: usize,
                    n_pre: usize,
                    n_post: usize,
                    loads: Vec<(i32, Reg8)>,
                }
                let mut best_prefix: Option<BestWalk> = None;
                for plen in (2..=entries.len()).rev() {
                    let slice = &entries[..plen];
                    let has_pair = slice.iter().any(|e| e.4);
                    if !has_pair {
                        continue;
                    }
                    let run_end = slice[plen - 1].2;
                    if !is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        run_end,
                        RegSet::r16(Reg16::HL),
                        FlagSet::NONE,
                    ) {
                        continue;
                    }
                    let ends_with_a = slice[plen - 1].1 == Reg8::A;
                    let need_preserve_a = !ends_with_a
                        && !is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            run_end,
                            RegSet::r8(Reg8::A),
                            FlagSet::NONE,
                        );
                    let mut loads: Vec<(i32, Reg8)> = slice
                        .iter()
                        .map(|&(off, r, _, _, _, _, _)| (off, r))
                        .collect();
                    if need_preserve_a {
                        loads.push((slice[plen - 1].0, Reg8::A));
                    }
                    loads.sort_by_key(|&(off, _)| off);
                    let min_off = loads[0].0;
                    let max_off = loads[loads.len() - 1].0;
                    let Some(span) = usize::try_from(max_off - min_off).ok() else {
                        continue;
                    };
                    if span > 12 {
                        continue;
                    }
                    let orig_bytes: usize = slice.iter().map(|e| e.3).sum();
                    let new_bytes = 3 + loads.len() + span;
                    if new_bytes < orig_bytes && make_walk_sym(&base, min_off).is_some() {
                        best_prefix = Some(BestWalk {
                            run_end,
                            n_pre: slice[plen - 1].5,
                            n_post: slice[plen - 1].6,
                            loads,
                        });
                        break;
                    }
                }

                if let Some(BestWalk {
                    run_end,
                    n_pre,
                    n_post,
                    loads,
                }) = best_prefix
                {
                    for mv in &pre_moves[..n_pre] {
                        out.push(mv.clone());
                    }
                    let min_off = loads[0].0;
                    let base_sym = make_walk_sym(&base, min_off).unwrap();
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: base_sym,
                    }));
                    let mut cur_off = min_off;
                    for (off, reg) in loads {
                        while cur_off < off {
                            out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                            cur_off += 1;
                        }
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: reg,
                            src: Op8::HlInd,
                        }));
                    }
                    for mv in &post_moves[..n_post] {
                        out.push(mv.clone());
                    }
                    changed = true;
                    i = run_end;
                    continue;
                }
            }

            out.push(lines[i].clone());
            i += 1;
        }
    }
    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_opt_wave(asm: &str) -> String {
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, _) = simplify_zero_init_loop_guards(&lines);
        out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn issue626_simplifies_zero_init_loop_guard_and_respects_liveness() {
        let asm = "\
render_vfx:
    ld a, (0xEF6A)
    ld b, a
    ld c, 0x00
    ld a, c
    cp b
    jr nc, render_vfx_bb2
render_vfx_bb1:
    ld a, c
    add a, b
    ld (0xC000), a
    inc c
    ld a, c
    cp b
    jr c, render_vfx_bb1
render_vfx_bb2:
    ret ; @live=-
";
        let got = run_opt_wave(asm);
        assert!(
            got.contains(
                "ld a, (0xEF6A)\n    or a\n    jr z, render_vfx_bb2\n    ld b, a\n    ld c, 0x00"
            ),
            "issue #626: expected or a; jr z; ld b, a; ld c, 0x00:\n{got}"
        );

        // Soundness: if `c` is live at exit (e.g. returned in `a` via `ld a, c`), do NOT sink `ld c, 0x00` past `jr z`.
        let c_live = asm.replace(
            "render_vfx_bb2:\n    ret ; @live=-",
            "render_vfx_bb2:\n    ld a, c\n    ret ; @live=a",
        );
        let got_clive = run_opt_wave(&c_live);
        assert!(
            got_clive.contains("ld b, a\n    ld c, 0x00\n    or a\n    jr z, render_vfx_bb2"),
            "issue #626 soundness: live c at exit must keep ld c, 0x00 before jr z:\n{got_clive}"
        );

        // Soundness: if `a` is live on fallthrough (expects 0 from `ld a, c`), do NOT rewrite `cp b` to `or a`.
        let a_live = asm.replace(
            "render_vfx_bb1:\n    ld a, c",
            "render_vfx_bb1:\n    add a, b",
        );
        let got_alive = run_opt_wave(&a_live);
        assert!(
            got_alive.contains("cp b\n    jr nc, render_vfx_bb2"),
            "issue #626 soundness: live A on fallthrough must keep ld a, c; cp b:\n{got_alive}"
        );

        // #626 follow-up Site 1 (`s5b_run_stasis`): `ld b, a; or a; ret z` proves `b != 0`,
        // eliminating the dead `ld a, c; cp b; jr nc` loop-entry guard completely (-4 B).
        let stasis = "\
s5b_run_stasis:
    ld a, (0xEF6A)
    ld b, a
    or a
    ret z
    ld c, 0x00
    ld a, c
    cp b
    jr nc, s5b_run_stasis_bb7
    ld a, c
    add a, b
    ret
s5b_run_stasis_bb7:
    ret
";
        let got_stasis = run_opt_wave(stasis);
        assert!(
            !got_stasis.contains("cp b") && !got_stasis.contains("jr nc"),
            "issue #626 Site 1: dead guard after or a; ret z must be dropped:\n{got_stasis}"
        );
        assert!(
            got_stasis.contains("ld c, 0x00"),
            "issue #626 Site 1: ld c, 0x00 must remain:\n{got_stasis}"
        );

        // #626 follow-up Site 2 (`s5b_step_primary_attack_tail9006`): `A` already holds `b`
        // across `ld (0xEF6A), a`, so `ld c, 0x00; ld a, c; cp b; jr nc` folds directly to
        // `or a; jr z` (even when `c` is live at exit).
        let step_atk = "\
s5b_step_primary_attack:
    ld a, b
    ld (0xEF6A), a
    ld c, 0x00
    ld a, c
    cp b
    jr nc, s5b_step_primary_attack_bb43
    ld a, c
    add a, b
    ret
s5b_step_primary_attack_bb43:
    ld a, c
    ret
";
        let got_step = run_opt_wave(step_atk);
        assert!(
            got_step.contains("ld c, 0x00\n    or a\n    jr z, s5b_step_primary_attack_bb43"),
            "issue #626 Site 2: expected ld c, 0x00; or a; jr z:\n{got_step}"
        );
    }

    #[test]
    fn issue625_eliminates_dead_indexed_store_and_feeding_load_soundly() {
        let asm = "\
s5b_tele_step:
    ld a, (ix + 4)
    ld hl, __aun_ram + 750
    ld (hl), a
    rlca
    rlca
    rlca
    rlca
    and 0x0F
    inc hl
    ld (hl), a
    inc a
    and 0x0F
    ld e, a
    dec hl
    ld a, (hl)
    ld (ix + 4), a
    ld a, e
    add a, a
    add a, a
    add a, a
    add a, a
    or 0x08
    ld e, a
    ld a, (hl)
    and 0x07
    or e
    ld (ix + 4), a
    ret ; @live=-
";
        let mut sb = HashMap::new();
        sb.insert("s5b_tele_step".to_string(), (750u16, 752u16));
        let priv_r = HashMap::new();
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = eliminate_dead_indexed_stores(&lines, &priv_r, &sb);
        assert!(changed);
        let got = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert_eq!(
            got.matches("ld (ix + 4), a").count(),
            1,
            "issue #625: expected dead intermediate ld (ix + 4), a to be eliminated:\n{got}"
        );
        assert_eq!(
            got.matches("ld a, (hl)").count(),
            1,
            "issue #625: expected dead feeding ld a, (hl) to be eliminated while keeping second read:\n{got}"
        );
        assert!(
            got.contains("dec hl"),
            "issue #625 soundness: must preserve dec hl needed by the surviving ld a, (hl):\n{got}"
        );

        // Soundness: if `(ix + 4)` is read between the two stores, keep both stores.
        let with_read = asm.replace(
            "    ld a, e\n    add a, a",
            "    ld b, (ix + 4)\n    ld a, e\n    add a, a",
        );
        let lines_r =
            LirLine::parse_legacy_lines(&with_read.lines().map(str::to_string).collect::<Vec<_>>());
        let (out_r, changed_r) = eliminate_dead_indexed_stores(&lines_r, &priv_r, &sb);
        assert!(!changed_r);
        let got_r = out_r.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert_eq!(got_r.matches("ld (ix + 4), a").count(), 2);

        // Soundness: if HL points to an unknown (non-private/sb) address, `ld a, (hl)` may alias `(ix + 4)`.
        let (out_u, changed_u) = eliminate_dead_indexed_stores(&lines, &priv_r, &HashMap::new());
        assert!(!changed_u);
        let got_u = out_u.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert_eq!(got_u.matches("ld (ix + 4), a").count(), 2);
    }

    #[test]
    fn issue621_reorders_ld_de_before_u8_table_idx_and_preserves_de_idx() {
        let asm = "\
lookup:
    ld l, a
    ld h, 0x00
    ld de, TBL_A
    add hl, de
    ld a, (hl)
    ret ; @live=a
";
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = reorder_u8_table_idx_de_first(&lines);
        assert!(changed);
        let got = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got.contains(
                "ld de, TBL_A\n    ld l, a\n    ld h, 0x00\n    add hl, de\n    ld a, (hl)"
            ),
            "issue #621: expected ld de, TBL_A reordered before ld l, a; ld h, 0x00:\n{got}"
        );

        // Soundness: if index is in `e`, `ld de, TBL_A` must NOT move before `ld l, e`.
        let e_idx = asm.replace("ld l, a", "ld l, e");
        let lines_e =
            LirLine::parse_legacy_lines(&e_idx.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_e) = reorder_u8_table_idx_de_first(&lines_e);
        assert!(!changed_e);
    }

    #[test]
    fn issue620_eliminates_hl_ram_pair_bounces_and_respects_liveness() {
        // Example 1: HL dead after `ld de, (__aun_ram + 557)` -> `ex de, hl` (1 B).
        let ex1 = "\
s5b_tele_lerp:
    ld l, c
    ld h, 0x00
    ld (__aun_ram + 557), hl
    ld a, b
    ld de, (__aun_ram + 557)
    ld hl, 0x0000
    add hl, de
    ret ; @live=h,l
";
        let mut priv_r = HashMap::new();
        priv_r.insert("s5b_tele_lerp".to_string(), vec![(557u16, 559u16)]);
        let lines =
            LirLine::parse_legacy_lines(&ex1.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = eliminate_ram_pair_bounces(&lines, &priv_r, &HashMap::new());
        assert!(changed);
        let got = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got.contains("ex de, hl") && !got.contains("ld de, (__aun_ram + 557)"),
            "issue #620 Example 1: expected ex de, hl replacing ld de, (__aun_ram + 557):\n{got}"
        );

        // Soundness: when HL is still live after `ld de, (addr)`, must emit `ld d, h; ld e, l` (NOT `ex de, hl`).
        let hl_live = ex1.replace("    ld hl, 0x0000\n", "");
        let lines_live =
            LirLine::parse_legacy_lines(&hl_live.lines().map(str::to_string).collect::<Vec<_>>());
        let (out_live, changed_live) =
            eliminate_ram_pair_bounces(&lines_live, &priv_r, &HashMap::new());
        assert!(changed_live);
        let got_live = out_live.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got_live.contains("ld d, h\n    ld e, l") && !got_live.contains("ex de, hl"),
            "issue #620 soundness: live HL after reload must use ld d, h; ld e, l:\n{got_live}"
        );

        // Example 2: `ld (__aun_ram + 578), hl` followed by disjoint stores + `push bc` + `ld bc, (__aun_ram + 578)`
        // folds to `ld b, h; ld c, l` AND full peephole eliminates the dead `ld (__aun_ram + 578), hl` store!
        let ex2 = "\
__aun_ram = 0xC000
render_vfx:
    add hl, de
    ld (__aun_ram + 578), hl
    ld a, (__aun_ram + 569)
    ld (__aun_ram + 554), a
    ld a, (__aun_ram + 568)
    ld e, a
    ld a, (__aun_ram + 566)
    push bc
    ld bc, (__aun_ram + 578)
    call draw_spr16 ; @uses=a,e,b,c
    pop bc
    ret ; @live=-
";
        let mut priv2 = HashMap::new();
        priv2.insert(
            "render_vfx".to_string(),
            vec![
                (0xC000 + 554u16, 0xC000 + 555u16),
                (0xC000 + 566u16, 0xC000 + 570u16),
                (0xC000 + 578u16, 0xC000 + 580u16),
            ],
        );
        let mut sb2 = HashMap::new();
        sb2.insert("render_vfx".to_string(), (0xC000 + 578u16, 0xC000 + 580u16));
        let full = crate::peephole::optimize_asm_full(ex2, &priv2, &sb2, &Default::default());
        assert!(
            full.contains("ld b, h\n    ld c, l")
                && !full.contains("ld bc, (__aun_ram + 578)")
                && !full.contains("ld (__aun_ram + 578), hl"),
            "issue #620 Example 2: expected ld b, h; ld c, l and dead store elimination:\n{full}"
        );

        // #620 follow-up 1: `s5b_tele_lerp_pair` with redundant `ld h, 0x00` between store & reload.
        let with_dead_ldh = "\
s5b_tele_lerp_pair:
    ld l, c
    ld h, 0x00
    ld (__aun_ram + 557), hl
    ld a, b
    ld h, 0x00
    ld de, (__aun_ram + 557)
    ld hl, 0x0000
    add hl, de
    ret ; @live=h,l
";
        let mut priv_lerp = HashMap::new();
        priv_lerp.insert("s5b_tele_lerp_pair".to_string(), vec![(557u16, 559u16)]);
        let lines_dl = LirLine::parse_legacy_lines(
            &with_dead_ldh
                .lines()
                .map(str::to_string)
                .collect::<Vec<_>>(),
        );
        let (out_dl, changed_dl) =
            eliminate_ram_pair_bounces(&lines_dl, &priv_lerp, &HashMap::new());
        assert!(changed_dl);
        let got_dl = out_dl.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got_dl.contains("ex de, hl")
                && !got_dl.contains("ld de, (__aun_ram + 557)")
                && got_dl.matches("ld h, 0x00").count() == 1,
            "issue #620 follow-up: redundant ld h, 0x00 must not block ex de, hl:\n{got_dl}"
        );

        // #620 follow-up 2: HL clobbered computing second operand while DE is untouched ->
        // hoist `ex de, hl` immediately after store and drop `ld de, (__aun_ram + 557)`.
        let clob_hl_free_de = "\
compute_pair:
    add hl, bc
    ld (__aun_ram + 557), hl
    ld a, (0xEF00)
    ld l, a
    ld h, 0x00
    add hl, hl
    ld de, (__aun_ram + 557)
    add hl, de
    ret ; @live=h,l
";
        let mut priv_cp = HashMap::new();
        priv_cp.insert("compute_pair".to_string(), vec![(557u16, 559u16)]);
        let lines_cp = LirLine::parse_legacy_lines(
            &clob_hl_free_de
                .lines()
                .map(str::to_string)
                .collect::<Vec<_>>(),
        );
        let (out_cp, changed_cp) = eliminate_ram_pair_bounces(&lines_cp, &priv_cp, &HashMap::new());
        assert!(changed_cp);
        let got_cp = out_cp.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got_cp.contains("ld (__aun_ram + 557), hl\n    ex de, hl\n    ld a, (0xEF00)")
                && !got_cp.contains("ld de, (__aun_ram + 557)"),
            "issue #620 follow-up: expected hoisted ex de, hl when HL clobbered and DE untouched:\n{got_cp}"
        );

        // Soundness 1: intervening `inc hl` reads HL, so hoist must use `ld d, h; ld e, l` (NOT `ex de, hl`).
        let hl_read = ex1.replace("    ld a, b\n", "    inc hl\n");
        let lines_hr =
            LirLine::parse_legacy_lines(&hl_read.lines().map(str::to_string).collect::<Vec<_>>());
        let (out_hr, changed_hr) = eliminate_ram_pair_bounces(&lines_hr, &priv_r, &HashMap::new());
        assert!(changed_hr);
        let got_hr = out_hr.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got_hr.contains("ld (__aun_ram + 557), hl\n    ld d, h\n    ld e, l\n    inc hl")
                && !got_hr.contains("ex de, hl"),
            "issue #620 soundness: live HL before inc hl must hoist ld d, h; ld e, l:\n{got_hr}"
        );

        // Soundness 2: intervening write to HL AND read/write of DE MUST block hoisting.
        let de_used = ex1.replace("    ld a, b\n", "    add hl, de\n");
        let lines_du =
            LirLine::parse_legacy_lines(&de_used.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_du) = eliminate_ram_pair_bounces(&lines_du, &priv_r, &HashMap::new());
        assert!(!changed_du);
    }

    #[test]
    fn issue622_sinks_a_producer_past_push_pop_af_and_respects_deps() {
        // Example 1 from #622: `s5b_tele_xor_dash`
        let ex1 = "\
s5b_tele_xor_dash:
    ld a, (ix + 4)
    and 0x07
    push af
    ld a, (__aun_ram + 732)
    ld d, a
    ld a, (__aun_ram + 730)
    ld b, a
    pop af
    call _gfx_xor_line_reg ; @uses=a,b,d
    ret ; @live=-
";
        let lines =
            LirLine::parse_legacy_lines(&ex1.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = sink_a_past_push_pop_af(&lines);
        assert!(changed);
        let got = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got.contains(
                "ld a, (__aun_ram + 732)\n    ld d, a\n    ld a, (__aun_ram + 730)\n    ld b, a\n    ld a, (ix + 4)\n    and 0x07\n    call _gfx_xor_line_reg"
            ) && !got.contains("push af")
                && !got.contains("pop af"),
            "issue #622 Example 1: expected push af/pop af eliminated by sinking A computation:\n{got}"
        );

        // Soundness: if P reads `d` (which M overwrites), MUST NOT sink P past M.
        let p_reads_d = ex1.replace("ld a, (ix + 4)", "ld a, d");
        let lines_d =
            LirLine::parse_legacy_lines(&p_reads_d.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_d) = sink_a_past_push_pop_af(&lines_d);
        assert!(!changed_d);

        // Soundness: if P uses `ld de, 0x2000; add hl, de; ld a, (hl)` AND M clobbers `HL` while
        // producing live `E`, neither `[ld a, (hl)]` nor the full prefix can sink past M.
        let p_clobbers_e = "\
portal_call:
    ld l, c
    ld h, 0x00
    ld de, 0x2000
    add hl, de
    ld a, (hl)
    push af
    ld hl, 0x2100
    ld e, (hl)
    pop af
    call draw_portal ; @uses=a,e
    ret ; @live=-
";
        let lines_e = LirLine::parse_legacy_lines(
            &p_clobbers_e.lines().map(str::to_string).collect::<Vec<_>>(),
        );
        let (_, changed_e) = sink_a_past_push_pop_af(&lines_e);
        assert!(!changed_e);
    }

    #[test]
    fn issue623_walks_nearby_ram_arg_loads_via_hl_and_respects_liveness() {
        // Exact 4-arg example from #623: slots +731, +734, +733, +735 (16 B -> 11 B).
        let ex1 = "\
s5b_tele_xor_dash:
    ld a, (__aun_ram + 731)
    ld b, a
    ld a, (__aun_ram + 734)
    ld c, a
    ld a, (__aun_ram + 733)
    ld d, a
    ld a, (__aun_ram + 735)
    ld e, a
    call _restore_balls_if_overlap ; @uses=b,c,d,e
    ret ; @live=-
";
        let lines =
            LirLine::parse_legacy_lines(&ex1.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = walk_ram_arg_loads_via_hl(&lines);
        assert!(changed);
        let got = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        let expected = "\
    ld hl, __aun_ram + 731
    ld b, (hl)
    inc hl
    inc hl
    ld d, (hl)
    inc hl
    ld c, (hl)
    inc hl
    ld e, (hl)";
        assert!(
            got.contains(expected),
            "issue #623: expected 11-byte HL walk for 4 args:\n{got}"
        );

        // Soundness: if `hl` is live at the call (`@uses=b,c,d,e,h,l`), MUST NOT clobber HL.
        let hl_live = ex1.replace("@uses=b,c,d,e", "@uses=b,c,d,e,h,l");
        let lines_hl =
            LirLine::parse_legacy_lines(&hl_live.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_hl) = walk_ram_arg_loads_via_hl(&lines_hl);
        assert!(!changed_hl);

        // Soundness: if `a` is ALSO live at the call (`@uses=a,b,c,d,e`), preserves `a` via `ld a, (hl)` at +735!
        let a_live = ex1.replace("@uses=b,c,d,e", "@uses=a,b,c,d,e");
        let lines_a =
            LirLine::parse_legacy_lines(&a_live.lines().map(str::to_string).collect::<Vec<_>>());
        let (out_a, changed_a) = walk_ram_arg_loads_via_hl(&lines_a);
        assert!(changed_a);
        let got_a = out_a.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got_a.contains("ld e, (hl)\n    ld a, (hl)")
                || got_a.contains("ld a, (hl)\n    ld e, (hl)"),
            "issue #623 soundness: live A must also be loaded from +735:\n{got_a}"
        );

        // Profitability: 2 loads with span 3 (`+730`, `+733`) cost 8 B via HL (3+2+3) vs 8 B via A -> do NOT rewrite.
        let wide = "\
wide_span:
    ld a, (__aun_ram + 730)
    ld b, a
    ld a, (__aun_ram + 733)
    ld c, a
    call foo ; @uses=b,c
    ret ; @live=-
";
        let lines_w =
            LirLine::parse_legacy_lines(&wide.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_w) = walk_ram_arg_loads_via_hl(&lines_w);
        assert!(!changed_w);

        // #623 follow-up: `s5b_tele_xor_dash_bb12` (`_caps_overlap_rect` inline asm! setup):
        // interleaved `ld c, d` + inline asm barrier with HL not in uses and clobbered/dead.
        let asm_site = "\
s5b_tele_xor_dash_bb12:
    push bc
    push de
    ld a, (__aun_ram + 731)
    ld b, a
    ld c, d
    ld a, (__aun_ram + 733)
    ld d, a
    ld a, (__aun_ram + 735)
    ld e, a
; @aun:asm_begin @uses=b,c,d,e @clobbers=a,b,c,d,e,h,l
    call _caps_overlap_rect
    sbc a, a
; @aun:asm_end
    pop de
    pop bc
    ret ; @live=a
";
        let lines_asm =
            LirLine::parse_legacy_lines(&asm_site.lines().map(str::to_string).collect::<Vec<_>>());
        let (out_asm, changed_asm) = walk_ram_arg_loads_via_hl(&lines_asm);
        assert!(changed_asm);
        let got_asm = out_asm.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        let expected_asm = "\
    ld c, d
    ld hl, __aun_ram + 731
    ld b, (hl)
    inc hl
    inc hl
    ld d, (hl)
    inc hl
    inc hl
    ld e, (hl)";
        assert!(
            got_asm.contains(expected_asm),
            "issue #623 follow-up: expected `ld c, d` hoisted before HL walk across inline asm:\n{got_asm}"
        );

        // Soundness: if inline asm uses `hl` (`@uses=b,c,d,e,h,l`), MUST NOT clobber HL.
        let asm_hl_live = asm_site.replace("@uses=b,c,d,e", "@uses=b,c,d,e,h,l");
        let lines_asm_hl = LirLine::parse_legacy_lines(
            &asm_hl_live.lines().map(str::to_string).collect::<Vec<_>>(),
        );
        let (_, changed_asm_hl) = walk_ram_arg_loads_via_hl(&lines_asm_hl);
        assert!(!changed_asm_hl);

        // Soundness: `ld c, b` after `ld b, a` reads newly loaded `B`, so it must sink AFTER the walk.
        let post_dep = "\
post_move_dep:
    ld a, (__aun_ram + 731)
    ld b, a
    ld c, b
    ld a, (__aun_ram + 733)
    ld d, a
    ld a, (__aun_ram + 735)
    ld e, a
    call foo ; @uses=b,c,d,e
    ret ; @live=-
";
        let lines_pd =
            LirLine::parse_legacy_lines(&post_dep.lines().map(str::to_string).collect::<Vec<_>>());
        let (out_pd, changed_pd) = walk_ram_arg_loads_via_hl(&lines_pd);
        assert!(changed_pd);
        let got_pd = out_pd.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        assert!(
            got_pd.contains("ld e, (hl)\n    ld c, b"),
            "issue #623 soundness: `ld c, b` must sink after HL walk:\n{got_pd}"
        );
    }
}
