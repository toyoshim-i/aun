//! Targeted Z80 LIR peephole optimizations (#626, #625, #620, #623).

use super::buffer::LineBuffer;
use super::index_copy::is_dead_at;
use super::{RuleKind, is_intra_fn_label, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion,
    MemoryAddress, MemoryKind, Op8, Reg8, Reg16, RegSet, SymExpr,
};
use std::collections::HashMap;

fn reg8_to_regset(r: Reg8) -> RegSet {
    RegSet::r8(r)
}

fn is_barrier_comment(line: &LirLine) -> bool {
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

fn next_inst_idx(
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

fn partition_fn_spans(lines: &[LirLine], kinds: &[RuleKind]) -> Vec<(usize, usize)> {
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

fn inst_of(line: &LirLine) -> Option<&LirInst> {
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

            // Form 2: `ld r_zero, 0x00; ld a, r_zero; cp r_lim; jp|jr nc, tgt` (when `r_zero` dead at `tgt`)
            if let Some(&LirInst::Ld8 {
                dst: r_zero,
                src: Op8::Imm(0),
            }) = inst_of(&lines[i])
                && r_zero != Reg8::A
                && let Some(i1) = next_inst_idx(lines, &kinds, i + 1, fn_e)
                && let Some(i2) = next_inst_idx(lines, &kinds, i1 + 1, fn_e)
                && let Some(i3) = next_inst_idx(lines, &kinds, i2 + 1, fn_e)
                && matches!(
                    inst_of(&lines[i1]),
                    Some(&LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(rz2),
                    }) if rz2 == r_zero
                )
                && let Some(&LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Reg(r_lim),
                }) = inst_of(&lines[i2])
                && r_lim != Reg8::A
                && r_lim != r_zero
                && let Some((is_jr, Cond::NC, tgt)) =
                    inst_of(&lines[i3]).and_then(parse_cond_branch)
                && let Some(&tgt_pos) = label_pos.get(tgt)
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i3 + 1,
                    RegSet::r8(Reg8::A),
                    FlagSet::ALL,
                )
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    tgt_pos,
                    reg8_to_regset(r_zero),
                    FlagSet::ALL,
                )
            {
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

            out.push(lines[i].clone());
            i += 1;
        }
    }
    (out, changed)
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
                                    is_disjoint_private_ram(off, sb_range, priv_ranges, allow_priv)
                                }),
                                MemoryAddress::Fixed(sym) => {
                                    parse_aun_ram_off(sym).is_some_and(|off| {
                                        is_disjoint_private_ram(
                                            off,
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
}
