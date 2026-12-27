//! Multi-BB `djnz` loop hoisting for invariant 8-bit `__aun_ram` reloads and spilled
//! second loop-carried pointers when `IX` is free (#946).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    ControlFlow, FlagSet, IndexReg, LirInst, LirLine, LirRegion, MemoryAddress, MemoryKind, Op8,
    Reg8, Reg16, RegSet, SymExpr,
};

fn is_non_volatile_barrier(line: &LirLine) -> bool {
    let is_vol = matches!(
        line.annotations.region,
        Some(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
    );
    line.is_barrier() && !is_vol
}

fn sym_to_abs(sym: &SymExpr, base: u16) -> Option<u16> {
    match sym {
        SymExpr::Sym(s) if s == "__aun_ram" => Some(base),
        SymExpr::SymOffset(s, off) if s == "__aun_ram" => base.checked_add_signed(*off),
        SymExpr::Addr(a) => Some(*a),
        _ => None,
    }
}

fn is_in_ranges(addr: u16, ranges: &[(u16, u16)]) -> bool {
    ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

fn sym_overlaps_abs(inst: &LirInst, abs: u16, width: u16, base: u16) -> bool {
    let (addr, lo_delta, hi_delta) = match inst {
        LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } => (addr, 0i32, 2i32),
        LirInst::LdMem8 { addr, .. } | LirInst::StMem8 { addr, .. } => (addr, 0i32, 1i32),
        // `ld ix/iy/hl, __aun_ram + k` can reach `[k - 128, k + 128)` via signed 8-bit
        // indexed displacements `(ix/iy + d)`.
        LirInst::Ld16Imm { val, .. } | LirInst::Ld8SymHi { sym: val, .. } => (val, -128i32, 128i32),
        LirInst::Raw(_) => return true,
        _ => return false,
    };
    let Some(a) = sym_to_abs(addr, base) else {
        return false;
    };
    let a0 = i32::from(a);
    let s_lo = i32::from(abs);
    let s_hi = s_lo + i32::from(width);
    a0 + lo_delta < s_hi && s_lo < a0 + hi_delta
}

fn has_fallthrough_into(kinds: &[RuleKind], start: usize, hdr: usize) -> bool {
    let mut prev = hdr;
    while prev > start {
        prev -= 1;
        match &kinds[prev] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Label(_) => return true,
            RuleKind::Directive => return false,
            RuleKind::Inst { inst, .. } => {
                return !matches!(
                    inst,
                    LirInst::Jp { cond: None, .. }
                        | LirInst::Jr { cond: None, .. }
                        | LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Halt
                        | LirInst::JpInd(_)
                );
            }
        }
    }
    false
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

fn next_code_in_range(kinds: &[RuleKind], mut idx: usize, limit: usize) -> Option<usize> {
    while idx < limit {
        match &kinds[idx] {
            RuleKind::EmptyOrComment => idx += 1,
            RuleKind::Inst { .. } => return Some(idx),
            _ => return None,
        }
    }
    None
}

/// Runs both #946 sub-passes over the function list:
/// 1. Hoist loop-invariant 8-bit `__aun_ram` reloads into free 8-bit registers (`C`, `H`, `L`,
///    `D`, `E`) in multi-BB `djnz` loops (and fold `ld a, (M); ld r_tmp, a; ld a, src; alu r_tmp`
///    into `ld a, src; alu R`).
/// 2. Promote a spilled second loop-carried 16-bit pointer in a `djnz` loop into `IX` when `IX`
///    is already saved by the function, untouched in the loop, and dead at all loop exits.
pub(super) fn hoist_multibb_djnz_invariants_and_ix_cursor(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let lines = demote_ix_iy_strided_byte_copy_loops(lines, no_bc_fns);
    let lines = hoist_multibb_djnz_invariant_u8_reloads(&lines, fn_private_ranges, no_bc_fns);
    promote_spilled_second_djnz_ptr_to_ix(&lines, fn_private_ranges)
}

/// #949: Eliminate `IX+IY` double-index-register overhead in simple 1-byte-per-row strided
/// volatile copy loops (`ld a, (iy + 0); ld (ix + 0), a; add ix, de; inc/dec iy; djnz`).
/// - For small constant trip counts `2 <= N <= 5` with `BC` dead on exit: unroll using
///   `HL = dst`, `DE = src`, `BC = stride` (`31 T/row`, last row `14 T`, zero IX/IY).
/// - For runtime trip counts with `0 < stride < 256` and `C` dead on exit: lower to
///   `HL = dst`, `DE = src`, `B = count`, `C = stride` (`56-59 T/row`, zero IX/IY).
/// - Otherwise: demote `dst` index register to `HL` (`60 T/row`, eliminates one index reg).
///
/// Then strips any now-unused `push ix`/`pop ix` and `push iy`/`pop iy` pairs in the function.
pub(super) fn demote_ix_iy_strided_byte_copy_loops(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    use crate::lir::{AluOp8, Cond};
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 32);
    let hl_mask = RegSet::r16(Reg16::HL);
    let de_mask = RegSet::r16(Reg16::DE);
    let bc_mask = RegSet::r16(Reg16::BC);
    let c_mask = RegSet::r8(Reg8::C);
    let a_mask = RegSet::r8(Reg8::A);

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => {
                out.extend_from_slice(&lines[start..end]);
                continue;
            }
        };
        let forbid_bc = no_bc_fns.contains(fn_name);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut replace_range: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut replace_single: HashMap<usize, LirLine> = HashMap::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();
        let mut any_changed = false;

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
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
            if !(start < hdr && hdr < be) {
                continue;
            }
            if claimed.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }
            if !has_fallthrough_into(&kinds, start, hdr)
                || has_external_entry(&kinds, &label_pos, start, end, hdr, be)
            {
                continue;
            }

            // Collect real instructions inside `(hdr + 1)..be`.
            let mut body_insts: Vec<usize> = Vec::new();
            let mut body_ok = true;
            let mut vol_begin_line: Option<LirLine> = None;
            let mut vol_end_line: Option<LirLine> = None;
            let mut has_vol_store = false;
            let mut in_vol = false;
            for idx in (hdr + 1)..be {
                match lines[idx].annotations.region {
                    Some(LirRegion::VolatileBegin) => {
                        in_vol = true;
                        vol_begin_line = Some(lines[idx].clone());
                        continue;
                    }
                    Some(LirRegion::VolatileEnd) => {
                        in_vol = false;
                        vol_end_line = Some(lines[idx].clone());
                        continue;
                    }
                    _ => {}
                }
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Inst { .. } => {
                        if in_vol {
                            has_vol_store = true;
                        }
                        body_insts.push(idx);
                    }
                    _ => {
                        body_ok = false;
                        break;
                    }
                }
            }
            if !body_ok || body_insts.len() != 4 {
                continue;
            }
            // Match:
            // [0]: `ld a, (src_idx + 0)`
            // [1]: `ld (dst_idx + 0), a`
            // [2],[3]: `add dst_idx, de` and `inc/dec src_idx` (in either order)
            let (src_idx, dst_idx) = match (&kinds[body_insts[0]], &kinds[body_insts[1]]) {
                (
                    RuleKind::Inst {
                        inst:
                            LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Indexed(sr, 0),
                            },
                        ..
                    },
                    RuleKind::Inst {
                        inst:
                            LirInst::LdInd8 {
                                reg: dr,
                                disp: 0,
                                src: Op8::Reg(Reg8::A),
                            },
                        ..
                    },
                ) if sr != dr => (*sr, *dr),
                _ => continue,
            };
            let dst_r16 = match dst_idx {
                IndexReg::IX => Reg16::IX,
                IndexReg::IY => Reg16::IY,
            };
            let src_r16 = match src_idx {
                IndexReg::IX => Reg16::IX,
                IndexReg::IY => Reg16::IY,
            };
            let is_dst_add = |k: &RuleKind| {
                matches!(
                    k,
                    RuleKind::Inst {
                        inst: LirInst::Add16 {
                            dst,
                            src: Reg16::DE,
                        },
                        ..
                    } if *dst == dst_r16
                )
            };
            let src_step = |k: &RuleKind| match k {
                RuleKind::Inst {
                    inst: LirInst::Inc16(r),
                    ..
                } if *r == src_r16 => Some(true),
                RuleKind::Inst {
                    inst: LirInst::Dec16(r),
                    ..
                } if *r == src_r16 => Some(false),
                _ => None,
            };
            let src_inc = if is_dst_add(&kinds[body_insts[2]])
                && let Some(inc) = src_step(&kinds[body_insts[3]])
            {
                inc
            } else if is_dst_add(&kinds[body_insts[3]])
                && let Some(inc) = src_step(&kinds[body_insts[2]])
            {
                inc
            } else {
                continue;
            };

            // Require `dst_r16`, `HL`, `A`, and flags dead on loop exit.
            let dst_mask = RegSet::r16(dst_r16);
            let src_mask = RegSet::r16(src_r16);
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                dst_mask | hl_mask | a_mask,
                FlagSet::ALL,
            ) {
                continue;
            }

            // Scan backward in the straight-line preheader before `hdr` to locate:
            // - `ld de, <stride>` (optional constant stride)
            // - `ld b, <count>` (optional constant count)
            // - `src_r16` setup (`ld hl, (M); push hl; pop src` / `push hl; pop src` / `ld src, imm`)
            // - `dst_r16` setup (`push hl; pop dst` / `ld dst, imm`)
            let mut stride_info: Option<(usize, u16)> = None;
            let mut b_const_info: Option<(usize, u8)> = None;
            let mut src_setup: Option<(usize, usize, Option<SymExpr>, Option<SymExpr>)> = None; // (first_idx, pop_idx, mem_sym, imm_sym)
            let mut dst_setup: Option<(usize, usize, Option<SymExpr>)> = None; // (first_idx, pop_idx, imm_sym)
            let mut de_touched = false;
            let mut b_touched = false;
            let mut hl_clobbered_after_dst = false;
            let mut mem_written_after_src = false;
            let mut p = hdr;
            let mut steps = 0usize;
            while p > start && steps < 24 {
                p -= 1;
                if is_non_volatile_barrier(&lines[p]) || lines[p].inline_asm {
                    break;
                }
                if claimed.iter().any(|&(a, b)| p >= a && p <= b) {
                    break;
                }
                match &kinds[p] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        steps += 1;
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Ret(_)
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::Jp { .. }
                                | LirInst::Jr { .. }
                                | LirInst::Djnz(_)
                                | LirInst::JpInd(_)
                                | LirInst::ExAf
                                | LirInst::Exx
                                | LirInst::Raw(_)
                        ) {
                            break;
                        }
                        if !de_touched
                            && let LirInst::Ld16Imm {
                                dst: Reg16::DE,
                                val: SymExpr::Addr(k),
                            } = inst
                        {
                            stride_info = Some((p, *k));
                            de_touched = true;
                            continue;
                        }
                        if !b_touched
                            && let LirInst::Ld8 {
                                dst: Reg8::B,
                                src: Op8::Imm(cnt),
                            } = inst
                        {
                            b_const_info = Some((p, *cnt));
                            b_touched = true;
                            continue;
                        }
                        if src_setup.is_none()
                            && !hl_clobbered_after_dst
                            && matches!(inst, LirInst::Pop(r) if *r == src_r16)
                            && let Some(prev_p) = (start..p)
                                .rev()
                                .find(|&q| !matches!(&kinds[q], RuleKind::EmptyOrComment))
                            && matches!(
                                &kinds[prev_p],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            // Check if preceded by `ld hl, (M)` or `ld hl, imm`.
                            let prev2 = (start..prev_p)
                                .rev()
                                .find(|&q| !matches!(&kinds[q], RuleKind::EmptyOrComment));
                            if let Some(p2) = prev2
                                && !mem_written_after_src
                                && let RuleKind::Inst {
                                    inst:
                                        LirInst::Ld16Mem {
                                            dst: Reg16::HL,
                                            addr,
                                        },
                                    ..
                                } = &kinds[p2]
                            {
                                src_setup = Some((p2, p, Some(addr.clone()), None));
                                p = p2;
                                continue;
                            }
                            if let Some(p2) = prev2
                                && let RuleKind::Inst {
                                    inst:
                                        LirInst::Ld16Imm {
                                            dst: Reg16::HL,
                                            val,
                                        },
                                    ..
                                } = &kinds[p2]
                            {
                                src_setup = Some((p2, p, None, Some(val.clone())));
                                p = p2;
                                continue;
                            }
                            break;
                        }
                        if src_setup.is_none()
                            && let LirInst::Ld16Imm { dst, val } = inst
                            && *dst == src_r16
                        {
                            src_setup = Some((p, p, None, Some(val.clone())));
                            continue;
                        }
                        if dst_setup.is_none()
                            && matches!(inst, LirInst::Pop(r) if *r == dst_r16)
                            && let Some(prev_p) = (start..p)
                                .rev()
                                .find(|&q| !matches!(&kinds[q], RuleKind::EmptyOrComment))
                            && matches!(
                                &kinds[prev_p],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            dst_setup = Some((prev_p, p, None));
                            break;
                        }
                        if dst_setup.is_none()
                            && let LirInst::Ld16Imm { dst, val } = inst
                            && *dst == dst_r16
                        {
                            dst_setup = Some((p, p, Some(val.clone())));
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque() {
                            break;
                        }
                        if eff
                            .memory
                            .iter()
                            .flatten()
                            .any(|m| matches!(m.kind, MemoryKind::Write | MemoryKind::ReadWrite))
                        {
                            mem_written_after_src = true;
                        }
                        if eff.writes.intersects(de_mask) || eff.reads.intersects(de_mask) {
                            de_touched = true;
                        }
                        if eff.writes.intersects(RegSet::r8(Reg8::B))
                            || eff.reads.intersects(RegSet::r8(Reg8::B))
                        {
                            b_touched = true;
                        }
                        if eff.writes.intersects(hl_mask) || eff.reads.intersects(hl_mask) {
                            hl_clobbered_after_dst = true;
                        }
                        if eff.writes.intersects(dst_mask) || eff.writes.intersects(src_mask) {
                            break;
                        }
                    }
                }
            }

            let src_dead_on_exit = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                src_mask | de_mask,
                FlagSet::NONE,
            );
            let bc_dead_on_exit = !forbid_bc
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be + 1,
                    bc_mask,
                    FlagSet::NONE,
                );
            let c_dead_on_exit = !forbid_bc
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be + 1,
                    c_mask,
                    FlagSet::NONE,
                );

            // Check if we can completely eliminate BOTH `IX` and `IY` (using `HL=dst`, `DE=src`).
            let can_drop_both_idx = src_dead_on_exit && stride_info.is_some();

            // Mode 1: Unroll small constant trip count `2 <= N <= 5` into `HL=dst, DE=src, BC=stride`.
            if can_drop_both_idx
                && bc_dead_on_exit
                && let Some((b_idx, cnt)) = b_const_info
                && (2..=5).contains(&cnt)
                && let Some((de_idx, stride)) = stride_info
            {
                let mut pre_emit: Vec<LirLine> = Vec::new();
                // Rewrite dst setup -> HL (or `push dst; pop hl` if dst came from earlier).
                if let Some((d_first, d_pop, d_imm)) = dst_setup
                    && !hl_clobbered_after_dst
                {
                    if let Some(imm) = d_imm {
                        replace_single.insert(
                            d_first,
                            LirLine::from(LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val: imm,
                            }),
                        );
                    } else {
                        delete_indices.insert(d_first);
                        delete_indices.insert(d_pop);
                    }
                } else {
                    pre_emit.push(LirLine::from(LirInst::Push(dst_r16)));
                    pre_emit.push(LirLine::from(LirInst::Pop(Reg16::HL)));
                }
                // Rewrite src setup -> DE (or `push src; pop de`).
                if let Some((s_first, s_pop, s_mem, s_imm)) = src_setup {
                    for k in s_first..=s_pop {
                        delete_indices.insert(k);
                    }
                    if let Some(m) = s_mem {
                        pre_emit.push(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::DE,
                            addr: m,
                        }));
                    } else if let Some(imm) = s_imm {
                        pre_emit.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: imm,
                        }));
                    }
                } else {
                    pre_emit.push(LirLine::from(LirInst::Push(src_r16)));
                    pre_emit.push(LirLine::from(LirInst::Pop(Reg16::DE)));
                }
                delete_indices.insert(b_idx);
                delete_indices.insert(de_idx);
                pre_emit.push(LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::BC,
                    val: SymExpr::Addr(stride),
                }));

                for iter_n in 0..cnt {
                    pre_emit.push(LirLine::from(LirInst::LdAInd16(Reg16::DE)));
                    if has_vol_store && let Some(ref vb) = vol_begin_line {
                        pre_emit.push(vb.clone());
                    }
                    pre_emit.push(LirLine::from(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A),
                    }));
                    if has_vol_store && let Some(ref ve) = vol_end_line {
                        pre_emit.push(ve.clone());
                    }
                    if iter_n + 1 < cnt {
                        pre_emit.push(LirLine::from(if src_inc {
                            LirInst::Inc16(Reg16::DE)
                        } else {
                            LirInst::Dec16(Reg16::DE)
                        }));
                        pre_emit.push(LirLine::from(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::BC,
                        }));
                    }
                }
                replace_range.insert(hdr, (be, pre_emit));
                claimed.push((hdr, be));
                any_changed = true;
                continue;
            }

            // Mode 2: Runtime count with `0 < stride < 256` and `C` dead on exit ->
            // `HL=dst, DE=src, B=count, C=stride` (zero IX/IY).
            if can_drop_both_idx
                && c_dead_on_exit
                && let Some((de_idx, stride)) = stride_info
                && (1..=255).contains(&stride)
            {
                let mut pre_emit: Vec<LirLine> = Vec::new();
                if let Some((d_first, d_pop, d_imm)) = dst_setup
                    && !hl_clobbered_after_dst
                {
                    if let Some(imm) = d_imm {
                        replace_single.insert(
                            d_first,
                            LirLine::from(LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val: imm,
                            }),
                        );
                    } else {
                        delete_indices.insert(d_first);
                        delete_indices.insert(d_pop);
                    }
                } else {
                    pre_emit.push(LirLine::from(LirInst::Push(dst_r16)));
                    pre_emit.push(LirLine::from(LirInst::Pop(Reg16::HL)));
                }
                if let Some((s_first, s_pop, s_mem, s_imm)) = src_setup {
                    for k in s_first..=s_pop {
                        delete_indices.insert(k);
                    }
                    if let Some(m) = s_mem {
                        pre_emit.push(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::DE,
                            addr: m,
                        }));
                    } else if let Some(imm) = s_imm {
                        pre_emit.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: imm,
                        }));
                    }
                } else {
                    pre_emit.push(LirLine::from(LirInst::Push(src_r16)));
                    pre_emit.push(LirLine::from(LirInst::Pop(Reg16::DE)));
                }
                delete_indices.insert(de_idx);
                pre_emit.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Imm(stride as u8),
                }));
                let nc_lbl = format!("{target}_nc949");
                pre_emit.push(lines[hdr].clone());
                pre_emit.push(LirLine::from(LirInst::LdAInd16(Reg16::DE)));
                if has_vol_store && let Some(ref vb) = vol_begin_line {
                    pre_emit.push(vb.clone());
                }
                pre_emit.push(LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::A),
                }));
                if has_vol_store && let Some(ref ve) = vol_end_line {
                    pre_emit.push(ve.clone());
                }
                pre_emit.push(LirLine::from(if src_inc {
                    LirInst::Inc16(Reg16::DE)
                } else {
                    LirInst::Dec16(Reg16::DE)
                }));
                pre_emit.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::L),
                }));
                pre_emit.push(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Reg(Reg8::C),
                }));
                pre_emit.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                }));
                pre_emit.push(LirLine::from(LirInst::Jr {
                    cond: Some(Cond::NC),
                    target: nc_lbl.clone(),
                }));
                pre_emit.push(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::H))));
                pre_emit.push(lines[hdr].insert_label(nc_lbl));
                pre_emit.push(lines[be].clone());

                replace_range.insert(hdr, (be, pre_emit));
                claimed.push((hdr, be));
                any_changed = true;
                continue;
            }

            // Mode 3: Demote `dst_idx` to `HL`, keeping `src_idx` and `DE=stride` (-16 T/row).
            let mut pre_emit: Vec<LirLine> = Vec::new();
            if let Some((d_first, d_pop, d_imm)) = dst_setup
                && !hl_clobbered_after_dst
                && src_setup.is_none()
            {
                if let Some(imm) = d_imm {
                    replace_single.insert(
                        d_first,
                        LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: imm,
                        }),
                    );
                } else {
                    delete_indices.insert(d_first);
                    delete_indices.insert(d_pop);
                }
            } else {
                pre_emit.push(LirLine::from(LirInst::Push(dst_r16)));
                pre_emit.push(LirLine::from(LirInst::Pop(Reg16::HL)));
            }
            pre_emit.push(lines[hdr].clone());
            pre_emit.push(lines[body_insts[0]].clone());
            if has_vol_store && let Some(ref vb) = vol_begin_line {
                pre_emit.push(vb.clone());
            }
            pre_emit.push(LirLine::from(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            }));
            if has_vol_store && let Some(ref ve) = vol_end_line {
                pre_emit.push(ve.clone());
            }
            pre_emit.push(LirLine::from(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE,
            }));
            pre_emit.push(LirLine::from(if src_inc {
                LirInst::Inc16(src_r16)
            } else {
                LirInst::Dec16(src_r16)
            }));
            pre_emit.push(lines[be].clone());

            replace_range.insert(hdr, (be, pre_emit));
            claimed.push((hdr, be));
            any_changed = true;
        }

        if !any_changed {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut new_fn: Vec<LirLine> = Vec::with_capacity(end - start + 16);
        let mut i = start;
        while i < end {
            if let Some((range_end, repl)) = replace_range.get(&i) {
                new_fn.extend_from_slice(repl);
                i = *range_end + 1;
                continue;
            }
            if delete_indices.contains(&i) {
                i += 1;
                continue;
            }
            if let Some(rep) = replace_single.get(&i) {
                new_fn.push(rep.clone());
            } else {
                new_fn.push(lines[i].clone());
            }
            i += 1;
        }

        // Strip any now-unused callee-save `push ix`/`pop ix` or `push iy`/`pop iy` prologue/epilogue
        // pairs using `strip_unused_index_save_restore` (preserving mid-body register transfers like
        // `push hl; pop ix` / `push ix; pop hl` when preheader setup could not be eliminated).
        let callee_preserves = |target: &str, reg: Reg16| -> bool {
            let mask = RegSet::r16(reg);
            target.starts_with("__aun_bank_")
                || super::hal_cleanups_ext::module_callee_preserves_reg(target, reg)
                || super::index_copy::known_runtime_call_abi(target)
                    .is_some_and(|(u, c)| !(u | c).intersects(mask))
        };
        super::hal_cleanups::strip_unused_index_save_restore(
            &mut new_fn,
            Reg16::IX,
            &callee_preserves,
        );
        super::hal_cleanups::strip_unused_index_save_restore(
            &mut new_fn,
            Reg16::IY,
            &callee_preserves,
        );
        out.extend_from_slice(&new_fn);
    }

    out
}

fn hoist_multibb_djnz_invariant_u8_reloads(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 16);

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => {
                out.extend_from_slice(&lines[start..end]);
                continue;
            }
        };
        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let forbid_bc = no_bc_fns.contains(fn_name);

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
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
            if !(start < hdr && hdr < be) {
                continue;
            }
            if claimed.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }
            if !has_fallthrough_into(&kinds, start, hdr)
                || has_external_entry(&kinds, &label_pos, start, end, hdr, be)
            {
                continue;
            }
            // Preheader loads use `A` (`ld a, (M); ld r, a`), so `A` must be dead entering `hdr`.
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                hdr + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                continue;
            }

            let mut body_ok = true;
            let mut body_touched = RegSet::NONE;
            let mut body_has_any_store = false;
            let mut in_volatile = false;
            let mut exits: Vec<usize> = Vec::new();
            if be + 1 < end {
                exits.push(be + 1);
            }
            let mut ret_sites: Vec<usize> = Vec::new();
            // (abs_addr, sym, is_priv, load_indices)
            let mut load_sites: BTreeMap<u16, (SymExpr, bool, Vec<usize>)> = BTreeMap::new();

            for idx in (hdr + 1)..be {
                match lines[idx].annotations.region {
                    Some(LirRegion::VolatileBegin) => {
                        in_volatile = true;
                        continue;
                    }
                    Some(LirRegion::VolatileEnd) => {
                        in_volatile = false;
                        continue;
                    }
                    _ => {}
                }
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::ExAf
                                | LirInst::Exx
                                | LirInst::JpInd(_)
                                | LirInst::Djnz(_)
                                | LirInst::Raw(_)
                        ) {
                            body_ok = false;
                            break;
                        }
                        if matches!(inst, LirInst::Ret(_)) {
                            ret_sites.push(idx);
                        }
                        if let LirInst::Jr { target: t, .. } | LirInst::Jp { target: t, .. } = inst
                        {
                            let Some(&tp) = label_pos.get(t.as_str()) else {
                                body_ok = false;
                                break;
                            };
                            if tp < hdr || tp > be {
                                exits.push(tp);
                            }
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque() || eff.io || matches!(eff.flow, ControlFlow::Unknown)
                        {
                            body_ok = false;
                            break;
                        }
                        if eff
                            .memory
                            .iter()
                            .flatten()
                            .any(|m| matches!(m.kind, MemoryKind::Write | MemoryKind::ReadWrite))
                        {
                            body_has_any_store = true;
                        }
                        body_touched |= eff.reads | eff.writes;
                        if !in_volatile
                            && let LirInst::LdMem8 { dst: Reg8::A, addr } = inst
                            && let Some(abs) = sym_to_abs(addr, uchiguri_base)
                        {
                            let is_priv = is_in_ranges(abs, priv_ranges);
                            let is_aun_ram = matches!(
                                addr,
                                SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s == "__aun_ram"
                            );
                            if is_priv || is_aun_ram {
                                let entry = load_sites
                                    .entry(abs)
                                    .or_insert_with(|| (addr.clone(), is_priv, Vec::new()));
                                entry.1 &= is_priv;
                                entry.2.push(idx);
                            }
                        }
                    }
                }
            }
            if !body_ok || load_sites.is_empty() {
                continue;
            }

            // Exclude any candidate slot written or address-taken anywhere inside the loop body,
            // or aliased by an indirect store `(hl)`/`(de)`/`(bc)`/`(ix+d)`/`(iy+d)` if its
            // address was taken anywhere in the function. Non-private `__aun_ram` reads are only
            // hoisted from pure read-only loops (`!body_has_any_store`).
            let body_has_indirect_store = ((hdr + 1)..be).any(|idx| {
                let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                    return false;
                };
                inst.effects().memory.iter().flatten().any(|m| {
                    matches!(m.kind, MemoryKind::Write | MemoryKind::ReadWrite)
                        && !matches!(m.address, MemoryAddress::Fixed(_))
                })
            });

            let mut valid_cands: Vec<(u16, SymExpr, Vec<usize>)> = Vec::new();
            for (abs, (sym, is_priv, sites)) in load_sites {
                if !is_priv && body_has_any_store {
                    continue;
                }
                let mutated_in_loop = ((hdr + 1)..be).any(|idx| {
                    let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                        return false;
                    };
                    match inst {
                        LirInst::StMem8 { .. }
                        | LirInst::St16Mem { .. }
                        | LirInst::Ld16Imm { .. } => sym_overlaps_abs(inst, abs, 1, uchiguri_base),
                        _ => false,
                    }
                });
                if mutated_in_loop {
                    continue;
                }
                if body_has_indirect_store {
                    let addr_taken_in_fn = (start..end).any(|idx| {
                        matches!(
                            &kinds[idx],
                            RuleKind::Inst {
                                inst: LirInst::Ld16Imm { .. },
                                ..
                            }
                        ) && match &kinds[idx] {
                            RuleKind::Inst { inst, .. } => {
                                sym_overlaps_abs(inst, abs, 1, uchiguri_base)
                            }
                            _ => false,
                        }
                    });
                    if addr_taken_in_fn {
                        continue;
                    }
                }
                valid_cands.push((abs, sym, sites));
            }
            if valid_cands.is_empty() {
                continue;
            }

            // Find free 8-bit registers (`C`, `H`, `L`, `D`, `E`).
            let mut free_regs: Vec<Reg8> = Vec::new();
            for &r in &[Reg8::C, Reg8::H, Reg8::L, Reg8::D, Reg8::E] {
                if r == Reg8::C && forbid_bc {
                    continue;
                }
                if body_touched.intersects(RegSet::r8(r)) {
                    continue;
                }
                let dead_at_rets = ret_sites.iter().all(|&ri| {
                    lines[ri]
                        .annotations
                        .live
                        .as_ref()
                        .is_some_and(|regs| !regs.contains(&r))
                });
                if !dead_at_rets {
                    continue;
                }
                let dead_at_exits = exits.iter().all(|&ex| {
                    super::liveness::is_dead_at_tracking_ex_de_hl(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        ex,
                        RegSet::r8(r),
                        FlagSet::NONE,
                    )
                });
                if dead_at_exits {
                    free_regs.push(r);
                }
            }
            if free_regs.is_empty() {
                continue;
            }

            let mut promoted_any = false;
            let pre = insert_before.entry(hdr).or_default();
            for ((_, sym, sites), reg) in valid_cands.into_iter().zip(free_regs.into_iter()) {
                pre.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: sym,
                }));
                pre.push(LirLine::from(LirInst::Ld8 {
                    dst: reg,
                    src: Op8::Reg(Reg8::A),
                }));
                for site in sites {
                    // #946 Case 1: `ld a, (M); ld r_tmp, a; ld a, src; <alu> r_tmp`
                    // (when `r_tmp` is dead after `<alu> r_tmp` and `src` doesn't read `r_tmp`)
                    // -> `ld a, src; <alu> reg` (eliminating `ld a, reg; ld r_tmp, a`).
                    let folded_cmp = (|| -> Option<(usize, usize, usize)> {
                        let i1 = next_code_in_range(&kinds, site + 1, be)?;
                        let RuleKind::Inst {
                            inst:
                                LirInst::Ld8 {
                                    dst: r_tmp,
                                    src: Op8::Reg(Reg8::A),
                                },
                            ..
                        } = &kinds[i1]
                        else {
                            return None;
                        };
                        if *r_tmp == Reg8::A || *r_tmp == reg {
                            return None;
                        }
                        let i2 = next_code_in_range(&kinds, i1 + 1, be)?;
                        let RuleKind::Inst { inst: ld2, .. } = &kinds[i2] else {
                            return None;
                        };
                        if !matches!(
                            ld2,
                            LirInst::Ld8 { dst: Reg8::A, .. }
                                | LirInst::LdMem8 { dst: Reg8::A, .. }
                                | LirInst::LdAInd16(_)
                        ) || ld2.effects().reads.intersects(RegSet::r8(*r_tmp))
                        {
                            return None;
                        }
                        let i3 = next_code_in_range(&kinds, i2 + 1, be)?;
                        let RuleKind::Inst {
                            inst:
                                LirInst::Alu8 {
                                    src: Op8::Reg(alu_r),
                                    ..
                                },
                            ..
                        } = &kinds[i3]
                        else {
                            return None;
                        };
                        if *alu_r != *r_tmp {
                            return None;
                        }
                        if !is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            i3 + 1,
                            RegSet::r8(*r_tmp),
                            FlagSet::NONE,
                        ) {
                            return None;
                        }
                        Some((i1, i2, i3))
                    })();
                    if let Some((i1, _i2, i3)) = folded_cmp
                        && let RuleKind::Inst {
                            inst: LirInst::Alu8 { op, .. },
                            ..
                        } = &kinds[i3]
                    {
                        delete_indices.insert(site);
                        delete_indices.insert(i1);
                        replace_line.insert(
                            i3,
                            LirLine::from(LirInst::Alu8 {
                                op: *op,
                                src: Op8::Reg(reg),
                            }),
                        );
                    } else {
                        replace_line.insert(
                            site,
                            LirLine::from(LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(reg),
                            }),
                        );
                    }
                }
                promoted_any = true;
            }
            if promoted_any {
                claimed.push((hdr, be));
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
        }
    }

    out
}

/// #946 Case 3: Promote a spilled second loop-carried 16-bit pointer `m_sym` in a `djnz` loop
/// into `IX` (`ld ix, (m_sym)` in preheader, `ld a, (ix + 0)` for reads, `inc/dec ix` for steps)
/// when the function already saves `IX`, `IX` is untouched in the loop, and `IX` is dead on all
/// loop exits.
fn promote_spilled_second_djnz_ptr_to_ix(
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
    let ix_mask = RegSet::r16(Reg16::IX);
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
        // Only touch `IX` in functions that already save/restore `IX` (`push ix` in prologue).
        let fn_saves_ix = kinds[start..end].iter().any(|k| {
            matches!(
                k,
                RuleKind::Inst {
                    inst: LirInst::Push(Reg16::IX),
                    ..
                }
            )
        });
        if !fn_saves_ix {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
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
            if !(start < hdr && hdr < be) {
                continue;
            }
            if claimed.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }
            if !has_fallthrough_into(&kinds, start, hdr)
                || has_external_entry(&kinds, &label_pos, start, end, hdr, be)
            {
                continue;
            }

            let mut body_ok = true;
            let mut exits: Vec<usize> = Vec::new();
            if be + 1 < end {
                exits.push(be + 1);
            }
            let mut ret_sites: Vec<usize> = Vec::new();
            let mut cand_slots: HashMap<u16, SymExpr> = HashMap::new();

            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => continue,
                    RuleKind::Directive => {
                        body_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::ExAf
                                | LirInst::Exx
                                | LirInst::JpInd(_)
                                | LirInst::Djnz(_)
                                | LirInst::Raw(_)
                        ) {
                            body_ok = false;
                            break;
                        }
                        if matches!(inst, LirInst::Ret(_)) {
                            ret_sites.push(idx);
                        }
                        if let LirInst::Jr { target: t, .. } | LirInst::Jp { target: t, .. } = inst
                        {
                            let Some(&tp) = label_pos.get(t.as_str()) else {
                                body_ok = false;
                                break;
                            };
                            if tp < hdr || tp > be {
                                exits.push(tp);
                            }
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.reads.intersects(ix_mask)
                            || eff.writes.intersects(ix_mask)
                        {
                            body_ok = false;
                            break;
                        }
                        if let LirInst::St16Mem {
                            addr,
                            src: Reg16::HL,
                        } = inst
                            && let Some(abs) = sym_to_abs(addr, uchiguri_base)
                            && is_in_ranges(abs, priv_ranges)
                        {
                            cand_slots.entry(abs).or_insert_with(|| addr.clone());
                        }
                    }
                }
            }
            if !body_ok || cand_slots.is_empty() {
                continue;
            }
            // Verify `IX` is dead on every exit path (will be restored by `pop ix` before `ret`).
            let ix_dead_on_exits = ret_sites.is_empty()
                && exits.iter().all(|&ex| {
                    is_dead_at(lines, &kinds, end, &label_pos, ex, ix_mask, FlagSet::NONE)
                });
            if !ix_dead_on_exits {
                continue;
            }

            let mut sorted_cands: Vec<(u16, SymExpr)> = cand_slots.into_iter().collect();
            sorted_cands.sort_by_key(|(abs, _)| *abs);

            for (abs, sym) in sorted_cands {
                // Reject if `sym` is referenced anywhere after `be` (or address-taken in fn).
                let used_after = ((be + 1)..end).any(|k| match &kinds[k] {
                    RuleKind::Inst { inst, .. } => sym_overlaps_abs(inst, abs, 2, uchiguri_base),
                    _ => false,
                });
                let addr_taken = (start..end).any(|k| {
                    matches!(
                        &kinds[k],
                        RuleKind::Inst {
                            inst: LirInst::Ld16Imm { .. },
                            ..
                        }
                    ) && match &kinds[k] {
                        RuleKind::Inst { inst, .. } => {
                            sym_overlaps_abs(inst, abs, 2, uchiguri_base)
                        }
                        _ => false,
                    }
                });
                if used_after || addr_taken {
                    continue;
                }

                // Match EVERY reference to `sym` inside `(hdr + 1)..be` as either:
                // - `ld hl, (sym); ld r, (hl)` (r != H, L) with `HL` dead after `ld r, (hl)`
                // - `ld hl, (sym); inc/dec hl; ld (sym), hl` with `HL` dead after `ld (sym), hl`
                let mut ops_ok = true;
                let mut step_count = 0usize;
                let mut read_rewrites: Vec<(usize, usize, Reg8)> = Vec::new();
                let mut step_rewrites: Vec<(usize, usize, usize, bool)> = Vec::new();
                let mut consumed: HashSet<usize> = HashSet::new();

                for idx in (hdr + 1)..be {
                    if consumed.contains(&idx) {
                        continue;
                    }
                    let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                        continue;
                    };
                    if !sym_overlaps_abs(inst, abs, 2, uchiguri_base) {
                        continue;
                    }
                    let LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    } = inst
                    else {
                        ops_ok = false;
                        break;
                    };
                    if addr != &sym {
                        ops_ok = false;
                        break;
                    }
                    let Some(i1) = next_code_in_range(&kinds, idx + 1, be) else {
                        ops_ok = false;
                        break;
                    };
                    match &kinds[i1] {
                        RuleKind::Inst {
                            inst:
                                LirInst::Ld8 {
                                    dst: r,
                                    src: Op8::HlInd,
                                },
                            ..
                        } if !matches!(r, Reg8::H | Reg8::L)
                            && super::liveness::is_dead_at_tracking_ex_de_hl(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                i1 + 1,
                                hl_mask,
                                FlagSet::NONE,
                            ) =>
                        {
                            consumed.insert(idx);
                            consumed.insert(i1);
                            read_rewrites.push((idx, i1, *r));
                        }
                        RuleKind::Inst {
                            inst: LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL),
                            ..
                        } => {
                            let is_inc = matches!(
                                &kinds[i1],
                                RuleKind::Inst {
                                    inst: LirInst::Inc16(Reg16::HL),
                                    ..
                                }
                            );
                            let Some(i2) = next_code_in_range(&kinds, i1 + 1, be) else {
                                ops_ok = false;
                                break;
                            };
                            if matches!(
                                &kinds[i2],
                                RuleKind::Inst {
                                    inst: LirInst::St16Mem {
                                        addr: a2,
                                        src: Reg16::HL,
                                    },
                                    ..
                                } if a2 == &sym
                            ) && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                i2 + 1,
                                hl_mask,
                                FlagSet::NONE,
                            ) {
                                consumed.insert(idx);
                                consumed.insert(i1);
                                consumed.insert(i2);
                                step_rewrites.push((idx, i1, i2, is_inc));
                                step_count += 1;
                            } else {
                                ops_ok = false;
                                break;
                            }
                        }
                        _ => {
                            ops_ok = false;
                            break;
                        }
                    }
                }
                if !ops_ok || step_count == 0 {
                    continue;
                }

                insert_before
                    .entry(hdr)
                    .or_default()
                    .push(LirLine::from(LirInst::Ld16Mem {
                        dst: Reg16::IX,
                        addr: sym,
                    }));
                for (ld_i, rd_i, r) in read_rewrites {
                    delete_indices.insert(ld_i);
                    replace_line.insert(
                        rd_i,
                        LirLine::from(LirInst::Ld8 {
                            dst: r,
                            src: Op8::Indexed(IndexReg::IX, 0),
                        }),
                    );
                }
                for (ld_i, step_i, st_i, is_inc) in step_rewrites {
                    delete_indices.insert(ld_i);
                    delete_indices.insert(st_i);
                    replace_line.insert(
                        step_i,
                        LirLine::from(if is_inc {
                            LirInst::Inc16(Reg16::IX)
                        } else {
                            LirInst::Dec16(Reg16::IX)
                        }),
                    );
                }
                claimed.push((hdr, be));
                break;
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
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_lines(src: &str) -> Vec<LirLine> {
        src.lines().map(LirLine::from).collect()
    }

    fn format_lines(lines: &[LirLine]) -> String {
        lines.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn issue946_hoists_invariant_u8_reloads_and_folds_cp_in_multibb_djnz() {
        let asm = "\
__aun_ram = 0xE000
rz_balls_overlap_rect:
    ld ix, 0xF0A7
    ld b, 0x04
rz_balls_overlap_rect_bb5:
    ld a, (ix + 0)
    cp h
    jr nc, rz_balls_overlap_rect_bb6
    ld a, (__aun_ram + 2)
    ld d, a
    ld a, (ix + 3)
    cp d
    jr nc, rz_balls_overlap_rect_bb6
    ld a, 0x01
    ret ; @live=a
rz_balls_overlap_rect_bb6:
    inc ix
    djnz rz_balls_overlap_rect_bb5
    xor a
    ret ; @live=a
";
        let lines = parse_lines(asm);
        let priv_ranges =
            HashMap::from([("rz_balls_overlap_rect".to_string(), vec![(0xE000, 0xE020)])]);
        let out =
            hoist_multibb_djnz_invariants_and_ix_cursor(&lines, &priv_ranges, &HashSet::new());
        let got = format_lines(&out);
        let body = got
            .split("rz_balls_overlap_rect_bb5:\n")
            .nth(1)
            .unwrap()
            .split("djnz rz_balls_overlap_rect_bb5")
            .next()
            .unwrap();
        assert!(
            !body.contains("__aun_ram + 2"),
            "issue #946 Case 1: invariant reload must be hoisted out of multi-BB djnz:\n{got}"
        );
        assert!(
            body.contains("ld a, (ix + 3)\n    cp c"),
            "issue #946 Case 1: expected folded `ld a, (ix + 3); cp c`:\n{got}"
        );
    }

    #[test]
    fn issue946_hoists_two_invariant_u8_reloads_and_stride_in_s4_ambient() {
        let asm = "\
__aun_ram = 0xE000
s4_step_ambient:
    ld b, 0x04
s4_step_ambient_bb22:
    ld d, (iy + 1)
    ld a, (__aun_ram + 10)
    sub d
    add a, 0x06
    cp 0x0D
    jr nc, s4_step_ambient_bb23
    ld d, (iy + 2)
    ld a, (__aun_ram + 11)
    sub d
    add a, 0x05
    cp 0x0B
    jr c, s4_step_ambient_bb25
s4_step_ambient_bb23:
    ld de, 0x0003
    add iy, de
    djnz s4_step_ambient_bb22
    xor a
    ret ; @live=a
s4_step_ambient_bb25:
    ld a, 0x01
    ret ; @live=a
";
        let lines = parse_lines(asm);
        let priv_ranges = HashMap::from([("s4_step_ambient".to_string(), vec![(0xE000, 0xE020)])]);
        // Run the exact pipeline sequence: late_peep -> hoist_stride_de -> loop_djnz_hoist
        let lines = super::super::late_peep::run_late_peep_folds(&lines);
        let lines = super::super::spill::hoist_loop_invariant_ix_iy_stride_de(&lines, &priv_ranges);
        let out =
            hoist_multibb_djnz_invariants_and_ix_cursor(&lines, &priv_ranges, &HashSet::new());
        let got = format_lines(&out);
        let body = got
            .split("s4_step_ambient_bb22:\n")
            .nth(1)
            .unwrap()
            .split("djnz s4_step_ambient_bb22")
            .next()
            .unwrap();
        assert!(
            !body.contains("ld de, 0x0003"),
            "issue #946 Case 2: ld de, 0x0003 must be hoisted after #891 frees D:\n{got}"
        );
        assert!(
            !body.contains("__aun_ram + 10") && !body.contains("__aun_ram + 11"),
            "issue #946 Case 2: both invariant 8-bit reloads must be hoisted into free regs:\n{got}"
        );
    }

    #[test]
    fn issue946_promotes_spilled_second_djnz_ptr_to_free_ix() {
        let asm = "\
__aun_ram = 0xE000
render_boss_anim:
    push ix
    ld de, 0xF000
    ld hl, 0xF0DF
    ld (__aun_ram + 14), hl
    ld b, 0x06
render_boss_anim_bb46:
    ld h, d
    ld l, e
    ld a, (hl)
    or a
    jr z, render_boss_anim_bb47
    ld hl, (__aun_ram + 14)
    ld a, (hl)
    or a
    jr z, render_boss_anim_bb49
render_boss_anim_bb47:
    ex de, hl
    ld de, 0x0005
    add hl, de
    ex de, hl
    ld hl, (__aun_ram + 14)
    inc hl
    ld (__aun_ram + 14), hl
    djnz render_boss_anim_bb46
render_boss_anim_bb49:
    pop ix
    ret ; @live=
";
        let lines = parse_lines(asm);
        let priv_ranges = HashMap::from([("render_boss_anim".to_string(), vec![(0xE000, 0xE020)])]);
        let out =
            hoist_multibb_djnz_invariants_and_ix_cursor(&lines, &priv_ranges, &HashSet::new());
        let got = format_lines(&out);
        let body = got
            .split("render_boss_anim_bb46:\n")
            .nth(1)
            .unwrap()
            .split("djnz render_boss_anim_bb46")
            .next()
            .unwrap();
        assert!(
            !body.contains("__aun_ram + 14"),
            "issue #946 Case 3: spilled 2nd loop pointer must be promoted to IX:\n{got}"
        );
        assert!(
            got.contains("ld ix, (__aun_ram + 14)\nrender_boss_anim_bb46:")
                && body.contains("ld a, (ix + 0)")
                && body.contains("inc ix"),
            "issue #946 Case 3: expected ld ix, (m) in preheader + ld a, (ix+0) + inc ix:\n{got}"
        );
    }

    #[test]
    fn issue949_eliminates_ix_iy_in_1x5_strided_volatile_copy_loop() {
        let asm = "\
__aun_ram = 0xE000
blit_1x5_pair:
    push ix
    push iy
    push hl
    pop ix
    ld hl, (__aun_ram + 10)
    push hl
    pop iy
    ld b, 0x05
    ld de, 0x0050
blit_1x5_pair_bb2:
    ld a, (iy + 0)
; @aun:volatile_begin
    ld (ix + 0), a
; @aun:volatile_end
    add ix, de
    inc iy
    djnz blit_1x5_pair_bb2
    pop iy
    pop ix
    ret ; @live=
";
        let lines = parse_lines(asm);
        let out = demote_ix_iy_strided_byte_copy_loops(&lines, &HashSet::new());
        let got = format_lines(&out);
        assert!(
            !got.contains("ix") && !got.contains("iy"),
            "issue #949: expected zero IX/IY instructions after unrolling 1x5 strided copy:\n{got}"
        );
        assert!(
            got.contains("ld de, (__aun_ram + 10)")
                && got.contains("ld bc, 0x0050")
                && got.matches("ld a, (de)").count() == 5
                && got.matches("ld (hl), a").count() == 5
                && got.matches("add hl, bc").count() == 4,
            "issue #949: expected 5x unrolled HL/DE/BC copy:\n{got}"
        );

        // Runtime trip count variant (count already in B, stride < 256) -> zero IX/IY loop with C=0x50.
        let asm_rt = "\
__aun_ram = 0xE000
blit_rt:
    push ix
    push iy
    push hl
    pop ix
    ld hl, (__aun_ram + 10)
    push hl
    pop iy
    ld de, 0x0050
blit_rt_bb2:
    ld a, (iy + 0)
; @aun:volatile_begin
    ld (ix + 0), a
; @aun:volatile_end
    add ix, de
    inc iy
    djnz blit_rt_bb2
    pop iy
    pop ix
    ret ; @live=
";
        let lines_rt = parse_lines(asm_rt);
        let out_rt = demote_ix_iy_strided_byte_copy_loops(&lines_rt, &HashSet::new());
        let got_rt = format_lines(&out_rt);
        assert!(
            !got_rt.contains("ix") && !got_rt.contains("iy"),
            "issue #949 runtime count: expected zero IX/IY instructions:\n{got_rt}"
        );
        assert!(
            got_rt.contains("ld c, 0x50")
                && got_rt.contains("ld a, (de)")
                && got_rt.contains("add a, c")
                && got_rt.contains("djnz blit_rt_bb2"),
            "issue #949 runtime count: expected HL/DE/C=0x50 zero-index loop:\n{got_rt}"
        );

        // Guarded loop (zero-count early exit between IX/IY setup and loop header, as in #777):
        // must NOT strip `push hl; pop ix` / `push ix; pop hl` transfers or callee-save IX/IY.
        let asm_guarded = "\
__aun_ram = 0xE000
put_col_guarded:
    push ix
    push iy
    push hl
    pop ix
    ld hl, (__aun_ram + 10)
    push hl
    pop iy
    ld b, c
    ld a, c
    or a
    jr z, put_col_guarded_bb4
    ld de, 0x0050
put_col_guarded_bb2:
    ld a, (iy + 0)
; @aun:volatile_begin
    ld (ix + 0), a
; @aun:volatile_end
    add ix, de
    inc iy
    djnz put_col_guarded_bb2
put_col_guarded_bb4:
    pop iy
    pop ix
    ret ; @live=
";
        let lines_g = parse_lines(asm_guarded);
        let out_g = demote_ix_iy_strided_byte_copy_loops(&lines_g, &HashSet::new());
        let got_g = format_lines(&out_g);
        assert!(
            got_g.contains("pop ix")
                && got_g.contains("push ix")
                && got_g.contains("pop iy")
                && got_g.contains("push iy")
                && got_g.contains("ld c, 0x50"),
            "issue #949 guarded loop: must keep IX/IY transfers and callee-save stack balance:\n{got_g}"
        );
    }

    #[test]
    fn issue946_reopen_s4_step_ambient_hoists_stride_and_u8_across_early_exit_call() {
        let asm = "\
__aun_ram = 0xE000
s4_amb_drag:
    ld d, (ix + 0)
    ld e, (ix + 1)
    ld a, d
    add a, e
    ld (ix + 0), a
    ret ; @live=
s4_step_ambient:
    ld b, 0x04
s4_step_ambient_bb22:
    ld a, (__aun_ram + 103)
    sub (iy + 1)
    add a, 0x06
    cp 0x0D
    jr nc, s4_step_ambient_bb23
    ld a, (__aun_ram + 104)
    sub (iy + 2)
    add a, 0x05
    cp 0x0B
    jr c, s4_step_ambient_bb25
s4_step_ambient_bb23:
    ld de, 0x0003
    add iy, de
    djnz s4_step_ambient_bb22
    jr s4_step_ambient_bb19
s4_step_ambient_bb25:
    ld (ix + 1), 0x0C
    ld a, (iy + 0)
    ld l, a
    ld h, 0xEC
    ld (__aun_ram + 109), hl
    push bc
    push ix
    ld ix, (__aun_ram + 109)
    call s4_amb_drag ; @uses=-
    pop ix
    pop bc
s4_step_ambient_bb19:
    ld a, c
    add a, 0x05
    ld c, a
    call resident_helper_ret_hl ; @uses=a
    ld (__aun_ram + 111), hl
    ld b, 0x04
s4_step_ambient_bb57:
    ld a, c
    sub (iy + 1)
    add a, 0x05
    cp 0x0B
    jr nc, s4_step_ambient_bb58
    ld a, (__aun_ram + 102)
    sub (iy + 2)
    add a, 0x04
    cp 0x09
    jr c, s4_step_ambient_bb60
s4_step_ambient_bb58:
    ld de, 0x0003
    add iy, de
    djnz s4_step_ambient_bb57
    jr s4_step_ambient_bb31
s4_step_ambient_bb60:
    call s4_amb_drag ; @uses=-
s4_step_ambient_bb31:
    call resident_helper_ret_hl ; @uses=-
    ld (__aun_ram + 113), hl
    ret ; @live=
";
        let lines = parse_lines(asm);
        let empty_priv: HashMap<String, Vec<(u16, u16)>> = HashMap::new();
        let summaries =
            super::super::hal_cleanups_ext::compute_module_callee_summaries(&lines, &empty_priv);
        let out = super::super::hal_cleanups_ext::with_module_callee_summaries(summaries, || {
            let after_de =
                super::super::spill::hoist_loop_invariant_ix_iy_stride_de(&lines, &empty_priv);
            hoist_multibb_djnz_invariants_and_ix_cursor(&after_de, &empty_priv, &HashSet::new())
        });
        let got = format_lines(&out);
        let bb22 = got
            .split("s4_step_ambient_bb22:")
            .nth(1)
            .expect("bb22")
            .split("s4_step_ambient_bb25:")
            .next()
            .unwrap();
        assert!(
            !bb22.contains("ld de, 0x0003")
                && !bb22.contains("__aun_ram + 103")
                && !bb22.contains("__aun_ram + 104"),
            "issue #946 reopen bb22: expected stride and invariant u8 loads hoisted out of djnz:\n{got}"
        );
        let bb57 = got
            .split("s4_step_ambient_bb57:")
            .nth(1)
            .expect("bb57")
            .split("s4_step_ambient_bb60:")
            .next()
            .unwrap();
        assert!(
            !bb57.contains("ld de, 0x0003") && !bb57.contains("__aun_ram + 102"),
            "issue #946 reopen bb57: expected stride and invariant u8 load hoisted out of djnz:\n{got}"
        );
    }

    #[test]
    fn ld16imm_overlaps_full_signed_8bit_indexed_window() {
        let base = 0xC000u16;
        let ld_ix = LirInst::Ld16Imm {
            dst: Reg16::IX,
            val: SymExpr::SymOffset("__aun_ram".into(), 6),
        };
        assert!(sym_overlaps_abs(&ld_ix, base + 5, 1, base));
        assert!(sym_overlaps_abs(&ld_ix, base + 6 + 127, 1, base));
        assert!(!sym_overlaps_abs(&ld_ix, base + 6 + 128, 1, base));
    }
}
