//! Reloads of spilled `__aun_ram` bytes that a register can serve instead.

use super::lir_query::{
    inst_of, inst_touches_reg8, is_aun_ram_sym, is_shared_ram_sym, label_of, next_code,
    reg_dead_after, retain_non_deleted, touches_reg8_or_calls,
};
use super::slot_buf::{SlotBuf, next_slot, top_level_fn_spans};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, LirRegion, MemoryKind, Op8,
    Reg8, Reg16, RegSet, SymExpr,
};
use crate::peephole::line_overlaps_ram_span;
use crate::peephole::liveness::OptBufLiveness;
use std::collections::{HashMap, HashSet};

/// Caches a spilled `u8` local that is read three or more times in `E` or `D` where that register
/// is dead (#410.1).
pub(super) fn promote_late_dead_reg_u8_reads(buf: &mut SlotBuf) {
    let SlotBuf {
        out,
        live,
        insertions,
        changed,
        ..
    } = buf;
    let fn_bounds = top_level_fn_spans(out);
    for (fn_s, fn_e) in fn_bounds {
        let mut label_idx: HashMap<String, usize> = HashMap::new();
        for (idx, slot) in out.iter().enumerate().take(fn_e).skip(fn_s) {
            if let Some(lbl) = slot.as_ref().and_then(label_of) {
                label_idx.insert(lbl.to_string(), idx);
            }
        }
        let mut mem_reads: HashMap<SymExpr, Vec<usize>> = HashMap::new();
        let mut mem_order: Vec<SymExpr> = Vec::new();
        for (idx, slot) in out.iter().enumerate().take(fn_e).skip(fn_s) {
            if let Some(LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr })) =
                slot.as_ref().map(|l| &l.item)
                && is_aun_ram_sym(addr)
            {
                let entry = mem_reads.entry(addr.clone()).or_default();
                if entry.is_empty() {
                    mem_order.push(addr.clone());
                }
                entry.push(idx);
            }
        }

        let mut used_regs = [false; 2]; // [E, D]
        for mem in mem_order {
            let reads = &mem_reads[&mem];
            if reads.len() < 3 {
                continue;
            }
            let first = reads[0];
            let last_read = *reads.last().unwrap();
            let mut cache_pos = first;
            let mut cfg_ok = true;
            for _ in 0..16 {
                let mut pulled = cache_pos;
                for (idx, slot) in out.iter().enumerate().take(fn_e).skip(fn_s) {
                    let Some(line) = slot else {
                        continue;
                    };
                    let target = match &line.item {
                        LirItem::Inst(
                            LirInst::Jr { target, .. }
                            | LirInst::Jp { target, .. }
                            | LirInst::Djnz(target),
                        ) => Some(target.as_str()),
                        _ => None,
                    };
                    if let Some(lbl) = target {
                        if let Some(&tidx) = label_idx.get(lbl) {
                            if idx < pulled && tidx > pulled && tidx <= last_read {
                                pulled = idx;
                            }
                            if idx >= pulled && tidx < pulled {
                                pulled = tidx;
                            }
                        } else if idx >= pulled {
                            cfg_ok = false;
                            break;
                        }
                    }
                    let has_asm_lbl = match &line.item {
                        LirItem::Label(l) => l.contains("__aun_asm_"),
                        _ => {
                            let mut found = false;
                            line.item.for_each_sym_ref(|tok| {
                                if tok.contains("__aun_asm_") {
                                    found = true;
                                }
                            });
                            found
                        }
                    };
                    if idx >= pulled && has_asm_lbl {
                        cfg_ok = false;
                        break;
                    }
                }
                if !cfg_ok || pulled == cache_pos {
                    break;
                }
                cache_pos = pulled;
            }
            if !cfg_ok || cache_pos <= fn_s {
                continue;
            }
            // Verify `mem` is never written in `[cache_pos..fn_e)` or address-taken anywhere.
            let mem_modified_or_escaped =
                out[fn_s..fn_e].iter().enumerate().any(|(off, slot)| {
                    let idx = fn_s + off;
                    let Some(line) = slot else {
                        return false;
                    };
                    match &line.item {
                        LirItem::Inst(
                            LirInst::LdMem8 { addr, .. } | LirInst::Ld16Mem { addr, .. },
                        ) if addr == &mem => false,
                        LirItem::Inst(LirInst::StMem8 { .. } | LirInst::St16Mem { .. }) => {
                            idx >= cache_pos && line_overlaps_ram_span(line, &mem, 1, None)
                        }
                        _ => line_overlaps_ram_span(line, &mem, 1, None),
                    }
                });
            if mem_modified_or_escaped {
                continue;
            }
            let mut chosen: Option<(usize, Reg8)> = None;
            for (ri, r) in [(0, Reg8::E), (1, Reg8::D)] {
                if !used_regs[ri]
                    && !out[cache_pos..fn_e]
                        .iter()
                        .any(|slot| slot.as_ref().is_some_and(|l| touches_reg8_or_calls(l, r)))
                {
                    chosen = Some((ri, r));
                    break;
                }
            }
            let Some((ri, r)) = chosen else {
                continue;
            };
            if cache_pos == first {
                used_regs[ri] = true;
                insertions.push((
                    first,
                    vec![LirLine::from(LirInst::Ld8 {
                        dst: r,
                        src: Op8::Reg(Reg8::A),
                    })],
                ));
                for &ridx in &reads[1..] {
                    out[ridx] = Some(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r),
                    }));
                    live.refresh_slot(ridx, out[ridx].as_ref());
                }
                *changed = true;
            } else {
                let mut hoist_site: Option<(usize, Vec<LirLine>)> = None;
                let mut probe = cache_pos;
                while probe > fn_s {
                    if out[probe].as_ref().and_then(label_of).is_some() {
                        if is_a_dead_in_fn(live, out, probe + 1, fn_e) {
                            hoist_site = Some((
                                probe,
                                vec![
                                    LirLine::from(LirInst::LdMem8 {
                                        dst: Reg8::A,
                                        addr: mem.clone(),
                                    }),
                                    LirLine::from(LirInst::Ld8 {
                                        dst: r,
                                        src: Op8::Reg(Reg8::A),
                                    }),
                                ],
                            ));
                        }
                        break;
                    }
                    if is_a_dead_in_fn(live, out, probe, fn_e) {
                        hoist_site = Some((
                            probe - 1,
                            vec![
                                LirLine::from(LirInst::LdMem8 {
                                    dst: Reg8::A,
                                    addr: mem.clone(),
                                }),
                                LirLine::from(LirInst::Ld8 {
                                    dst: r,
                                    src: Op8::Reg(Reg8::A),
                                }),
                            ],
                        ));
                        break;
                    }
                    let prev = probe - 1;
                    if prev > fn_s
                        && let Some(prev_line) = &out[prev]
                        && matches!(
                            &prev_line.item,
                            LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A }) if addr == &mem
                        )
                        && !touches_reg8_or_calls(prev_line, r)
                    {
                        hoist_site = Some((
                            prev,
                            vec![LirLine::from(LirInst::Ld8 {
                                dst: r,
                                src: Op8::Reg(Reg8::A),
                            })],
                        ));
                        break;
                    }
                    if prev <= fn_s {
                        break;
                    }
                    if let Some(prev_line) = &out[prev]
                        && (label_of(prev_line).is_some()
                            || touches_reg8_or_calls(prev_line, r)
                            || matches!(
                                prev_line.item,
                                LirItem::Inst(
                                    LirInst::Jr { .. } | LirInst::Jp { .. } | LirInst::Ret(_)
                                )
                            ))
                    {
                        break;
                    }
                    probe = prev;
                }
                let Some((ins_after, ins_lines)) = hoist_site else {
                    continue;
                };
                used_regs[ri] = true;
                insertions.push((ins_after, ins_lines));
                for &ridx in reads {
                    out[ridx] = Some(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r),
                    }));
                    live.refresh_slot(ridx, out[ridx].as_ref());
                }
                *changed = true;
            }
            // Fold `ld a, r; and (1<<bit); jr/jp/ret z|nz` -> `bit {bit}, r` (-1 B each).
            for &ridx in reads {
                if !matches!(
                    out[ridx].as_ref().map(|l| &l.item),
                    Some(LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(rr),
                    })) if *rr == r
                ) {
                    continue;
                }
                let Some(i_and) = next_slot(out, ridx + 1) else {
                    continue;
                };
                if i_and >= fn_e {
                    continue;
                }
                let Some(LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::And,
                    src: Op8::Imm(mask),
                })) = out[i_and].as_ref().map(|l| &l.item)
                else {
                    continue;
                };
                if mask.count_ones() != 1 {
                    continue;
                }
                let mask = *mask;
                let Some(i_br) = next_slot(out, i_and + 1) else {
                    continue;
                };
                if i_br >= fn_e {
                    continue;
                }
                let br_line = out[i_br].as_ref().unwrap();
                let br_target: Option<Option<&str>> = match &br_line.item {
                    LirItem::Inst(
                        LirInst::Jr {
                            cond: Some(Cond::Z | Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::Z | Cond::NZ),
                            target,
                        },
                    ) => Some(Some(target.as_str())),
                    LirItem::Inst(LirInst::Ret(Some(Cond::Z | Cond::NZ))) => Some(None),
                    _ => None,
                };
                let Some(target_opt) = br_target else {
                    continue;
                };
                let fall_dead = is_a_dead_in_fn(live, out, i_br + 1, fn_e);
                let target_dead = match target_opt {
                    None => br_line
                        .annotations
                        .live
                        .as_ref()
                        .is_some_and(|regs| !regs.contains(&Reg8::A)),
                    Some(lbl) => label_idx
                        .get(lbl)
                        .is_some_and(|&tidx| is_a_dead_in_fn(live, out, tidx + 1, fn_e)),
                };
                if fall_dead && target_dead {
                    let bit = mask.trailing_zeros() as u8;
                    live.set_slot(out, ridx, None);
                    out[i_and] = Some(LirLine::from(LirInst::Bit {
                        bit,
                        target: Op8::Reg(r),
                    }));
                    live.refresh_slot(i_and, out[i_and].as_ref());
                    *changed = true;
                }
            }
        }
    }
}

fn is_a_dead_in_fn(
    live: &mut OptBufLiveness,
    out: &[Option<LirLine>],
    start: usize,
    fn_e: usize,
) -> bool {
    live.is_dead_at_capped(
        out,
        start,
        fn_e,
        RegSet::r8(Reg8::A),
        FlagSet::NONE,
        false,
        None,
    )
}

/// Eliminates loop-counter spills within a block
/// (`ld a, r; inc/dec a; ld (S), a ... ld a, (S); ld r, a`, #459.1).
pub(super) fn fold_loop_counter_spill(
    lines: &mut Vec<LirLine>,
    multi_fn_ram_syms: Option<&HashSet<String>>,
) -> bool {
    let mut ram_refs: HashMap<String, usize> = HashMap::new();
    for line in lines.iter() {
        if let Some(inst) = inst_of(line) {
            let sym_opt = match inst {
                LirInst::LdMem8 { addr, .. }
                | LirInst::StMem8 { addr, .. }
                | LirInst::Ld16Mem { addr, .. }
                | LirInst::St16Mem { addr, .. } => Some(addr),
                _ => None,
            };
            if let Some(sym) = sym_opt
                && is_shared_ram_sym(sym)
            {
                *ram_refs.entry(sym.format_zilog()).or_default() += 1;
            }
        }
    }

    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let Some(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(r @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
        }) = inst_of(&lines[i])
        else {
            i += 1;
            continue;
        };
        let r = *r;
        let Some(i1) = next_code(lines, i + 1) else {
            break;
        };
        let is_inc = matches!(inst_of(&lines[i1]), Some(LirInst::Inc8(Op8::Reg(Reg8::A))));
        let is_dec = matches!(inst_of(&lines[i1]), Some(LirInst::Dec8(Op8::Reg(Reg8::A))));
        if !is_inc && !is_dec {
            i += 1;
            continue;
        }
        let Some(i2) = next_code(lines, i1 + 1) else {
            break;
        };
        let Some(LirInst::StMem8 {
            addr: slot,
            src: Reg8::A,
        }) = inst_of(&lines[i2])
        else {
            i += 1;
            continue;
        };
        if !is_shared_ram_sym(slot) {
            i += 1;
            continue;
        }
        let slot = slot.clone();
        let slot_key = slot.format_zilog();
        if ram_refs.get(&slot_key).copied().unwrap_or(0) != 2
            || multi_fn_ram_syms.is_some_and(|s| s.contains(&slot_key))
        {
            i += 1;
            continue;
        }

        let mut k = i2 + 1;
        let mut found: Option<(usize, usize)> = None;
        while let Some(cur) = next_code(lines, k) {
            if !matches!(lines[cur].item, LirItem::Inst(_)) {
                break;
            }
            if let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[cur])
                && addr == &slot
            {
                if let Some(next) = next_code(lines, cur + 1)
                    && matches!(
                        inst_of(&lines[next]),
                        Some(LirInst::Ld8 {
                            dst,
                            src: Op8::Reg(Reg8::A)
                        }) if *dst == r
                    )
                {
                    found = Some((cur, next));
                }
                break;
            }
            if inst_touches_reg8(&lines[cur], r)
                || line_overlaps_ram_span(&lines[cur], &slot, 1, None)
            {
                break;
            }
            k = cur + 1;
        }

        if let Some((reload_i, mov_r_i)) = found {
            lines[i] = LirLine::from(if is_inc {
                LirInst::Inc8(Op8::Reg(r))
            } else {
                LirInst::Dec8(Op8::Reg(r))
            });
            lines[i1] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            });
            deleted[i2] = true;
            if reg_dead_after(lines, mov_r_i + 1, RegSet::r8(Reg8::A), FlagSet::NONE) {
                deleted[reload_i] = true;
            } else {
                lines[reload_i] = LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r),
                });
            }
            deleted[mov_r_i] = true;
            changed = true;
            i = mov_r_i + 1;
            continue;
        }
        i += 1;
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}

/// Intra-BB spill-to-register forwarding for `__aun_ram` byte slots (#934).
///
/// Tracks which 8-bit registers (`A, B, C, D, E, H, L`) still hold the exact byte
/// stored to `(__aun_ram + k)` (e.g. `ld a, e; ld (__aun_ram + 39), a; ...; ld a, (__aun_ram + 39)`),
/// rewriting the reload to `ld a, e` (4T/1B vs 13T/3B) — and dropping an immediately following
/// self-copy `ld e, a` — so subsequent `eliminate_dead_scratch_stores` can also remove the spill
/// when no reloads remain.
pub(in crate::peephole) fn forward_spilled_reg_reloads(lines: &mut Vec<LirLine>) -> bool {
    let aun_ram_off = |addr: &SymExpr| -> Option<i16> {
        match addr {
            SymExpr::Sym(s) if s == "__aun_ram" => Some(0),
            SymExpr::SymOffset(s, off) if s == "__aun_ram" => Some(*off),
            _ => None,
        }
    };
    let swap_de_hl_set = |s: RegSet| -> RegSet {
        let mut out = s.without(RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::HL));
        if s.contains(RegSet::r8(Reg8::D)) {
            out |= RegSet::r8(Reg8::H);
        }
        if s.contains(RegSet::r8(Reg8::E)) {
            out |= RegSet::r8(Reg8::L);
        }
        if s.contains(RegSet::r8(Reg8::H)) {
            out |= RegSet::r8(Reg8::D);
        }
        if s.contains(RegSet::r8(Reg8::L)) {
            out |= RegSet::r8(Reg8::E);
        }
        out
    };

    let mut mem_to_r8: std::collections::HashMap<i16, RegSet> = std::collections::HashMap::new();
    let mut a_eq_reg: Option<Reg8> = None;
    let mut in_guard = false;
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;

    for idx in 0..lines.len() {
        let region = lines[idx].annotations.region;
        if region == Some(LirRegion::VolatileBegin) || region == Some(LirRegion::AsmBegin) {
            in_guard = true;
            mem_to_r8.clear();
            a_eq_reg = None;
            continue;
        }
        if region == Some(LirRegion::VolatileEnd) || region == Some(LirRegion::AsmEnd) {
            in_guard = false;
            mem_to_r8.clear();
            a_eq_reg = None;
            continue;
        }
        if in_guard {
            continue;
        }
        let inst = match &lines[idx].item {
            LirItem::Blank | LirItem::Comment(_) => continue,
            LirItem::Inst(inst) => inst.clone(),
            _ => {
                mem_to_r8.clear();
                a_eq_reg = None;
                continue;
            }
        };

        match &inst {
            LirInst::StMem8 { addr, src: Reg8::A } if aun_ram_off(addr).is_some() => {
                let off = aun_ram_off(addr).unwrap();
                let mut regs = RegSet::r8(Reg8::A);
                if let Some(r) = a_eq_reg {
                    regs |= RegSet::r8(r);
                }
                mem_to_r8.insert(off, regs);
            }
            LirInst::LdMem8 { dst: Reg8::A, addr } if aun_ram_off(addr).is_some() => {
                let off = aun_ram_off(addr).unwrap();
                if let Some(&regs) = mem_to_r8.get(&off) {
                    if regs.contains(RegSet::r8(Reg8::A)) {
                        deleted[idx] = true;
                        changed = true;
                        continue;
                    }
                    if let Some(src_r) = [Reg8::B, Reg8::C, Reg8::D, Reg8::E, Reg8::H, Reg8::L]
                        .into_iter()
                        .find(|&r| regs.contains(RegSet::r8(r)))
                    {
                        lines[idx] = LirLine::from(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(src_r),
                        });
                        for (&k, v) in mem_to_r8.iter_mut() {
                            if k == off {
                                *v |= RegSet::r8(Reg8::A);
                            } else {
                                *v = v.without(RegSet::r8(Reg8::A));
                            }
                        }
                        a_eq_reg = Some(src_r);
                        changed = true;
                        continue;
                    }
                }
                for v in mem_to_r8.values_mut() {
                    *v = v.without(RegSet::r8(Reg8::A));
                }
                mem_to_r8.insert(off, RegSet::r8(Reg8::A));
                a_eq_reg = None;
            }
            LirInst::Ld8 {
                dst,
                src: Op8::Reg(src_r),
            } => {
                if *dst != Reg8::A && *src_r == Reg8::A && a_eq_reg == Some(*dst) {
                    // `ld a, r; ld r, a` -> drop redundant `ld r, a` (#934).
                    deleted[idx] = true;
                    changed = true;
                    continue;
                }
                if *dst != *src_r {
                    let dst_bit = RegSet::r8(*dst);
                    let src_bit = RegSet::r8(*src_r);
                    for v in mem_to_r8.values_mut() {
                        if v.contains(src_bit) {
                            *v |= dst_bit;
                        } else {
                            *v = v.without(dst_bit);
                        }
                    }
                    if *dst == Reg8::A {
                        a_eq_reg = Some(*src_r);
                    } else if a_eq_reg == Some(*dst) {
                        a_eq_reg = None;
                    }
                }
            }
            LirInst::ExDeHl => {
                for v in mem_to_r8.values_mut() {
                    *v = swap_de_hl_set(*v);
                }
                a_eq_reg = a_eq_reg.map(|r| match r {
                    Reg8::D => Reg8::H,
                    Reg8::E => Reg8::L,
                    Reg8::H => Reg8::D,
                    Reg8::L => Reg8::E,
                    other => other,
                });
            }
            LirInst::St16Mem { addr, src } if aun_ram_off(addr).is_some() => {
                let off = aun_ram_off(addr).unwrap();
                mem_to_r8.remove(&off);
                mem_to_r8.remove(&(off + 1));
                let pair = match src {
                    Reg16::BC => Some((Reg8::C, Reg8::B)),
                    Reg16::DE => Some((Reg8::E, Reg8::D)),
                    Reg16::HL => Some((Reg8::L, Reg8::H)),
                    _ => None,
                };
                if let Some((lo_r, hi_r)) = pair {
                    mem_to_r8.insert(off, RegSet::r8(lo_r));
                    mem_to_r8.insert(off + 1, RegSet::r8(hi_r));
                }
            }
            _ => {
                let eff = inst.effects();
                if eff.flow != ControlFlow::Next
                    || eff.is_reg_opaque()
                    || matches!(inst, LirInst::ExAf | LirInst::Exx)
                    || eff
                        .memory
                        .iter()
                        .flatten()
                        .any(|m| !matches!(m.kind, MemoryKind::Read))
                {
                    mem_to_r8.clear();
                    a_eq_reg = None;
                } else if eff.writes.bits() != 0 {
                    for v in mem_to_r8.values_mut() {
                        *v = v.without(eff.writes);
                    }
                    if eff.writes.contains(RegSet::r8(Reg8::A))
                        || a_eq_reg.is_some_and(|r| eff.writes.contains(RegSet::r8(r)))
                    {
                        a_eq_reg = None;
                    }
                }
            }
        }
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}
