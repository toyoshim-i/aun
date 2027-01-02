//! Multi-BB `djnz` loop hoisting for invariant 8-bit `__aun_ram` reloads and spilled
//! second loop-carried pointers when `IX` is free (#946).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::buffer::LineBuffer;
use super::context::{has_external_entry, has_fallthrough_into, is_non_volatile_barrier};
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    ControlFlow, FlagSet, LirInst, LirLine, LirRegion, MemoryAddress, MemoryKind, Op8, Reg8,
    RegSet, SymExpr,
};

fn sym_to_abs(sym: &SymExpr, base: u16) -> Option<u16> {
    super::resolve_ram_addr(sym, Some(base))
}

fn is_in_ranges(addr: u16, ranges: &[(u16, u16)]) -> bool {
    ranges.iter().any(|&(lo, hi)| addr >= lo && addr < hi)
}

fn sym_overlaps_abs(inst: &LirInst, abs: u16, width: u16, base: u16) -> bool {
    super::inst_overlaps_ram_span(inst, &SymExpr::Addr(abs), i32::from(width), Some(base))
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

pub(super) fn hoist_multibb_djnz_invariant_u8_reloads(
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

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_lines(src: &str) -> Vec<LirLine> {
        src.lines().map(LirLine::from).collect()
    }

    fn format_lines(lines: &[LirLine]) -> String {
        lines
            .iter()
            .map(LirLine::render_zilog)
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn ld16imm_overlaps_full_signed_8bit_indexed_window() {
        let base = 0xC000u16;
        let ld_ix = LirInst::Ld16Imm {
            dst: crate::lir::Reg16::IX,
            val: SymExpr::SymOffset("__aun_ram".into(), 6),
        };
        assert!(sym_overlaps_abs(&ld_ix, base + 5, 1, base));
        assert!(sym_overlaps_abs(&ld_ix, base + 6 + 127, 1, base));
        assert!(!sym_overlaps_abs(&ld_ix, base + 6 + 128, 1, base));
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
        let out = hoist_multibb_djnz_invariant_u8_reloads(&lines, &priv_ranges, &HashSet::new());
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
        let out = hoist_multibb_djnz_invariant_u8_reloads(&lines, &priv_ranges, &HashSet::new());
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
        let summaries = super::super::context::compute_module_callee_summaries(&lines, &empty_priv);
        let out = super::super::context::with_module_callee_summaries(summaries, || {
            let after_de =
                super::super::spill::hoist_loop_invariant_ix_iy_stride_de(&lines, &empty_priv);
            hoist_multibb_djnz_invariant_u8_reloads(&after_de, &empty_priv, &HashSet::new())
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
}
