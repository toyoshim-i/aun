//! Bresenham-style inner loop optimizations (#838):
//! 1. `cse_cmp_sub_carry_branch`: CSE `if a < b { (a -% b) +% c ... } else { a -% b }` from
//!    `cp d; jr c, L_lt; sub d; ld r, a; jr L_join` + recomputed `sub d` in `L_lt` into a single
//!    `sub d; ld r, a; jr nc, L_join` reusing both Carry and `r = a -% b`.
//! 2. `keep_multiblock_djnz_cursor_in_hl`: Keep a private 16-bit cursor (`M_off`) in `HL`
//!    across multi-block `djnz` loops when `HL` is exclusively used for `M_off`.
//! 3. `avoid_post_rot_mask_spill_via_push_de`: Replace post-rotate `ld (M_mask), a ...
//!    ld a, (M_mask); ld e, a` with `ld e, a` by bracketing cold `ld de, (M_sy); add hl, de`
//!    with `push de / pop de`, and hoist loop-invariant `ld a, (M_dy); ld d, a` out of the loop.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::loop_hl::is_regpair_dead_from;
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16,
    RegSet, SymExpr,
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

/// Pass 1: CSE `if err < dy { err = (err -% dy) +% dx; ... } else { err = err -% dy; }` into
/// a single `sub dy; ld r_err, a; jr nc, L_join` reusing both Carry and `r_err = err -% dy` (#838).
pub(super) fn cse_cmp_sub_carry_branch(lines: &[LirLine]) -> LineBuffer {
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
            // Match:
            //   ld a, r_err
            //   cp r_dy
            //   jr/jp c, L_lt
            //   sub r_dy
            //   ld r_err, a
            //   jr/jp L_join
            let RuleKind::Inst {
                inst:
                    LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r_err),
                    },
                ..
            } = &kinds[i]
            else {
                continue;
            };
            let r_err = *r_err;
            if r_err == Reg8::A {
                continue;
            }
            let Some(cp_idx) = next_code_in_block(&kinds, i + 1, end - 1) else {
                continue;
            };
            let RuleKind::Inst {
                inst:
                    LirInst::Alu8 {
                        op: AluOp8::Cp,
                        src: dy_op,
                    },
                ..
            } = &kinds[cp_idx]
            else {
                continue;
            };
            let dy_op = *dy_op;
            if matches!(dy_op, Op8::Reg(r) if r == Reg8::A || r == r_err) {
                continue;
            }
            let Some(br_lt_idx) = next_code_in_block(&kinds, cp_idx + 1, end - 1) else {
                continue;
            };
            let (lt_is_jr, lt_target) = match &kinds[br_lt_idx] {
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::C),
                            target,
                        },
                    ..
                } => (true, target.clone()),
                RuleKind::Inst {
                    inst:
                        LirInst::Jp {
                            cond: Some(Cond::C),
                            target,
                        },
                    ..
                } => (false, target.clone()),
                _ => continue,
            };
            let mut opt_ld_a_err_ge: Option<usize> = None;
            let Some(mut sub_ge_idx) = next_code_in_block(&kinds, br_lt_idx + 1, end - 1) else {
                continue;
            };
            if matches!(
                &kinds[sub_ge_idx],
                RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(sr),
                    },
                    ..
                } if *sr == r_err
            ) {
                opt_ld_a_err_ge = Some(sub_ge_idx);
                let Some(next_i) = next_code_in_block(&kinds, sub_ge_idx + 1, end - 1) else {
                    continue;
                };
                sub_ge_idx = next_i;
            }
            if !matches!(
                &kinds[sub_ge_idx],
                RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Sub,
                        src,
                    },
                    ..
                } if *src == dy_op
            ) {
                continue;
            }
            let Some(st_ge_idx) = next_code_in_block(&kinds, sub_ge_idx + 1, end - 1) else {
                continue;
            };
            if !matches!(
                &kinds[st_ge_idx],
                RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(Reg8::A),
                    },
                    ..
                } if *dst == r_err
            ) {
                continue;
            }
            let Some(jmp_join_idx) = next_code_in_block(&kinds, st_ge_idx + 1, end - 1) else {
                continue;
            };
            let (join_is_jr, join_target) = match &kinds[jmp_join_idx] {
                RuleKind::Inst {
                    inst: LirInst::Jr { cond: None, target },
                    ..
                } => (true, target.clone()),
                RuleKind::Inst {
                    inst: LirInst::Jp { cond: None, target },
                    ..
                } => (false, target.clone()),
                _ => continue,
            };

            let Some(&lt_lbl_idx) = label_pos.get(lt_target.as_str()) else {
                continue;
            };
            // Require `L_lt` to have `br_lt_idx` as its sole incoming jump (and no fallthrough
            // from any other block: either immediately after `jmp_join_idx`, or preceded by an
            // unconditional transfer).
            let lt_is_fallthrough_after_join = ((jmp_join_idx + 1)..lt_lbl_idx)
                .all(|k| matches!(kinds[k], RuleKind::EmptyOrComment));
            if !lt_is_fallthrough_after_join {
                continue;
            }
            let other_jump_to_lt =
                kinds
                    .iter()
                    .enumerate()
                    .take(end)
                    .skip(start)
                    .any(|(idx, k)| {
                        if idx == br_lt_idx {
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
                        tgt == Some(lt_target.as_str())
                    });
            if other_jump_to_lt {
                continue;
            }

            // Look for optional `M_dy` reload before `cp_idx` (e.g. `ld a, (M_dy); ld d, a`).
            let dy_mem: Option<SymExpr> = if let Op8::Reg(r_dy) = dy_op {
                let mut q = i;
                let mut found_mem = None;
                while q > start {
                    q -= 1;
                    match &kinds[q] {
                        RuleKind::EmptyOrComment => continue,
                        RuleKind::Inst {
                            inst:
                                LirInst::Ld8 {
                                    dst,
                                    src: Op8::Reg(Reg8::A),
                                },
                            ..
                        } if *dst == r_dy => {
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
                                found_mem = Some(addr.clone());
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                found_mem
            } else {
                None
            };

            // Scan inside `L_lt` for the recomputed `ld a, r_err; sub dy_op` (optionally preceded
            // by a reload `ld a, (M_dy); ld r_dy, a`), with NO earlier read or write of `r_err`.
            let err_mask = RegSet::r8(r_err);
            let mut k = lt_lbl_idx + 1;
            type RecompMatch = (Option<(usize, usize)>, usize, usize);
            let mut found_recomp: Option<RecompMatch> = None;
            while k < end {
                if is_non_volatile_barrier(&lines[k]) {
                    break;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment => {
                        k += 1;
                        continue;
                    }
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        // Check `ld a, (M_dy); ld r_dy, a; ld a, r_err; sub r_dy`
                        if let (Some(m_dy), Op8::Reg(r_dy)) = (&dy_mem, &dy_op)
                            && matches!(inst, LirInst::LdMem8 { dst: Reg8::A, addr } if addr == m_dy)
                            && let Some(ld_dy_idx) = next_code_in_block(&kinds, k + 1, end - 1)
                            && matches!(
                                &kinds[ld_dy_idx],
                                RuleKind::Inst {
                                    inst: LirInst::Ld8 {
                                        dst,
                                        src: Op8::Reg(Reg8::A),
                                    },
                                    ..
                                } if *dst == *r_dy
                            )
                            && let Some(ld_err_idx) =
                                next_code_in_block(&kinds, ld_dy_idx + 1, end - 1)
                            && matches!(
                                &kinds[ld_err_idx],
                                RuleKind::Inst {
                                    inst: LirInst::Ld8 {
                                        dst: Reg8::A,
                                        src: Op8::Reg(sr),
                                    },
                                    ..
                                } if *sr == r_err
                            )
                            && let Some(sub_lt_idx) =
                                next_code_in_block(&kinds, ld_err_idx + 1, end - 1)
                            && matches!(
                                &kinds[sub_lt_idx],
                                RuleKind::Inst {
                                    inst: LirInst::Alu8 {
                                        op: AluOp8::Sub,
                                        src,
                                    },
                                    ..
                                } if *src == dy_op
                            )
                        {
                            found_recomp = Some((Some((k, ld_dy_idx)), ld_err_idx, sub_lt_idx));
                            break;
                        }
                        // Check direct `ld a, r_err; sub dy_op`
                        if matches!(
                            inst,
                            LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(sr),
                            } if *sr == r_err
                        ) && let Some(sub_lt_idx) = next_code_in_block(&kinds, k + 1, end - 1)
                            && matches!(
                                &kinds[sub_lt_idx],
                                RuleKind::Inst {
                                    inst: LirInst::Alu8 {
                                        op: AluOp8::Sub,
                                        src,
                                    },
                                    ..
                                } if *src == dy_op
                            )
                        {
                            found_recomp = Some((None, k, sub_lt_idx));
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(err_mask)
                            || eff.writes.intersects(err_mask)
                        {
                            break;
                        }
                        k += 1;
                    }
                }
            }
            let Some((reload_dy_pair, ld_err_idx, sub_lt_idx)) = found_recomp else {
                continue;
            };

            // Check what follows `sub_lt_idx`:
            // Form A: `ld r_tmp, a; ld a, <dx>; add a, r_tmp` -> replace `add a, r_tmp` with
            //         `add a, r_err` and delete `[reload_dy]; ld a, r_err; sub dy; ld r_tmp, a`!
            // Form B: `add a, <dx>` (when flags from `sub` are dead) -> delete `[reload_dy]; sub dy`,
            //         keeping `ld a, r_err; add a, <dx>`!
            let Some(after_sub) = next_code_in_block(&kinds, sub_lt_idx + 1, end - 1) else {
                continue;
            };
            let mut extra_dels: Vec<usize> = Vec::new();
            let mut extra_reps: Vec<(usize, LirLine)> = Vec::new();
            let mut extra_dead_regs = RegSet::NONE;
            let liveness_pt;

            if let RuleKind::Inst {
                inst:
                    LirInst::Ld8 {
                        dst: r_tmp,
                        src: Op8::Reg(Reg8::A),
                    },
                ..
            } = &kinds[after_sub]
                && *r_tmp != Reg8::A
                && *r_tmp != r_err
                && let Some(ld_dx_idx) = next_code_in_block(&kinds, after_sub + 1, end - 1)
                && matches!(
                    &kinds[ld_dx_idx],
                    RuleKind::Inst {
                        inst: LirInst::LdMem8 { dst: Reg8::A, .. }
                            | LirInst::Ld8 { dst: Reg8::A, .. },
                        ..
                    }
                )
            {
                if let Some(add_idx) = next_code_in_block(&kinds, ld_dx_idx + 1, end - 1)
                    && matches!(
                        &kinds[add_idx],
                        RuleKind::Inst {
                            inst: LirInst::Alu8 {
                                op: AluOp8::Add,
                                src: Op8::Reg(sr),
                            },
                            ..
                        } if *sr == *r_tmp
                    )
                {
                    extra_dels.push(ld_err_idx);
                    extra_dels.push(sub_lt_idx);
                    extra_dels.push(after_sub);
                    extra_reps.push((
                        add_idx,
                        LirLine::from(LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Reg(r_err),
                        }),
                    ));
                    extra_dead_regs |= RegSet::r8(*r_tmp);
                    liveness_pt = add_idx + 1;
                } else if let Some(ld_d_idx) = next_code_in_block(&kinds, ld_dx_idx + 1, end - 1)
                    && let RuleKind::Inst {
                        inst:
                            LirInst::Ld8 {
                                dst: r_dx,
                                src: Op8::Reg(Reg8::A),
                            },
                        ..
                    } = &kinds[ld_d_idx]
                    && *r_dx != Reg8::A
                    && *r_dx != r_err
                    && *r_dx != *r_tmp
                    && let Some(ld_a_tmp_idx) = next_code_in_block(&kinds, ld_d_idx + 1, end - 1)
                    && matches!(
                        &kinds[ld_a_tmp_idx],
                        RuleKind::Inst {
                            inst: LirInst::Ld8 {
                                dst: Reg8::A,
                                src: Op8::Reg(sr),
                            },
                            ..
                        } if *sr == *r_tmp
                    )
                    && let Some(add_idx) = next_code_in_block(&kinds, ld_a_tmp_idx + 1, end - 1)
                    && matches!(
                        &kinds[add_idx],
                        RuleKind::Inst {
                            inst: LirInst::Alu8 {
                                op: AluOp8::Add,
                                src: Op8::Reg(sr),
                            },
                            ..
                        } if *sr == *r_dx
                    )
                {
                    // Pre-size_peep form: `ld e, a; ld a, (M_dx); ld d, a; ld a, e; add a, d`
                    // -> `ld a, (M_dx); add a, r_err`!
                    extra_dels.push(ld_err_idx);
                    extra_dels.push(sub_lt_idx);
                    extra_dels.push(after_sub);
                    extra_dels.push(ld_d_idx);
                    extra_dels.push(ld_a_tmp_idx);
                    extra_reps.push((
                        add_idx,
                        LirLine::from(LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Reg(r_err),
                        }),
                    ));
                    extra_dead_regs = extra_dead_regs | RegSet::r8(*r_tmp) | RegSet::r8(*r_dx);
                    liveness_pt = add_idx + 1;
                } else {
                    continue;
                }
            } else if matches!(
                &kinds[after_sub],
                RuleKind::Inst {
                    inst: LirInst::Alu8 {
                        op: AluOp8::Add,
                        ..
                    },
                    ..
                }
            ) {
                extra_dels.push(sub_lt_idx);
                liveness_pt = after_sub;
            } else {
                continue;
            }

            if let Some((r1, r2)) = reload_dy_pair {
                if let Op8::Reg(r_dy) = dy_op {
                    extra_dead_regs |= RegSet::r8(r_dy);
                }
                extra_dels.push(r1);
                extra_dels.push(r2);
            }

            // Safety checks:
            // 1. Flags & extra_dead_regs must be dead at `liveness_pt`.
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                liveness_pt,
                extra_dead_regs,
                FlagSet::ALL,
            ) {
                continue;
            }
            // 2. Flags & `A` must be dead on entry to `L_lt` (`lt_lbl_idx + 1`), because `A` now
            //    holds `err - dy` instead of `err` on entry to `L_lt`.
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                lt_lbl_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            ) {
                continue;
            }

            // Rewrite `bb5`:
            //   cp dy_op         -> sub dy_op
            //   jr/jp c, L_lt    -> ld r_err, a
            //   sub dy_op        -> jr/jp nc, L_join
            //   ld r_err, a      -> (deleted)
            //   jr/jp L_join     -> (deleted)
            let use_jr = join_is_jr && lt_is_jr;
            replace_line.insert(
                cp_idx,
                LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Sub,
                    src: dy_op,
                }),
            );
            replace_line.insert(
                br_lt_idx,
                LirLine::from(LirInst::Ld8 {
                    dst: r_err,
                    src: Op8::Reg(Reg8::A),
                }),
            );
            replace_line.insert(
                sub_ge_idx,
                LirLine::from(if use_jr {
                    LirInst::Jr {
                        cond: Some(Cond::NC),
                        target: join_target,
                    }
                } else {
                    LirInst::Jp {
                        cond: Some(Cond::NC),
                        target: join_target,
                    }
                }),
            );
            if let Some(d) = opt_ld_a_err_ge {
                delete_idxs.insert(d);
            }
            delete_idxs.insert(st_ge_idx);
            delete_idxs.insert(jmp_join_idx);
            for d in extra_dels {
                delete_idxs.insert(d);
            }
            for (idx, line) in extra_reps {
                replace_line.insert(idx, line);
            }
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

/// Pass 2: Keep a private 16-bit cursor (`M_off`) in `HL` across multi-block `djnz` loops when
/// every `HL` use in the loop belongs to `M_off` (#838).
pub(super) fn keep_multiblock_djnz_cursor_in_hl(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    match_dec_b_nz: bool,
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
            let (target, body_end) = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(target),
                    ..
                } => (target.as_str(), be),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(crate::lir::Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(crate::lir::Cond::NZ),
                            target,
                        },
                    ..
                } if match_dec_b_nz => {
                    let prev = (start..be)
                        .rev()
                        .find(|&k| !matches!(&kinds[k], RuleKind::EmptyOrComment));
                    if prev.is_some_and(|k| {
                        matches!(
                            &kinds[k],
                            RuleKind::Inst {
                                inst: LirInst::Dec8(Op8::Reg(Reg8::B)),
                                ..
                            }
                        )
                    }) {
                        (target.as_str(), prev.unwrap())
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            let Some(&hdr) = label_pos.get(target) else {
                continue;
            };
            if hdr >= body_end {
                continue;
            }
            // Reject external jumps into `hdr..=be`.
            let ext_entry = kinds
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
                });
            if ext_entry {
                continue;
            }

            // Scan `(hdr + 1)..be` to find candidate `m_sym` loaded into `HL` and verify every
            // `HL` operation in the loop is strictly operating on `m_sym`.
            let mut m_sym: Option<SymExpr> = None;
            let mut load_idxs: Vec<usize> = Vec::new();
            let mut store_idxs: Vec<usize> = Vec::new();
            let mut early_exit_targets: Vec<usize> = Vec::new();
            let mut body_ok = true;

            for idx in (hdr + 1)..body_end {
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
                        match inst {
                            LirInst::Call { .. }
                            | LirInst::Ret(_)
                            | LirInst::Reti
                            | LirInst::Retn
                            | LirInst::JpInd(_) => {
                                body_ok = false;
                                break;
                            }
                            LirInst::Jr { target: t, .. }
                            | LirInst::Jp { target: t, .. }
                            | LirInst::Djnz(t) => {
                                // Internal branch stays within `(hdr..=be)`, or forward early exit
                                // out of the loop (#875, validated below).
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
                                continue;
                            }
                            LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr,
                            } => {
                                if !is_private_aun_ram(addr, uchiguri_base, priv_ranges) {
                                    body_ok = false;
                                    break;
                                }
                                if let Some(ref existing) = m_sym {
                                    if existing != addr {
                                        body_ok = false;
                                        break;
                                    }
                                } else {
                                    m_sym = Some(addr.clone());
                                }
                                load_idxs.push(idx);
                                continue;
                            }
                            LirInst::St16Mem {
                                addr,
                                src: Reg16::HL,
                            } => {
                                if m_sym.as_ref() != Some(addr) {
                                    body_ok = false;
                                    break;
                                }
                                store_idxs.push(idx);
                                continue;
                            }
                            // Pure uses of `HL` as pointer: `(hl)` read/write.
                            LirInst::StHlInd8 { .. }
                            | LirInst::Ld8 {
                                src: Op8::HlInd, ..
                            }
                            | LirInst::Alu8 {
                                src: Op8::HlInd, ..
                            } => {
                                continue;
                            }
                            // In-place updates to `HL`: must be immediately followed by `ld (m_sym), hl`!
                            LirInst::Inc16(Reg16::HL)
                            | LirInst::Dec16(Reg16::HL)
                            | LirInst::Add16 { dst: Reg16::HL, .. } => {
                                let Some(next_i) =
                                    next_code_in_block(&kinds, idx + 1, body_end - 1)
                                else {
                                    body_ok = false;
                                    break;
                                };
                                if !matches!(
                                    &kinds[next_i],
                                    RuleKind::Inst {
                                        inst: LirInst::St16Mem {
                                            addr,
                                            src: Reg16::HL,
                                        },
                                        ..
                                    } if m_sym.as_ref() == Some(addr)
                                ) {
                                    body_ok = false;
                                    break;
                                }
                                continue;
                            }
                            _ => {
                                let eff = inst.effects();
                                if eff.unknown
                                    || eff.reads.intersects(hl_mask)
                                    || eff.writes.intersects(hl_mask)
                                {
                                    body_ok = false;
                                    break;
                                }
                                if let Some(ref sym) = m_sym
                                    && sym_overlaps_word(&lines[idx], sym)
                                {
                                    body_ok = false;
                                    break;
                                }
                            }
                        }
                    }
                }
            }

            let Some(m_sym) = m_sym else {
                continue;
            };
            if !body_ok || load_idxs.is_empty() || store_idxs.is_empty() {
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
            let mut all_exits = vec![be + 1];
            all_exits.extend_from_slice(&early_exit_targets);
            if !is_regpair_dead_from(lines, &kinds, &label_pos, end, &all_exits, Reg16::HL) {
                continue;
            }
            let m_read_after = ((be + 1)..end).any(|k| sym_overlaps_word(&lines[k], &m_sym));
            if m_read_after && !early_exit_targets.is_empty() {
                continue;
            }

            for i in load_idxs {
                delete_indices.insert(i);
            }
            for i in store_idxs {
                delete_indices.insert(i);
            }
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

/// Pass 4: Eliminate post-rotate `mask` spill/reload (`rrca; ld (M_mask), a ... ld a, (M_mask);
/// ld e, a`) in a `djnz` loop by replacing `ld (M_mask), a` with `ld e, a` and protecting cold
/// `ld de, (M_sy); add hl, de` blocks with `push de / pop de`, and hoist loop-invariant
/// `ld a, (M_dy); ld d, a` into the preheader (#838).
pub(super) fn avoid_post_rot_mask_spill_via_push_de(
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

        let mut delete_idxs: HashSet<usize> = HashSet::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let (target, body_end) = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(target),
                    ..
                } => (target.as_str(), be),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(crate::lir::Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(crate::lir::Cond::NZ),
                            target,
                        },
                    ..
                } => {
                    let prev = (start..be)
                        .rev()
                        .find(|&k| !matches!(&kinds[k], RuleKind::EmptyOrComment));
                    if prev.is_some_and(|k| {
                        matches!(
                            &kinds[k],
                            RuleKind::Inst {
                                inst: LirInst::Dec8(Op8::Reg(Reg8::B)),
                                ..
                            }
                        )
                    }) {
                        (target.as_str(), prev.unwrap())
                    } else {
                        continue;
                    }
                }
                _ => continue,
            };
            let Some(&hdr) = label_pos.get(target) else {
                continue;
            };
            if hdr >= body_end {
                continue;
            }
            // Reject external jumps into `hdr..=be`.
            let ext_entry = kinds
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
                });
            if ext_entry {
                continue;
            }

            // Look for `ld a, (M_mask); ld e, a` immediately before `djnz`.
            let mut ld_e_a_idx = None;
            let mut q = be;
            while q > hdr {
                q -= 1;
                match &kinds[q] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Inst {
                        inst:
                            LirInst::Ld8 {
                                dst: Reg8::E,
                                src: Op8::Reg(Reg8::A),
                            },
                        ..
                    } => {
                        ld_e_a_idx = Some(q);
                        break;
                    }
                    _ => break,
                }
            }
            let Some(ld_e_a_idx) = ld_e_a_idx else {
                continue;
            };
            let mut ld_a_mask_idx = None;
            let mut m_mask: Option<SymExpr> = None;
            let mut r = ld_e_a_idx;
            while r > hdr {
                r -= 1;
                match &kinds[r] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Inst {
                        inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                        ..
                    } if is_private_aun_ram(addr, uchiguri_base, priv_ranges) => {
                        ld_a_mask_idx = Some(r);
                        m_mask = Some(addr.clone());
                        break;
                    }
                    _ => break,
                }
            }
            let (Some(ld_a_mask_idx), Some(m_mask)) = (ld_a_mask_idx, m_mask) else {
                continue;
            };

            // Verify `m_mask` is NOT referenced anywhere outside `hdr..=be`.
            let mask_str = m_mask.format_zilog();
            let mask_used_outside =
                (start..end).any(|k| (k < hdr || k > be) && lines[k].contains(&mask_str));
            if mask_used_outside {
                continue;
            }

            // Find the single `ld (m_mask), a` store inside `(hdr + 1)..ld_a_mask_idx`.
            let mut st_mask_idx = None;
            let mut multi_mask = false;
            for k in (hdr + 1)..ld_a_mask_idx {
                if let RuleKind::Inst {
                    inst: LirInst::StMem8 { addr, src: Reg8::A },
                    ..
                } = &kinds[k]
                    && addr == &m_mask
                {
                    if st_mask_idx.is_some() {
                        multi_mask = true;
                        break;
                    }
                    st_mask_idx = Some(k);
                } else if lines[k].contains(&mask_str) {
                    multi_mask = true;
                    break;
                }
            }
            let Some(st_mask_idx) = st_mask_idx else {
                continue;
            };
            if multi_mask {
                continue;
            }

            // Scan `(st_mask_idx + 1)..ld_a_mask_idx` to verify `E` is never read and the ONLY
            // instructions writing `E` are `ld de, <mem/imm>` immediately followed by `add hl, de`
            // (with `DE` dead right after `add hl, de`).
            let e_mask = RegSet::r8(Reg8::E);
            let mut de_pairs: Vec<(usize, usize)> = Vec::new();
            let mut scan_ok = true;
            let mut k = st_mask_idx + 1;
            while k < ld_a_mask_idx {
                if is_non_volatile_barrier(&lines[k]) || lines[k].inline_asm {
                    scan_ok = false;
                    break;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => {
                        k += 1;
                        continue;
                    }
                    RuleKind::Directive => {
                        scan_ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Ld16Mem { dst: Reg16::DE, .. }
                                | LirInst::Ld16Imm { dst: Reg16::DE, .. }
                        ) && let Some(add_i) =
                            next_code_in_block(&kinds, k + 1, ld_a_mask_idx - 1)
                            && matches!(
                                &kinds[add_i],
                                RuleKind::Inst {
                                    inst: LirInst::Add16 {
                                        dst: Reg16::HL,
                                        src: Reg16::DE,
                                    },
                                    ..
                                }
                            )
                        {
                            de_pairs.push((k, add_i));
                            k = add_i + 1;
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.reads.intersects(e_mask)
                            || eff.writes.intersects(e_mask)
                        {
                            scan_ok = false;
                            break;
                        }
                        k += 1;
                    }
                }
            }
            if !scan_ok || de_pairs.is_empty() {
                continue;
            }

            // Check that `A` is dead at `be + 1` (since we delete `ld a, (m_mask)` before `djnz`).
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                continue;
            }

            // Apply mask spill elimination:
            //   ld (m_mask), a -> ld e, a (preserves Carry flag for `jr nc`!)
            //   wrap each `(ld de, ...; add hl, de)` with `push de` .. `pop de`
            //   delete `ld a, (m_mask); ld e, a`
            replace_line.insert(
                st_mask_idx,
                LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Reg(Reg8::A),
                }),
            );
            delete_idxs.insert(ld_a_mask_idx);
            delete_idxs.insert(ld_e_a_idx);
            for &(ld_de_i, add_i) in &de_pairs {
                insert_before
                    .entry(ld_de_i)
                    .or_default()
                    .push(LirLine::from(LirInst::Push(Reg16::DE)));
                insert_after
                    .entry(add_i)
                    .or_default()
                    .push(LirLine::from(LirInst::Pop(Reg16::DE)));
            }

            // Bonus: Now that every `ld de, ...; add hl, de` is bracketed by `push de / pop de`,
            // check if there is a loop-invariant `ld a, (M_dy); ld d, a` in `(hdr + 1)..ld_a_mask_idx`
            // where `D` is otherwise untouched in the loop and dead after `be` -> hoist before `hdr`!
            let d_mask = RegSet::r8(Reg8::D);
            let mut dy_load: Option<(usize, usize, SymExpr)> = None;
            let mut d_other_write = false;
            for idx in (hdr + 1)..ld_a_mask_idx {
                if de_pairs.iter().any(|&(a, b)| idx >= a && idx <= b) {
                    continue;
                }
                let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                    continue;
                };
                if matches!(
                    inst,
                    LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::A),
                    }
                ) && let Some(prev) = ((hdr + 1)..idx)
                    .rev()
                    .find(|&p| !matches!(kinds[p], RuleKind::EmptyOrComment))
                    && let RuleKind::Inst {
                        inst: LirInst::LdMem8 { dst: Reg8::A, addr },
                        ..
                    } = &kinds[prev]
                {
                    if dy_load.is_some() {
                        d_other_write = true;
                        break;
                    }
                    dy_load = Some((prev, idx, addr.clone()));
                } else if inst.effects().writes.intersects(d_mask) {
                    d_other_write = true;
                    break;
                }
            }
            if !d_other_write
                && let Some((ld_a_dy, ld_d_a, m_dy)) = dy_load
                && !((hdr + 1)..be).any(|k| {
                    matches!(&kinds[k], RuleKind::Inst { inst: LirInst::StMem8 { addr, .. }, .. } if addr == &m_dy)
                })
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    ld_d_a + 1,
                    RegSet::r8(Reg8::A),
                    FlagSet::NONE,
                )
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be + 1,
                    d_mask,
                    FlagSet::NONE,
                )
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    hdr + 1,
                    RegSet::r8(Reg8::A),
                    FlagSet::NONE,
                )
            {
                delete_idxs.insert(ld_a_dy);
                delete_idxs.insert(ld_d_a);
                let pre = insert_before.entry(hdr).or_default();
                pre.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: m_dy,
                }));
                pre.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Reg(Reg8::A),
                }));
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(pre) = insert_before.get(&i) {
                out.extend_from_slice(pre);
            }
            if !delete_idxs.contains(&i) {
                if let Some(rep) = replace_line.get(&i) {
                    out.push(rep.clone());
                } else {
                    out.push(line.clone());
                }
            }
            if let Some(post) = insert_after.get(&i) {
                out.extend_from_slice(post);
            }
        }
    }

    out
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
                    LirInst::Jr { cond: None, .. }
                        | LirInst::Jp { cond: None, .. }
                        | LirInst::JpInd(_)
                        | LirInst::Ret(None)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::Halt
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

/// Pass 5 (#932): Hoist loop-carried spilled `HL` pointers, paired `ex de, hl` + memory-loaded
/// `DE` strides, and single-BB loop-invariant `ld a, r` loads out of small inner loops.
pub(super) fn hoist_loop_carried_hl_ptr_and_de_stride(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let stage1 = hoist_general_loop_hl_cursor(lines, fn_private_ranges);
    let stage2 =
        super::loop_bresenham_ix::hoist_invariant_de_stride_in_loop(&stage1, fn_private_ranges);
    let stage3 = hoist_ex_de_hl_mem_stride(&stage2, fn_private_ranges);
    hoist_single_bb_invariant_ld_a_reg(&stage3)
}

/// Sub-pass 5a (#932): Generalize `keep_multiblock_djnz_cursor_in_hl` to any single-entry loop
/// (`djnz`, conditional `jr`/`jp`, or unconditional `jr`/`jp` with conditional `ret` exits)
/// where `HL` exclusively holds a private `__aun_ram` pointer.
fn hoist_general_loop_hl_cursor(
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

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();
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

            let mut m_sym: Option<SymExpr> = None;
            let mut load_idxs: Vec<usize> = Vec::new();
            let mut store_idxs: Vec<usize> = Vec::new();
            let mut early_exit_targets: Vec<usize> = Vec::new();
            let mut hl_loaded_in_bb = false;
            let mut body_ok = true;

            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    body_ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) => {
                        hl_loaded_in_bb = false;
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
                            let hl_live_on_ret =
                                lines[idx].annotations.live.as_ref().is_none_or(|regs| {
                                    regs.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                            if hl_live_on_ret {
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
                            dst: Reg16::HL,
                            addr,
                        } => {
                            if !is_private_aun_ram(addr, uchiguri_base, priv_ranges) {
                                body_ok = false;
                                break;
                            }
                            if let Some(ref existing) = m_sym {
                                if existing != addr {
                                    body_ok = false;
                                    break;
                                }
                            } else {
                                m_sym = Some(addr.clone());
                            }
                            load_idxs.push(idx);
                            hl_loaded_in_bb = true;
                        }
                        LirInst::St16Mem {
                            addr,
                            src: Reg16::HL,
                        } => {
                            if m_sym.as_ref() != Some(addr) || !hl_loaded_in_bb {
                                body_ok = false;
                                break;
                            }
                            store_idxs.push(idx);
                        }
                        LirInst::StHlInd8 { .. }
                        | LirInst::Ld8 {
                            src: Op8::HlInd, ..
                        }
                        | LirInst::Alu8 {
                            src: Op8::HlInd, ..
                        } => {
                            if !hl_loaded_in_bb {
                                body_ok = false;
                                break;
                            }
                        }
                        LirInst::Inc16(Reg16::HL)
                        | LirInst::Dec16(Reg16::HL)
                        | LirInst::Add16 { dst: Reg16::HL, .. } => {
                            if !hl_loaded_in_bb {
                                body_ok = false;
                                break;
                            }
                            let Some(next_i) = next_code_in_block(&kinds, idx + 1, be - 1) else {
                                body_ok = false;
                                break;
                            };
                            if !matches!(
                                &kinds[next_i],
                                RuleKind::Inst {
                                    inst: LirInst::St16Mem {
                                        addr,
                                        src: Reg16::HL,
                                    },
                                    ..
                                } if m_sym.as_ref() == Some(addr)
                            ) {
                                body_ok = false;
                                break;
                            }
                        }
                        _ => {
                            let eff = inst.effects();
                            if eff.unknown
                                || eff.reads.intersects(hl_mask)
                                || eff.writes.intersects(hl_mask)
                            {
                                body_ok = false;
                                break;
                            }
                        }
                    },
                }
            }

            let Some(m_sym) = m_sym else {
                continue;
            };
            if !body_ok || load_idxs.is_empty() || store_idxs.is_empty() {
                continue;
            }
            // Verify no other instruction in `(hdr + 1)..be` overlaps `m_sym`.
            let other_mem_overlap = ((hdr + 1)..be).any(|idx| {
                !load_idxs.contains(&idx)
                    && !store_idxs.contains(&idx)
                    && sym_overlaps_word(&lines[idx], &m_sym)
            });
            if other_mem_overlap {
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

            let mut all_exits: Vec<usize> = Vec::new();
            if !be_is_uncond && be + 1 < end {
                all_exits.push(be + 1);
            }
            all_exits.extend_from_slice(&early_exit_targets);
            // At a bottom-tested exit (`be + 1`) when `hl_loaded_in_bb` is true, the original
            // loop already left `HL == m_sym`, so `HL` may stay live into `be + 1` (e.g. `bb31`
            // directly dereferencing `(hl)` right after `bb29`, #932).
            let exits_needing_dead_hl: Vec<usize> = if !be_is_uncond && hl_loaded_in_bb {
                early_exit_targets.clone()
            } else {
                all_exits.clone()
            };
            if !exits_needing_dead_hl.is_empty()
                && !is_regpair_dead_from(
                    lines,
                    &kinds,
                    &label_pos,
                    end,
                    &exits_needing_dead_hl,
                    Reg16::HL,
                )
            {
                continue;
            }
            let m_read_after = !all_exits.is_empty()
                && ((be + 1)..end).any(|k| sym_overlaps_word(&lines[k], &m_sym));
            if m_read_after && (be_is_uncond || !early_exit_targets.is_empty()) {
                continue;
            }

            // If the immediately preceding instruction before `hdr` is already `ld (m_sym), hl`,
            // `HL` already holds `m_sym` on entry so no preheader reload is needed.
            let prev_already_holds_hl = (start..hdr)
                .rev()
                .find(|&p| !matches!(&kinds[p], RuleKind::EmptyOrComment))
                .is_some_and(|p| {
                    matches!(
                        &kinds[p],
                        RuleKind::Inst {
                            inst: LirInst::St16Mem {
                                addr,
                                src: Reg16::HL,
                            },
                            ..
                        } if addr == &m_sym
                    )
                });

            claimed.push((hdr, be));
            for i in load_idxs {
                delete_indices.insert(i);
            }
            for i in store_idxs {
                delete_indices.insert(i);
            }
            if !prev_already_holds_hl {
                insert_before
                    .entry(hdr)
                    .or_default()
                    .push(LirLine::from(LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr: m_sym.clone(),
                    }));
            }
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

/// Sub-pass 5b (#932): In a single-BB bottom-tested loop wrapped in `ex de, hl ... ld de, (M_sy);
/// add hl, de; ex de, hl`, hoist `ex de, hl` and `ld de, (M_sy)` into the preheader so the
/// pointer stays in `HL` and the invariant stride stays in `DE`.
fn hoist_ex_de_hl_mem_stride(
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

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut claimed: Vec<(usize, usize)> = Vec::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let target = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(target),
                    ..
                } => target.as_str(),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(_),
                            target,
                        },
                    ..
                } => target.as_str(),
                _ => continue,
            };
            let Some(&hdr) = label_pos.get(target) else {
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

            // Locate `first_ex`, `ld de, (stride_sym)`, `add hl, de`, `last_ex` in `(hdr + 1)..be`.
            let mut first_ex: Option<usize> = None;
            let mut ld_de_idx: Option<(usize, SymExpr)> = None;
            let mut add_idx: Option<usize> = None;
            let mut last_ex: Option<usize> = None;
            let mut body_ok = true;

            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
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
                                | LirInst::Ret(_)
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::Jr { .. }
                                | LirInst::Jp { .. }
                                | LirInst::Djnz(_)
                                | LirInst::JpInd(_)
                                | LirInst::Raw(_)
                        ) {
                            body_ok = false;
                            break;
                        }
                        if matches!(inst, LirInst::ExDeHl) {
                            if first_ex.is_none() {
                                first_ex = Some(idx);
                            } else if add_idx.is_some() && last_ex.is_none() {
                                last_ex = Some(idx);
                            } else {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        if first_ex.is_none() {
                            let eff = inst.effects();
                            if eff.unknown
                                || eff.reads.intersects(de_mask | hl_mask)
                                || eff.writes.intersects(de_mask | hl_mask)
                            {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        if last_ex.is_some() {
                            let eff = inst.effects();
                            if eff.unknown
                                || eff.reads.intersects(de_mask | hl_mask)
                                || eff.writes.intersects(de_mask | hl_mask)
                            {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        if ld_de_idx.is_none() {
                            if let LirInst::Ld16Mem {
                                dst: Reg16::DE,
                                addr,
                            } = inst
                                && is_private_aun_ram(addr, uchiguri_base, priv_ranges)
                            {
                                ld_de_idx = Some((idx, addr.clone()));
                                continue;
                            }
                            let eff = inst.effects();
                            if eff.unknown
                                || eff.reads.intersects(de_mask)
                                || eff.writes.intersects(de_mask)
                            {
                                body_ok = false;
                                break;
                            }
                            continue;
                        }
                        if add_idx.is_none()
                            && matches!(
                                inst,
                                LirInst::Add16 {
                                    dst: Reg16::HL,
                                    src: Reg16::DE,
                                }
                            )
                        {
                            add_idx = Some(idx);
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.unknown || eff.writes.intersects(de_mask) {
                            body_ok = false;
                            break;
                        }
                    }
                }
            }

            let (Some(f_ex), Some((ld_de, stride_sym)), Some(_), Some(l_ex)) =
                (first_ex, ld_de_idx, add_idx, last_ex)
            else {
                continue;
            };
            if !body_ok {
                continue;
            }
            // Ensure no other instruction in `(hdr + 1)..be` overlaps `stride_sym` and its
            // address is never taken in the function.
            let overlap = ((hdr + 1)..be)
                .any(|idx| idx != ld_de && sym_overlaps_word(&lines[idx], &stride_sym));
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

            // `HL` must be dead after the loop; if `DE` is live, restore via post-loop `ex de, hl`.
            let exits = if be + 1 < end { vec![be + 1] } else { vec![] };
            if !is_regpair_dead_from(lines, &kinds, &label_pos, end, &exits, Reg16::HL) {
                continue;
            }
            let de_dead_after =
                is_regpair_dead_from(lines, &kinds, &label_pos, end, &exits, Reg16::DE);

            claimed.push((hdr, be));
            delete_indices.insert(f_ex);
            delete_indices.insert(ld_de);
            delete_indices.insert(l_ex);
            let pre = insert_before.entry(hdr).or_default();
            pre.push(LirLine::from(LirInst::ExDeHl));
            pre.push(LirLine::from(LirInst::Ld16Mem {
                dst: Reg16::DE,
                addr: stride_sym,
            }));
            if !de_dead_after {
                insert_after
                    .entry(be)
                    .or_default()
                    .push(LirLine::from(LirInst::ExDeHl));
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

/// Sub-pass 5c (#932): Hoist loop-invariant `ld a, r` (`r != A`) out of a single-BB bottom-tested
/// loop when `A` is unread before `ld a, r` and neither `A` nor `r` is written anywhere else in
/// the loop.
fn hoist_single_bb_invariant_ld_a_reg(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let a_mask = RegSet::r8(Reg8::A);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut insert_before: HashMap<usize, Vec<LirLine>> = HashMap::new();

        for (be, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let target = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(target),
                    ..
                } => target.as_str(),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(_),
                            target,
                        },
                    ..
                } => target.as_str(),
                _ => continue,
            };
            let Some(&hdr) = label_pos.get(target) else {
                continue;
            };
            if !(start < hdr && hdr < be) {
                continue;
            }
            if !has_fallthrough_into(&kinds, start, hdr)
                || has_external_entry(&kinds, &label_pos, start, end, hdr, be)
            {
                continue;
            }

            // Verify single-BB loop and find a unique `ld a, r` candidate.
            let mut cand: Option<(usize, Reg8)> = None;
            let mut ok = true;
            for idx in (hdr + 1)..be {
                if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                    ok = false;
                    break;
                }
                match &kinds[idx] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => {
                        ok = false;
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Ret(_)
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::Jr { .. }
                                | LirInst::Jp { .. }
                                | LirInst::Djnz(_)
                                | LirInst::JpInd(_)
                                | LirInst::Raw(_)
                        ) {
                            ok = false;
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown {
                            ok = false;
                            break;
                        }
                        if let LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(src_r),
                        } = inst
                            && *src_r != Reg8::A
                        {
                            if cand.is_some() {
                                ok = false;
                                break;
                            }
                            cand = Some((idx, *src_r));
                        } else if cand.is_none() {
                            if eff.reads.intersects(a_mask) || eff.writes.intersects(a_mask) {
                                ok = false;
                                break;
                            }
                        } else if eff.writes.intersects(a_mask) {
                            ok = false;
                            break;
                        }
                    }
                }
            }

            let Some((ld_idx, src_r)) = cand else {
                continue;
            };
            if !ok {
                continue;
            }
            let src_mask = RegSet::r8(src_r);
            let src_written = ((hdr + 1)..=be).any(|idx| {
                matches!(&kinds[idx], RuleKind::Inst { inst, .. }
                    if inst.effects().writes.intersects(src_mask))
            });
            if src_written {
                continue;
            }

            delete_indices.insert(ld_idx);
            insert_before
                .entry(hdr)
                .or_default()
                .push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(src_r),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lir::{LirLine, Reg8};

    fn parse_lines(src: &str) -> Vec<LirLine> {
        src.lines().map(LirLine::from).collect()
    }

    fn format_lines(lines: &[LirLine]) -> String {
        lines.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn issue932_horizontal_fill_hoists_hl_ptr_and_invariant_ld_a_c() {
        let lines = parse_lines(
            "__aun_ram = 0xE000\n\
             draw_line:\n\
                 ld b, 8\n\
             draw_line_bb29:\n\
                 ld hl, (__aun_ram + 2)\n\
                 ld a, c\n\
                 ld (hl), a\n\
                 inc hl\n\
                 ld (__aun_ram + 2), hl\n\
                 djnz draw_line_bb29\n\
                 ld hl, (__aun_ram + 2)\n\
                 ld (hl), d\n\
                 ret",
        );
        let mut priv_ranges = HashMap::new();
        priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
        let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
        let asm = format_lines(&out);
        let body = asm
            .split("draw_line_bb29:\n")
            .nth(1)
            .unwrap()
            .split("djnz draw_line_bb29")
            .next()
            .unwrap();
        assert!(
            !body.contains("__aun_ram + 2"),
            "loop body should not reload/store p:\n{asm}"
        );
        assert!(
            !body.contains("ld a, c"),
            "loop body should hoist invariant `ld a, c`:\n{asm}"
        );
        assert!(
            asm.contains("    ld hl, (__aun_ram + 2)\n    ld a, c\ndraw_line_bb29:"),
            "preheader should hoist both ptr load and `ld a, c`:\n{asm}"
        );
        assert!(
            asm.contains("djnz draw_line_bb29\n    ld (__aun_ram + 2), hl"),
            "post-loop should store updated HL back because p is read after:\n{asm}"
        );
    }

    #[test]
    fn issue932_vertical_solid_hoists_ex_de_hl_mem_stride_and_ld_a_b() {
        let mut lines = parse_lines(
            "__aun_ram = 0xE000\n\
             draw_line:\n\
                 ld c, 10\n\
             draw_line_bb39:\n\
                 ex de, hl\n\
                 ld a, b\n\
                 ld (hl), a\n\
                 ld de, (__aun_ram + 7)\n\
                 add hl, de\n\
                 ex de, hl\n\
                 dec c\n\
                 jr nz, draw_line_bb39\n\
                 ret",
        );
        lines.last_mut().unwrap().annotations.live = Some(vec![]);
        let mut priv_ranges = HashMap::new();
        priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
        let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
        let asm = format_lines(&out);
        let body = asm
            .split("draw_line_bb39:\n")
            .nth(1)
            .unwrap()
            .split("jr nz, draw_line_bb39")
            .next()
            .unwrap();
        assert!(
            !body.contains("ex de, hl")
                && !body.contains("__aun_ram + 7")
                && !body.contains("ld a, b"),
            "vertical solid loop body should contain only ld (hl), a / add hl, de / dec c:\n{asm}"
        );
        assert!(
            asm.contains("    ex de, hl\n    ld de, (__aun_ram + 7)\n    ld a, b\ndraw_line_bb39:"),
            "preheader should hoist ex de, hl, stride load, and ld a, b:\n{asm}"
        );
    }

    #[test]
    fn issue932_vertical_dashed_hoists_hl_across_ret_z_and_uncond_jr() {
        let mut lines = parse_lines(
            "__aun_ram = 0xE000\n\
             draw_line:\n\
                 ld c, 10\n\
             draw_line_bb45:\n\
                 ld a, c\n\
                 or a\n\
                 ret z\n\
                 and 0x04\n\
                 ld e, a\n\
                 ld a, (__aun_ram + 3)\n\
                 cp e\n\
                 jr nz, draw_line_bb50\n\
                 ld hl, (__aun_ram + 9)\n\
                 ld a, b\n\
                 ld (hl), a\n\
             draw_line_bb50:\n\
                 ld hl, (__aun_ram + 9)\n\
                 ld de, (__aun_ram + 7)\n\
                 add hl, de\n\
                 ld (__aun_ram + 9), hl\n\
                 dec c\n\
                 jr draw_line_bb45",
        );
        // Mark `ret z` as void return (`HL` dead).
        for line in &mut lines {
            if matches!(line.item, LirItem::Inst(LirInst::Ret(Some(_)))) {
                line.annotations.live = Some(vec![]);
            }
        }
        let mut priv_ranges = HashMap::new();
        priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
        let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
        let asm = format_lines(&out);
        let body = asm.split("draw_line_bb45:\n").nth(1).unwrap();
        assert!(
            !body.contains("__aun_ram + 9"),
            "vertical dashed loop body should not reload or store off:\n{asm}"
        );
        assert!(
            asm.contains("    ld hl, (__aun_ram + 9)\ndraw_line_bb45:"),
            "preheader should hoist ld hl, (__aun_ram + 9):\n{asm}"
        );
    }

    #[test]
    fn issue932_rejects_hl_live_on_ret_z_and_external_entry() {
        // 1. `ret z` with `HL` live must NOT hoist `HL`.
        let mut lines = parse_lines(
            "__aun_ram = 0xE000\n\
             draw_line:\n\
                 ld c, 10\n\
             draw_line_bb45:\n\
                 ld a, c\n\
                 or a\n\
                 ret z\n\
                 ld hl, (__aun_ram + 9)\n\
                 ld (hl), b\n\
                 inc hl\n\
                 ld (__aun_ram + 9), hl\n\
                 dec c\n\
                 jr draw_line_bb45",
        );
        for line in &mut lines {
            if matches!(line.item, LirItem::Inst(LirInst::Ret(Some(_)))) {
                line.annotations.live = Some(vec![Reg8::H, Reg8::L]);
            }
        }
        let mut priv_ranges = HashMap::new();
        priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
        let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
        assert_eq!(format_lines(&out), format_lines(&lines));

        // 2. External jump directly into loop header must NOT hoist.
        let lines_ext = parse_lines(
            "__aun_ram = 0xE000\n\
             draw_line:\n\
                 jr z, draw_line_bb29\n\
                 ld b, 8\n\
             draw_line_bb29:\n\
                 ld hl, (__aun_ram + 2)\n\
                 ld a, c\n\
                 ld (hl), a\n\
                 inc hl\n\
                 ld (__aun_ram + 2), hl\n\
                 djnz draw_line_bb29\n\
                 ret",
        );
        let out_ext = hoist_loop_carried_hl_ptr_and_de_stride(&lines_ext, &priv_ranges);
        assert_eq!(format_lines(&out_ext), format_lines(&lines_ext));
    }

    #[test]
    fn issue932_horizontal_fill_hoists_when_hl_live_into_post_loop_bb31() {
        let lines = parse_lines(
            "__aun_ram = 0xE000\n\
             draw_line:\n\
                 ld a, c\n\
             draw_line_bb29:\n\
                 ld hl, (__aun_ram + 2)\n\
                 ld (hl), a\n\
                 inc hl\n\
                 ld (__aun_ram + 2), hl\n\
                 djnz draw_line_bb29\n\
             draw_line_bb31:\n\
                 ld a, (__aun_ram + 1)\n\
                 ld (hl), a\n\
                 ret",
        );
        let mut priv_ranges = HashMap::new();
        priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
        let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
        let asm = format_lines(&out);
        let body = asm
            .split("draw_line_bb29:\n")
            .nth(1)
            .unwrap()
            .split("djnz draw_line_bb29")
            .next()
            .unwrap();
        assert!(
            !body.contains("__aun_ram + 2"),
            "bb29 should hoist HL even when bb31 reads (hl):\n{asm}"
        );
    }

    #[test]
    fn issue932_vertical_dashed_hoists_both_hl_and_de_when_xor_frees_e() {
        let mut lines = parse_lines(
            "__aun_ram = 0xE000\n\
             draw_line:\n\
                 ld c, 10\n\
             draw_line_bb45:\n\
                 ld a, c\n\
                 or a\n\
                 ret z\n\
                 ld a, (__aun_ram + 3)\n\
                 xor c\n\
                 and 0x04\n\
                 jr nz, draw_line_bb50\n\
                 ld hl, (__aun_ram + 9)\n\
                 ld a, b\n\
                 ld (hl), a\n\
             draw_line_bb50:\n\
                 ld hl, (__aun_ram + 9)\n\
                 ld de, (__aun_ram + 7)\n\
                 add hl, de\n\
                 ld (__aun_ram + 9), hl\n\
                 dec c\n\
                 jr draw_line_bb45",
        );
        for line in &mut lines {
            if matches!(line.item, LirItem::Inst(LirInst::Ret(Some(_)))) {
                line.annotations.live = Some(vec![]);
            }
        }
        let mut priv_ranges = HashMap::new();
        priv_ranges.insert("draw_line".to_string(), vec![(0xE000, 0xE010)]);
        let out = hoist_loop_carried_hl_ptr_and_de_stride(&lines, &priv_ranges);
        let asm = format_lines(&out);
        let body = asm.split("draw_line_bb45:\n").nth(1).unwrap();
        assert!(
            !body.contains("__aun_ram + 9") && !body.contains("__aun_ram + 7"),
            "vertical dashed loop should hoist both HL=off and DE=sy:\n{asm}"
        );
    }
}
