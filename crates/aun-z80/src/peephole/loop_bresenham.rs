//! Bresenham-style inner loop optimizations (#838):
//! 1. `cse_cmp_sub_carry_branch`: CSE `if a < b { (a -% b) +% c ... } else { a -% b }` from
//!    `cp d; jr c, L_lt; sub d; ld r, a; jr L_join` + recomputed `sub d` in `L_lt` into a single
//!    `sub d; ld r, a; jr nc, L_join` reusing both Carry and `r = a -% b`.
//! 2. `lower_u8_countdown_break_to_djnz`: Lower 1..=256-iteration loops
//!    (`ld a, b; or a; ret z; [tail]; dec b; jr/jp hdr`) to `inc b` in preheader + `djnz hdr`.
//! 3. `keep_multiblock_djnz_cursor_in_hl`: Keep a private 16-bit cursor (`M_off`) in `HL`
//!    across multi-block `djnz` loops when `HL` is exclusively used for `M_off`.
//! 4. `avoid_post_rot_mask_spill_via_push_de`: Replace post-rotate `ld (M_mask), a ...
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

/// Pass 2: Lower 1..=256-iteration loops (`rem = n; loop { ... if rem == 0 { break; } rem -= 1; }`)
/// ending with `ld a, b; or a; ret z; [tail]; dec b; jr/jp hdr` into `inc b` before `hdr` +
/// `djnz hdr; ret` (#838).
pub(super) fn lower_u8_countdown_break_to_djnz(lines: &[LirLine]) -> LineBuffer {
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

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut applied = false;

        for (be_abs, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if applied {
                break;
            }
            let target = match kind {
                RuleKind::Inst {
                    inst: LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target },
                    ..
                } => target.as_str(),
                _ => continue,
            };
            let Some(&hdr_abs) = label_pos.get(target) else {
                continue;
            };
            if hdr_abs >= be_abs {
                continue;
            }

            // Require `dec b` immediately before `be_abs`.
            let mut dec_b_idx = None;
            let mut q = be_abs;
            while q > hdr_abs {
                q -= 1;
                match &kinds[q] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Inst {
                        inst: LirInst::Dec8(Op8::Reg(Reg8::B)),
                        ..
                    } => {
                        dec_b_idx = Some(q);
                        break;
                    }
                    _ => break,
                }
            }
            let Some(dec_b_idx) = dec_b_idx else {
                continue;
            };

            // Reject external jumps into `[hdr_abs..=be_abs]` (so `hdr_abs` is entered strictly via
            // fallthrough from `hdr_abs - 1`).
            let ext_entry = kinds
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
                    tgt.and_then(|t| label_pos.get(t))
                        .is_some_and(|&tp| tp >= hdr_abs && tp <= be_abs)
                });
            if ext_entry {
                continue;
            }

            // Scan backward from `dec_b_idx` within the same basic block to find:
            //   ld a, b
            //   or a
            //   ret z   (or jr/jp z, L_exit)
            //   <tail_body: pure reg loads that don't touch B or memory>
            //   dec b
            let mut tail_exit_idx = None;
            let mut tail_body: Vec<usize> = Vec::new();
            let mut scan = dec_b_idx;
            let b_mask = RegSet::r8(Reg8::B);
            let mut tail_writes = RegSet::NONE;
            while scan > hdr_abs {
                scan -= 1;
                match &kinds[scan] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Ret(Some(Cond::Z))
                                | LirInst::Jr {
                                    cond: Some(Cond::Z),
                                    ..
                                }
                                | LirInst::Jp {
                                    cond: Some(Cond::Z),
                                    ..
                                }
                        ) {
                            tail_exit_idx = Some(scan);
                            break;
                        }
                        let eff = inst.effects();
                        // Only allow pure register/RAM-load tail instructions that don't touch B
                        // or write memory (safe to execute on the final iteration when exiting).
                        let writes_mem = matches!(
                            inst,
                            LirInst::StMem8 { .. }
                                | LirInst::St16Mem { .. }
                                | LirInst::StHlInd8 { .. }
                                | LirInst::LdInd8 { .. }
                                | LirInst::StInd16A(_)
                        );
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || writes_mem
                            || eff.reads.intersects(b_mask)
                            || eff.writes.intersects(b_mask)
                        {
                            break;
                        }
                        tail_writes |= eff.writes;
                        tail_body.push(scan);
                    }
                }
            }
            let Some(tail_exit_idx) = tail_exit_idx else {
                continue;
            };
            tail_body.reverse();

            // Match `ld a, b; or a` immediately before `tail_exit_idx`.
            let mut r = tail_exit_idx;
            while r > hdr_abs && matches!(kinds[r - 1], RuleKind::EmptyOrComment) {
                r -= 1;
            }
            if r == hdr_abs
                || !matches!(
                    &kinds[r - 1],
                    RuleKind::Inst {
                        inst: LirInst::Alu8 {
                            op: AluOp8::Or,
                            src: Op8::Reg(Reg8::A),
                        },
                        ..
                    }
                )
            {
                continue;
            }
            let or_a_idx = r - 1;
            let mut r2 = or_a_idx;
            while r2 > hdr_abs && matches!(kinds[r2 - 1], RuleKind::EmptyOrComment) {
                r2 -= 1;
            }
            if r2 == hdr_abs
                || !matches!(
                    &kinds[r2 - 1],
                    RuleKind::Inst {
                        inst: LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(Reg8::B),
                        },
                        ..
                    }
                )
            {
                continue;
            }
            let ld_a_b_idx = r2 - 1;

            // Verify `B` is NEVER read or written anywhere in `(hdr_abs + 1)..ld_a_b_idx`, and no
            // calls or exits occur inside `(hdr_abs + 1)..ld_a_b_idx`.
            let body_ok = ((hdr_abs + 1)..ld_a_b_idx).all(|k| {
                if is_non_volatile_barrier(&lines[k]) {
                    return false;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => true,
                    RuleKind::Directive => false,
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Call { .. }
                                | LirInst::Ret(_)
                                | LirInst::Reti
                                | LirInst::Retn
                                | LirInst::JpInd(_)
                        ) {
                            return false;
                        }
                        let eff = inst.effects();
                        !eff.unknown
                            && !eff.reads.intersects(b_mask)
                            && !eff.writes.intersects(b_mask)
                    }
                }
            });
            if !body_ok {
                continue;
            }

            // Check exit liveness: `B` is guaranteed to be 0 on exit in BOTH `ld a, b; or a; ret z`
            // and `djnz hdr; ret`, so `B` does NOT need to be dead on exit! Only `A` and registers
            // written by `tail_body` need to be dead on exit.
            let exit_check_regs = RegSet::r8(Reg8::A) | tail_writes;
            let exit_line = match &kinds[tail_exit_idx] {
                RuleKind::Inst {
                    inst: LirInst::Ret(Some(Cond::Z)),
                    ..
                } => {
                    let live_ok = match &lines[tail_exit_idx].annotations.live {
                        Some(regs) => {
                            let ls = regs
                                .iter()
                                .fold(RegSet::NONE, |acc, &reg| acc | RegSet::r8(reg));
                            !ls.intersects(exit_check_regs)
                        }
                        None => false,
                    };
                    if !live_ok {
                        continue;
                    }
                    let mut ret_line = LirLine::from(LirInst::Ret(None));
                    ret_line.annotations.live = lines[tail_exit_idx].annotations.live.clone();
                    ret_line
                }
                RuleKind::Inst {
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
                } => {
                    let Some(&ex_idx) = label_pos.get(t.as_str()) else {
                        continue;
                    };
                    if !is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        ex_idx + 1,
                        exit_check_regs,
                        FlagSet::ALL,
                    ) {
                        continue;
                    }
                    LirLine::from(LirInst::Jr {
                        cond: None,
                        target: t.clone(),
                    })
                }
                _ => continue,
            };

            // Verify flags are dead before `hdr_abs` (since `inc b` modifies S/Z/H/PV/N).
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                hdr_abs + 1,
                RegSet::NONE,
                FlagSet::ALL,
            ) {
                continue;
            }

            // Check approximate loop byte size fits in `djnz` (-128..+127; conservatively <= 110 B).
            let approx_bytes: usize = ((hdr_abs + 1)..=be_abs)
                .filter_map(|k| match &kinds[k] {
                    RuleKind::Inst { inst, .. } => Some(inst.byte_len()),
                    _ => None,
                })
                .sum();
            if approx_bytes > 110 {
                continue;
            }

            let mut new_fn = Vec::with_capacity(fn_lines.len());
            let mut idx = start;
            while idx < end {
                if idx == hdr_abs {
                    new_fn.push(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::B))));
                    new_fn.push(lines[idx].clone());
                    idx += 1;
                    continue;
                }
                if idx == ld_a_b_idx {
                    for &tb in &tail_body {
                        new_fn.push(lines[tb].clone());
                    }
                    new_fn.push(LirLine::from(LirInst::Djnz(target.to_string())));
                    new_fn.push(exit_line.clone());
                    idx = be_abs + 1;
                    continue;
                }
                new_fn.push(lines[idx].clone());
                idx += 1;
            }
            fn_lines = new_fn;
            applied = true;
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    out
}

/// Pass 3: Keep a private 16-bit cursor (`M_off`) in `HL` across multi-block `djnz` loops when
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
