//! Targeted Z80 LIR peephole optimizations (#626, #625, #620, #623).

use super::buffer::LineBuffer;
use super::index_copy::is_dead_at;
use super::{RuleKind, is_intra_fn_label, rule_view};
use crate::lir::{AluOp8, Cond, FlagSet, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, RegSet};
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
}
