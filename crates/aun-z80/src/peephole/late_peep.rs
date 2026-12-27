//! Late peephole folds for compare swaps, page-aligned adds, post-increment
//! pointer reads, and direct memory inc/dec (#860, #864, #865, #867, #871).

use std::collections::HashMap;

use super::RuleKind;
use super::buffer::LineBuffer;
use crate::lir::{AluOp8, ControlFlow, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, ShiftOp};

/// Fold `dec b; [ld a, b; or a;] jr/jp nz, target` -> `djnz target` and
/// `dec b; [ld a, b; or a;] ret z; jr/jp target` -> `djnz target; ret` when the branch distance
/// fits in `i8` (`<= 100` bytes conservatively) and flags (and `A` if elided) are dead (#870, #943).
fn try_fold_dec_b_nz_to_djnz(
    lines: &[LirLine],
    kinds: &[RuleKind],
    i: usize,
    fn_e: usize,
    label_pos: &HashMap<&str, usize>,
    out: &mut LineBuffer,
) -> Option<usize> {
    use super::index_copy::is_dead_at;
    use super::opt_wave::{inst_of, is_barrier_comment, next_inst_idx};
    use crate::lir::{Cond, FlagSet, RegSet};

    if !matches!(inst_of(&lines[i]), Some(LirInst::Dec8(Op8::Reg(Reg8::B)))) {
        return None;
    }
    let mut cur = next_inst_idx(lines, kinds, i + 1, fn_e)?;
    if ((i + 1)..cur).any(|k| is_barrier_comment(&lines[k])) {
        return None;
    }
    // Optional redundant `ld a, b; or a` after `dec b` (which already sets Z).
    let mut elided_a = false;
    if matches!(
        inst_of(&lines[cur]),
        Some(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(Reg8::B),
        })
    ) && let Some(or_i) = next_inst_idx(lines, kinds, cur + 1, fn_e)
        && !((cur + 1)..or_i).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[or_i]),
            Some(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::A),
            })
        )
        && let Some(after_or) = next_inst_idx(lines, kinds, or_i + 1, fn_e)
        && !((or_i + 1)..after_or).any(|k| is_barrier_comment(&lines[k]))
    {
        elided_a = true;
        cur = after_or;
    }

    let fits_djnz = |tp: usize, from_i: usize, is_jp: bool| -> bool {
        if !is_jp {
            return true;
        }
        let (lo, hi) = if tp < from_i {
            (tp, from_i)
        } else {
            (from_i, tp)
        };
        let span_bytes: usize = lines[lo..=hi]
            .iter()
            .map(|l| match &l.item {
                LirItem::Inst(inst) => inst.byte_len(),
                _ => 0,
            })
            .sum();
        span_bytes <= 100
    };
    let dead_flags = if elided_a {
        FlagSet::ALL
    } else {
        FlagSet::S | FlagSet::Z | FlagSet::H | FlagSet::PV | FlagSet::N
    };
    let dead_regs = if elided_a {
        RegSet::r8(Reg8::A)
    } else {
        RegSet::NONE
    };

    // Case 1: `dec b; [ld a, b; or a;] jr/jp nz, target` -> `djnz target`
    if let Some((target, is_jp)) = match inst_of(&lines[cur]) {
        Some(LirInst::Jr {
            cond: Some(Cond::NZ),
            target,
        }) => Some((target, false)),
        Some(LirInst::Jp {
            cond: Some(Cond::NZ),
            target,
        }) => Some((target, true)),
        _ => None,
    } && let Some(&tp) = label_pos.get(target.as_str())
        && fits_djnz(tp, cur, is_jp)
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            cur + 1,
            dead_regs,
            dead_flags,
        )
        && is_dead_at(lines, kinds, fn_e, label_pos, tp + 1, dead_regs, dead_flags)
    {
        out.push(LirLine::from(LirInst::Djnz(target.clone())));
        return Some(cur + 1);
    }

    // Case 2 (#943): `dec b; [ld a, b; or a;] ret z; jr/jp target` -> `djnz target; ret`
    if matches!(inst_of(&lines[cur]), Some(LirInst::Ret(Some(Cond::Z))))
        && (!elided_a
            || lines[cur]
                .annotations
                .live
                .as_ref()
                .is_some_and(|regs| !regs.contains(&Reg8::A)))
        && let Some(br_i) = next_inst_idx(lines, kinds, cur + 1, fn_e)
        && !((cur + 1)..br_i).any(|k| is_barrier_comment(&lines[k]))
        && let Some((target, is_jp)) = match inst_of(&lines[br_i]) {
            Some(LirInst::Jr { cond: None, target }) => Some((target, false)),
            Some(LirInst::Jp { cond: None, target }) => Some((target, true)),
            _ => None,
        }
        && let Some(&tp) = label_pos.get(target.as_str())
        && fits_djnz(tp, br_i, is_jp)
        && is_dead_at(lines, kinds, fn_e, label_pos, tp + 1, dead_regs, dead_flags)
    {
        out.push(LirLine::from(LirInst::Djnz(target.clone())));
        out.push(lines[cur].rewrite_instruction_with_live(
            LirInst::Ret(None),
            lines[cur].annotations.live.clone(),
        ));
        return Some(br_i + 1);
    }

    None
}

/// Early pass wrapper for [`try_fold_dec_b_nz_to_djnz`] so `djnz`-keyed loop optimizations
/// see `djnz` backedges produced by MIR countdown loops whose body exceeded codegen's
/// conservative 16-IR-inst `can_use_direct_djnz` threshold.
pub(super) fn fold_dec_b_nz_to_djnz(lines: &[LirLine]) -> LineBuffer {
    use super::index_copy::collect_fn_spans;
    use super::rule_view;

    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut prev_end = 0usize;

    for (fn_s, fn_e) in fn_spans {
        if prev_end < fn_s {
            out.extend_from_slice(&lines[prev_end..fn_s]);
        }
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut i = fn_s;
        while i < fn_e {
            if !lines[i].inline_asm
                && let Some(next_i) =
                    try_fold_dec_b_nz_to_djnz(lines, &kinds, i, fn_e, &label_pos, &mut out)
            {
                i = next_i;
                continue;
            }
            out.push(lines[i].clone());
            i += 1;
        }
        prev_end = fn_e;
    }
    if prev_end < lines.len() {
        out.extend_from_slice(&lines[prev_end..]);
    }
    out
}

/// #858 / #860: Late peephole for redundant `ld a, (m1); ld d, a; ld a, src2; cp d` operand swaps
/// and page-aligned `ld de, (K << 8); add hl, de` high-byte lowering.
#[allow(clippy::too_many_arguments)]
pub(super) fn try_fold_cmp_swap_or_page_add(
    lines: &[LirLine],
    kinds: &[super::RuleKind],
    i: usize,
    fn_e: usize,
    label_pos: &HashMap<&str, usize>,
    in_asm: bool,
    in_volatile: bool,
    out: &mut LineBuffer,
) -> Option<usize> {
    use super::index_copy::{is_dead_at, is_dead_at_for_bc_removal};
    use super::opt_wave::{inst_of, is_barrier_comment, next_inst_idx};
    use crate::lir::{FlagSet, RegSet, SymExpr};

    // #883: Fold `ld r, (ix/iy + d); ld a, r` (23 T, 4 B) -> `ld a, (ix/iy + d)` (19 T, 3 B)
    // when `r` is dead after `ld a, r` (frees `B` for `djnz` in `rz_balls_overlap_rect`).
    if !in_asm
        && !in_volatile
        && i + 1 < fn_e
        && let Some(LirInst::Ld8 {
            dst: tmp_r,
            src: idx_src @ Op8::Indexed(_, _),
        }) = inst_of(&lines[i])
        && *tmp_r != Reg8::A
        && matches!(
            inst_of(&lines[i + 1]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(src_r),
            }) if src_r == tmp_r
        )
        && is_dead_at_for_bc_removal(
            lines,
            kinds,
            fn_e,
            label_pos,
            i + 2,
            RegSet::r8(*tmp_r),
            FlagSet::NONE,
        )
    {
        out.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: *idx_src,
        }));
        return Some(i + 2);
    }

    // #886: Fold `ld a, (hl); add a, a; ld (hl), a` (18 T, 3 B) -> `sla (hl)` (15 T, 2 B)
    // when `A`, `H`, and `P/V` are dead after (`S`, `Z`, `N`, `C` match identically).
    // If preceded by `ld hl, sym+k` and followed by `ld hl, sym+(k±1)`, also fold the second
    // load into `inc hl` / `dec hl` (-4 T, -2 B; combined -7 T, -3 B).
    if !in_asm
        && !in_volatile
        && i + 3 < fn_e
        && let Some(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: sym1,
        }) = inst_of(&lines[i])
        && matches!(
            inst_of(&lines[i + 1]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && matches!(
            inst_of(&lines[i + 2]),
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            })
        )
        && matches!(
            inst_of(&lines[i + 3]),
            Some(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            })
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            i + 4,
            RegSet::r8(Reg8::A),
            FlagSet::H | FlagSet::PV,
        )
    {
        out.push(lines[i].clone());
        out.push(LirLine::from(LirInst::Shift8 {
            op: crate::lir::ShiftOp::Sla,
            target: Op8::HlInd,
        }));
        if i + 4 < fn_e
            && let Some(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: sym2,
            }) = inst_of(&lines[i + 4])
        {
            let delta: Option<i64> = match (sym1, sym2) {
                (SymExpr::Addr(a1), SymExpr::Addr(a2)) => Some(i64::from(*a2) - i64::from(*a1)),
                (SymExpr::Sym(s1), SymExpr::SymOffset(s2, o2)) if s1 == s2 => Some(i64::from(*o2)),
                (SymExpr::SymOffset(s1, o1), SymExpr::Sym(s2)) if s1 == s2 => Some(-i64::from(*o1)),
                (SymExpr::SymOffset(s1, o1), SymExpr::SymOffset(s2, o2)) if s1 == s2 => {
                    Some(i64::from(*o2) - i64::from(*o1))
                }
                _ => None,
            };
            if delta == Some(1) {
                out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                return Some(i + 5);
            }
            if delta == Some(-1) {
                out.push(LirLine::from(LirInst::Dec16(Reg16::HL)));
                return Some(i + 5);
            }
        }
        return Some(i + 4);
    }

    if !in_asm
        && !in_volatile
        && i + 2 < fn_e
        && matches!(
            inst_of(&lines[i]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && matches!(
            inst_of(&lines[i + 1]),
            Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Reg(Reg8::A),
            })
        )
        && matches!(
            inst_of(&lines[i + 2]),
            Some(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            })
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            i + 3,
            RegSet::r8(Reg8::A),
            FlagSet::H | FlagSet::PV,
        )
    {
        out.push(LirLine::from(LirInst::Shift8 {
            op: crate::lir::ShiftOp::Sla,
            target: Op8::HlInd,
        }));
        return Some(i + 3);
    }

    // #870: `dec b; jr/jp nz, target` (3-4 B, 14-16 T) -> `djnz target` (2 B, 13 T)
    // when flags written by `dec b` (`S|Z|H|PV|N`) are dead on both fallthrough and target.
    if !in_asm
        && let Some(next_i) = try_fold_dec_b_nz_to_djnz(lines, kinds, i, fn_e, label_pos, out)
    {
        return Some(next_i);
    }

    // #867: Post-increment/decrement pointer read/write detour:
    //   `inc hl; ld d, h; ld e, l; dec hl; ld r, (hl); ex de, hl` (7 B, 31 T)
    // -> `ld r, (hl); inc hl` (2 B, 13 T; -5 B, -24 T) when `DE` is dead after `ex de, hl`.
    if !in_asm
        && let Some(step_inc) = match inst_of(&lines[i]) {
            Some(LirInst::Inc16(Reg16::HL)) => Some(true),
            Some(LirInst::Dec16(Reg16::HL)) => Some(false),
            _ => None,
        }
        && let Some(m1_i) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..m1_i).any(|k| is_barrier_comment(&lines[k]))
        && let Some(m2_i) = next_inst_idx(lines, kinds, m1_i + 1, fn_e)
        && !((m1_i + 1)..m2_i).any(|k| is_barrier_comment(&lines[k]))
        && ((matches!(
            inst_of(&lines[m1_i]),
            Some(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::H),
            })
        ) && matches!(
            inst_of(&lines[m2_i]),
            Some(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::L),
            })
        )) || (matches!(
            inst_of(&lines[m1_i]),
            Some(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::L),
            })
        ) && matches!(
            inst_of(&lines[m2_i]),
            Some(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::H),
            })
        )))
        && let Some(undo_i) = next_inst_idx(lines, kinds, m2_i + 1, fn_e)
        && !((m2_i + 1)..undo_i).any(|k| is_barrier_comment(&lines[k]))
        && (matches!(
            inst_of(&lines[undo_i]),
            Some(LirInst::Dec16(Reg16::HL)) if step_inc
        ) || matches!(
            inst_of(&lines[undo_i]),
            Some(LirInst::Inc16(Reg16::HL)) if !step_inc
        ))
        && let Some(acc_i) = next_inst_idx(lines, kinds, undo_i + 1, fn_e)
        && !((undo_i + 1)..acc_i).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[acc_i]),
            Some(LirInst::Ld8 {
                dst: Reg8::A | Reg8::B | Reg8::C,
                src: Op8::HlInd,
            }) | Some(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A | Reg8::B | Reg8::C) | Op8::Imm(_),
            })
        )
        && let Some(ex_i) = next_inst_idx(lines, kinds, acc_i + 1, fn_e)
        && !((acc_i + 1)..ex_i).any(|k| is_barrier_comment(&lines[k]))
        && matches!(inst_of(&lines[ex_i]), Some(LirInst::ExDeHl))
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            ex_i + 1,
            RegSet::r16(Reg16::DE),
            FlagSet::NONE,
        )
    {
        out.push(lines[acc_i].clone());
        out.push(lines[i].clone());
        return Some(ex_i + 1);
    }

    // #871: `ld r, (ix/iy + k); ld a, (addr1); ld d, a; ld a, r; cp d` (9 B, 44 T)
    // -> `ld hl, addr1; ld a, (ix/iy + k); cp (hl)` (7 B, 36 T) when `HL` is dead, or
    // -> `ld a, (addr1); ld d, a; ld a, (ix/iy + k); cp d` (7 B, 40 T) when `HL` is live.
    if !in_asm
        && !in_volatile
        && let Some(LirInst::Ld8 {
            dst: tmp_r @ (Reg8::B | Reg8::C | Reg8::E),
            src: idx_src @ Op8::Indexed(_, _),
        }) = inst_of(&lines[i])
        && let Some(ld_a1_i) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..ld_a1_i).any(|k| is_barrier_comment(&lines[k]))
        && let Some(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: addr1,
        }) = inst_of(&lines[ld_a1_i])
        && let Some(ld_d_i) = next_inst_idx(lines, kinds, ld_a1_i + 1, fn_e)
        && !((ld_a1_i + 1)..ld_d_i).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[ld_d_i]),
            Some(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::A),
            })
        )
        && let Some(ld_a2_i) = next_inst_idx(lines, kinds, ld_d_i + 1, fn_e)
        && !((ld_d_i + 1)..ld_a2_i).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[ld_a2_i]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r2),
            }) if r2 == tmp_r
        )
        && let Some(cp_i) = next_inst_idx(lines, kinds, ld_a2_i + 1, fn_e)
        && !((ld_a2_i + 1)..cp_i).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[cp_i]),
            Some(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Reg(Reg8::D),
            })
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            cp_i + 1,
            RegSet::r8(Reg8::D),
            FlagSet::NONE,
        )
        && if matches!(tmp_r, Reg8::B | Reg8::C) {
            // Removing `ld b/c, (ix+k)` only reduces B/C writes (safe wrt IPRA `ret @live=b`).
            is_dead_at_for_bc_removal(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_i + 1,
                RegSet::r8(*tmp_r),
                FlagSet::NONE,
            )
        } else {
            is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_i + 1,
                RegSet::r8(*tmp_r),
                FlagSet::NONE,
            )
        }
    {
        if is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            cp_i + 1,
            RegSet::r16(Reg16::HL),
            FlagSet::NONE,
        ) {
            out.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr1.clone(),
            }));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: *idx_src,
            }));
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::HlInd,
            }));
        } else {
            out.push(LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: addr1.clone(),
            }));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::A),
            }));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: *idx_src,
            }));
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Reg(Reg8::D),
            }));
        }
        return Some(cp_i + 1);
    }

    if !in_asm
        && !in_volatile
        && let Some(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: addr1,
        }) = inst_of(&lines[i])
        && let Some(ld_d_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..ld_d_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[ld_d_idx]),
            Some(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::A),
            })
        )
        && let Some(ld_a2_idx) = next_inst_idx(lines, kinds, ld_d_idx + 1, fn_e)
        && !((ld_d_idx + 1)..ld_a2_idx).any(|k| is_barrier_comment(&lines[k]))
        && let Some(cp_idx) = next_inst_idx(lines, kinds, ld_a2_idx + 1, fn_e)
        && !((ld_a2_idx + 1)..cp_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[cp_idx]),
            Some(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Reg(Reg8::D),
            })
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            cp_idx + 1,
            RegSet::r8(Reg8::D),
            FlagSet::NONE,
        )
    {
        if let Some(LirInst::Ld8 {
            dst: Reg8::A,
            src: src2,
        }) = inst_of(&lines[ld_a2_idx])
            && !matches!(src2, Op8::Reg(Reg8::A | Reg8::D))
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            )
            && let Some(br_idx) = next_inst_idx(lines, kinds, cp_idx + 1, fn_e)
            && matches!(
                inst_of(&lines[br_idx]),
                Some(
                    LirInst::Jr {
                        cond: Some(crate::lir::Cond::Z | crate::lir::Cond::NZ),
                        ..
                    } | LirInst::Jp {
                        cond: Some(crate::lir::Cond::Z | crate::lir::Cond::NZ),
                        ..
                    } | LirInst::Ret(Some(crate::lir::Cond::Z | crate::lir::Cond::NZ))
                )
            )
        {
            out.push(lines[i].clone());
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: *src2,
            }));
            return Some(cp_idx + 1);
        }
        // #864: Non-equality (and equality) `ld a, (addr1); ld d, a; ld a, r; cp d` (6 B, 25 T)
        // -> `ld hl, addr1; ld a, r; cp (hl)` (5 B, 21 T, preserves D, identical flags & A).
        if let Some(LirInst::Ld8 {
            dst: Reg8::A,
            src: src2 @ Op8::Reg(Reg8::B | Reg8::C | Reg8::E),
        }) = inst_of(&lines[ld_a2_idx])
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_idx + 1,
                RegSet::r16(Reg16::HL),
                FlagSet::NONE,
            )
        {
            out.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr1.clone(),
            }));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: *src2,
            }));
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::HlInd,
            }));
            return Some(cp_idx + 1);
        }
        if let Some(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: addr2,
        }) = inst_of(&lines[ld_a2_idx])
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                cp_idx + 1,
                RegSet::r16(Reg16::HL),
                FlagSet::NONE,
            )
        {
            out.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr1.clone(),
            }));
            out.push(LirLine::from(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: addr2.clone(),
            }));
            out.push(LirLine::from(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::HlInd,
            }));
            return Some(cp_idx + 1);
        }
    }

    if !in_asm
        && let Some(LirInst::Ld16Imm {
            dst: pair @ (Reg16::DE | Reg16::BC),
            val: SymExpr::Addr(imm),
        }) = inst_of(&lines[i])
        && (*imm & 0x00FF) == 0
        && *imm != 0
        && let Some(add_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..add_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[add_idx]),
            Some(LirInst::Add16 {
                dst: Reg16::HL,
                src,
            }) if src == pair
        )
    {
        let hi = (*imm >> 8) as u8;
        let pair_dead = if *pair == Reg16::DE {
            super::liveness::is_dead_at_tracking_ex_de_hl(
                lines,
                kinds,
                fn_e,
                label_pos,
                add_idx + 1,
                RegSet::r16(Reg16::DE),
                FlagSet::ALL,
            )
        } else {
            is_dead_at_for_bc_removal(
                lines,
                kinds,
                fn_e,
                label_pos,
                add_idx + 1,
                RegSet::r16(Reg16::BC),
                FlagSet::ALL,
            )
        };
        if pair_dead {
            if matches!(hi, 1 | 2 | 0xFE | 0xFF) {
                let (is_inc, reps) = match hi {
                    1 => (true, 1),
                    2 => (true, 2),
                    0xFF => (false, 1),
                    _ => (false, 2),
                };
                for line in &lines[(i + 1)..add_idx] {
                    out.push(line.clone());
                }
                for _ in 0..reps {
                    out.push(LirLine::from(if is_inc {
                        LirInst::Inc8(Op8::Reg(Reg8::H))
                    } else {
                        LirInst::Dec8(Op8::Reg(Reg8::H))
                    }));
                }
                return Some(add_idx + 1);
            }
            if is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                add_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                for line in &lines[(i + 1)..add_idx] {
                    out.push(line.clone());
                }
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }));
                out.push(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Imm(hi),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::A),
                }));
                return Some(add_idx + 1);
            }
        }
    }

    // #871/#945: `ld b, h; ld c, l` (or `ld c, l; ld b, h`) + `ld hl, (K << 8); add hl, bc`
    // (6 B, 29 T) -> `ld a, h; add a, K; ld h, a` (4 B, 15 T) when `BC`, `A`, and flags are dead.
    if !in_asm
        && let Some(c_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..c_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            (inst_of(&lines[i]), inst_of(&lines[c_idx])),
            (
                Some(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Reg(Reg8::H),
                }),
                Some(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::L),
                })
            ) | (
                Some(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::L),
                }),
                Some(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Reg(Reg8::H),
                })
            )
        )
        && let Some(hl_idx) = next_inst_idx(lines, kinds, c_idx + 1, fn_e)
        && !((c_idx + 1)..hl_idx).any(|k| is_barrier_comment(&lines[k]))
        && let Some(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::Addr(imm),
        }) = inst_of(&lines[hl_idx])
        && (*imm & 0x00FF) == 0
        && *imm != 0
        && let Some(add_idx) = next_inst_idx(lines, kinds, hl_idx + 1, fn_e)
        && !((hl_idx + 1)..add_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[add_idx]),
            Some(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::BC,
            })
        )
        && is_dead_at_for_bc_removal(
            lines,
            kinds,
            fn_e,
            label_pos,
            add_idx + 1,
            RegSet::r16(Reg16::BC),
            FlagSet::NONE,
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            add_idx + 1,
            RegSet::r8(Reg8::A),
            FlagSet::ALL,
        )
    {
        let hi = (*imm >> 8) as u8;
        out.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(Reg8::H),
        }));
        out.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Imm(hi),
        }));
        out.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::H,
            src: Op8::Reg(Reg8::A),
        }));
        return Some(add_idx + 1);
    }

    // #865: Direct memory inc/dec: `ld a, (nn); inc/dec a; ld (nn), a` (7 B, 30 T) ->
    // `ld hl, nn; inc/dec (hl)` (4 B, 21 T) when `HL` and `A` are dead after the store.
    if !in_asm
        && !in_volatile
        && let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[i])
        && let Some(op_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..op_idx).any(|k| is_barrier_comment(&lines[k]))
        && let Some(is_inc) = match inst_of(&lines[op_idx]) {
            Some(LirInst::Inc8(Op8::Reg(Reg8::A))) => Some(true),
            Some(LirInst::Dec8(Op8::Reg(Reg8::A))) => Some(false),
            _ => None,
        }
        && let Some(st_idx) = next_inst_idx(lines, kinds, op_idx + 1, fn_e)
        && !((op_idx + 1)..st_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[st_idx]),
            Some(LirInst::StMem8 {
                addr: addr2,
                src: Reg8::A,
            }) if addr2 == addr
        )
        && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            st_idx + 1,
            RegSet::r16(Reg16::HL) | RegSet::r8(Reg8::A),
            FlagSet::NONE,
        )
    {
        out.push(LirLine::from(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: addr.clone(),
        }));
        out.push(LirLine::from(if is_inc {
            LirInst::Inc8(Op8::HlInd)
        } else {
            LirInst::Dec8(Op8::HlInd)
        }));
        return Some(st_idx + 1);
    }

    // #865: Hoist `push bc` before paired `(hl)` -> RAM spill -> `push bc; ld hl, m1; ld c, (hl);
    // inc hl; ld b, (hl)` so the two bytes load directly into `C`/`B` with zero RAM spill (-14 B).
    if !in_asm
        && !in_volatile
        && matches!(
            inst_of(&lines[i]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && let Some(st1_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && let Some(LirInst::StMem8 {
            addr: m1 @ SymExpr::SymOffset(s1, off1),
            src: Reg8::A,
        }) = inst_of(&lines[st1_idx])
        && s1 == "__aun_ram"
        && let Some(inc_idx) = next_inst_idx(lines, kinds, st1_idx + 1, fn_e)
        && matches!(inst_of(&lines[inc_idx]), Some(LirInst::Inc16(Reg16::HL)))
        && let Some(ld2_idx) = next_inst_idx(lines, kinds, inc_idx + 1, fn_e)
        && matches!(
            inst_of(&lines[ld2_idx]),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && let Some(st2_idx) = next_inst_idx(lines, kinds, ld2_idx + 1, fn_e)
        && let Some(LirInst::StMem8 {
            addr: m2 @ SymExpr::SymOffset(s2, off2),
            src: Reg8::A,
        }) = inst_of(&lines[st2_idx])
        && s2 == "__aun_ram"
        && *off2 == off1.wrapping_add(1)
        && !((i + 1)..st2_idx).any(|k| is_barrier_comment(&lines[k]))
    {
        // Scan up to 8 straight-line instructions after `st2_idx` that don't touch `BC`, `SP`,
        // or `m1`/`m2`, looking for `push bc; ld hl, m1; ld c, (hl); inc hl; ld b, (hl)`.
        let m1_s = m1.format_zilog();
        let m2_s = m2.format_zilog();
        let mut cur = st2_idx + 1;
        let mut mid_ok = true;
        let mut push_bc_idx: Option<usize> = None;
        let mut steps = 0usize;
        while cur < fn_e && steps < 8 {
            if is_barrier_comment(&lines[cur]) {
                mid_ok = false;
                break;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment => {
                    cur += 1;
                    continue;
                }
                RuleKind::Label(_) | RuleKind::Directive => {
                    mid_ok = false;
                    break;
                }
                RuleKind::Inst { inst, .. } => {
                    if matches!(inst, LirInst::Push(Reg16::BC)) {
                        push_bc_idx = Some(cur);
                        break;
                    }
                    let eff = inst.effects();
                    if eff.unknown
                        || eff.flow != crate::lir::ControlFlow::Next
                        || eff.stack != crate::lir::StackEffect::Adjust(0)
                        || (eff.reads | eff.writes).intersects(RegSet::r16(Reg16::BC))
                        || lines[cur].contains(&m1_s)
                        || lines[cur].contains(&m2_s)
                    {
                        mid_ok = false;
                        break;
                    }
                    steps += 1;
                    cur += 1;
                }
            }
        }
        if mid_ok
            && let Some(pbc) = push_bc_idx
            && let Some(ldhl_idx) = next_inst_idx(lines, kinds, pbc + 1, fn_e)
            && matches!(
                inst_of(&lines[ldhl_idx]),
                Some(LirInst::Ld16Imm { dst: Reg16::HL, val }) if val == m1
            )
            && let Some(ldc_idx) = next_inst_idx(lines, kinds, ldhl_idx + 1, fn_e)
            && matches!(
                inst_of(&lines[ldc_idx]),
                Some(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::HlInd,
                })
            )
            && let Some(inc2_idx) = next_inst_idx(lines, kinds, ldc_idx + 1, fn_e)
            && matches!(inst_of(&lines[inc2_idx]), Some(LirInst::Inc16(Reg16::HL)))
            && let Some(ldb_idx) = next_inst_idx(lines, kinds, inc2_idx + 1, fn_e)
            && matches!(
                inst_of(&lines[ldb_idx]),
                Some(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::HlInd,
                })
            )
            && !((pbc + 1)..ldb_idx).any(|k| is_barrier_comment(&lines[k]))
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                ldb_idx + 1,
                RegSet::r16(Reg16::HL) | RegSet::r8(Reg8::A),
                FlagSet::NONE,
            )
            && !((ldb_idx + 1)..fn_e).any(|k| lines[k].contains(&m1_s) || lines[k].contains(&m2_s))
        {
            out.push(LirLine::from(LirInst::Push(Reg16::BC)));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::HlInd,
            }));
            out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
            out.push(LirLine::from(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::HlInd,
            }));
            for line in &lines[(st2_idx + 1)..pbc] {
                out.push(line.clone());
            }
            return Some(ldb_idx + 1);
        }
    }

    // #878: Fold commutative `(hl) <op> (bc)/(de)` RMW through `push hl; ...; pop hl` into
    // `ld a, (bc)/(de); <op> (hl); ld (hl), a` (54 T, 10 B -> 21 T, 3 B, -33 T, -7 B):
    //   push hl
    //   ld a, (hl)
    //   ld h, b/d ; ld l, c/e   (either order)
    //   ld <r>, (hl)
    //   <xor|or|and|add> <r>
    //   pop hl
    //   ld (hl), a
    if !in_asm
        && !in_volatile
        && i + 7 < fn_e
        && matches!(lines[i].item, LirItem::Inst(LirInst::Push(Reg16::HL)))
        && matches!(
            lines[i + 1].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && matches!(lines[i + 6].item, LirItem::Inst(LirInst::Pop(Reg16::HL)))
        && matches!(
            lines[i + 7].item,
            LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            })
        )
    {
        let ptr_pair = match (&lines[i + 2].item, &lines[i + 3].item) {
            (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }),
            )
            | (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }),
            ) => Some(Reg16::BC),
            (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::D),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::E),
                }),
            )
            | (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::E),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::D),
                }),
            ) => Some(Reg16::DE),
            _ => None,
        };
        if let Some(pair) = ptr_pair
            && let LirItem::Inst(LirInst::Ld8 {
                dst: tmp_r,
                src: Op8::HlInd,
            }) = lines[i + 4].item
            && tmp_r != Reg8::A
            && let LirItem::Inst(LirInst::Alu8 {
                op,
                src: Op8::Reg(alu_r),
            }) = lines[i + 5].item
            && alu_r == tmp_r
            && matches!(op, AluOp8::Xor | AluOp8::Or | AluOp8::And | AluOp8::Add)
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                i + 8,
                RegSet::r8(tmp_r),
                FlagSet::NONE,
            )
        {
            out.push(LirLine::from(LirInst::LdAInd16(pair)));
            out.push(LirLine::from(LirInst::Alu8 {
                op,
                src: Op8::HlInd,
            }));
            out.push(LirLine::from(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            }));
            return Some(i + 8);
        }
    }

    // #882: Bit 0 variant without `push hl ... pop hl`: when `HL` already equals `(m_sym)` from
    // a preceding `ld (m_sym), hl` or `ld hl, (m_sym)` in the same straight-line prefix:
    //   ld a, (hl)
    //   ld h, b/d ; ld l, c/e   (either order)
    //   ld <r>, (hl)
    //   <xor|or|and|add> <r>
    //   ld hl, (m_sym)
    //   ld (hl), a
    // -> `ld a, (bc)/(de); <op> (hl); ld (hl), a` (46 T, 9 B -> 21 T, 3 B, -25 T, -6 B).
    if !in_asm
        && !in_volatile
        && i + 6 < fn_e
        && matches!(
            lines[i].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            })
        )
        && let LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: m_sym,
        }) = &lines[i + 5].item
        && matches!(
            lines[i + 6].item,
            LirItem::Inst(LirInst::StHlInd8 {
                src: Op8::Reg(Reg8::A),
            })
        )
    {
        let ptr_pair = match (&lines[i + 1].item, &lines[i + 2].item) {
            (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }),
            )
            | (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }),
            ) => Some(Reg16::BC),
            (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::D),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::E),
                }),
            )
            | (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::E),
                }),
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::D),
                }),
            ) => Some(Reg16::DE),
            _ => None,
        };
        if let Some(pair) = ptr_pair
            && let LirItem::Inst(LirInst::Ld8 {
                dst: tmp_r,
                src: Op8::HlInd,
            }) = lines[i + 3].item
            && tmp_r != Reg8::A
            && let LirItem::Inst(LirInst::Alu8 {
                op,
                src: Op8::Reg(alu_r),
            }) = lines[i + 4].item
            && alu_r == tmp_r
            && matches!(op, AluOp8::Xor | AluOp8::Or | AluOp8::And | AluOp8::Add)
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                i + 7,
                RegSet::r8(tmp_r),
                FlagSet::NONE,
            )
        {
            // Confirm `HL` already equals `(m_sym)` from a recent `ld (m_sym), hl` or
            // `ld hl, (m_sym)` with no intervening label, write to `HL`, or store to `m_sym`.
            let mut hl_matches_m = false;
            let mut back = i;
            for _ in 0..10 {
                if back == 0 {
                    break;
                }
                back -= 1;
                match &lines[back].item {
                    LirItem::Blank | LirItem::Comment(_) => continue,
                    LirItem::Label(_) => break,
                    LirItem::Inst(
                        LirInst::St16Mem {
                            addr,
                            src: Reg16::HL,
                        }
                        | LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr,
                        },
                    ) if addr == m_sym => {
                        hl_matches_m = true;
                        break;
                    }
                    LirItem::Inst(inst) => {
                        if lines[back].inline_asm || lines[back].is_barrier() {
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.writes.intersects(RegSet::r16(Reg16::HL))
                            || matches!(
                                inst,
                                LirInst::Call { .. }
                                    | LirInst::Ret(_)
                                    | LirInst::Jp { cond: None, .. }
                                    | LirInst::Jr { cond: None, .. }
                                    | LirInst::St16Mem { .. }
                                    | LirInst::StMem8 { .. }
                            )
                        {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            if hl_matches_m {
                out.push(LirLine::from(LirInst::LdAInd16(pair)));
                out.push(LirLine::from(LirInst::Alu8 {
                    op,
                    src: Op8::HlInd,
                }));
                out.push(LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::A),
                }));
                return Some(i + 7);
            }
        }
    }

    // #887: Fold `inc hl` x N; `push hl`; (`dec hl`; `ld r_k, (hl)`) x N; `pop hl`
    // (with distinct `r_k` not in `{H, L}`) into a stack-free forward walk:
    // `ld r_N, (hl); inc hl; ...; ld r_1, (hl); inc hl` (saves 17 T and 3 B for N = 2).
    if !in_asm
        && !in_volatile
        && !lines[i].inline_asm
        && !lines[i].is_barrier()
        && matches!(&lines[i].item, LirItem::Inst(LirInst::Inc16(Reg16::HL)))
    {
        let next_real = |mut idx: usize| -> Option<usize> {
            while idx < fn_e {
                match &lines[idx].item {
                    LirItem::Blank | LirItem::Comment(_) => idx += 1,
                    _ => return Some(idx),
                }
            }
            None
        };
        let mut cur = i;
        let mut n = 0usize;
        while let Some(idx) = next_real(cur) {
            if !lines[idx].inline_asm
                && !lines[idx].is_barrier()
                && matches!(&lines[idx].item, LirItem::Inst(LirInst::Inc16(Reg16::HL)))
            {
                n += 1;
                cur = idx + 1;
            } else {
                break;
            }
        }
        if n >= 1
            && let Some(push_idx) = next_real(cur)
            && !lines[push_idx].inline_asm
            && !lines[push_idx].is_barrier()
            && matches!(
                &lines[push_idx].item,
                LirItem::Inst(LirInst::Push(Reg16::HL))
            )
        {
            let mut scan = push_idx + 1;
            let mut regs: Vec<Reg8> = Vec::with_capacity(n);
            let mut ok = true;
            for _ in 0..n {
                let Some(dec_idx) = next_real(scan) else {
                    ok = false;
                    break;
                };
                if lines[dec_idx].inline_asm
                    || lines[dec_idx].is_barrier()
                    || !matches!(
                        &lines[dec_idx].item,
                        LirItem::Inst(LirInst::Dec16(Reg16::HL))
                    )
                {
                    ok = false;
                    break;
                }
                let Some(ld_idx) = next_real(dec_idx + 1) else {
                    ok = false;
                    break;
                };
                if lines[ld_idx].inline_asm || lines[ld_idx].is_barrier() {
                    ok = false;
                    break;
                }
                match &lines[ld_idx].item {
                    LirItem::Inst(LirInst::Ld8 {
                        dst,
                        src: Op8::HlInd,
                    }) if *dst != Reg8::H && *dst != Reg8::L && !regs.contains(dst) => {
                        regs.push(*dst);
                        scan = ld_idx + 1;
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok
                && let Some(pop_idx) = next_real(scan)
                && !lines[pop_idx].inline_asm
                && !lines[pop_idx].is_barrier()
                && matches!(&lines[pop_idx].item, LirItem::Inst(LirInst::Pop(Reg16::HL)))
            {
                for r in regs.into_iter().rev() {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: r,
                        src: Op8::HlInd,
                    }));
                    out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                }
                return Some(pop_idx + 1);
            }
        }
    }

    // #891: Fold `ld r, (ix/iy + d); ld a, X; <alu> r` into `ld a, X; <alu> (ix/iy + d)`
    // whenever `r` is dead after `<alu> r` and `ld a, X` neither reads `r` nor modifies `ix`/`iy`.
    // Saves 4 T and 1 B per site and frees `D`/`E` so `#874` can hoist `ld de, stride` out of
    // `ix`/`iy` `djnz` loops (e.g. `s4_step_ambient_bb22`).
    if !in_asm
        && !in_volatile
        && i + 2 < fn_e
        && !lines[i].inline_asm
        && !lines[i].is_barrier()
        && !lines[i + 1].inline_asm
        && !lines[i + 1].is_barrier()
        && !lines[i + 2].inline_asm
        && !lines[i + 2].is_barrier()
        && let LirItem::Inst(LirInst::Ld8 {
            dst: r,
            src: Op8::Indexed(idx_reg, disp),
        }) = &lines[i].item
        && *r != Reg8::A
        && let LirItem::Inst(ld_a_inst) = &lines[i + 1].item
        && matches!(
            ld_a_inst,
            LirInst::Ld8 { dst: Reg8::A, .. } | LirInst::LdMem8 { .. } | LirInst::LdAInd16(_)
        )
        && !ld_a_inst.effects().reads.intersects(RegSet::r8(*r))
        && let LirItem::Inst(LirInst::Alu8 {
            op,
            src: Op8::Reg(r2),
        }) = &lines[i + 2].item
        && *r2 == *r
        && super::index_copy::is_dead_at_for_bc_removal(
            lines,
            kinds,
            fn_e,
            label_pos,
            i + 3,
            RegSet::r8(*r),
            FlagSet::NONE,
        )
    {
        out.push(lines[i + 1].clone());
        out.push(LirLine::from(LirInst::Alu8 {
            op: *op,
            src: Op8::Indexed(*idx_reg, *disp),
        }));
        return Some(i + 3);
    }

    // #944 (1): Optimize 16-bit right shifts by 2-3 (`srl/sra h; rr l` repeated 2-3 times) via
    // `ld a, l; (srl/sra h; rra) * k` whenever `A` and flags are dead after the shift.
    if !in_asm
        && let Some(LirInst::Shift8 {
            op: h_op @ (ShiftOp::Srl | ShiftOp::Sra),
            target: Op8::Reg(Reg8::H),
        }) = inst_of(&lines[i])
    {
        let mut pair_ends: [usize; 3] = [0; 3];
        let mut count = 0usize;
        let mut cur = i;
        while count < 3 {
            let Some(LirInst::Shift8 {
                op: cur_op,
                target: Op8::Reg(Reg8::H),
            }) = inst_of(&lines[cur])
            else {
                break;
            };
            if *cur_op != *h_op {
                break;
            }
            let Some(rr_idx) = next_inst_idx(lines, kinds, cur + 1, fn_e) else {
                break;
            };
            if ((cur + 1)..rr_idx).any(|k| is_barrier_comment(&lines[k]))
                || !matches!(
                    inst_of(&lines[rr_idx]),
                    Some(LirInst::Shift8 {
                        op: ShiftOp::Rr,
                        target: Op8::Reg(Reg8::L),
                    })
                )
            {
                break;
            }
            pair_ends[count] = rr_idx;
            count += 1;
            let Some(next_h) = next_inst_idx(lines, kinds, rr_idx + 1, fn_e) else {
                break;
            };
            if ((rr_idx + 1)..next_h).any(|k| is_barrier_comment(&lines[k])) {
                break;
            }
            cur = next_h;
        }
        if count >= 2 {
            let last_rr = pair_ends[count - 1];
            let tail_opt = next_inst_idx(lines, kinds, last_rr + 1, fn_e).and_then(|ti| {
                if ((last_rr + 1)..ti).any(|k| is_barrier_comment(&lines[k])) {
                    return None;
                }
                match inst_of(&lines[ti]) {
                    Some(LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(Reg8::L),
                    }) if !matches!(dst, Reg8::H | Reg8::L) => Some((ti, *dst)),
                    _ => None,
                }
            });
            if let Some((ti, dst)) = tail_opt {
                let dead_mask = if dst == Reg8::A {
                    RegSet::r8(Reg8::L)
                } else {
                    RegSet::r8(Reg8::L) | RegSet::r8(Reg8::A)
                };
                if is_dead_at(
                    lines,
                    kinds,
                    fn_e,
                    label_pos,
                    ti + 1,
                    dead_mask,
                    FlagSet::ALL,
                ) {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::L),
                    }));
                    for _ in 0..count {
                        out.push(LirLine::from(LirInst::Shift8 {
                            op: *h_op,
                            target: Op8::Reg(Reg8::H),
                        }));
                        out.push(LirLine::from(LirInst::Rra));
                    }
                    if dst != Reg8::A {
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst,
                            src: Op8::Reg(Reg8::A),
                        }));
                    }
                    return Some(ti + 1);
                }
            }
            if count == 3
                && is_dead_at(
                    lines,
                    kinds,
                    fn_e,
                    label_pos,
                    last_rr + 1,
                    RegSet::r8(Reg8::A),
                    FlagSet::ALL,
                )
            {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::L),
                }));
                for _ in 0..3 {
                    out.push(LirLine::from(LirInst::Shift8 {
                        op: *h_op,
                        target: Op8::Reg(Reg8::H),
                    }));
                    out.push(LirLine::from(LirInst::Rra));
                }
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::A),
                }));
                return Some(last_rr + 1);
            }
        }
    }

    // #944 (2): Constant-fold `xor a; add a, imm` -> `ld a, imm`, and `xor a; add a, imm; ld r, a`
    // -> `ld r, imm` (e.g. `ld l, a; xor a; add a, 0xEC; ld h, a` -> `ld l, a; ld h, 0xEC`)
    // when flags (and `A` for the 3-insn form) are dead after.
    if !in_asm
        && matches!(
            inst_of(&lines[i]),
            Some(
                LirInst::Alu8 {
                    op: AluOp8::Xor,
                    src: Op8::Reg(Reg8::A),
                } | LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Imm(0),
                }
            )
        )
        && let Some(add_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..add_idx).any(|k| is_barrier_comment(&lines[k]))
        && let Some(LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Imm(imm),
        }) = inst_of(&lines[add_idx])
    {
        if let Some(ld_idx) = next_inst_idx(lines, kinds, add_idx + 1, fn_e)
            && !((add_idx + 1)..ld_idx).any(|k| is_barrier_comment(&lines[k]))
            && let Some(LirInst::Ld8 {
                dst,
                src: Op8::Reg(Reg8::A),
            }) = inst_of(&lines[ld_idx])
            && *dst != Reg8::A
            && is_dead_at(
                lines,
                kinds,
                fn_e,
                label_pos,
                ld_idx + 1,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            )
        {
            out.push(LirLine::from(LirInst::Ld8 {
                dst: *dst,
                src: Op8::Imm(*imm),
            }));
            return Some(ld_idx + 1);
        }
        if is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            add_idx + 1,
            RegSet::NONE,
            FlagSet::ALL,
        ) {
            if *imm == 0 {
                out.push(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Xor,
                    src: Op8::Reg(Reg8::A),
                }));
            } else {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Imm(*imm),
                }));
            }
            return Some(add_idx + 1);
        }
    }

    None
}

/// Runs [`try_fold_cmp_swap_or_page_add`] as a standalone post-inter pass so patterns exposed
/// after `optimize_chunk_inter` (e.g. `+0xC000` adds in strided-LDI / 2D-LDIR paths, #871) are
/// also folded.
#[cfg(test)]
pub(super) fn run_late_peep_folds(lines: &[LirLine]) -> LineBuffer {
    run_late_peep_folds_with_priv(lines, &HashMap::new())
}

pub(super) fn run_late_peep_folds_with_priv(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    use super::index_copy::collect_fn_spans;
    use super::{RuleKind, rule_view};
    use crate::lir::LirRegion;

    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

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
                None => {}
            }
            if !in_asm && let Some(end_idx) = super::local::match_redundant_ex_de_hl(lines, i, fn_e)
            {
                for line in &lines[i + 1..end_idx] {
                    out.push(line.clone());
                }
                i = end_idx + 1;
                continue;
            }
            if let Some(next_i) = try_fold_cmp_swap_or_page_add(
                lines,
                &kinds,
                i,
                fn_e,
                &label_pos,
                in_asm,
                in_volatile,
                &mut out,
            ) {
                i = next_i;
                continue;
            }
            out.push(lines[i].clone());
            i += 1;
        }
    }
    let out = super::loop_djnz::fold_port_plus_one_reload_to_inc_c(&out);
    let out = fold_unrolled_strided_hl_chain(&out, fn_private_ranges);
    fold_hl_spill_to_ex_de_hl(&out, fn_private_ranges)
}

/// #945: Eliminate an intra-BB single-use `ld (m), hl; ...; ld de, (m)` scratch roundtrip
/// when `DE` is untouched across the gap, `HL` is dead immediately after `ld (m), hl`, and
/// `m` is a private `__aun_ram` slot dead after the reload. Replaces `ld (m), hl` with
/// `ex de, hl` and deletes `ld de, (m)` (-32 T, -6 B).
fn fold_hl_spill_to_ex_de_hl(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    use super::index_copy::{collect_fn_spans, is_dead_at};
    use super::{RuleKind, rule_view};
    use crate::lir::{FlagSet, LirRegion, RegSet, SymExpr};
    use std::collections::HashSet;

    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let de_mask = RegSet::r16(Reg16::DE);
    let hl_mask = RegSet::r16(Reg16::HL);

    let is_aun_ram_sym = |sym: &SymExpr| matches!(sym, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s == "__aun_ram");
    fn sym_base_off(sym: &SymExpr) -> Option<(&str, i32)> {
        match sym {
            SymExpr::Sym(s) => Some((s.as_str(), 0)),
            SymExpr::SymOffset(s, o) => Some((s.as_str(), i32::from(*o))),
            _ => None,
        }
    }
    let sym_overlaps = |line: &LirLine, sym: &SymExpr| -> bool {
        let Some((s_base, s_off)) = sym_base_off(sym) else {
            return true;
        };
        let LirItem::Inst(inst) = &line.item else {
            return false;
        };
        let (addr, width) = match inst {
            LirInst::Ld16Mem { addr, .. } | LirInst::St16Mem { addr, .. } => (addr, 2i32),
            LirInst::LdMem8 { addr, .. } | LirInst::StMem8 { addr, .. } => (addr, 1i32),
            LirInst::Ld16Imm { val, .. } => {
                if let Some((a_base, a_off)) = sym_base_off(val) {
                    return a_base == s_base && a_off - 128 < s_off + 2 && s_off < a_off + 128;
                }
                return false;
            }
            LirInst::Raw(s) => {
                return !matches!(
                    s.trim().to_ascii_lowercase().as_str(),
                    "ldi" | "ldd" | "ldir" | "lddr"
                );
            }
            _ => return false,
        };
        let Some((a_base, a_off)) = sym_base_off(addr) else {
            return false;
        };
        a_base == s_base && a_off < s_off + 2 && s_off < a_off + width
    };

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        let priv_ranges = fn_private_ranges
            .get(fn_name)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut replace_with_ex: HashSet<usize> = HashSet::new();
        let mut delete_idxs: HashSet<usize> = HashSet::new();

        for i in fn_s..fn_e {
            if delete_idxs.contains(&i) || replace_with_ex.contains(&i) {
                continue;
            }
            let LirItem::Inst(LirInst::St16Mem {
                addr: m_sym,
                src: Reg16::HL,
            }) = &lines[i].item
            else {
                continue;
            };
            if lines[i].inline_asm || lines[i].is_barrier() || !is_aun_ram_sym(m_sym) {
                continue;
            }
            if !is_dead_at(
                lines,
                &kinds,
                fn_e,
                &label_pos,
                i + 1,
                hl_mask,
                FlagSet::NONE,
            ) {
                continue;
            }
            let mut found_reload = None;
            let mut steps = 0usize;
            for (k, line_k) in lines.iter().enumerate().take(fn_e).skip(i + 1) {
                if line_k.inline_asm || line_k.is_barrier() {
                    break;
                }
                match &line_k.item {
                    LirItem::Blank | LirItem::Comment(_) => continue,
                    LirItem::Inst(LirInst::Ld16Mem {
                        dst: Reg16::DE,
                        addr,
                    }) if addr == m_sym => {
                        found_reload = Some(k);
                        break;
                    }
                    LirItem::Inst(inst) => {
                        steps += 1;
                        if steps > 16 {
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(de_mask)
                            || eff.writes.intersects(de_mask)
                            || sym_overlaps(line_k, m_sym)
                        {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            let Some(reload_idx) = found_reload else {
                continue;
            };
            // Ensure `m_sym` is not address-taken anywhere in the function and is dead after
            // `reload_idx` (either never referenced elsewhere, or overwritten before any read on
            // all reachable paths — e.g. uchiguri scratch slot reused by a second blit).
            let addr_taken_or_raw = (fn_s..fn_e).any(|k| {
                matches!(
                    &lines[k].item,
                    LirItem::Inst(LirInst::Ld16Imm { .. } | LirInst::Raw(_))
                ) && sym_overlaps(&lines[k], m_sym)
            });
            if addr_taken_or_raw {
                continue;
            }
            let used_elsewhere =
                (fn_s..fn_e).any(|k| k != i && k != reload_idx && sym_overlaps(&lines[k], m_sym));
            if used_elsewhere {
                let is_priv = sym_base_off(m_sym)
                    .and_then(|(b, o)| {
                        if b == "__aun_ram" {
                            uchiguri_base.checked_add_signed(o as i16)
                        } else {
                            None
                        }
                    })
                    .is_some_and(|abs| {
                        priv_ranges
                            .iter()
                            .any(|&(lo, hi)| abs >= lo && abs.saturating_add(1) < hi)
                    });
                // Verify `m_sym` is dead from `reload_idx + 1` (never read on any reachable path
                // before a full 16-bit overwrite at some other instruction or function return).
                // Note: `i` and `reload_idx` themselves are being removed, so step past them
                // rather than treating `i` as a kill.
                let mut visited: HashSet<usize> = HashSet::new();
                let mut work: Vec<usize> = vec![reload_idx + 1];
                let mut dead_after = true;
                while let Some(mut cur) = work.pop() {
                    while cur < fn_e {
                        if matches!(lines[cur].item, LirItem::Blank | LirItem::Comment(_))
                            && !matches!(lines[cur].annotations.region, Some(LirRegion::AsmBegin))
                        {
                            cur += 1;
                            continue;
                        }
                        if !visited.insert(cur) {
                            break;
                        }
                        if visited.len() > 1024 {
                            dead_after = false;
                            break;
                        }
                        if cur == i || cur == reload_idx {
                            cur += 1;
                            continue;
                        }
                        if matches!(lines[cur].annotations.region, Some(LirRegion::AsmBegin)) {
                            let mut scan = cur + 1;
                            let mut ae = None;
                            while scan < fn_e {
                                if matches!(lines[scan].annotations.region, Some(LirRegion::AsmEnd))
                                {
                                    ae = Some(scan);
                                    break;
                                }
                                if sym_overlaps(&lines[scan], m_sym) {
                                    ae = None;
                                    break;
                                }
                                scan += 1;
                            }
                            if let Some(end_idx) = ae {
                                cur = end_idx + 1;
                                continue;
                            }
                            dead_after = false;
                            break;
                        }
                        match &lines[cur].item {
                            LirItem::Inst(LirInst::St16Mem { addr, .. }) if addr == m_sym => {
                                break;
                            }
                            LirItem::Inst(LirInst::Ret(None) | LirInst::Reti | LirInst::Retn) => {
                                break;
                            }
                            LirItem::Inst(LirInst::Jp { cond: None, target })
                            | LirItem::Inst(LirInst::Jr { cond: None, target }) => {
                                if target.starts_with("__aun_bank_exit_") {
                                    break;
                                }
                                if let Some(&tp) = label_pos.get(target.as_str()) {
                                    work.push(tp);
                                    break;
                                }
                                dead_after = false;
                                break;
                            }
                            LirItem::Inst(LirInst::Jp {
                                cond: Some(_),
                                target,
                            })
                            | LirItem::Inst(LirInst::Jr {
                                cond: Some(_),
                                target,
                            })
                            | LirItem::Inst(LirInst::Djnz(target)) => {
                                if target.starts_with("__aun_bank_exit_") {
                                    cur += 1;
                                    continue;
                                }
                                if let Some(&tp) = label_pos.get(target.as_str()) {
                                    work.push(tp);
                                    cur += 1;
                                    continue;
                                }
                                dead_after = false;
                                break;
                            }
                            LirItem::Inst(LirInst::Call { .. }) if is_priv => {
                                // Private uchiguri frame slots cannot be accessed by callees.
                                cur += 1;
                                continue;
                            }
                            LirItem::Inst(LirInst::Call { .. } | LirInst::JpInd(_)) => {
                                dead_after = false;
                                break;
                            }
                            _ => {
                                if sym_overlaps(&lines[cur], m_sym) {
                                    dead_after = false;
                                    break;
                                }
                                cur += 1;
                            }
                        }
                    }
                    if !dead_after {
                        break;
                    }
                }
                if !dead_after {
                    continue;
                }
            }
            replace_with_ex.insert(i);
            delete_idxs.insert(reload_idx);
        }

        for (i, line) in lines.iter().enumerate().take(fn_e).skip(fn_s) {
            if delete_idxs.contains(&i) {
                continue;
            }
            if replace_with_ex.contains(&i) {
                out.push(LirLine::from(LirInst::ExDeHl));
            } else {
                out.push(line.clone());
            }
        }
    }
    out
}

/// #882: In an unrolled constant-stride chain (e.g. `#[unroll(100%)] sp_xor8_fast`) where
/// `ld (m_g), hl` saves a base pointer and stages `s = 1..=N` each compute `HL = (m_g) + s*K`
/// inside a conditional branch while never otherwise touching `HL` or `DE`, hoist `ld de, K`
/// once before stage 0's branch and step `add hl, de` at each stage label, eliminating `m_g`
/// and all `N - 1` RAM reloads of `g`.
fn fold_unrolled_strided_hl_chain(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    use super::index_copy::{collect_fn_spans, is_dead_at};
    use super::{RuleKind, rule_view};
    use crate::lir::{FlagSet, RegSet, SymExpr};
    use std::collections::HashSet;

    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (fn_s, fn_e) in fn_spans {
        let priv_ranges: &[(u16, u16)] = match &kinds[fn_s] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[]),
            _ => &[],
        };
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut del_idxs: HashSet<usize> = HashSet::new();
        let mut insert_after: HashMap<usize, Vec<LirLine>> = HashMap::new();

        let mut i = fn_s;
        while i < fn_e {
            let LirItem::Inst(LirInst::St16Mem {
                addr: m_g,
                src: Reg16::HL,
            }) = &lines[i].item
            else {
                i += 1;
                continue;
            };
            if !super::is_private_ram_span(m_g, 2, uchiguri_base, priv_ranges, None) {
                i += 1;
                continue;
            }
            // Scan stage 0 from `i + 1` to the first label `l1_idx`, finding the first branch
            // targeting `l1_lbl` and verifying no instruction writes `HL` or `m_g`, and finding
            // the last read of `DE` before that branch so we can insert `ld de, K` right after it.
            let mut l1_idx_opt = None;
            let mut br0_idx_opt = None;
            let mut last_de_read_before_br0 = i;
            let mut stage0_ok = true;
            let mut k = i + 1;
            while k < fn_e {
                match &lines[k].item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        k += 1;
                    }
                    LirItem::Label(_) => {
                        l1_idx_opt = Some(k);
                        break;
                    }
                    LirItem::Inst(inst) => {
                        if lines[k].inline_asm || lines[k].is_barrier() {
                            stage0_ok = false;
                            break;
                        }
                        let eff = inst.effects();
                        if eff.unknown || eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                            stage0_ok = false;
                            break;
                        }
                        if br0_idx_opt.is_none() {
                            if let LirInst::Jr { cond: Some(_), .. }
                            | LirInst::Jp { cond: Some(_), .. } = inst
                            {
                                br0_idx_opt = Some(k);
                            } else if eff.reads.intersects(RegSet::r16(Reg16::DE)) {
                                last_de_read_before_br0 = k;
                            } else if eff.writes.intersects(RegSet::r16(Reg16::DE)) {
                                stage0_ok = false;
                                break;
                            }
                        } else if eff.reads.intersects(RegSet::r16(Reg16::DE))
                            || eff.writes.intersects(RegSet::r16(Reg16::DE))
                            || eff.flow != ControlFlow::Next
                        {
                            stage0_ok = false;
                            break;
                        }
                        k += 1;
                    }
                    _ => {
                        stage0_ok = false;
                        break;
                    }
                }
            }
            let (Some(l1_idx), Some(br0_idx)) = (l1_idx_opt, br0_idx_opt) else {
                i += 1;
                continue;
            };
            if !stage0_ok {
                i += 1;
                continue;
            }
            let LirItem::Label(l1_lbl) = &lines[l1_idx].item else {
                i += 1;
                continue;
            };
            let br0_tgt = match &lines[br0_idx].item {
                LirItem::Inst(LirInst::Jr { target, .. } | LirInst::Jp { target, .. }) => {
                    Some(target.as_str())
                }
                _ => None,
            };
            if br0_tgt != Some(l1_lbl.as_str()) {
                i += 1;
                continue;
            }

            // Now match consecutive stages `s = 1, 2, ...` starting at `l1_idx`.
            let mut stride_k: Option<u16> = None;
            let mut stage_labels: Vec<usize> = Vec::new();
            let mut stage_dels: Vec<usize> = Vec::new();
            let mut cur_lbl_idx = l1_idx;
            let mut stage_num: u16 = 1;
            let mut end_lbl_idx_opt = None;

            loop {
                // Find the next label after `cur_lbl_idx`.
                let Some(next_lbl_idx) =
                    ((cur_lbl_idx + 1)..fn_e).find(|&x| matches!(lines[x].item, LirItem::Label(_)))
                else {
                    break;
                };
                let LirItem::Label(next_lbl) = &lines[next_lbl_idx].item else {
                    break;
                };
                // Scan `(cur_lbl_idx + 1)..next_lbl_idx`:
                // - guard ending in `jr/jp cc, next_lbl` (not touching HL or DE)
                // - `[ld hl, (m_g)]; ld de, s*K; add hl, de`
                // - remaining body not writing HL or reading/writing DE or branching.
                let mut cur_del: Vec<usize> = Vec::new();
                let mut saw_br = false;
                let mut saw_add = false;
                let mut stage_ok = true;
                let mut s_idx = cur_lbl_idx + 1;
                while s_idx < next_lbl_idx {
                    match &lines[s_idx].item {
                        LirItem::Blank | LirItem::Comment(_) => {
                            s_idx += 1;
                        }
                        LirItem::Inst(inst) => {
                            if lines[s_idx].inline_asm || lines[s_idx].is_barrier() {
                                stage_ok = false;
                                break;
                            }
                            if !saw_br {
                                match inst {
                                    LirInst::Jr {
                                        cond: Some(_),
                                        target,
                                    }
                                    | LirInst::Jp {
                                        cond: Some(_),
                                        target,
                                    } if target == next_lbl => {
                                        saw_br = true;
                                        s_idx += 1;
                                        continue;
                                    }
                                    _ => {
                                        let eff = inst.effects();
                                        if eff.unknown
                                            || eff.flow != ControlFlow::Next
                                            || eff.reads.intersects(
                                                RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE),
                                            )
                                            || eff.writes.intersects(
                                                RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE),
                                            )
                                        {
                                            stage_ok = false;
                                            break;
                                        }
                                        s_idx += 1;
                                        continue;
                                    }
                                }
                            }
                            if !saw_add {
                                // Optional `ld hl, (m_g)` (required for s >= 2).
                                let mut p = s_idx;
                                if let LirItem::Inst(LirInst::Ld16Mem {
                                    dst: Reg16::HL,
                                    addr,
                                }) = &lines[p].item
                                    && addr == m_g
                                {
                                    cur_del.push(p);
                                    p += 1;
                                    while p < next_lbl_idx
                                        && matches!(
                                            lines[p].item,
                                            LirItem::Blank | LirItem::Comment(_)
                                        )
                                    {
                                        p += 1;
                                    }
                                } else if stage_num >= 2 {
                                    stage_ok = false;
                                    break;
                                }
                                // Expect `ld de, s * K; add hl, de`.
                                if p + 1 < next_lbl_idx
                                    && let LirItem::Inst(LirInst::Ld16Imm {
                                        dst: Reg16::DE,
                                        val: SymExpr::Addr(off),
                                    }) = lines[p].item
                                    && matches!(
                                        lines[p + 1].item,
                                        LirItem::Inst(LirInst::Add16 {
                                            dst: Reg16::HL,
                                            src: Reg16::DE,
                                        })
                                    )
                                {
                                    let k_val = if let Some(sk) = stride_k {
                                        sk
                                    } else if off > 0 {
                                        off
                                    } else {
                                        stage_ok = false;
                                        break;
                                    };
                                    if off == k_val.wrapping_mul(stage_num) {
                                        stride_k = Some(k_val);
                                        cur_del.push(p);
                                        cur_del.push(p + 1);
                                        saw_add = true;
                                        s_idx = p + 2;
                                        continue;
                                    }
                                }
                                stage_ok = false;
                                break;
                            }
                            // After `add hl, de`: allow reading `(hl)` but no writes to HL/DE or reads of DE.
                            let eff = inst.effects();
                            if eff.unknown
                                || eff.flow != ControlFlow::Next
                                || eff.writes.intersects(RegSet::r16(Reg16::HL))
                                || eff.reads.intersects(RegSet::r16(Reg16::DE))
                                || eff.writes.intersects(RegSet::r16(Reg16::DE))
                            {
                                stage_ok = false;
                                break;
                            }
                            s_idx += 1;
                        }
                        _ => {
                            stage_ok = false;
                            break;
                        }
                    }
                }
                if !stage_ok || !saw_br || !saw_add {
                    break;
                }
                stage_labels.push(cur_lbl_idx);
                stage_dels.extend(cur_del);
                end_lbl_idx_opt = Some(next_lbl_idx);
                cur_lbl_idx = next_lbl_idx;
                stage_num += 1;
            }

            if stage_labels.len() >= 3
                && let (Some(k_val), Some(end_lbl_idx)) = (stride_k, end_lbl_idx_opt)
            {
                let m_g_str = m_g.format_zilog();
                let m_g_used_outside = (fn_s..fn_e).any(|x| {
                    if x == i || stage_dels.contains(&x) {
                        return false;
                    }
                    lines[x].contains(&m_g_str)
                });
                let hl_de_dead_after = is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    end_lbl_idx,
                    RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE),
                    FlagSet::NONE,
                );
                if !m_g_used_outside && hl_de_dead_after {
                    del_idxs.insert(i);
                    for d in stage_dels {
                        del_idxs.insert(d);
                    }
                    insert_after
                        .entry(last_de_read_before_br0)
                        .or_default()
                        .push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: SymExpr::Addr(k_val),
                        }));
                    for lbl_idx in stage_labels {
                        insert_after.entry(lbl_idx).or_default().push(LirLine::from(
                            LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::DE,
                            },
                        ));
                    }
                    i = end_lbl_idx;
                    continue;
                }
            }
            i += 1;
        }

        for (idx, line) in lines.iter().enumerate().take(fn_e).skip(fn_s) {
            if !del_idxs.contains(&idx) {
                out.push(line.clone());
            }
            if let Some(ins) = insert_after.get(&idx) {
                for l in ins {
                    out.push(l.clone());
                }
            }
        }
    }
    out
}

#[cfg(test)]
#[path = "late_peep_tests.rs"]
mod tests;
