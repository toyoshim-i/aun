//! Late peephole folds for compare swaps, page-aligned adds, post-increment
//! pointer reads, and direct memory inc/dec (#860, #864, #865, #867, #871).

use std::collections::HashMap;

use super::RuleKind;
use super::buffer::LineBuffer;
use crate::lir::{AluOp8, ControlFlow, LirInst, LirItem, LirLine, Op8, Reg8, Reg16};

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

    // #870: `dec b; jr/jp nz, target` (3-4 B, 14-16 T) -> `djnz target` (2 B, 13 T)
    // when flags written by `dec b` (`S|Z|H|PV|N`) are dead on both fallthrough and target.
    if !in_asm
        && matches!(inst_of(&lines[i]), Some(LirInst::Dec8(Op8::Reg(Reg8::B))))
        && let Some(br_i) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..br_i).any(|k| is_barrier_comment(&lines[k]))
        && let Some((target, is_jp)) = match inst_of(&lines[br_i]) {
            Some(LirInst::Jr {
                cond: Some(crate::lir::Cond::NZ),
                target,
            }) => Some((target, false)),
            Some(LirInst::Jp {
                cond: Some(crate::lir::Cond::NZ),
                target,
            }) => Some((target, true)),
            _ => None,
        }
        && let Some(&tp) = label_pos.get(target.as_str())
        && (!is_jp || {
            let (lo, hi) = if tp < br_i { (tp, br_i) } else { (br_i, tp) };
            let span_bytes: usize = lines[lo..=hi]
                .iter()
                .map(|l| match &l.item {
                    crate::lir::LirItem::Inst(inst) => inst.byte_len(),
                    _ => 0,
                })
                .sum();
            span_bytes <= 100
        })
    {
        let dec_flags = FlagSet::S | FlagSet::Z | FlagSet::H | FlagSet::PV | FlagSet::N;
        if is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            br_i + 1,
            RegSet::NONE,
            dec_flags,
        ) && is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            tp + 1,
            RegSet::NONE,
            dec_flags,
        ) {
            out.push(LirLine::from(LirInst::Djnz(target.clone())));
            return Some(br_i + 1);
        }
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
            dst: Reg16::DE,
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
                src: Reg16::DE,
            })
        )
    {
        let hi = (*imm >> 8) as u8;
        let de_dead = is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            add_idx + 1,
            RegSet::r16(Reg16::DE),
            FlagSet::ALL,
        ) || (is_dead_at(
            lines,
            kinds,
            fn_e,
            label_pos,
            add_idx + 1,
            RegSet::NONE,
            FlagSet::ALL,
        ) && {
            // #864/#871: `ex de, hl` after `add hl, de` (optionally after 1-2 non-DE-reading
            // setup instructions like `ld a, (m)` / `ld a, r` / `ld bc, imm`) only moves `DE`
            // into `HL`; if `HL` is dead after `ex de, hl`, `DE` was dead.
            let mut scan = add_idx + 1;
            let mut ex_idx = None;
            for _ in 0..3 {
                let Some(k) = next_inst_idx(lines, kinds, scan, fn_e) else {
                    break;
                };
                if (scan..k).any(|m| is_barrier_comment(&lines[m])) {
                    break;
                }
                match inst_of(&lines[k]) {
                    Some(LirInst::ExDeHl) => {
                        ex_idx = Some(k);
                        break;
                    }
                    Some(inst) => {
                        let eff = inst.effects();
                        if eff.flow != ControlFlow::Next
                            || eff.reads.intersects(RegSet::r16(Reg16::DE))
                            || eff.writes.intersects(RegSet::r16(Reg16::DE))
                            || eff.writes.intersects(RegSet::r16(Reg16::HL))
                        {
                            break;
                        }
                        scan = k + 1;
                    }
                    None => break,
                }
            }
            ex_idx.is_some_and(|ex_i| {
                is_dead_at(
                    lines,
                    kinds,
                    fn_e,
                    label_pos,
                    ex_i + 1,
                    RegSet::r16(Reg16::HL),
                    FlagSet::NONE,
                )
            })
        });
        if de_dead {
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

    // #871: `ld b, h; ld c, l; ld hl, (K << 8); add hl, bc` (6 B, 29 T) ->
    // `ld a, h; add a, K; ld h, a` (4 B, 15 T) when `BC`, `A`, and flags are dead after.
    if !in_asm
        && matches!(
            inst_of(&lines[i]),
            Some(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Reg(Reg8::H),
            })
        )
        && let Some(c_idx) = next_inst_idx(lines, kinds, i + 1, fn_e)
        && !((i + 1)..c_idx).any(|k| is_barrier_comment(&lines[k]))
        && matches!(
            inst_of(&lines[c_idx]),
            Some(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Reg(Reg8::L),
            })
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

    None
}

/// Runs [`try_fold_cmp_swap_or_page_add`] as a standalone post-inter pass so patterns exposed
/// after `optimize_chunk_inter` (e.g. `+0xC000` adds in strided-LDI / 2D-LDIR paths, #871) are
/// also folded.
pub(super) fn run_late_peep_folds(lines: &[LirLine]) -> LineBuffer {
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
    out
}
