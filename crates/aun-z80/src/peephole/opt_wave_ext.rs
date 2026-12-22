//! Extended Z80 LIR peephole passes for `#622` (`push af / pop af` elimination via
//! `HL`-indirect RAM loads or free scratch registers with commutative ALU fusion).

use super::buffer::LineBuffer;
use super::index_copy::is_dead_at;
use super::opt_wave::{
    WalkBase, inst_of, is_barrier_comment, next_inst_idx, partition_fn_spans, split_walk_addr,
    summarize_straight_line_slice,
};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, ControlFlow, FlagSet, IndexReg, LirInst, LirLine, LirRegion, MemoryAddress, MemoryKind,
    Op8, Reg8, Reg16, RegSet, SymExpr,
};
use std::collections::{HashMap, HashSet};

fn is_bcde(r: Reg8) -> bool {
    matches!(r, Reg8::B | Reg8::C | Reg8::D | Reg8::E)
}

fn is_gpr8(r: Reg8) -> bool {
    matches!(r, Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L)
}

fn is_commutative_alu8(op: AluOp8) -> bool {
    matches!(op, AluOp8::Add | AluOp8::And | AluOp8::Or | AluOp8::Xor)
}

/// Attempts Tier 2 (#622): rewrite `push af; <M>; pop af` when `M` only performs RAM-to-reg
/// loads `ld a, (addr); ld r, a` (plus optional extra `ld r2, a` from the same load, and
/// non-A/non-HL/non-flag-reading reg/imm/indexed moves into `{B, C, D, E}`), and `HL` is dead
/// at `pop_idx + 1`.
///
/// Replaces `push af; ...; pop af` with `ld hl, addr; ld r, (hl)` (walking nearby addresses
/// with `inc hl`/`dec hl` within ±2), which preserves BOTH `A` and `F` and strictly shrinks
/// code size (>= 2 B) and cycles (>= 21 T).
fn try_rewrite_via_hl_indirect(
    lines: &[LirLine],
    kinds: &[RuleKind],
    push_idx: usize,
    pop_idx: usize,
    fn_e: usize,
    label_pos: &HashMap<&str, usize>,
) -> Option<Vec<LirLine>> {
    if !is_dead_at(
        lines,
        kinds,
        fn_e,
        label_pos,
        pop_idx + 1,
        RegSet::r16(Reg16::HL),
        FlagSet::NONE,
    ) {
        return None;
    }

    let mut emitted: Vec<LirLine> = Vec::new();
    let mut cur_hl_addr: Option<SymExpr> = None;
    let mut saw_ram_pair = false;
    let mut idx = push_idx + 1;
    while idx < pop_idx {
        if is_barrier_comment(&lines[idx]) {
            return None;
        }
        match &kinds[idx] {
            RuleKind::EmptyOrComment => {
                idx += 1;
                continue;
            }
            RuleKind::Label(_) | RuleKind::Directive => return None,
            RuleKind::Inst { .. } => {}
        }
        let inst = inst_of(&lines[idx])?;
        if let LirInst::LdMem8 { dst: Reg8::A, addr } = inst {
            let r_idx = next_inst_idx(lines, kinds, idx + 1, pop_idx)?;
            let LirInst::Ld8 {
                dst: first_dst,
                src: Op8::Reg(Reg8::A),
            } = inst_of(&lines[r_idx])?
            else {
                return None;
            };
            if !is_bcde(*first_dst) {
                return None;
            }
            // Collect any additional `ld r2, a` copies immediately reusing this same loaded byte.
            let mut dsts = vec![*first_dst];
            let mut after = r_idx + 1;
            while let Some(n_idx) = next_inst_idx(lines, kinds, after, pop_idx) {
                if let Some(&LirInst::Ld8 {
                    dst: extra_dst,
                    src: Op8::Reg(Reg8::A),
                }) = inst_of(&lines[n_idx])
                    && is_bcde(extra_dst)
                {
                    dsts.push(extra_dst);
                    after = n_idx + 1;
                } else {
                    break;
                }
            }

            // Position `HL` at `addr` (reusing previous `HL` via `inc hl` / `dec hl` if within ±2).
            let mut stepped = false;
            if let Some(prev) = &cur_hl_addr
                && let (Some((b1, o1)), Some((b2, o2))) =
                    (split_walk_addr(prev), split_walk_addr(addr))
                && b1 == b2
            {
                let diff = o2 - o1;
                if (-2..=2).contains(&diff) {
                    if diff > 0 {
                        for _ in 0..diff {
                            emitted.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                        }
                    } else if diff < 0 {
                        for _ in 0..(-diff) {
                            emitted.push(LirLine::from(LirInst::Dec16(Reg16::HL)));
                        }
                    }
                    stepped = true;
                }
            }
            if !stepped {
                emitted.push(LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: addr.clone(),
                }));
            }
            for r in dsts {
                emitted.push(LirLine::from(LirInst::Ld8 {
                    dst: r,
                    src: Op8::HlInd,
                }));
            }
            cur_hl_addr = Some(addr.clone());
            saw_ram_pair = true;
            idx = after;
            continue;
        }

        // Allow independent non-A/non-HL pure register/immediate/indexed moves into `{B,C,D,E}`.
        if let LirInst::Ld8 { dst, src } = inst
            && is_bcde(*dst)
            && matches!(
                src,
                Op8::Imm(_) | Op8::Indexed(..) | Op8::Reg(Reg8::B | Reg8::C | Reg8::D | Reg8::E)
            )
        {
            emitted.push(lines[idx].clone());
            idx += 1;
            continue;
        }

        return None;
    }

    saw_ram_pair.then_some(emitted)
}

/// #622: Eliminate remaining `push af; <M>; pop af` blocks that `sink_a_past_push_pop_af`
/// could not sink:
/// 1. When `M` consists of RAM-to-register loads `ld a, (addr); ld r, a` (plus independent
///    `{B,C,D,E}` moves) and `HL` is dead after `pop af`, rewrite via `ld hl, addr; ld r, (hl)`
///    (-2 B+, -21 T+, preserves both `A` and flags).
/// 2. Otherwise, when flags are dead after `pop af`, `M` is straight-line and doesn't read
///    incoming flags, and a scratch GPR `r_free` is untouched by `M` and dead after `pop af`:
///    - If `M` ends with `ld r_tmp, a` and `pop af` is immediately followed by a commutative
///      8-bit ALU op (`add`/`and`/`or`/`xor r_tmp`) after which `r_tmp` is dead (e.g.
///      `s5b_tele_step_bb9`), fuse to `ld r_free, a; <M without ld r_tmp, a>; <op> r_free`
///      (-2 B / -21 T).
///    - Otherwise replace `push af; <M>; pop af` with `ld r_free, a; <M>; ld a, r_free`
///      (same 2 B, -13 T, zero stack traffic).
pub(super) fn eliminate_push_pop_af_via_hl_or_reg(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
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
        let forbid_bc = fn_name.is_some_and(|f| no_bc_fns.contains(f));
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
            // A standalone region marker emits no machine instruction. Keep
            // the volatile load intact, removing only its redundant save.
            if in_volatile
                && !in_asm
                && i + 2 < fn_e
                && matches!(inst_of(&lines[i]), Some(LirInst::Push(Reg16::AF)))
                && lines[i + 1].annotations.region == Some(LirRegion::VolatileEnd)
                && matches!(inst_of(&lines[i + 2]), Some(LirInst::Pop(Reg16::AF)))
            {
                out.push(lines[i + 1].clone());
                in_volatile = false;
                changed = true;
                i += 3;
                continue;
            }
            if in_asm || in_volatile {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            if !matches!(inst_of(&lines[i]), Some(LirInst::Push(Reg16::AF))) {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            let push_idx = i;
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
                out.push(lines[i].clone());
                i += 1;
                continue;
            };

            // Tier 2: HL-indirect RAM load rewrite (strictly smaller & preserves flags!).
            if let Some(hl_repl) =
                try_rewrite_via_hl_indirect(lines, &kinds, push_idx, pop_idx, fn_e, &label_pos)
            {
                for line in hl_repl {
                    out.push(line);
                }
                changed = true;
                i = pop_idx + 1;
                continue;
            }

            // Tier 3: Free scratch register replacement (+ commutative trailing ALU fusion).
            if let Some(m_sum) = summarize_straight_line_slice(lines, &kinds, push_idx + 1, pop_idx)
                && !m_sum.upward_reads_flags
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    pop_idx + 1,
                    RegSet::NONE,
                    FlagSet::ALL,
                )
            {
                // Tier 3a-self: `push af; <M_prefix>; ld r_tmp, a; pop af; <comm_alu> r_tmp`
                // -> `ld r_tmp, a; <M_prefix>; <comm_alu> r_tmp` when `M_prefix` does not touch
                // `r_tmp` and `r_tmp` is dead after `alu_idx`. Reuses `r_tmp` itself so no extra
                // free register is required (and `BC` preservation is unaffected).
                let last_m_idx = ((push_idx + 1)..pop_idx)
                    .rev()
                    .find(|&k| matches!(kinds[k], RuleKind::Inst { .. }));
                let next_after_pop = next_inst_idx(lines, &kinds, pop_idx + 1, fn_e);
                if let (Some(lm), Some(alu_idx)) = (last_m_idx, next_after_pop)
                    && let Some(&LirInst::Ld8 {
                        dst: r_tmp,
                        src: Op8::Reg(Reg8::A),
                    }) = inst_of(&lines[lm])
                    && is_gpr8(r_tmp)
                    && let Some(&LirInst::Alu8 {
                        op,
                        src: Op8::Reg(alu_r),
                    }) = inst_of(&lines[alu_idx])
                    && alu_r == r_tmp
                    && is_commutative_alu8(op)
                    && is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        alu_idx + 1,
                        RegSet::r8(r_tmp),
                        FlagSet::NONE,
                    )
                    && summarize_straight_line_slice(lines, &kinds, push_idx + 1, lm).is_some_and(
                        |pre| !(pre.upward_reads | pre.writes).intersects(RegSet::r8(r_tmp)),
                    )
                {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: r_tmp,
                        src: Op8::Reg(Reg8::A),
                    }));
                    for line in &lines[(push_idx + 1)..lm] {
                        out.push(line.clone());
                    }
                    out.push(LirLine::from(LirInst::Alu8 {
                        op,
                        src: Op8::Reg(r_tmp),
                    }));
                    changed = true;
                    i = alu_idx + 1;
                    continue;
                }

                let m_touched = m_sum.upward_reads | m_sum.writes;
                let candidates = [Reg8::D, Reg8::H, Reg8::L, Reg8::B, Reg8::C, Reg8::E];
                let free_reg = candidates.into_iter().find(|&r| {
                    if forbid_bc && matches!(r, Reg8::B | Reg8::C) {
                        return false;
                    }
                    let rset = RegSet::r8(r);
                    !m_touched.intersects(rset)
                        && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            pop_idx + 1,
                            rset,
                            FlagSet::NONE,
                        )
                });

                if let Some(r_free) = free_reg {
                    // Check Tier 3a: M ends with `ld r_tmp, a` and `pop af` is immediately
                    // followed by commutative `<op> r_tmp` where `r_tmp` is dead afterwards.
                    let last_m_idx = ((push_idx + 1)..pop_idx)
                        .rev()
                        .find(|&k| matches!(kinds[k], RuleKind::Inst { .. }));
                    let next_after_pop = next_inst_idx(lines, &kinds, pop_idx + 1, fn_e);
                    if let (Some(lm), Some(alu_idx)) = (last_m_idx, next_after_pop)
                        && let Some(&LirInst::Ld8 {
                            dst: r_tmp,
                            src: Op8::Reg(Reg8::A),
                        }) = inst_of(&lines[lm])
                        && is_gpr8(r_tmp)
                        && r_tmp != r_free
                        && let Some(&LirInst::Alu8 {
                            op,
                            src: Op8::Reg(alu_r),
                        }) = inst_of(&lines[alu_idx])
                        && alu_r == r_tmp
                        && is_commutative_alu8(op)
                        && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            alu_idx + 1,
                            RegSet::r8(r_tmp),
                            FlagSet::NONE,
                        )
                    {
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: r_free,
                            src: Op8::Reg(Reg8::A),
                        }));
                        for line in &lines[(push_idx + 1)..lm] {
                            out.push(line.clone());
                        }
                        out.push(LirLine::from(LirInst::Alu8 {
                            op,
                            src: Op8::Reg(r_free),
                        }));
                        changed = true;
                        i = alu_idx + 1;
                        continue;
                    }

                    // Tier 3b: General `ld r_free, a; <M>; ld a, r_free`.
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: r_free,
                        src: Op8::Reg(Reg8::A),
                    }));
                    for line in &lines[(push_idx + 1)..pop_idx] {
                        out.push(line.clone());
                    }
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(r_free),
                    }));
                    changed = true;
                    i = pop_idx + 1;
                    continue;
                }
            }

            // #860: Eliminate redundant `ld a, <m1>; ld d, a; ld a, <src2>; cp d` operand swaps:
            // 1) If `<src2>` is a GPR8/imm/indexed and only Z flag is needed (next inst is `z`/`nz`
            //    branch/ret) with `A` & `D` dead after `cp d`, fold to `ld a, <m1>; cp <src2>`
            //    (-2 B, -8 T, preserves D).
            // 2) If `<m1>` is `(addr1)` and `<src2>` is `(addr2)` (both memory loads) and `HL` & `D`
            //    are dead after `cp d`, fold to `ld hl, addr1; ld a, (addr2); cp (hl)`
            //    (-1 B, -4 T, preserves D and ALL flags identically!).
            if !in_asm
                && !in_volatile
                && let Some(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: addr1,
                }) = inst_of(&lines[i])
                && let Some(ld_d_idx) = next_inst_idx(lines, &kinds, i + 1, fn_e)
                && !((i + 1)..ld_d_idx).any(|k| is_barrier_comment(&lines[k]))
                && matches!(
                    inst_of(&lines[ld_d_idx]),
                    Some(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::A),
                    })
                )
                && let Some(ld_a2_idx) = next_inst_idx(lines, &kinds, ld_d_idx + 1, fn_e)
                && !((ld_d_idx + 1)..ld_a2_idx).any(|k| is_barrier_comment(&lines[k]))
                && let Some(cp_idx) = next_inst_idx(lines, &kinds, ld_a2_idx + 1, fn_e)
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
                    &kinds,
                    fn_e,
                    &label_pos,
                    cp_idx + 1,
                    RegSet::r8(Reg8::D),
                    FlagSet::NONE,
                )
            {
                let mut rewrote_cmp = false;
                if let Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: src2,
                }) = inst_of(&lines[ld_a2_idx])
                    && !matches!(src2, Op8::Reg(Reg8::A | Reg8::D))
                    && is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        cp_idx + 1,
                        RegSet::r8(Reg8::A),
                        FlagSet::NONE,
                    )
                    && let Some(br_idx) = next_inst_idx(lines, &kinds, cp_idx + 1, fn_e)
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
                    changed = true;
                    i = cp_idx + 1;
                    rewrote_cmp = true;
                } else if let Some(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: addr2,
                }) = inst_of(&lines[ld_a2_idx])
                    && is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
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
                    changed = true;
                    i = cp_idx + 1;
                    rewrote_cmp = true;
                }
                if rewrote_cmp {
                    continue;
                }
            }

            // #858: Lower page-aligned `ld de, (K << 8); add hl, de` (4 B, 21 T, clobbers DE)
            // into `inc h`/`dec h` (K in ±1, ±2) or `ld a, h; add a, K; ld h, a` (4 B, 15 T,
            // preserves DE) when `DE` and `F` (and `A` for the general case) are dead afterwards.
            if !in_asm
                && let Some(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: SymExpr::Addr(imm),
                }) = inst_of(&lines[i])
                && (*imm & 0x00FF) == 0
                && *imm != 0
                && let Some(add_idx) = next_inst_idx(lines, &kinds, i + 1, fn_e)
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
                let de_f_dead = is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    add_idx + 1,
                    RegSet::r16(Reg16::DE),
                    FlagSet::ALL,
                );
                if de_f_dead {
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
                        changed = true;
                        i = add_idx + 1;
                        continue;
                    }
                    if is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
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
                        changed = true;
                        i = add_idx + 1;
                        continue;
                    }
                }
            }

            out.push(lines[i].clone());
            i += 1;
        }
    }
    (out, changed)
}

/// #627 / #561: Sink leading function-entry `ld a, r; ld (priv_slot), a` parameter spills
/// (`r` in `{B, C, D, E}`) past an immediate early-return guard (`ld a, ...; cmp/test; ret cc`,
/// plus up to 3 post-guard straight-line instructions until `A` and flags are dead) when the
/// guard does not touch any spilled register or private slot.
pub(super) fn sink_entry_param_spills_past_early_return(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> (LineBuffer, bool) {
    if fn_private_ranges.is_empty() {
        return (LineBuffer::from(lines.to_vec()), false);
    }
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
        let Some(priv_ranges) = fn_name.and_then(|f| fn_private_ranges.get(f).map(Vec::as_slice))
        else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };
        let Some(first_i) = next_inst_idx(lines, &kinds, fn_s + 1, fn_e) else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };

        // Collect leading `ld a, r; ld (priv_slot), a` pairs for `r` in `{B, C, D, E}`.
        let mut spills: Vec<(usize, usize, Reg8, u16)> = Vec::new();
        let mut spill_regs = RegSet::NONE;
        let mut spill_addrs: HashSet<u16> = HashSet::new();
        let mut cur = first_i;
        while let Some(ld_idx) = next_inst_idx(lines, &kinds, cur, fn_e) {
            let Some(&LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            }) = inst_of(&lines[ld_idx])
            else {
                break;
            };
            if !is_bcde(r) {
                break;
            }
            let Some(st_idx) = next_inst_idx(lines, &kinds, ld_idx + 1, fn_e) else {
                break;
            };
            let Some(LirInst::StMem8 { addr, src: Reg8::A }) = inst_of(&lines[st_idx]) else {
                break;
            };
            let abs = match (addr, uchiguri_base) {
                (SymExpr::Addr(a), _) => Some(*a),
                (SymExpr::Sym(s), Some(b)) if s == "__aun_ram" => Some(b),
                (SymExpr::SymOffset(s, o), Some(b)) if s == "__aun_ram" && *o >= 0 => {
                    Some(b.wrapping_add(*o as u16))
                }
                (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
                (SymExpr::SymOffset(s, o), None) if s == "__aun_ram" && *o >= 0 => Some(*o as u16),
                _ => None,
            };
            let Some(abs) = abs else {
                break;
            };
            if !priv_ranges.iter().any(|&(s, e)| abs >= s && abs < e) {
                break;
            }
            spills.push((ld_idx, st_idx, r, abs));
            spill_regs |= RegSet::r8(r);
            spill_addrs.insert(abs);
            cur = st_idx + 1;
        }

        if spills.is_empty() {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        }
        let spills_start = spills[0].0;
        let spills_end = spills.last().unwrap().1 + 1;

        let Some(guard_start) = next_inst_idx(lines, &kinds, spills_end, fn_e) else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };
        let first_guard_eff = inst_of(&lines[guard_start]).map(|i| i.effects());
        let first_overwrites_a = first_guard_eff.is_some_and(|e| {
            e.writes.intersects(RegSet::r8(Reg8::A)) && !e.reads.intersects(RegSet::r8(Reg8::A))
        });
        if !first_overwrites_a {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        }

        let mut ret_idx: Option<usize> = None;
        let mut scan = guard_start;
        let mut steps = 0usize;
        let mut guard_ok = true;
        while scan < fn_e && steps < 4 {
            if is_barrier_comment(&lines[scan]) {
                guard_ok = false;
                break;
            }
            match &kinds[scan] {
                RuleKind::EmptyOrComment => {
                    scan += 1;
                    continue;
                }
                RuleKind::Label(_) | RuleKind::Directive => {
                    guard_ok = false;
                    break;
                }
                RuleKind::Inst { .. } => {}
            }
            let Some(inst) = inst_of(&lines[scan]) else {
                guard_ok = false;
                break;
            };
            steps += 1;
            if matches!(inst, LirInst::Ret(Some(_))) {
                ret_idx = Some(scan);
                break;
            }
            let eff = inst.effects();
            if eff.flow != ControlFlow::Next
                || eff.unknown
                || eff.io
                || eff.changes_interrupts
                || eff.writes.intersects(spill_regs)
            {
                guard_ok = false;
                break;
            }
            for mem in eff.memory.iter().flatten() {
                if matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite) {
                    guard_ok = false;
                    break;
                }
                if let MemoryAddress::Fixed(sym) = mem.address {
                    let m_abs = match (sym, uchiguri_base) {
                        (SymExpr::Addr(a), _) => Some(*a),
                        (SymExpr::Sym(s), Some(b)) if s == "__aun_ram" => Some(b),
                        (SymExpr::SymOffset(s, o), Some(b)) if s == "__aun_ram" && *o >= 0 => {
                            Some(b.wrapping_add(*o as u16))
                        }
                        (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
                        (SymExpr::SymOffset(s, o), None) if s == "__aun_ram" && *o >= 0 => {
                            Some(*o as u16)
                        }
                        _ => None,
                    };
                    if m_abs.is_some_and(|a| spill_addrs.contains(&a)) {
                        guard_ok = false;
                        break;
                    }
                }
            }
            if !guard_ok {
                break;
            }
            scan += 1;
        }
        let Some(ret_idx) = (if guard_ok { ret_idx } else { None }) else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut insert_at: Option<usize> = None;
        let mut post = ret_idx + 1;
        let mut post_steps = 0usize;
        while post <= fn_e && post_steps <= 3 {
            if is_dead_at(
                lines,
                &kinds,
                fn_e,
                &label_pos,
                post,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            ) {
                insert_at = Some(post);
                break;
            }
            if post >= fn_e || is_barrier_comment(&lines[post]) {
                break;
            }
            match &kinds[post] {
                RuleKind::EmptyOrComment => {
                    post += 1;
                    continue;
                }
                RuleKind::Label(_) | RuleKind::Directive => break,
                RuleKind::Inst { .. } => {}
            }
            let Some(inst) = inst_of(&lines[post]) else {
                break;
            };
            let eff = inst.effects();
            if eff.flow != ControlFlow::Next
                || eff.unknown
                || eff.io
                || eff.changes_interrupts
                || eff.writes.intersects(spill_regs)
            {
                break;
            }
            let mut touches_slot = false;
            for mem in eff.memory.iter().flatten() {
                if let MemoryAddress::Fixed(sym) = mem.address {
                    let m_abs = match (sym, uchiguri_base) {
                        (SymExpr::Addr(a), _) => Some(*a),
                        (SymExpr::Sym(s), Some(b)) if s == "__aun_ram" => Some(b),
                        (SymExpr::SymOffset(s, o), Some(b)) if s == "__aun_ram" && *o >= 0 => {
                            Some(b.wrapping_add(*o as u16))
                        }
                        (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
                        (SymExpr::SymOffset(s, o), None) if s == "__aun_ram" && *o >= 0 => {
                            Some(*o as u16)
                        }
                        _ => None,
                    };
                    if m_abs.is_some_and(|a| spill_addrs.contains(&a)) {
                        touches_slot = true;
                        break;
                    }
                }
            }
            if touches_slot {
                break;
            }
            post_steps += 1;
            post += 1;
        }

        let Some(insert_at) = insert_at else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };

        changed = true;
        out.extend_from_slice(&lines[fn_s..spills_start]);
        out.extend_from_slice(&lines[spills_end..insert_at]);
        out.extend_from_slice(&lines[spills_start..spills_end]);
        out.extend_from_slice(&lines[insert_at..fn_e]);
    }
    (out, changed)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum StaticCopyKind {
    Byte,
    Word(Reg16),
    Ldir,
}

struct StaticCopyItem {
    start: usize,
    end: usize,
    src_expr: SymExpr,
    dst_expr: SymExpr,
    src_base: WalkBase,
    src_off: i32,
    dst_base: WalkBase,
    dst_off: i32,
    byte_len: u32,
    code_bytes: u32,
    kind: StaticCopyKind,
}

fn line_has_region_marker(line: &LirLine) -> bool {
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

fn next_clean_inst(
    lines: &[LirLine],
    kinds: &[RuleKind],
    mut idx: usize,
    end: usize,
) -> Option<usize> {
    while idx < end {
        if is_barrier_comment(&lines[idx]) || line_has_region_marker(&lines[idx]) {
            return None;
        }
        match &kinds[idx] {
            RuleKind::EmptyOrComment => idx += 1,
            RuleKind::Inst { .. } => return Some(idx),
            RuleKind::Label(_) | RuleKind::Directive => return None,
        }
    }
    None
}

fn parse_static_copy_item(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    fn_e: usize,
) -> Option<StaticCopyItem> {
    if is_barrier_comment(&lines[start]) || line_has_region_marker(&lines[start]) {
        return None;
    }
    match inst_of(&lines[start])? {
        LirInst::LdMem8 {
            dst: Reg8::A,
            addr: src,
        } => {
            let st_idx = next_clean_inst(lines, kinds, start + 1, fn_e)?;
            let LirInst::StMem8 {
                addr: dst,
                src: Reg8::A,
            } = inst_of(&lines[st_idx])?
            else {
                return None;
            };
            let (src_base, src_off) = split_walk_addr(src)?;
            let (dst_base, dst_off) = split_walk_addr(dst)?;
            if src_base == dst_base && src_off == dst_off {
                return None;
            }
            Some(StaticCopyItem {
                start,
                end: st_idx,
                src_expr: src.clone(),
                dst_expr: dst.clone(),
                src_base,
                src_off,
                dst_base,
                dst_off,
                byte_len: 1,
                code_bytes: 6,
                kind: StaticCopyKind::Byte,
            })
        }
        LirInst::Ld16Mem {
            dst: r16,
            addr: src,
        } if matches!(r16, Reg16::HL | Reg16::DE | Reg16::BC) => {
            let st_idx = next_clean_inst(lines, kinds, start + 1, fn_e)?;
            let LirInst::St16Mem {
                addr: dst,
                src: r16_st,
            } = inst_of(&lines[st_idx])?
            else {
                return None;
            };
            if r16_st != r16 {
                return None;
            }
            let (src_base, src_off) = split_walk_addr(src)?;
            let (dst_base, dst_off) = split_walk_addr(dst)?;
            if src_base == dst_base && src_off == dst_off {
                return None;
            }
            Some(StaticCopyItem {
                start,
                end: st_idx,
                src_expr: src.clone(),
                dst_expr: dst.clone(),
                src_base,
                src_off,
                dst_base,
                dst_off,
                byte_len: 2,
                code_bytes: if *r16 == Reg16::HL { 6 } else { 8 },
                kind: StaticCopyKind::Word(*r16),
            })
        }
        LirInst::Ld16Imm { dst, val } if matches!(dst, Reg16::HL | Reg16::DE | Reg16::BC) => {
            let i2 = next_clean_inst(lines, kinds, start + 1, fn_e)?;
            let i3 = next_clean_inst(lines, kinds, i2 + 1, fn_e)?;
            let i4 = next_clean_inst(lines, kinds, i3 + 1, fn_e)?;
            if !matches!(inst_of(&lines[i4]), Some(LirInst::Ldir)) {
                return None;
            }
            let mut hl: Option<&SymExpr> = None;
            let mut de: Option<&SymExpr> = None;
            let mut bc: Option<u16> = None;
            for (r, v) in [
                Some((*dst, val)),
                match inst_of(&lines[i2]) {
                    Some(LirInst::Ld16Imm { dst: d, val: v }) => Some((*d, v)),
                    _ => None,
                },
                match inst_of(&lines[i3]) {
                    Some(LirInst::Ld16Imm { dst: d, val: v }) => Some((*d, v)),
                    _ => None,
                },
            ]
            .into_iter()
            .flatten()
            {
                match r {
                    Reg16::HL if hl.is_none() => hl = Some(v),
                    Reg16::DE if de.is_none() => de = Some(v),
                    Reg16::BC if bc.is_none() => {
                        if let SymExpr::Addr(n) = v
                            && *n > 0
                        {
                            bc = Some(*n);
                        } else {
                            return None;
                        }
                    }
                    _ => return None,
                }
            }
            let (src, dst, count) = (hl?, de?, bc?);
            let (src_base, src_off) = split_walk_addr(src)?;
            let (dst_base, dst_off) = split_walk_addr(dst)?;
            if src_base == dst_base && src_off == dst_off {
                return None;
            }
            Some(StaticCopyItem {
                start,
                end: i4,
                src_expr: src.clone(),
                dst_expr: dst.clone(),
                src_base,
                src_off,
                dst_base,
                dst_off,
                byte_len: u32::from(count),
                code_bytes: 11,
                kind: StaticCopyKind::Ldir,
            })
        }
        _ => None,
    }
}

/// #636: Coalesce contiguous static-to-static field copies (`ld a,(S+i); ld (D+i),a`,
/// `ld hl,(S+i); ld (D+i),hl`, and adjacent `ldir` blocks) whose `(src, dst)` addresses advance
/// monotonically by the same delta:
/// - `>= 3` bytes in `goal = "size"` (or `>= 5` bytes in `goal = "speed"`) -> single
///   `ld hl, S; ld de, D; ld bc, N; ldir` (11 B) when `BC`/`DE`/`HL` (and `A` if written) are
///   free, flags `H|PV|N` are dead (or run ends with `ldir`), `!no_bc_fns`, and ranges do not
///   overlap.
/// - Adjacent 1-byte pairs (`ld a,(S); ld (D),a; ld a,(S+1); ld (D+1),a`) not folded into `ldir`
///   -> `ld hl, (S); ld (D), hl` (12 B -> 6 B, 52 T -> 32 T) when `A` and `HL` are dead after.
pub(super) fn coalesce_static_field_copies(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
    size_mode: bool,
) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let ldir_min_bytes: u32 = if size_mode { 3 } else { 5 };

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => Some(lbl.strip_suffix("__ix").unwrap_or(lbl.as_str())),
            _ => None,
        };
        let forbid_bc = fn_name.is_some_and(|f| no_bc_fns.contains(f));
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
            let Some(first) = parse_static_copy_item(lines, &kinds, i, fn_e) else {
                out.push(lines[i].clone());
                i += 1;
                continue;
            };

            let mut run = vec![first];
            let mut total_bytes = run[0].byte_len;
            let mut orig_code_bytes = run[0].code_bytes;
            loop {
                let prev_end = run.last().unwrap().end;
                let Some(next_start) = next_clean_inst(lines, &kinds, prev_end + 1, fn_e) else {
                    break;
                };
                let Some(next_item) = parse_static_copy_item(lines, &kinds, next_start, fn_e)
                else {
                    break;
                };
                let f = &run[0];
                let expected_src = i64::from(f.src_off) + i64::from(total_bytes);
                let expected_dst = i64::from(f.dst_off) + i64::from(total_bytes);
                if next_item.src_base == f.src_base
                    && next_item.dst_base == f.dst_base
                    && i64::from(next_item.src_off) == expected_src
                    && i64::from(next_item.dst_off) == expected_dst
                {
                    total_bytes += next_item.byte_len;
                    orig_code_bytes += next_item.code_bytes;
                    run.push(next_item);
                } else {
                    break;
                }
            }

            if run.len() < 2 {
                let end = run[0].end;
                out.extend_from_slice(&lines[i..=end]);
                i = end + 1;
                continue;
            }

            let run_end = run.last().unwrap().end;
            let after = run_end + 1;
            let f = &run[0];
            let overlaps = f.src_base == f.dst_base && {
                let s0 = i64::from(f.src_off);
                let s1 = s0 + i64::from(total_bytes);
                let d0 = i64::from(f.dst_off);
                let d1 = d0 + i64::from(total_bytes);
                s0 < d1 && d0 < s1
            };

            if !overlaps
                && !forbid_bc
                && total_bytes >= ldir_min_bytes
                && orig_code_bytes > 11
                && let Ok(len_u16) = u16::try_from(total_bytes)
            {
                let ends_with_ldir = run.last().unwrap().kind == StaticCopyKind::Ldir;
                let mut req_regs = if ends_with_ldir {
                    RegSet::NONE
                } else {
                    RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::BC)
                };
                if run.iter().any(|it| it.kind == StaticCopyKind::Byte) {
                    req_regs |= RegSet::r8(Reg8::A);
                }
                let req_flags = if ends_with_ldir {
                    FlagSet::NONE
                } else {
                    FlagSet::H | FlagSet::PV | FlagSet::N
                };
                if is_dead_at(lines, &kinds, fn_e, &label_pos, after, req_regs, req_flags) {
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: f.src_expr.clone(),
                    }));
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: f.dst_expr.clone(),
                    }));
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::BC,
                        val: SymExpr::Addr(len_u16),
                    }));
                    out.push(LirLine::from(LirInst::Ldir));
                    changed = true;
                    i = after;
                    continue;
                }
            }

            // Fallback: coalesce adjacent 1-byte static copies into 16-bit `ld hl, (S); ld (D), hl`.
            let mut k = 0usize;
            while k < run.len() {
                if k + 1 < run.len()
                    && run[k].kind == StaticCopyKind::Byte
                    && run[k + 1].kind == StaticCopyKind::Byte
                {
                    let a = &run[k];
                    let b = &run[k + 1];
                    let pair_overlaps = a.src_base == a.dst_base && {
                        let s0 = i64::from(a.src_off);
                        let d0 = i64::from(a.dst_off);
                        s0 < d0 + 2 && d0 < s0 + 2
                    };
                    let pair_after = b.end + 1;
                    let req = RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL);
                    if !pair_overlaps
                        && is_dead_at(
                            lines,
                            &kinds,
                            fn_e,
                            &label_pos,
                            pair_after,
                            req,
                            FlagSet::NONE,
                        )
                    {
                        out.push(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr: a.src_expr.clone(),
                        }));
                        out.push(LirLine::from(LirInst::St16Mem {
                            addr: a.dst_expr.clone(),
                            src: Reg16::HL,
                        }));
                        changed = true;
                        k += 2;
                        continue;
                    }
                }
                let item = &run[k];
                let slice_end = if k + 1 < run.len() {
                    run[k + 1].start
                } else {
                    after
                };
                out.extend_from_slice(&lines[item.start..slice_end]);
                k += 1;
            }
            i = after;
        }
    }
    (out, changed)
}

#[derive(Clone)]
struct IndexedCopyItem {
    end: usize,
    src_reg: IndexReg,
    src_off: i8,
    dst_reg: IndexReg,
    dst_off: i8,
    byte_len: u32,
    code_bytes: u32,
    written_regs: RegSet,
}

fn idx_to_reg16(reg: IndexReg) -> Reg16 {
    match reg {
        IndexReg::IX => Reg16::IX,
        IndexReg::IY => Reg16::IY,
    }
}

/// Parses a single 1-, 2-, or 4-byte indexed-to-indexed copy starting at `start`:
/// `k` loads `ld r_j, (src_reg + s_j)` into distinct 8-bit registers followed immediately by
/// `k` stores `ld (dst_reg + d_j), r_j` covering contiguous `[min_s..min_s+k)` -> `[min_d..min_d+k)`.
fn parse_indexed_copy_item(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    fn_e: usize,
) -> Option<IndexedCopyItem> {
    if is_barrier_comment(&lines[start]) || line_has_region_marker(&lines[start]) {
        return None;
    }
    let LirInst::Ld8 {
        dst: r0,
        src: Op8::Indexed(src_reg, s0),
    } = inst_of(&lines[start])?
    else {
        return None;
    };
    let src_reg = *src_reg;
    let mut loads: Vec<(Reg8, i8)> = vec![(*r0, *s0)];
    let mut loaded_set = RegSet::r8(*r0);
    let mut cur = start;

    let first_store = loop {
        let nxt = next_clean_inst(lines, kinds, cur + 1, fn_e)?;
        match inst_of(&lines[nxt])? {
            LirInst::Ld8 {
                dst,
                src: Op8::Indexed(reg, disp),
            } if *reg == src_reg && loads.len() < 4 && !loaded_set.intersects(RegSet::r8(*dst)) => {
                loads.push((*dst, *disp));
                loaded_set |= RegSet::r8(*dst);
                cur = nxt;
            }
            LirInst::LdInd8 { .. } => break nxt,
            _ => return None,
        }
    };

    let k = loads.len();
    if !matches!(k, 1 | 2 | 4) {
        return None;
    }

    let LirInst::LdInd8 {
        reg: dst_reg,
        disp: d0,
        src: Op8::Reg(sr0),
    } = inst_of(&lines[first_store])?
    else {
        return None;
    };
    let dst_reg = *dst_reg;
    let mut stores: Vec<(Reg8, i8)> = vec![(*sr0, *d0)];
    let mut end = first_store;
    for _ in 1..k {
        let nxt = next_clean_inst(lines, kinds, end + 1, fn_e)?;
        let LirInst::LdInd8 {
            reg,
            disp,
            src: Op8::Reg(sr),
        } = inst_of(&lines[nxt])?
        else {
            return None;
        };
        if *reg != dst_reg {
            return None;
        }
        stores.push((*sr, *disp));
        end = nxt;
    }

    let min_s = loads.iter().map(|&(_, d)| d).min()?;
    let min_d = stores.iter().map(|&(_, d)| d).min()?;
    for off in 0..(k as i32) {
        let want_s = i32::from(min_s) + off;
        let want_d = i32::from(min_d) + off;
        let load_r = loads
            .iter()
            .find_map(|&(r, s)| (i32::from(s) == want_s).then_some(r))?;
        let store_r = stores
            .iter()
            .find_map(|&(r, d)| (i32::from(d) == want_d).then_some(r))?;
        if load_r != store_r {
            return None;
        }
    }

    if src_reg == dst_reg && min_s == min_d {
        return None;
    }

    Some(IndexedCopyItem {
        end,
        src_reg,
        src_off: min_s,
        dst_reg,
        dst_off: min_d,
        byte_len: k as u32,
        code_bytes: (k as u32) * 6,
        written_regs: loaded_set,
    })
}

/// Builds `HL = src_reg + src_off`, `DE = dst_reg + dst_off`, `BC = len`, `ldir`
/// (saving/restoring `DE` and/or `BC` around the sequence when live), returning
/// `(insts, code_bytes, uses_add16)`.
fn build_indexed_ldir_seq(
    src_reg: IndexReg,
    src_off: i8,
    dst_reg: IndexReg,
    dst_off: i8,
    len: u16,
    bc_live: bool,
    de_live: bool,
) -> (Vec<LirInst>, u32, bool) {
    let src_r16 = idx_to_reg16(src_reg);
    let dst_r16 = idx_to_reg16(dst_reg);
    let src_small = (-4..=4).contains(&src_off);
    let dst_small = (-4..=4).contains(&dst_off);
    let uses_add16 = !src_small || !dst_small;
    let mut seq: Vec<LirInst> = Vec::with_capacity(16);
    let mut bytes: u32 = 0;

    let push_inc_dec = |seq: &mut Vec<LirInst>, bytes: &mut u32, r: Reg16, off: i8| {
        let count = off.unsigned_abs();
        for _ in 0..count {
            seq.push(if off > 0 {
                LirInst::Inc16(r)
            } else {
                LirInst::Dec16(r)
            });
            *bytes += 1;
        }
    };

    if de_live {
        seq.push(LirInst::Push(Reg16::DE));
        bytes += 1;
    }

    let mut bc_pushed = false;
    if src_small && dst_small {
        seq.push(LirInst::Push(src_r16));
        seq.push(LirInst::Pop(Reg16::HL));
        bytes += 3;
        push_inc_dec(&mut seq, &mut bytes, Reg16::HL, src_off);
        seq.push(LirInst::Push(dst_r16));
        seq.push(LirInst::Pop(Reg16::DE));
        bytes += 3;
        push_inc_dec(&mut seq, &mut bytes, Reg16::DE, dst_off);
    } else if !src_small && dst_small {
        seq.push(LirInst::Push(src_r16));
        seq.push(LirInst::Pop(Reg16::HL));
        seq.push(LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Addr(src_off as i16 as u16),
        });
        seq.push(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::DE,
        });
        bytes += 7;
        seq.push(LirInst::Push(dst_r16));
        seq.push(LirInst::Pop(Reg16::DE));
        bytes += 3;
        push_inc_dec(&mut seq, &mut bytes, Reg16::DE, dst_off);
    } else if src_small && !dst_small {
        seq.push(LirInst::Push(dst_r16));
        seq.push(LirInst::Pop(Reg16::HL));
        seq.push(LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Addr(dst_off as i16 as u16),
        });
        seq.push(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::DE,
        });
        seq.push(LirInst::ExDeHl);
        bytes += 8;
        seq.push(LirInst::Push(src_r16));
        seq.push(LirInst::Pop(Reg16::HL));
        bytes += 3;
        push_inc_dec(&mut seq, &mut bytes, Reg16::HL, src_off);
    } else {
        seq.push(LirInst::Push(dst_r16));
        seq.push(LirInst::Pop(Reg16::HL));
        seq.push(LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: SymExpr::Addr(dst_off as i16 as u16),
        });
        seq.push(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::DE,
        });
        seq.push(LirInst::ExDeHl);
        bytes += 8;
        seq.push(LirInst::Push(src_r16));
        seq.push(LirInst::Pop(Reg16::HL));
        bytes += 3;
        if bc_live {
            seq.push(LirInst::Push(Reg16::BC));
            bytes += 1;
            bc_pushed = true;
        }
        seq.push(LirInst::Ld16Imm {
            dst: Reg16::BC,
            val: SymExpr::Addr(src_off as i16 as u16),
        });
        seq.push(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::BC,
        });
        bytes += 4;
    }

    if bc_live && !bc_pushed {
        seq.push(LirInst::Push(Reg16::BC));
        bytes += 1;
        bc_pushed = true;
    }
    seq.push(LirInst::Ld16Imm {
        dst: Reg16::BC,
        val: SymExpr::Addr(len),
    });
    seq.push(LirInst::Ldir);
    bytes += 5;
    if bc_pushed {
        seq.push(LirInst::Pop(Reg16::BC));
        bytes += 1;
    }
    if de_live {
        seq.push(LirInst::Pop(Reg16::DE));
        bytes += 1;
    }
    (seq, bytes, uses_add16)
}

/// #644: Coalesce contiguous indexed-to-indexed struct field copies (`(iy+s..)` -> `(ix+d..)`,
/// `(ix+s..)` -> `(iy+d..)`, or non-overlapping same-register `(ix+s..)` -> `(ix+d..)`) into a
/// single `ldir` (`push src; pop hl; push dst; pop de; [inc/add]; [push bc]; ld bc, N; ldir;
/// [pop bc]`) when copying `>= 6` contiguous bytes (`>= 3` in `goal = "size"`) and the `ldir`
/// sequence is strictly smaller than the original indexed copies.
pub(super) fn coalesce_indexed_field_copies(
    lines: &[LirLine],
    no_bc_fns: &HashSet<String>,
    size_mode: bool,
) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let ldir_min_bytes: u32 = if size_mode { 3 } else { 6 };

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => Some(lbl.strip_suffix("__ix").unwrap_or(lbl.as_str())),
            _ => None,
        };
        let forbid_bc = fn_name.is_some_and(|f| no_bc_fns.contains(f));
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
            let Some(first) = parse_indexed_copy_item(lines, &kinds, i, fn_e) else {
                out.push(lines[i].clone());
                i += 1;
                continue;
            };

            let mut run = vec![first];
            let mut total_bytes = run[0].byte_len;
            loop {
                let prev_end = run.last().unwrap().end;
                let Some(next_start) = next_clean_inst(lines, &kinds, prev_end + 1, fn_e) else {
                    break;
                };
                let Some(next_item) = parse_indexed_copy_item(lines, &kinds, next_start, fn_e)
                else {
                    break;
                };
                let f = &run[0];
                let expected_src = i32::from(f.src_off) + total_bytes as i32;
                let expected_dst = i32::from(f.dst_off) + total_bytes as i32;
                if next_item.src_reg == f.src_reg
                    && next_item.dst_reg == f.dst_reg
                    && i32::from(next_item.src_off) == expected_src
                    && i32::from(next_item.dst_off) == expected_dst
                {
                    total_bytes += next_item.byte_len;
                    run.push(next_item);
                } else {
                    break;
                }
            }

            // Try the longest valid prefix of `run` (e.g. if the final field copy leaves its
            // loaded register live for a subsequent return or computation).
            let mut emitted_prefix: Option<(Vec<LirInst>, usize)> = None;
            let f = &run[0];
            for prefix_len in (2..=run.len()).rev() {
                let slice = &run[..prefix_len];
                let pref_bytes: u32 = slice.iter().map(|it| it.byte_len).sum();
                if pref_bytes < ldir_min_bytes {
                    break;
                }
                let Ok(len_u16) = u16::try_from(pref_bytes) else {
                    continue;
                };
                if f.src_reg == f.dst_reg {
                    let s0 = i32::from(f.src_off);
                    let s1 = s0 + pref_bytes as i32;
                    let d0 = i32::from(f.dst_off);
                    let d1 = d0 + pref_bytes as i32;
                    if s0 < d1 && d0 < s1 {
                        continue;
                    }
                }
                let after = slice.last().unwrap().end + 1;
                let written_regs = slice
                    .iter()
                    .fold(RegSet::NONE, |acc, it| acc | it.written_regs);
                let orig_code_bytes: u32 = slice.iter().map(|it| it.code_bytes).sum();
                let bc_live = forbid_bc
                    || !is_dead_at(
                        lines,
                        &kinds,
                        fn_e,
                        &label_pos,
                        after,
                        RegSet::r16(Reg16::BC),
                        FlagSet::NONE,
                    );
                let de_live = !is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    after,
                    RegSet::r16(Reg16::DE),
                    FlagSet::NONE,
                );
                let (seq, new_code_bytes, uses_add16) = build_indexed_ldir_seq(
                    f.src_reg, f.src_off, f.dst_reg, f.dst_off, len_u16, bc_live, de_live,
                );
                if new_code_bytes >= orig_code_bytes {
                    continue;
                }
                let req_regs = RegSet::r16(Reg16::HL) | written_regs;
                let req_flags = if uses_add16 {
                    FlagSet::H | FlagSet::PV | FlagSet::N | FlagSet::C
                } else {
                    FlagSet::H | FlagSet::PV | FlagSet::N
                };
                if is_dead_at(lines, &kinds, fn_e, &label_pos, after, req_regs, req_flags) {
                    emitted_prefix = Some((seq, after));
                    break;
                }
            }

            if let Some((seq, after)) = emitted_prefix {
                for inst in seq {
                    out.push(LirLine::from(inst));
                }
                changed = true;
                i = after;
            } else {
                let end = run[0].end;
                out.extend_from_slice(&lines[i..=end]);
                i = end + 1;
            }
        }
    }
    (out, changed)
}

/// #640: Rewrite memory read-modify-write `inc/dec` sequences to `inc/dec (hl)` using full CFG
/// liveness (`is_dead_at`, supporting loops, conditional branches, `@uses=`, and `@live=`):
/// - Form 1 (indirect): `ld a, (hl); inc/dec a; ld (hl), a` -> `inc/dec (hl)` (3 B / 18 T -> 1 B / 11 T)
///   when `A` is dead afterward (`inc/dec (hl)` sets the exact same flags as `inc/dec a`).
/// - Form 2 (direct): `ld a, (addr); inc/dec a; ld (addr), a` -> `ld hl, addr; inc/dec (hl)`
///   (7 B / 30 T -> 4 B / 21 T) when both `A` and `HL` are dead afterward.
pub(super) fn fold_mem_inc_dec_to_hl(lines: &[LirLine]) -> (LineBuffer, bool) {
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
            if in_asm
                || in_volatile
                || is_barrier_comment(&lines[i])
                || line_has_region_marker(&lines[i])
            {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            // Form 1: `ld a, (hl); inc/dec a; ld (hl), a` -> `inc/dec (hl)` (plus `ld a, (hl)` if A is live).
            if matches!(
                inst_of(&lines[i]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            ) && let Some(i1) = next_clean_inst(lines, &kinds, i + 1, fn_e)
                && let Some(is_inc) = match inst_of(&lines[i1]) {
                    Some(LirInst::Inc8(Op8::Reg(Reg8::A))) => Some(true),
                    Some(LirInst::Dec8(Op8::Reg(Reg8::A))) => Some(false),
                    _ => None,
                }
                && let Some(i2) = next_clean_inst(lines, &kinds, i1 + 1, fn_e)
                && matches!(
                    inst_of(&lines[i2]),
                    Some(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A)
                    })
                )
            {
                let a_dead = is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i2 + 1,
                    RegSet::r8(Reg8::A),
                    FlagSet::NONE,
                );
                out.push(LirLine::from(if is_inc {
                    LirInst::Inc8(Op8::HlInd)
                } else {
                    LirInst::Dec8(Op8::HlInd)
                }));
                if !a_dead {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::HlInd,
                    }));
                }
                changed = true;
                i = i2 + 1;
                continue;
            }

            // Form 2: `ld a, (addr); inc/dec a; ld (addr), a` -> `ld hl, addr; inc/dec (hl)`
            if let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[i])
                && let Some(i1) = next_clean_inst(lines, &kinds, i + 1, fn_e)
                && let Some(is_inc) = match inst_of(&lines[i1]) {
                    Some(LirInst::Inc8(Op8::Reg(Reg8::A))) => Some(true),
                    Some(LirInst::Dec8(Op8::Reg(Reg8::A))) => Some(false),
                    _ => None,
                }
                && let Some(i2) = next_clean_inst(lines, &kinds, i1 + 1, fn_e)
                && let Some(LirInst::StMem8 {
                    addr: addr2,
                    src: Reg8::A,
                }) = inst_of(&lines[i2])
                && addr2 == addr
                && is_dead_at(
                    lines,
                    &kinds,
                    fn_e,
                    &label_pos,
                    i2 + 1,
                    RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL),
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
                changed = true;
                i = i2 + 1;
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

    fn run_ext(asm: &str, no_bc: &[&str]) -> (String, bool) {
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
        let no_bc_set: HashSet<String> = no_bc.iter().map(|s| (*s).to_string()).collect();
        let (out, changed) = eliminate_push_pop_af_via_hl_or_reg(&lines, &no_bc_set);
        let text = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        (text, changed)
    }

    #[test]
    fn issue622_fuses_push_pop_af_with_free_scratch_reg_in_s5b_tele_step() {
        // Exact `s5b_tele_step_bb9` (`#[bits]` update) cited in #622 follow-up:
        // with D free, saves 2 B / 21 T.
        let asm = "\
s5b_tele_step:
    or 0x08
    push af
    ld a, e
    and 0x07
    ld e, a
    pop af
    or e
    ld (ix + 4), a
    ret ; @live=-
";
        let (got, changed) = run_ext(asm, &[]);
        assert!(changed);
        assert!(
            got.contains(
                "or 0x08\n    ld d, a\n    ld a, e\n    and 0x07\n    or d\n    ld (ix + 4), a"
            ),
            "issue #622 s5b_tele_step_bb9: expected free D scratch fusion:\n{got}"
        );
        assert!(!got.contains("push af") && !got.contains("pop af"));

        // Soundness: if E is live after `or e` (`@live=e`), MUST NOT drop `ld e, a`!
        let e_live = asm.replace("@live=-", "@live=e");
        let (got_el, changed_el) = run_ext(&e_live, &[]);
        assert!(changed_el);
        assert!(
            got_el
                .contains("ld d, a\n    ld a, e\n    and 0x07\n    ld e, a\n    ld a, d\n    or e"),
            "issue #622 soundness: live E must keep ld e, a and use Tier 3b:\n{got_el}"
        );

        // Soundness: non-commutative `sub e` must NOT fuse to `sub d`!
        let non_comm = asm.replace("    or e\n", "    sub e\n");
        let (got_nc, changed_nc) = run_ext(&non_comm, &[]);
        assert!(changed_nc);
        assert!(
            got_nc.contains("ld d, a") && got_nc.contains("ld a, d\n    sub e"),
            "issue #622 soundness: non-commutative sub must not swap operands:\n{got_nc}"
        );

        // Soundness: if flags are live after `pop af` (`jr z` before `or e`), MUST NOT touch.
        let flags_live = "\
flag_keep:
    or 0x08
    push af
    ld a, e
    and 0x07
    ld e, a
    pop af
    jr z, flag_keep_done
    ld (ix + 4), a
flag_keep_done:
    ret ; @live=-
";
        let (_, changed_fl) = run_ext(flags_live, &[]);
        assert!(!changed_fl);
    }

    #[test]
    fn issue622_eliminates_push_pop_af_around_ram_arg_loads_via_hl_even_when_unsinkable() {
        // Unsinkable A (arrives from earlier block / call or from `c` which M overwrites):
        // HL is dead at call -> rewrites to `ld hl, __aun_ram + 730; ld c, (hl)` (-2 B / -21 T)!
        let asm = "\
call_site:
    ld a, c
    push af
    ld a, (__aun_ram + 730)
    ld c, a
    ld a, (__aun_ram + 732)
    ld d, a
    pop af
    call draw_fn ; @uses=a,c,d
    ret ; @live=-
";
        let (got, changed) = run_ext(asm, &[]);
        assert!(changed);
        assert!(
            got.contains(
                "ld a, c\n    ld hl, __aun_ram + 730\n    ld c, (hl)\n    inc hl\n    inc hl\n    ld d, (hl)\n    call draw_fn"
            ),
            "issue #622 Tier 2: expected HL-indirect rewrite dropping push/pop af:\n{got}"
        );

        // Even when flags ARE live after `pop af`, Tier 2 (`ld hl; ld c, (hl)`) preserves flags!
        let flags_live = "\
call_flags:
    or a
    push af
    ld a, (__aun_ram + 730)
    ld c, a
    pop af
    ret z ; @live=c
    ret ; @live=a,c
";
        let (got_fl, changed_fl) = run_ext(flags_live, &[]);
        assert!(changed_fl);
        assert!(
            got_fl.contains("or a\n    ld hl, __aun_ram + 730\n    ld c, (hl)\n    ret z"),
            "issue #622 Tier 2: HL-indirect load preserves flags across push/pop af:\n{got_fl}"
        );

        // Soundness: if HL is live at call (`@uses=a,c,d,h,l`), Tier 2 must NOT clobber HL;
        // Tier 3 uses free B (unless in `no_bc_fns`, in which case it stays untouched).
        let hl_live = asm.replace("@uses=a,c,d", "@uses=a,c,d,h,l");
        let (got_no_bc, changed_no_bc) = run_ext(&hl_live, &["call_site"]);
        // E is still free and dead at `@uses=a,c,d,h,l` -> uses E.
        assert!(changed_no_bc);
        assert!(
            got_no_bc.contains("ld e, a") && got_no_bc.contains("ld a, e"),
            "issue #622 Tier 3b: expected free E when HL live and BC forbidden:\n{got_no_bc}"
        );
        // When ALL of A,B,C,D,E,H,L are live at call, MUST leave push/pop af untouched.
        let all_live = asm.replace("@uses=a,c,d", "@uses=a,b,c,d,e,h,l");
        let (_, changed_all) = run_ext(&all_live, &[]);
        assert!(!changed_all);
    }

    #[test]
    fn issue627_sinks_entry_param_spills_past_early_return_guard_soundly() {
        let asm = "\
__aun_ram = 0xC000
guarded_fn:
    ld a, b
    ld (__aun_ram + 10), a
    ld a, d
    ld (__aun_ram + 11), a
    ld a, (ix + 0)
    cp 0x0A
    ret nc ; @live=-
    inc a
    ld (ix + 0), a
    call side_effect ; @uses=-
    ld a, (__aun_ram + 10)
    ld b, a
    ld a, (__aun_ram + 11)
    add a, b
    ret ; @live=a
";
        let mut priv_r = HashMap::new();
        priv_r.insert("guarded_fn".to_string(), vec![(0xC00A, 0xC00C)]);
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = sink_entry_param_spills_past_early_return(&lines, &priv_r);
        assert!(changed);
        let got = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        let fn_pos = got.find("guarded_fn:").unwrap();
        let ret_pos = got.find("ret nc").unwrap();
        assert!(
            !got[fn_pos..ret_pos].contains("__aun_ram"),
            "issue #627: entry spills must be sunk past early-return guard:\n{got}"
        );
        assert!(
            got.contains("ld (ix + 0), a\n    ld a, b\n    ld (__aun_ram + 10), a"),
            "issue #627: expected spills placed once A is dead after guard:\n{got}"
        );

        // Soundness: if guard modifies a spilled reg (`ld b, 0` before `ret nc`), MUST NOT sink.
        let clob_b = asm.replace("    cp 0x0A", "    ld b, 0x00\n    cp 0x0A");
        let lines_cb =
            LirLine::parse_legacy_lines(&clob_b.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_cb) = sink_entry_param_spills_past_early_return(&lines_cb, &priv_r);
        assert!(!changed_cb);
    }

    #[test]
    fn issue622_post_dse_hl_indirect_preserves_feeding_ram_store() {
        // Regression test: Tier 2 HL-indirect rewrite must run AFTER dead_store DSE so the
        // feeding `ld (__aun_ram + 5), a` store is never misclassified as dead.
        let asm = "\
__aun_ram = 0xC000
sum4:
    ld a, (0x1000)
    ld (__aun_ram + 5), a
    ld a, (0x1001)
    push af
    ld a, (__aun_ram + 5)
    ld d, a
    pop af
    add a, d
    ret ; @live=a
";
        let mut priv_r = HashMap::new();
        priv_r.insert("sum4".to_string(), vec![(0xC005, 0xC006)]);
        let opt =
            crate::peephole::optimize_asm_full(asm, &priv_r, &HashMap::new(), &HashSet::new());
        assert!(
            opt.contains("ld (__aun_ram + 5), a") || !opt.contains("__aun_ram + 5"),
            "issue #622 soundness: must never read __aun_ram + 5 without its feeding store:\n{opt}"
        );
    }

    #[test]
    fn issue636_coalesces_static_field_copies_to_ldir_and_16bit_pairs_with_guards() {
        let run = |asm: &str, no_bc: &[&str], size_mode: bool| -> (String, bool) {
            let lines =
                LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
            let no_bc_set: HashSet<String> = no_bc.iter().map(|s| (*s).to_string()).collect();
            let (out, changed) = coalesce_static_field_copies(&lines, &no_bc_set, size_mode);
            (
                out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n"),
                changed,
            )
        };

        // All 4 runs from `sys_stage_end_impl_bb4` in #636 (131 B -> 4 * 11 B = 44 B in size mode):
        let bbb88_runs = "\
sys_stage_end:
    ld a, (0xEC89)
    ld (0xF355), a
    ld hl, (0xEC8A)
    ld (0xF356), hl
    ld hl, (0xEC8C)
    ld (0xF358), hl
    ld a, (0xECA6)
    ld (0xF35A), a
    ld a, (0xECA7)
    ld (0xF35B), a
    ld a, (0xECA8)
    ld (0xF35C), a
    ld a, (0xECA9)
    ld (0xF35D), a
    ld hl, (0xF01E)
    ld (0xF360), hl
    ld a, (0xF020)
    ld (0xF362), a
    ld a, (0xF021)
    ld (0xF363), a
    ld a, (0xF022)
    ld (0xF364), a
    ld a, (0xF023)
    ld (0xF365), a
    ld a, (0xF024)
    ld (0xF366), a
    ld a, (0xF025)
    ld (0xF367), a
    ld a, (0xF026)
    ld (0xF368), a
    ld a, (0xF02E)
    ld (0xF369), a
    ld a, (0xF02F)
    ld (0xF36A), a
    ld a, (0xF030)
    ld (0xF36B), a
    ld a, (0xF031)
    ld (0xF36C), a
    ld a, (0xF032)
    ld (0xF36D), a
    ld hl, 0xF033
    ld de, 0xF36E
    ld bc, 0x0005
    ldir
    ret ; @live=-
";
        let (got_sz, ch_sz) = run(bbb88_runs, &[], true);
        assert!(ch_sz);
        assert_eq!(
            got_sz.matches("ldir").count(),
            4,
            "expected 4 ldirs:\n{got_sz}"
        );
        assert!(
            got_sz.contains("ld hl, 0xEC89\n    ld de, 0xF355\n    ld bc, 0x0005\n    ldir")
                && got_sz.contains("ld hl, 0xECA6\n    ld de, 0xF35A\n    ld bc, 0x0004\n    ldir")
                && got_sz.contains("ld hl, 0xF01E\n    ld de, 0xF360\n    ld bc, 0x0009\n    ldir")
                && got_sz.contains("ld hl, 0xF02E\n    ld de, 0xF369\n    ld bc, 0x000A\n    ldir"),
            "issue #636: expected all 4 runs coalesced into single ldirs:\n{got_sz}"
        );

        // Speed mode: 4-byte run uses 2x 16-bit `ld hl` (64 T) instead of `ldir` (109 T),
        // while 5+/9/10-byte runs use `ldir`.
        let (got_sp, ch_sp) = run(bbb88_runs, &[], false);
        assert!(ch_sp);
        assert_eq!(got_sp.matches("ldir").count(), 3, "speed mode:\n{got_sp}");
        assert!(
            got_sp.contains(
                "ld hl, (0xECA6)\n    ld (0xF35A), hl\n    ld hl, (0xECA8)\n    ld (0xF35C), hl"
            ),
            "issue #636 speed mode: 4-byte run should coalesce into 2x 16-bit pairs:\n{got_sp}"
        );

        // 2-byte run coalesces into `ld hl, (S); ld (D), hl` even in `no_bc_fns`.
        let pair_asm = "\
copy2:
    ld a, (0xC100)
    ld (0xC200), a
    ld a, (0xC101)
    ld (0xC201), a
    ret ; @live=-
";
        let (got_p, ch_p) = run(pair_asm, &["copy2"], true);
        assert!(ch_p);
        assert!(
            got_p.contains("ld hl, (0xC100)\n    ld (0xC200), hl") && !got_p.contains("ld a,"),
            "issue #636: 2-byte pair should become ld hl,(S); ld (D),hl:\n{got_p}"
        );

        // Soundness 1: overlapping forward copy (`0xC100..0xC103 -> 0xC101..0xC104`) MUST NOT coalesce.
        let overlap_asm = "\
ovl_fn:
    ld a, (0xC100)
    ld (0xC101), a
    ld a, (0xC101)
    ld (0xC102), a
    ld a, (0xC102)
    ld (0xC103), a
    ret ; @live=-
";
        let (_, ch_ov) = run(overlap_asm, &[], true);
        assert!(
            !ch_ov,
            "issue #636 soundness: overlapping range must not coalesce"
        );

        // Soundness 2: live BC blocks `ldir`, falls back to 16-bit pairs.
        let bc_live_asm = "\
bc_live:
    ld a, (0xC100)
    ld (0xC200), a
    ld a, (0xC101)
    ld (0xC201), a
    ld a, (0xC102)
    ld (0xC202), a
    ld (0xC300), bc
    ret ; @live=-
";
        let (got_bc, _) = run(bc_live_asm, &[], true);
        assert!(
            !got_bc.contains("ldir"),
            "live BC must block ldir:\n{got_bc}"
        );
        assert!(
            got_bc.contains("ld hl, (0xC100)\n    ld (0xC200), hl"),
            "live BC should still allow 16-bit pair fallback:\n{got_bc}"
        );

        // Soundness 3: live A after byte run blocks BOTH `ldir` and `ld hl` on final byte.
        let a_live_asm = "\
a_live:
    ld a, (0xC100)
    ld (0xC200), a
    ld a, (0xC101)
    ld (0xC201), a
    ret ; @live=a
";
        let (_, ch_al) = run(a_live_asm, &[], true);
        assert!(!ch_al, "live A must block coalescing byte copies");
    }

    #[test]
    fn issue636_e2e_minimal_repro_coalesces_to_single_9byte_ldir() {
        let src = r#"
            target repro : z80 {
                space Rom : code @ 0x0000..0x7FFF;
                space Ram : ram  @ 0xC000..0xFFFF;
            }
            struct Src { a: u8, b: u8, c: u8, d: u8, e: [u8; 5] }
            struct Dst { a: u8, b: u8, c: u8, d: u8, e: [u8; 5] }
            static mut S: Src @ 0xC100;
            static mut D: Dst @ 0xC200;

            #[inline(never)]
            pub fn copy_fields() {
                D.a = S.a;
                D.b = S.b;
                D.c = S.c;
                D.d = S.d;
                D.e = S.e;
            }

            pub fn main() {
                S.a = 1u8;
                S.b = 2u8;
                S.c = 3u8;
                S.d = 4u8;
                S.e[0] = 5u8;
                S.e[1] = 6u8;
                S.e[2] = 7u8;
                S.e[3] = 8u8;
                S.e[4] = 9u8;
                copy_fields();
            }
        "#;
        let mut prog = aun_front::compile_str(0, src).expect("front #636");
        prog.opt_goal = aun_ir::OptGoal::Size;
        let opts = crate::CompileOptions {
            release: true,
            ..Default::default()
        };
        let out = crate::compile_z80_with_options(&prog, &[], opts).expect("compile_z80 #636");
        let asm = &out.asm_listing;
        let fn_start = asm.find("copy_fields:").expect("copy_fields label");
        let fn_rest = &asm[fn_start..];
        let fn_end = fn_rest.find("\n    ret").map_or(fn_rest.len(), |p| p + 8);
        let body = &fn_rest[..fn_end];
        assert!(
            body.contains("ld hl, 0xC100")
                && body.contains("ld de, 0xC200")
                && body.contains("ld bc, 0x0009")
                && body.contains("ldir")
                && !body.contains("ld a,"),
            "issue #636 E2E: expected single 9-byte ldir in copy_fields:\n{body}"
        );
    }

    #[test]
    fn issue640_folds_indirect_and_direct_mem_inc_dec_to_hl_with_cfg_liveness() {
        let run_fold = |asm: &str| -> (String, bool) {
            let lines =
                LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
            let (out, changed) = fold_mem_inc_dec_to_hl(&lines);
            let text = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
            (text, changed)
        };

        // 1. Indirect `(hl)` form before conditional branch (Z/NZ flags preserved, A dead):
        let ind_loop = "\
ind_fn:
    ld hl, 0xC100
ind_fn_lp:
    ld a, (hl)
    dec a
    ld (hl), a
    jr nz, ind_fn_lp
    ret ; @live=-
";
        let (got, changed) = run_fold(ind_loop);
        assert!(changed);
        assert!(
            got.contains("ind_fn_lp:\n    dec (hl)\n    jr nz, ind_fn_lp"),
            "issue #640 Form 1: expected `dec (hl)` preserving NZ flag:\n{got}"
        );

        // 2. Direct `(addr)` form before backward loop `jp nz` (A and HL dead on both paths):
        let dir_loop = "\
__aun_ram = 0xC000
dir_fn:
    ld hl, __aun_ram + 163
    ld (hl), 0x03
dir_fn_lp:
    ld a, (__aun_ram + 164)
    inc a
    ld (__aun_ram + 164), a
    ld a, (__aun_ram + 163)
    dec a
    ld (__aun_ram + 163), a
    jp nz, dir_fn_lp
    ret ; @live=-
";
        let (got_d, changed_d) = run_fold(dir_loop);
        assert!(changed_d);
        assert!(
            got_d.contains("ld hl, __aun_ram + 164\n    inc (hl)")
                && got_d.contains("ld hl, __aun_ram + 163\n    dec (hl)\n    jp nz, dir_fn_lp"),
            "issue #640 Form 2: expected both direct inc/dec folded to ld hl + inc/dec (hl):\n{got_d}"
        );

        // 3. Soundness when A is live afterward (e.g. returned in A):
        //    - Form 1 still folds to `inc (hl); ld a, (hl)` (saves 1 B while preserving A & flags).
        //    - Form 2 MUST NOT fold when A is live.
        let live_a_ind = "\
live_a_ind:
    ld a, (hl)
    inc a
    ld (hl), a
    ret ; @live=a
";
        let (got_la, changed_la) = run_fold(live_a_ind);
        assert!(
            changed_la && got_la.contains("inc (hl)\n    ld a, (hl)\n    ret"),
            "issue #640: Form 1 with live A should fold to `inc (hl); ld a, (hl)`:\n{got_la}"
        );
        let live_a_dir = "\
live_a_dir:
    ld a, (0xECC8)
    inc a
    ld (0xECC8), a
    ret ; @live=a
";
        let (_, changed_lad) = run_fold(live_a_dir);
        assert!(
            !changed_lad,
            "issue #640: Form 2 must not fold when A is live"
        );

        // 4. Soundness: if HL is live afterward (e.g. returned in HL), MUST NOT fold Form 2,
        //    but Form 1 STILL folds because `inc (hl)` preserves HL!
        let live_hl_dir = "\
live_hl_dir:
    ld a, (0xECC8)
    inc a
    ld (0xECC8), a
    ret ; @live=h,l
";
        let (_, changed_lhl) = run_fold(live_hl_dir);
        assert!(!changed_lhl, "issue #640: Form 2 must not clobber live HL");
        let live_hl_ind = "\
live_hl_ind:
    ld a, (hl)
    inc a
    ld (hl), a
    ret ; @live=h,l
";
        let (got_lhi, changed_lhi) = run_fold(live_hl_ind);
        assert!(
            changed_lhi && got_lhi.contains("inc (hl)\n    ret"),
            "issue #640: Form 1 preserves HL and must still fold when HL is live:\n{got_lhi}"
        );
    }

    #[test]
    fn issue644_coalesce_indexed_field_copies_unit() {
        let run_pass = |asm: &str, no_bc: bool, size_mode: bool| -> (String, bool) {
            let src_lines: Vec<String> = asm.lines().map(String::from).collect();
            let lir = LirLine::parse_legacy_lines(&src_lines);
            let mut no_bc_fns = HashSet::new();
            if no_bc {
                no_bc_fns.insert("f".to_string());
            }
            let (out, changed) = coalesce_indexed_field_copies(&lir, &no_bc_fns, size_mode);
            (
                LirLine::into_legacy_lines(out.into_vec()).join("\n"),
                changed,
            )
        };

        // 1. 8 contiguous bytes (iy+0..7) -> (ix+1..8) with live BC wraps with push/pop bc.
        let with_live_bc = "\
f:
    ld l, (iy + 0)
    ld h, (iy + 1)
    ld (ix + 1), l
    ld (ix + 2), h
    ld l, (iy + 2)
    ld h, (iy + 3)
    ld (ix + 3), l
    ld (ix + 4), h
    ld l, (iy + 4)
    ld h, (iy + 5)
    ld (ix + 5), l
    ld (ix + 6), h
    ld l, (iy + 6)
    ld h, (iy + 7)
    ld (ix + 7), l
    ld (ix + 8), h
    inc c
    ret ; @live=b,c
";
        let (got_bc, ch_bc) = run_pass(with_live_bc, false, false);
        assert!(ch_bc);
        assert!(
            got_bc.contains("push iy\n    pop hl\n    push ix\n    pop de\n    inc de\n    push bc\n    ld bc, 0x0008\n    ldir\n    pop bc"),
            "issue #644: expected 8-byte ldir with push/pop bc:\n{got_bc}"
        );

        // 2. When BC is dead and not in no_bc_fns, omits push/pop bc.
        let dead_bc = with_live_bc.replace("inc c\n    ret ; @live=b,c", "ret ; @live=-");
        let (got_nobc, ch_nobc) = run_pass(&dead_bc, false, false);
        assert!(ch_nobc);
        assert!(
            got_nobc.contains("ld bc, 0x0008\n    ldir\n    ret") && !got_nobc.contains("push bc"),
            "issue #644: expected ldir without push/pop bc when BC is dead:\n{got_nobc}"
        );
        // Same function in no_bc_fns must still wrap with push/pop bc.
        let (got_forbid, ch_forbid) = run_pass(&dead_bc, true, false);
        assert!(
            ch_forbid && got_forbid.contains("push bc\n    ld bc, 0x0008\n    ldir\n    pop bc"),
            "issue #644: no_bc_fns must preserve BC with push/pop bc:\n{got_forbid}"
        );

        // 3. Large offsets on both src (+10) and dst (+20) with live BC.
        let large_offs = "\
f:
    ld l, (iy + 10)
    ld h, (iy + 11)
    ld (ix + 20), l
    ld (ix + 21), h
    ld l, (iy + 12)
    ld h, (iy + 13)
    ld (ix + 22), l
    ld (ix + 23), h
    ld l, (iy + 14)
    ld h, (iy + 15)
    ld (ix + 24), l
    ld (ix + 25), h
    inc c
    ret ; @live=b,c
";
        let (got_lo, ch_lo) = run_pass(large_offs, false, false);
        assert!(
            ch_lo
                && got_lo.contains("ld de, 0x0014\n    add hl, de\n    ex de, hl")
                && got_lo.contains("push bc\n    ld bc, 0x000A\n    add hl, bc\n    ld bc, 0x0006\n    ldir\n    pop bc"),
            "issue #644: expected dual-offset add + ldir:\n{got_lo}"
        );

        // 4. Same-register overlapping copy must NOT coalesce into ldir.
        let self_overlap = "\
f:
    ld l, (ix + 0)
    ld h, (ix + 1)
    ld (ix + 2), l
    ld (ix + 3), h
    ld l, (ix + 2)
    ld h, (ix + 3)
    ld (ix + 4), l
    ld (ix + 5), h
    ld l, (ix + 4)
    ld h, (ix + 5)
    ld (ix + 6), l
    ld (ix + 7), h
    ret ; @live=-
";
        let (_, ch_ov) = run_pass(self_overlap, false, false);
        assert!(
            !ch_ov,
            "issue #644: overlapping same-register indexed copy must not coalesce"
        );

        // 5. Trailing live HL trims the coalesced ldir to the preceding 6-byte prefix.
        let live_hl_tail = "\
f:
    ld l, (iy + 0)
    ld h, (iy + 1)
    ld (ix + 0), l
    ld (ix + 1), h
    ld l, (iy + 2)
    ld h, (iy + 3)
    ld (ix + 2), l
    ld (ix + 3), h
    ld l, (iy + 4)
    ld h, (iy + 5)
    ld (ix + 4), l
    ld (ix + 5), h
    ld l, (iy + 6)
    ld h, (iy + 7)
    ld (ix + 6), l
    ld (ix + 7), h
    ret ; @live=h,l
";
        let (got_trim, ch_trim) = run_pass(live_hl_tail, false, false);
        assert!(
            ch_trim
                && got_trim.contains("ld bc, 0x0006\n    ldir")
                && got_trim.contains("ld l, (iy + 6)\n    ld h, (iy + 7)"),
            "issue #644: trailing live HL must trim ldir to 6-byte prefix:\n{got_trim}"
        );
    }
}
