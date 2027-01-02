//! Targeted Z80 peephole cleanups for HAL / I/O routines (#694):
//! 1. Elide redundant `ld tmp, src ... ld a, tmp` copies when `src` is unchanged (e.g. across
//!    `in a, (c)`), and fold `ld a, r; inc a; ld r, a` into `inc r; ld a, r`.
//! 2. Strip dead `push ix`/`pop ix` and `push iy`/`pop iy` pairs left behind after IX/IY loop
//!    demotion in call-free functions.
//! 3. Collapse `ex de, hl; ld a, (hl); ...; ex de, hl` into `ld a, (de); ...` and drop redundant
//!    `ld (M), de ... ld de, (M)` spills when `DE` is preserved across the region.
//! 4. Promote single-store function-local invariant `u8` `__aun_ram` slots into an unused `E`/`D`
//!    register in call-free functions.
//! 5. Fold `ld l, (hl); ld h, d; ex de, hl` (dead `HL`) into `ld e, (hl)` and cancel the
//!    surrounding `push hl; ld d, (hl); inc hl; ld e, (hl); pop hl; inc hl; inc hl`.

use std::collections::{HashMap, HashSet};

use super::buffer::LineBuffer;
use super::context::{ChunkFeatures, PeepholeFnContext};
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8,
    Reg16, RegSet, SymExpr,
};

mod callee_facts;
mod index_cursor;
mod register_shuffle;
mod sat16_store;

use callee_facts::CalleeFacts;
pub(super) use sat16_store::sink_sat16_store_above_zero_join;

/// Replaces the instruction at `at`, keeping its membership in an inline asm region.
fn replace_inst(lines: &mut [LirLine], kinds: &mut [RuleKind], at: usize, inst: LirInst) {
    let mut line = LirLine::from(inst);
    line.inline_asm = lines[at].inline_asm;
    kinds[at] = rule_view(&line);
    lines[at] = line;
}

/// Records that the asm region around `at` now reads `reg` when it was entered after `copy_at`.
/// Liveness trusts the region's `@uses`, so a missing register would make its last load look dead.
fn add_asm_region_use(lines: &mut [LirLine], copy_at: usize, at: usize, reg: Reg8) {
    if !lines[at].inline_asm {
        return;
    }
    let begin = lines[copy_at..at]
        .iter_mut()
        .rfind(|l| l.annotations.region == Some(LirRegion::AsmBegin));
    if let Some(uses) = begin.and_then(|l| l.annotations.uses.as_mut())
        && !uses.contains(&reg)
    {
        uses.push(reg);
    }
}

/// Runs before IX->HL loop demotion: eliminates `ld tmp, src; ...; ld a, tmp` when `src` is
/// unmodified and `tmp` is dead after `ld a, tmp`, and folds `ld a, r; inc a; ld r, a` into
/// `inc r; ld a, r`.
pub(super) fn elide_redundant_reg_copies(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (rel, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), rel);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut fn_kinds: Vec<RuleKind> = kinds[start..end].to_vec();
        let fn_len = fn_lines.len();
        let mut delete: HashSet<usize> = HashSet::new();

        for i in 0..fn_len {
            if delete.contains(&i) {
                continue;
            }
            let (tmp, src) = match &fn_kinds[i] {
                RuleKind::Inst {
                    inst:
                        LirInst::Ld8 {
                            dst,
                            src: Op8::Reg(src),
                        },
                    ..
                } => (*dst, *src),
                _ => continue,
            };
            if tmp == src || tmp == Reg8::A || src == Reg8::A {
                continue;
            }
            let tmp_mask = RegSet::r8(tmp);
            let src_mask = RegSet::r8(src);
            let mut found_j: Option<(usize, Option<AluOp8>)> = None;
            for (j, kj) in fn_kinds.iter().enumerate().skip(i + 1) {
                if delete.contains(&j) {
                    continue;
                }
                match kj {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Inst { inst, .. } => {
                        if matches!(
                            inst,
                            LirInst::Ld8 { dst: Reg8::A, src: Op8::Reg(r) } if *r == tmp
                        ) {
                            found_j = Some((j, None));
                            break;
                        }
                        if let LirInst::Alu8 {
                            op,
                            src: Op8::Reg(r),
                        } = inst
                            && *r == tmp
                        {
                            found_j = Some((j, Some(*op)));
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(tmp_mask)
                            || eff.writes.intersects(tmp_mask | src_mask)
                        {
                            break;
                        }
                    }
                    _ => break,
                }
            }
            let Some((j, alu_op)) = found_j else {
                continue;
            };
            if !is_dead_at(
                &fn_lines,
                &fn_kinds,
                fn_len,
                &label_pos,
                j + 1,
                tmp_mask,
                FlagSet::NONE,
            ) {
                continue;
            }
            delete.insert(i);
            fn_lines[i] = LirLine::blank();
            fn_kinds[i] = RuleKind::EmptyOrComment;
            add_asm_region_use(&mut fn_lines, i, j, src);
            let load_a = LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(src),
            };
            if let Some(op) = alu_op {
                let alu = LirInst::Alu8 {
                    op,
                    src: Op8::Reg(src),
                };
                replace_inst(&mut fn_lines, &mut fn_kinds, j, alu);
                continue;
            }
            replace_inst(&mut fn_lines, &mut fn_kinds, j, load_a.clone());

            // Check if `ld a, src` is immediately followed by `inc a; ld src, a` -> `inc src; ld a, src`.
            let next_inst =
                |kinds_slice: &[RuleKind], del: &HashSet<usize>, from: usize| -> Option<usize> {
                    for (k, kk) in kinds_slice.iter().enumerate().skip(from) {
                        if del.contains(&k) || matches!(kk, RuleKind::EmptyOrComment) {
                            continue;
                        }
                        return matches!(kk, RuleKind::Inst { .. }).then_some(k);
                    }
                    None
                };
            if let Some(k1) = next_inst(&fn_kinds, &delete, j + 1)
                && matches!(
                    &fn_kinds[k1],
                    RuleKind::Inst {
                        inst: LirInst::Inc8(Op8::Reg(Reg8::A)),
                        ..
                    }
                )
                && let Some(k2) = next_inst(&fn_kinds, &delete, k1 + 1)
                && matches!(
                    &fn_kinds[k2],
                    RuleKind::Inst {
                        inst: LirInst::Ld8 { dst, src: Op8::Reg(Reg8::A) },
                        ..
                    } if *dst == src
                )
            {
                let inc = LirInst::Inc8(Op8::Reg(src));
                replace_inst(&mut fn_lines, &mut fn_kinds, j, inc);
                replace_inst(&mut fn_lines, &mut fn_kinds, k1, load_a);
                delete.insert(k2);
                fn_lines[k2] = LirLine::blank();
                fn_kinds[k2] = RuleKind::EmptyOrComment;
            }
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&offset) {
                out.push(line);
            }
        }
    }
    out
}

/// Cleanups that run after the loop passes.
pub(super) fn cleanup_hal_leftovers(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let lines = cleanup_across_calls(lines, fn_private_ranges);
    reuse_known_zero_a_after_nz_branch(&lines)
}

/// Cleanups that need the callee summaries of the chunk.
fn cleanup_across_calls(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let ctx = PeepholeFnContext::build(lines);
    let facts = CalleeFacts::collect(&ctx, fn_private_ranges);
    let out = register_shuffle::simplify_register_shuffles(&ctx, &facts, fn_private_ranges);
    if ChunkFeatures::scan(&out).has_index_reg {
        index_cursor::demote_sequential_ix_reads_to_hl(&out, &facts)
    } else {
        out
    }
}

/// After `or a` / `and a` followed by `jr/jp nz, L`, register `A` is provably `0x00` on
/// the fallthrough path. Rewrites `ld (hl), 0x00` / `ld (ix+d), 0x00` / `ld (iy+d), 0x00`
/// to store `a` directly and drops redundant `xor a` when flags are dead (#734).
fn reuse_known_zero_a_after_nz_branch(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;
    let a_mask = RegSet::r8(Reg8::A);

    for (start, end) in fn_spans {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        for i in start..end {
            let is_test_a = matches!(
                &fn_lines[i - start].item,
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or | AluOp8::And,
                    src: Op8::Reg(Reg8::A),
                })
            );
            if !is_test_a || i + 1 >= end {
                continue;
            }
            let is_nz_branch = matches!(
                &fn_lines[i + 1 - start].item,
                LirItem::Inst(
                    LirInst::Jr {
                        cond: Some(Cond::NZ),
                        ..
                    } | LirInst::Jp {
                        cond: Some(Cond::NZ),
                        ..
                    }
                )
            );
            if !is_nz_branch {
                continue;
            }
            // Walk straight-line fallthrough while `A` remains 0x00.
            let mut k = i + 2;
            while k < end {
                if lines[k].is_barrier() || lines[k].inline_asm {
                    break;
                }
                match &fn_lines[k - start].item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        k += 1;
                        continue;
                    }
                    LirItem::Inst(LirInst::StHlInd8 { src: Op8::Imm(0) }) => {
                        fn_lines[k - start] = LirLine::from(LirInst::StHlInd8 {
                            src: Op8::Reg(Reg8::A),
                        });
                        k += 1;
                        continue;
                    }
                    LirItem::Inst(LirInst::LdInd8 {
                        reg,
                        disp,
                        src: Op8::Imm(0),
                    }) => {
                        fn_lines[k - start] = LirLine::from(LirInst::LdInd8 {
                            reg: *reg,
                            disp: *disp,
                            src: Op8::Reg(Reg8::A),
                        });
                        k += 1;
                        continue;
                    }
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Xor,
                        src: Op8::Reg(Reg8::A),
                    }) => {
                        if is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            k + 1,
                            RegSet::NONE,
                            FlagSet::ALL,
                        ) {
                            delete.insert(k);
                        }
                        k += 1;
                        continue;
                    }
                    LirItem::Inst(LirInst::Exx) => {
                        // `exx` swaps BC/DE/HL with BC'/DE'/HL' and preserves `A == 0x00`.
                        k += 1;
                        continue;
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != ControlFlow::Next
                            || eff.writes.intersects(a_mask)
                        {
                            break;
                        }
                        k += 1;
                    }
                    _ => break,
                }
            }
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}

/// Removes a single entry `push ix|iy` and its matching exit `pop ix|iy` when `reg` is never
/// otherwise read or written in `fn_lines` (including across callees proven to preserve `reg`).
pub(super) fn strip_unused_index_save_restore(
    fn_lines: &mut Vec<LirLine>,
    reg: Reg16,
    callee_preserves_reg: &impl Fn(&str, Reg16) -> bool,
) {
    let kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    for (idx, kind) in kinds.iter().enumerate() {
        if let RuleKind::Label(lbl) = kind {
            label_pos.insert(lbl.as_str(), idx);
        }
    }
    let is_safe_region_or_ldi = |idx: usize| -> bool {
        matches!(
            &fn_lines[idx].item,
            LirItem::Inst(LirInst::Ldi | LirInst::Ldd | LirInst::Ldir | LirInst::Lddr)
                | LirItem::Region(
                    crate::lir::LirRegion::AsmBegin
                        | crate::lir::LirRegion::AsmEnd
                        | crate::lir::LirRegion::VolatileBegin
                        | crate::lir::LirRegion::VolatileEnd
                )
        ) || matches!(&fn_lines[idx].item, LirItem::Inst(inst) if !matches!(inst, LirInst::Raw(_))
            && !inst.effects().is_reg_opaque()
            && inst.effects().flow == ControlFlow::Next
            && inst.effects().stack == crate::lir::StackEffect::Adjust(0))
    };
    let fn_has_unsafe_barrier = (0..fn_lines.len()).any(|idx| {
        ((fn_lines[idx].is_barrier() || fn_lines[idx].inline_asm) && !is_safe_region_or_ldi(idx))
            || matches!(
                &kinds[idx],
                RuleKind::Directive
                    | RuleKind::Inst {
                        inst: LirInst::JpInd(_) | LirInst::Reti | LirInst::Retn,
                        ..
                    }
            )
    });
    if fn_has_unsafe_barrier {
        return;
    }

    let mask = RegSet::r16(reg);
    let mut pushes = Vec::new();
    let mut pops = Vec::new();
    let mut seen_branch_or_label = false;
    for (idx, kind) in kinds.iter().enumerate() {
        match kind {
            RuleKind::Label(_) if idx > 0 => seen_branch_or_label = true,
            RuleKind::Inst { inst, .. } => {
                if *inst == LirInst::Push(reg) {
                    if seen_branch_or_label {
                        return;
                    }
                    pushes.push(idx);
                } else if *inst == LirInst::Pop(reg) {
                    pops.push(idx);
                } else if let LirInst::Call { target, .. } = inst {
                    if !callee_preserves_reg(target.as_str(), reg) {
                        return;
                    }
                    seen_branch_or_label = true;
                } else {
                    let eff = inst.effects();
                    if eff.is_reg_opaque()
                        || eff.reads.intersects(mask)
                        || eff.writes.intersects(mask)
                    {
                        return;
                    }
                    if eff.flow != ControlFlow::Next {
                        seen_branch_or_label = true;
                    }
                }
            }
            _ => {}
        }
    }
    if pushes.len() != 1 || pops.is_empty() {
        return;
    }

    // Verify every exit (`ret` or external tail `jp`) is preceded by a `pop reg` (ignoring
    // sibling `pop ix|iy`, `ei`, and comments) and every `pop reg` feeds an exit.
    let mut matched_pops: HashSet<usize> = HashSet::new();
    for (idx, kind) in kinds.iter().enumerate() {
        let is_exit = match kind {
            RuleKind::Inst {
                inst: LirInst::Ret(cond),
                ..
            } => {
                if cond.is_some() {
                    return;
                }
                true
            }
            RuleKind::Inst {
                inst: LirInst::Jp { cond, target },
                ..
            } if !label_pos.contains_key(target.as_str()) => {
                if cond.is_some() {
                    return;
                }
                true
            }
            RuleKind::Inst {
                inst: LirInst::Jr { target, .. } | LirInst::Djnz(target),
                ..
            } if !label_pos.contains_key(target.as_str()) => return,
            _ => false,
        };
        if !is_exit {
            continue;
        }
        let mut p = idx;
        let mut found_pop = None;
        while p > 0 {
            p -= 1;
            match &kinds[p] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Inst {
                    inst: LirInst::Pop(r),
                    ..
                } if *r == reg => {
                    found_pop = Some(p);
                    break;
                }
                RuleKind::Inst {
                    inst: LirInst::Pop(Reg16::IX | Reg16::IY) | LirInst::Ei,
                    ..
                } => continue,
                _ => break,
            }
        }
        let Some(pp) = found_pop else {
            return;
        };
        matched_pops.insert(pp);
    }
    if matched_pops.len() != pops.len() {
        return;
    }
    let mut delete: HashSet<usize> = HashSet::with_capacity(pops.len() + 1);
    delete.insert(pushes[0]);
    delete.extend(pops);
    let mut idx = 0usize;
    fn_lines.retain(|_| {
        let keep = !delete.contains(&idx);
        idx += 1;
        keep
    });
}

/// Issue #701 peepholes:
/// 1. Fuse consecutive same-target `nz` byte-zero tests:
///    `or a; jr nz, L; ld a, <op2>; or a; jr nz, L` -> `or <op2>; jr nz, L`
///    (and chains `or <op1>; jr nz, L; ld a, <op2>; or a; jr nz, L` -> `or <op1>; or <op2>; jr nz, L`)
///    when `A` and flags are dead at `L`.
/// 2. Rewrite 16-bit constant subtract `ld rr, K; or a; sbc hl, rr` (with `rr` in `{DE, BC}`,
///    `K != 0`) into `ld rr, -K; add hl, rr` when `rr` and flags are dead afterwards.
pub(super) fn fuse_zero_tests_and_const_sub16(lines: &LineBuffer) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in spans {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        let next_in_bb = |mut idx: usize, del: &HashSet<usize>, fl: &[LirLine]| -> Option<usize> {
            while idx < end {
                if del.contains(&idx) {
                    idx += 1;
                    continue;
                }
                match &fl[idx - start].item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        idx += 1;
                    }
                    LirItem::Inst(_) => return Some(idx),
                    _ => return None,
                }
            }
            None
        };

        // Pass 1: fuse consecutive same-target `nz` byte-zero tests.
        let mut changed = true;
        while changed {
            changed = false;
            for i in start..end {
                if delete.contains(&i) {
                    continue;
                }
                let is_or_a = match &fn_lines[i - start].item {
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src,
                    }) => matches!(src, Op8::Reg(Reg8::A)),
                    _ => continue,
                };
                let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                    continue;
                };
                let (t1, br1_is_jp) = match &fn_lines[i1 - start].item {
                    LirItem::Inst(LirInst::Jr {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.clone(), false),
                    LirItem::Inst(LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.clone(), true),
                    _ => continue,
                };
                let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                    continue;
                };
                let op2 = match &fn_lines[i2 - start].item {
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: src @ (Op8::Reg(_) | Op8::HlInd | Op8::Indexed(_, _)),
                    }) if !matches!(src, Op8::Reg(Reg8::A)) => *src,
                    _ => continue,
                };
                let Some(i3) = next_in_bb(i2 + 1, &delete, &fn_lines) else {
                    continue;
                };
                if !matches!(
                    &fn_lines[i3 - start].item,
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    })
                ) {
                    continue;
                }
                let Some(i4) = next_in_bb(i3 + 1, &delete, &fn_lines) else {
                    continue;
                };
                let (t2, br2_is_jp) = match &fn_lines[i4 - start].item {
                    LirItem::Inst(LirInst::Jr {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.as_str(), false),
                    LirItem::Inst(LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target,
                    }) => (target.as_str(), true),
                    _ => continue,
                };
                if t1 != t2 {
                    continue;
                }
                let Some(&target_pos) = label_pos.get(t1.as_str()) else {
                    continue;
                };
                if !is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    target_pos,
                    RegSet::r8(Reg8::A),
                    FlagSet::ALL,
                ) {
                    continue;
                }
                if is_or_a {
                    fn_lines[i - start] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: op2,
                    });
                    delete.insert(i1);
                } else {
                    fn_lines[i1 - start] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: op2,
                    });
                }
                delete.insert(i2);
                delete.insert(i3);
                if br1_is_jp && !br2_is_jp {
                    fn_lines[i4 - start] = LirLine::from(LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target: t1,
                    });
                }
                changed = true;
                break;
            }
        }

        // Pass 2: `ld rr, K; or a; sbc hl, rr` -> `ld rr, -K; add hl, rr` when `rr` & flags dead.
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let (rr, k) = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Ld16Imm {
                    dst: rr @ (Reg16::DE | Reg16::BC),
                    val: SymExpr::Addr(k),
                }) if *k != 0 => (*rr, *k),
                _ => continue,
            };
            let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or | AluOp8::And,
                    src: Op8::Reg(Reg8::A),
                })
            ) {
                continue;
            }
            let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::SbcHl { src }) if *src == rr
            ) {
                continue;
            }
            let rr_mask = RegSet::r16(rr);
            let dead_after = if is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i2 + 1,
                rr_mask,
                FlagSet::ALL,
            ) {
                true
            } else if rr == Reg16::DE
                && let Some(i3) = next_in_bb(i2 + 1, &delete, &fn_lines)
                && matches!(&fn_lines[i3 - start].item, LirItem::Inst(LirInst::ExDeHl))
            {
                is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i3 + 1,
                    RegSet::r16(Reg16::HL),
                    FlagSet::ALL,
                )
            } else {
                false
            };
            if !dead_after {
                continue;
            }
            fn_lines[i - start] = LirLine::from(LirInst::Ld16Imm {
                dst: rr,
                val: SymExpr::Addr(0u16.wrapping_sub(k)),
            });
            delete.insert(i1);
            fn_lines[i2 - start] = LirLine::from(LirInst::Add16 {
                dst: Reg16::HL,
                src: rr,
            });
        }

        // Pass 3 (#711): forward dataflow tracking constant `DE`/`BC` values across the
        // function's CFG (preserving `DE`/`BC` across `__aun_cmp_s16` and overflow-trampoline
        // labels) so indexed 16-bit constant stores reuse the live register pair
        // (`ld (ix+d), #lo; ld (ix+d+1), #hi` -> `ld (ix+d), e; ld (ix+d+1), d`).
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Const16 {
            Unvisited,
            Val(u16),
            Top,
        }
        let meet = |a: Const16, b: Const16| -> Const16 {
            match (a, b) {
                (Const16::Unvisited, x) | (x, Const16::Unvisited) => x,
                (Const16::Val(x), Const16::Val(y)) if x == y => Const16::Val(x),
                _ => Const16::Top,
            }
        };
        let mut lbl_in: HashMap<usize, (Const16, Const16)> = HashMap::new();
        lbl_in.insert(start, (Const16::Top, Const16::Top));
        for &pos in label_pos.values() {
            lbl_in
                .entry(pos)
                .or_insert((Const16::Unvisited, Const16::Unvisited));
        }
        let mut df_changed = true;
        let mut df_iters = 0usize;
        while df_changed && df_iters < 16 {
            df_changed = false;
            df_iters += 1;
            let mut cur_de = Const16::Top;
            let mut cur_bc = Const16::Top;
            let mut reachable = true;
            for i in start..end {
                if delete.contains(&i) {
                    continue;
                }
                if let LirItem::Label(_) = &fn_lines[i - start].item {
                    if reachable {
                        let e = lbl_in
                            .entry(i)
                            .or_insert((Const16::Unvisited, Const16::Unvisited));
                        let nd = meet(e.0, cur_de);
                        let nb = meet(e.1, cur_bc);
                        if (nd, nb) != *e {
                            *e = (nd, nb);
                            df_changed = true;
                        }
                    }
                    let (ed, eb) = lbl_in[&i];
                    cur_de = ed;
                    cur_bc = eb;
                    reachable = cur_de != Const16::Unvisited || cur_bc != Const16::Unvisited;
                    continue;
                }
                if !reachable {
                    continue;
                }
                match &fn_lines[i - start].item {
                    LirItem::Org(_)
                    | LirItem::Bndry(_)
                    | LirItem::DataBytes(_)
                    | LirItem::DataWords(_)
                    | LirItem::Equ(..) => {
                        reachable = false;
                    }
                    LirItem::Region(
                        crate::lir::LirRegion::AsmBegin | crate::lir::LirRegion::AsmEnd,
                    ) => {
                        cur_de = Const16::Top;
                        cur_bc = Const16::Top;
                    }
                    LirItem::Inst(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: SymExpr::Addr(k),
                    }) => cur_de = Const16::Val(*k),
                    LirItem::Inst(LirInst::Ld16Imm {
                        dst: Reg16::BC,
                        val: SymExpr::Addr(k),
                    }) => cur_bc = Const16::Val(*k),
                    LirItem::Inst(LirInst::Call { target, .. }) if target == "__aun_cmp_s16" => {}
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if eff.writes.intersects(RegSet::r16(Reg16::DE)) {
                            cur_de = Const16::Top;
                        }
                        if eff.writes.intersects(RegSet::r16(Reg16::BC)) {
                            cur_bc = Const16::Top;
                        }
                        match eff.flow {
                            ControlFlow::Next => {}
                            ControlFlow::Branch {
                                target,
                                conditional,
                            } => {
                                if let Some(&tpos) = label_pos.get(target) {
                                    let e = lbl_in
                                        .entry(tpos)
                                        .or_insert((Const16::Unvisited, Const16::Unvisited));
                                    let nd = meet(e.0, cur_de);
                                    let nb = meet(e.1, cur_bc);
                                    if (nd, nb) != *e {
                                        *e = (nd, nb);
                                        df_changed = true;
                                    }
                                }
                                if !conditional {
                                    reachable = false;
                                }
                            }
                            ControlFlow::Call { .. } => {
                                cur_de = Const16::Top;
                                cur_bc = Const16::Top;
                            }
                            _ => {
                                reachable = false;
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        // Rewrite indexed 16-bit constant stores using the converged `Const16` facts.
        let mut cur_de = Const16::Top;
        let mut cur_bc = Const16::Top;
        let mut i = start;
        while i < end {
            if delete.contains(&i) {
                i += 1;
                continue;
            }
            match &fn_lines[i - start].item {
                LirItem::Label(_) => {
                    let (ed, eb) = lbl_in
                        .get(&i)
                        .copied()
                        .unwrap_or((Const16::Top, Const16::Top));
                    cur_de = ed;
                    cur_bc = eb;
                }
                LirItem::Org(_)
                | LirItem::Bndry(_)
                | LirItem::DataBytes(_)
                | LirItem::DataWords(_)
                | LirItem::Equ(..)
                | LirItem::Region(
                    crate::lir::LirRegion::AsmBegin | crate::lir::LirRegion::AsmEnd,
                ) => {
                    cur_de = Const16::Top;
                    cur_bc = Const16::Top;
                }
                LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: SymExpr::Addr(k),
                }) => cur_de = Const16::Val(*k),
                LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::BC,
                    val: SymExpr::Addr(k),
                }) => cur_bc = Const16::Val(*k),
                LirItem::Inst(LirInst::Call { target, .. }) if target == "__aun_cmp_s16" => {}
                LirItem::Inst(LirInst::LdInd8 {
                    reg,
                    disp,
                    src: Op8::Imm(b0),
                }) => {
                    if let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines)
                        && let LirItem::Inst(LirInst::LdInd8 {
                            reg: reg1,
                            disp: disp1,
                            src: Op8::Imm(b1),
                        }) = &fn_lines[i1 - start].item
                        && *reg1 == *reg
                        && (*disp1 == disp.wrapping_add(1) || *disp == disp1.wrapping_add(1))
                    {
                        let (lo_b, hi_b, lo_first) = if *disp1 == disp.wrapping_add(1) {
                            (*b0, *b1, true)
                        } else {
                            (*b1, *b0, false)
                        };
                        let val16 = u16::from_le_bytes([lo_b, hi_b]);
                        let pair_regs = if cur_de == Const16::Val(val16) {
                            Some((Reg8::E, Reg8::D))
                        } else if cur_bc == Const16::Val(val16) {
                            Some((Reg8::C, Reg8::B))
                        } else {
                            None
                        };
                        if let Some((r_lo, r_hi)) = pair_regs {
                            let (r0, r1) = if lo_first { (r_lo, r_hi) } else { (r_hi, r_lo) };
                            let (r_a, d_a) = (*reg, *disp);
                            let (r_b, d_b) = (*reg1, *disp1);
                            fn_lines[i - start] = LirLine::from(LirInst::LdInd8 {
                                reg: r_a,
                                disp: d_a,
                                src: Op8::Reg(r0),
                            });
                            fn_lines[i1 - start] = LirLine::from(LirInst::LdInd8 {
                                reg: r_b,
                                disp: d_b,
                                src: Op8::Reg(r1),
                            });
                            i = i1 + 1;
                            continue;
                        }
                    }
                }
                LirItem::Inst(inst) => {
                    let eff = inst.effects();
                    match eff.flow {
                        ControlFlow::Next
                        | ControlFlow::Branch {
                            conditional: true, ..
                        } => {
                            if eff.writes.intersects(RegSet::r16(Reg16::DE)) {
                                cur_de = Const16::Top;
                            }
                            if eff.writes.intersects(RegSet::r16(Reg16::BC)) {
                                cur_bc = Const16::Top;
                            }
                        }
                        _ => {
                            cur_de = Const16::Top;
                            cur_bc = Const16::Top;
                        }
                    }
                }
                _ => {}
            }
            i += 1;
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}

fn rewrite_op8_unit_to_hl(op: Op8, unit: IndexReg) -> Option<Op8> {
    match op {
        Op8::Indexed(r, 0) if r == unit => Some(Op8::HlInd),
        Op8::Indexed(r, _) if r == unit => None,
        other => Some(other),
    }
}

pub(super) fn rewrite_inst_unit_to_hl(inst: &LirInst, unit: IndexReg) -> Option<LirInst> {
    let unit_r16 = match unit {
        IndexReg::IX => Reg16::IX,
        IndexReg::IY => Reg16::IY,
    };
    let eff = inst.effects();
    if !eff.reads.intersects(RegSet::r16(unit_r16)) && !eff.writes.intersects(RegSet::r16(unit_r16))
    {
        return Some(inst.clone());
    }
    match inst {
        LirInst::Ld8 { dst, src } => Some(LirInst::Ld8 {
            dst: *dst,
            src: rewrite_op8_unit_to_hl(*src, unit)?,
        }),
        LirInst::LdInd8 { reg, disp: 0, src } if *reg == unit => {
            Some(LirInst::StHlInd8 { src: *src })
        }
        LirInst::Alu8 { op, src } => Some(LirInst::Alu8 {
            op: *op,
            src: rewrite_op8_unit_to_hl(*src, unit)?,
        }),
        LirInst::Inc8(op) => Some(LirInst::Inc8(rewrite_op8_unit_to_hl(*op, unit)?)),
        LirInst::Dec8(op) => Some(LirInst::Dec8(rewrite_op8_unit_to_hl(*op, unit)?)),
        LirInst::Shift8 { op, target } => Some(LirInst::Shift8 {
            op: *op,
            target: rewrite_op8_unit_to_hl(*target, unit)?,
        }),
        LirInst::Bit { bit, target } => Some(LirInst::Bit {
            bit: *bit,
            target: rewrite_op8_unit_to_hl(*target, unit)?,
        }),
        LirInst::Set { bit, target } => Some(LirInst::Set {
            bit: *bit,
            target: rewrite_op8_unit_to_hl(*target, unit)?,
        }),
        LirInst::Res { bit, target } => Some(LirInst::Res {
            bit: *bit,
            target: rewrite_op8_unit_to_hl(*target, unit)?,
        }),
        LirInst::Inc16(r) if *r == unit_r16 => Some(LirInst::Inc16(Reg16::HL)),
        LirInst::Dec16(r) if *r == unit_r16 => Some(LirInst::Dec16(Reg16::HL)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Redirecting an operand inside an asm region must update the region's `@uses`; otherwise
    /// the load of the new source register before the region looks dead.
    #[test]
    fn copy_elision_into_asm_region_keeps_source_register_live() {
        let src = "foo:\n    ld h, a\n    ld d, h\n; @aun:asm_begin @uses=a,e,d @clobbers=e,a,d\n    rra\n    ld a, e\n    adc a, d\n    ld e, a\n; @aun:asm_end\n    ld h, e\n    ld a, h\n    ret ; @live=a\n";
        let text: Vec<String> = src.lines().map(str::to_string).collect();
        let lines = elide_redundant_reg_copies(&LirLine::parse_legacy_lines(&text)).into_vec();
        let adc = lines
            .iter()
            .find(|l| l.render_zilog().contains("adc a, h"))
            .expect("the copy through D is elided");
        assert!(adc.inline_asm);
        let begin = lines
            .iter()
            .find(|l| l.annotations.region == Some(LirRegion::AsmBegin))
            .unwrap();
        assert!(begin.annotations.uses.as_ref().unwrap().contains(&Reg8::H));
    }
}
