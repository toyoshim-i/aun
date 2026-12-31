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
mod leaf_word_spill;
mod loop_ram_hoist;
mod register_shuffle;
mod sat16_store;

use callee_facts::CalleeFacts;
pub(super) use sat16_store::sink_sat16_store_above_zero_join;

fn overlaps_sym(line: &LirLine, sym: &SymExpr, width: i16, uchiguri_base: Option<u16>) -> bool {
    super::line_overlaps_ram_span(line, sym, i32::from(width), uchiguri_base)
}

fn is_call_free_local_fn(
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    label_pos: &HashMap<&str, usize>,
) -> bool {
    for kind in &kinds[start..end] {
        let RuleKind::Inst { inst, .. } = kind else {
            continue;
        };
        let eff = inst.effects();
        if eff.is_reg_opaque()
            || matches!(
                eff.flow,
                ControlFlow::Call { .. } | ControlFlow::Indirect { .. }
            )
        {
            return false;
        }
        if let LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target) =
            inst
            && !label_pos.contains_key(target.as_str())
        {
            return false;
        }
    }
    true
}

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

/// Runs after loop demotion passes: strips dead `push/pop ix|iy`, collapses
/// `ex de, hl; ld a, (hl); ...; ex de, hl` + redundant `DE` spills, promotes invariant
/// call-free `u8` RAM slots into free `E`/`D`, and folds `u16` `(hi << 8) | lo` builds.
pub(super) fn cleanup_hal_leftovers(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let feat = ChunkFeatures::scan(lines);
    let mut lines: LineBuffer = if feat.has_index_reg {
        strip_dead_ix_iy_saves(lines)
    } else {
        lines.to_vec().into()
    };
    if feat.has_ex_de_hl || !fn_private_ranges.is_empty() {
        lines = simplify_ex_de_hl_and_de_spill(&lines, fn_private_ranges);
    }
    if !fn_private_ranges.is_empty() {
        lines = promote_invariant_u8_ram_slot(&lines, fn_private_ranges);
    }
    lines = fold_u16_hi_lo_build_and_hl_push_pop(&lines);
    lines = cleanup_across_calls(&lines, fn_private_ranges, no_bc_fns);
    reuse_known_zero_a_after_nz_branch(&lines)
}

/// Cleanups that need the callee summaries of the chunk.
fn cleanup_across_calls(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let ctx = PeepholeFnContext::build(lines);
    let facts = CalleeFacts::collect(&ctx, fn_private_ranges);
    let mut out = register_shuffle::simplify_register_shuffles(&ctx, &facts, fn_private_ranges);
    let feat = ChunkFeatures::scan(&out);
    if feat.has_index_reg {
        out = index_cursor::demote_sequential_ix_reads_to_hl(&out, &facts);
    }
    if fn_private_ranges.is_empty() {
        return out;
    }
    if feat.has_backedge {
        out = loop_ram_hoist::hoist_invariant_ram_byte_in_call_loop(
            &out,
            fn_private_ranges,
            no_bc_fns,
            &facts,
        );
        if ChunkFeatures::scan(&out).has_index_reg {
            out = index_cursor::keep_outer_loop_idx_cursor_via_push_pop(
                &out,
                fn_private_ranges,
                &facts,
            );
        }
    }
    leaf_word_spill::eliminate_leaf_ram_word_spills(&out, fn_private_ranges, no_bc_fns)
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

fn strip_dead_ix_iy_saves(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let callee_preserves = |target: &str, reg: Reg16| -> bool {
        let mask = RegSet::r16(reg);
        super::context::callee_preserves_reg(target, reg)
            || super::index_copy::known_runtime_call_abi(target)
                .is_some_and(|(u, c)| !(u | c).intersects(mask))
    };
    for (start, end) in fn_spans {
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        strip_unused_index_save_restore(&mut fn_lines, Reg16::IX, &callee_preserves);
        strip_unused_index_save_restore(&mut fn_lines, Reg16::IY, &callee_preserves);
        out.extend(fn_lines);
    }
    out
}

fn simplify_ex_de_hl_and_de_spill(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_de_mask = RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE);

    for (start, end) in fn_spans {
        let priv_ranges: &[(u16, u16)] = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[]),
            _ => &[],
        };
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        // Pass A: `ex de, hl; ld a, (hl); <no HL/DE touch, self-contained jumps>; ex de, hl`
        // -> `ld a, (de); ...`
        for i in start..end {
            if delete.contains(&i)
                || !matches!(
                    &kinds[i],
                    RuleKind::Inst {
                        inst: LirInst::ExDeHl,
                        ..
                    }
                )
            {
                continue;
            }
            let mut next_i = i + 1;
            while next_i < end && matches!(kinds[next_i], RuleKind::EmptyOrComment) {
                next_i += 1;
            }
            if next_i >= end
                || !matches!(
                    &kinds[next_i],
                    RuleKind::Inst {
                        inst: LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::HlInd,
                        },
                        ..
                    }
                )
            {
                continue;
            }
            let mut match_end = None;
            let mut internal_labels: HashSet<&str> = HashSet::new();
            let mut internal_jumps: Vec<&str> = Vec::new();
            for (k, kk) in kinds.iter().enumerate().take(end).skip(next_i + 1) {
                match kk {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(lbl) => {
                        internal_labels.insert(lbl.as_str());
                    }
                    RuleKind::Inst { inst, .. } => {
                        if *inst == LirInst::ExDeHl {
                            match_end = Some(k);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || matches!(
                                eff.flow,
                                ControlFlow::Call { .. }
                                    | ControlFlow::Return { .. }
                                    | ControlFlow::Indirect { .. }
                            )
                            || eff.reads.intersects(hl_de_mask)
                            || eff.writes.intersects(hl_de_mask)
                        {
                            break;
                        }
                        if let LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target) = inst
                        {
                            internal_jumps.push(target.as_str());
                        }
                    }
                    _ => break,
                }
            }
            let Some(k_end) = match_end else {
                continue;
            };
            // Verify all jumps inside `(next_i+1..k_end)` stay inside and no external jump targets
            // any internal label.
            let jumps_contained = internal_jumps.iter().all(|t| internal_labels.contains(t));
            let no_ext_entry = (start..end).all(|idx| {
                if idx > i && idx < k_end {
                    return true;
                }
                let RuleKind::Inst { inst, .. } = &kinds[idx] else {
                    return true;
                };
                match inst {
                    LirInst::Jp { target, .. }
                    | LirInst::Jr { target, .. }
                    | LirInst::Djnz(target) => !internal_labels.contains(target.as_str()),
                    _ => true,
                }
            });
            if jumps_contained && no_ext_entry {
                delete.insert(i);
                fn_lines[next_i - start] = LirLine::from(LirInst::LdAInd16(Reg16::DE));
                delete.insert(k_end);
            }
        }

        // Pass B: `ld (M), de; <no DE writes, self-contained>; ld de, (M)` where `M` is private
        // and not referenced anywhere else in the function -> delete both.
        let de_mask = RegSet::r16(Reg16::DE);
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let LirItem::Inst(LirInst::St16Mem {
                addr: sym,
                src: Reg16::DE,
            }) = &fn_lines[i - start].item
            else {
                continue;
            };
            if !super::is_private_ram_span(sym, 2, uchiguri_base, priv_ranges, None) {
                continue;
            }
            let sym = sym.clone();
            let mut load_idx = None;
            let mut internal_labels: HashSet<&str> = HashSet::new();
            let mut internal_jumps: Vec<&str> = Vec::new();
            for k in (i + 1)..end {
                if delete.contains(&k) {
                    continue;
                }
                match &fn_lines[k - start].item {
                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => continue,
                    LirItem::Label(lbl) => {
                        internal_labels.insert(lbl.as_str());
                    }
                    LirItem::Inst(inst) => {
                        if matches!(inst, LirInst::Ld16Mem { dst: Reg16::DE, addr } if *addr == sym)
                        {
                            load_idx = Some(k);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || matches!(
                                eff.flow,
                                ControlFlow::Call { .. }
                                    | ControlFlow::Return { .. }
                                    | ControlFlow::Indirect { .. }
                            )
                            || eff.writes.intersects(de_mask)
                        {
                            break;
                        }
                        if let LirInst::Jp { target, .. }
                        | LirInst::Jr { target, .. }
                        | LirInst::Djnz(target) = inst
                        {
                            internal_jumps.push(target.as_str());
                        }
                    }
                    _ => break,
                }
            }
            let Some(k_load) = load_idx else {
                continue;
            };
            let jumps_contained = internal_jumps.iter().all(|t| internal_labels.contains(t));
            let other_ref = (start..end).any(|idx| {
                idx != i
                    && idx != k_load
                    && !delete.contains(&idx)
                    && overlaps_sym(&fn_lines[idx - start], &sym, 2, uchiguri_base)
            });
            if jumps_contained && !other_ref {
                delete.insert(i);
                delete.insert(k_load);
            }
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    out
}

fn promote_invariant_u8_ram_slot(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let priv_ranges = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(|v| v.as_slice()),
            _ => None,
        };
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        if let Some(ranges) = priv_ranges
            && !ranges.is_empty()
            && is_call_free_local_fn(&kinds, start, end, &label_pos)
        {
            let in_priv = |addr: &SymExpr| -> bool {
                let abs_opt = match addr {
                    SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
                    SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
                        Some(uchiguri_base.wrapping_add(*off as u16))
                    }
                    _ => None,
                };
                abs_opt.is_some_and(|a| ranges.iter().any(|&(lo, hi)| a >= lo && a < hi))
            };
            let mut used_regs = RegSet::NONE;
            for kind in &kinds[start..end] {
                if let RuleKind::Inst { inst, .. } = kind {
                    let eff = inst.effects();
                    used_regs = used_regs | eff.reads | eff.writes;
                }
            }
            let free_reg = [Reg8::E, Reg8::D]
                .into_iter()
                .find(|&r| !used_regs.intersects(RegSet::r8(r)));
            // Soundness: if the function takes the address of any `__aun_ram` slot via
            // `ld r16, __aun_ram + k` (e.g. from `share_hl_static_base` walking `(hl)` with
            // `inc hl` / `dec hl`), indirect `(hl)` reads/writes can alias `addr` without
            // mentioning `addr` directly in `overlaps_sym`.
            let takes_ram_addr = lines[start..end].iter().any(|l| {
                matches!(
                    &l.item,
                    LirItem::Inst(LirInst::Ld16Imm {
                        val: SymExpr::Sym(s) | SymExpr::SymOffset(s, _),
                        ..
                    }) if s == "__aun_ram"
                )
            });
            if !takes_ram_addr && let Some(reg) = free_reg {
                // Find a private Uchiguri byte slot stored once in the entry block via `ld (M), a`
                // and only read via `ld a, (M)` strictly after the store.
                let mut candidate: Option<(usize, SymExpr, Vec<usize>)> = None;
                for (i, ki) in kinds.iter().enumerate().take(end).skip(start) {
                    match ki {
                        RuleKind::Label(_) if i > start => break,
                        RuleKind::Inst {
                            inst: LirInst::StMem8 { addr, src: Reg8::A },
                            ..
                        } if in_priv(addr) => {
                            let mut loads = Vec::new();
                            let mut bad = false;
                            for (k, lk) in lines.iter().enumerate().take(end).skip(start) {
                                if k == i {
                                    continue;
                                }
                                if !overlaps_sym(lk, addr, 1, Some(uchiguri_base)) {
                                    continue;
                                }
                                if k > i
                                    && matches!(
                                        &lk.item,
                                        LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr: a2 }) if a2 == addr
                                    )
                                {
                                    loads.push(k);
                                } else {
                                    bad = true;
                                    break;
                                }
                            }
                            if !bad && !loads.is_empty() {
                                candidate = Some((i, addr.clone(), loads));
                                break;
                            }
                        }
                        RuleKind::Inst { inst, .. } if inst.effects().flow != ControlFlow::Next => {
                            break;
                        }
                        _ => {}
                    }
                }
                if let Some((store_idx, _, load_idxs)) = candidate {
                    fn_lines[store_idx - start] = LirLine::from(LirInst::Ld8 {
                        dst: reg,
                        src: Op8::Reg(Reg8::A),
                    });
                    for lidx in load_idxs {
                        fn_lines[lidx - start] = LirLine::from(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::Reg(reg),
                        });
                    }
                }
            }
        }
        for line in fn_lines {
            out.push(line);
        }
    }
    out
}

fn fold_u16_hi_lo_build_and_hl_push_pop(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        let next_code = |from: usize, del: &HashSet<usize>| -> Option<usize> {
            for (k, kk) in kinds.iter().enumerate().take(end).skip(from) {
                if del.contains(&k) || matches!(kk, RuleKind::EmptyOrComment) {
                    continue;
                }
                return matches!(kk, RuleKind::Inst { .. }).then_some(k);
            }
            None
        };

        // Pass A: `ld l, <src>; ld h, d; ex de, hl` (with `HL` dead after `ex de, hl`) -> `ld e, <src>` (#694, #714).
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let src_op = match &kinds[i] {
                RuleKind::Inst {
                    inst: LirInst::Ld8 { dst: Reg8::L, src },
                    ..
                } => *src,
                _ => continue,
            };
            let Some(i1) = next_code(i + 1, &delete) else {
                continue;
            };
            let Some(i2) = next_code(i1 + 1, &delete) else {
                continue;
            };
            if matches!(
                &kinds[i1],
                RuleKind::Inst {
                    inst: LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Reg(Reg8::D),
                    },
                    ..
                }
            ) && matches!(
                &kinds[i2],
                RuleKind::Inst {
                    inst: LirInst::ExDeHl,
                    ..
                }
            ) && is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                i2 + 1,
                hl_mask,
                FlagSet::NONE,
            ) {
                fn_lines[i - start] = LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: src_op,
                });
                delete.insert(i1);
                delete.insert(i2);
            }
        }

        // Pass B: `push hl; ld d, (hl); inc hl; ld e, (hl); pop hl; inc hl; inc hl`
        // -> `ld d, (hl); inc hl; ld e, (hl); inc hl`
        let next_live = |from: usize, del: &HashSet<usize>, fl: &[LirLine]| -> Option<usize> {
            for k in from..end {
                if del.contains(&k) {
                    continue;
                }
                match &fl[k - start].item {
                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => continue,
                    LirItem::Inst(_) => return Some(k),
                    _ => return None,
                }
            }
            None
        };
        for i in start..end {
            if delete.contains(&i)
                || !matches!(
                    &fn_lines[i - start].item,
                    LirItem::Inst(LirInst::Push(Reg16::HL))
                )
            {
                continue;
            }
            let Some(i1) = next_live(i + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i2) = next_live(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i3) = next_live(i2 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i4) = next_live(i3 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i5) = next_live(i4 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i6) = next_live(i5 + 1, &delete, &fn_lines) else {
                continue;
            };
            let ok = matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::HlInd,
                })
            ) && matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            ) && matches!(
                &fn_lines[i3 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::HlInd,
                })
            ) && matches!(
                &fn_lines[i4 - start].item,
                LirItem::Inst(LirInst::Pop(Reg16::HL))
            ) && matches!(
                &fn_lines[i5 - start].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            ) && matches!(
                &fn_lines[i6 - start].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            );
            if ok {
                delete.insert(i);
                delete.insert(i4);
                delete.insert(i5);
            }
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    out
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

fn rewrite_op8_index(op: Op8, from: IndexReg, to: IndexReg) -> Op8 {
    match op {
        Op8::Indexed(r, d) if r == from => Op8::Indexed(to, d),
        other => other,
    }
}

fn rewrite_inst_index_reg(inst: &LirInst, from: IndexReg, to: IndexReg) -> Option<LirInst> {
    let from_r16 = match from {
        IndexReg::IX => Reg16::IX,
        IndexReg::IY => Reg16::IY,
    };
    let eff = inst.effects();
    if !eff.reads.intersects(RegSet::r16(from_r16)) && !eff.writes.intersects(RegSet::r16(from_r16))
    {
        return Some(inst.clone());
    }
    match inst {
        LirInst::Ld8 { dst, src } => Some(LirInst::Ld8 {
            dst: *dst,
            src: rewrite_op8_index(*src, from, to),
        }),
        LirInst::LdInd8 { reg, disp, src } if *reg == from => Some(LirInst::LdInd8 {
            reg: to,
            disp: *disp,
            src: *src,
        }),
        LirInst::Alu8 { op, src } => Some(LirInst::Alu8 {
            op: *op,
            src: rewrite_op8_index(*src, from, to),
        }),
        LirInst::Inc8(op) => Some(LirInst::Inc8(rewrite_op8_index(*op, from, to))),
        LirInst::Dec8(op) => Some(LirInst::Dec8(rewrite_op8_index(*op, from, to))),
        LirInst::Shift8 { op, target } => Some(LirInst::Shift8 {
            op: *op,
            target: rewrite_op8_index(*target, from, to),
        }),
        LirInst::Bit { bit, target } => Some(LirInst::Bit {
            bit: *bit,
            target: rewrite_op8_index(*target, from, to),
        }),
        LirInst::Set { bit, target } => Some(LirInst::Set {
            bit: *bit,
            target: rewrite_op8_index(*target, from, to),
        }),
        LirInst::Res { bit, target } => Some(LirInst::Res {
            bit: *bit,
            target: rewrite_op8_index(*target, from, to),
        }),
        _ => None,
    }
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

/// Issue #698: In a call-free `djnz` loop over three parallel cursors:
/// - Cursor 1: strided `IY`/`IX` stepped by `add iy/ix, de` with loop-invariant `DE = stride`
/// - Cursor 2: unit-stepped (`inc`/`dec`) other index reg (`IX`/`IY`), only accessed at offset 0
/// - Cursor 3: unit-stepped (`inc`/`dec`) 16-bit cursor spilled to a private `__aun_ram` slot,
///   with `HL` otherwise free in the loop
///
/// Reassigns Cursor 1 -> `IX` (stepping via `push bc; ld bc, stride; add ix, bc; pop bc`),
/// Cursor 2 -> `HL` (`(hl)` + `inc/dec hl`), and Cursor 3 -> `DE` (`(de)` + `inc/dec de`).
/// This frees `IY` completely (subsequently stripped by `cleanup_hal_leftovers`) and eliminates
/// all `__aun_ram` cursor spills and reloads.
pub(super) fn promote_three_cursor_strided_loop(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    if fn_private_ranges.is_empty() {
        return lines.to_vec().into();
    }
    let uchiguri_base = super::detect_uchiguri_base(lines).unwrap_or(0);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let priv_ranges = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(|v| v.as_slice()),
            _ => None,
        };
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let Some(ranges) = priv_ranges else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if ranges.is_empty() || !is_call_free_local_fn(&kinds, start, end, &label_pos) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let in_priv = |addr: &SymExpr| -> bool {
            let abs_opt = match addr {
                SymExpr::Sym(s) if s == "__aun_ram" => Some(uchiguri_base),
                SymExpr::SymOffset(s, off) if s == "__aun_ram" && *off >= 0 => {
                    Some(uchiguri_base.wrapping_add(*off as u16))
                }
                _ => None,
            };
            abs_opt.is_some_and(|a| ranges.iter().any(|&(lo, hi)| a >= lo && a < hi))
        };

        // Find a single `djnz <hdr>` or `dec b; jp/jr nz, <hdr>` loop in this function.
        let mut djnz_found: Option<(usize, usize)> = None;
        for idx in start..end {
            let back_target: Option<&str> = match &lines[idx].item {
                LirItem::Inst(LirInst::Djnz(target)) => Some(target.as_str()),
                LirItem::Inst(
                    LirInst::Jp {
                        cond: Some(Cond::NZ),
                        target,
                    }
                    | LirInst::Jr {
                        cond: Some(Cond::NZ),
                        target,
                    },
                ) if idx > start
                    && matches!(
                        &lines[idx - 1].item,
                        LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::B)))
                    ) =>
                {
                    Some(target.as_str())
                }
                _ => None,
            };
            if let Some(target) = back_target
                && let Some(&hdr) = label_pos.get(target)
                && hdr < idx
            {
                if djnz_found.is_some() {
                    djnz_found = None;
                    break;
                }
                djnz_found = Some((hdr, idx));
            }
        }
        let Some((hdr, djnz_pos)) = djnz_found else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        // Ensure no pushes/pops inside the loop and no control flow escaping/entering weirdly.
        let mut loop_clean = true;
        let mut add_de_idx: Option<(usize, IndexReg)> = None;
        for (idx, line) in lines.iter().enumerate().take(djnz_pos + 1).skip(hdr + 1) {
            match &line.item {
                LirItem::Inst(LirInst::Push(_) | LirInst::Pop(_) | LirInst::ExDeHl) => {
                    loop_clean = false;
                    break;
                }
                LirItem::Inst(LirInst::Add16 {
                    dst: r @ (Reg16::IX | Reg16::IY),
                    src: Reg16::DE,
                }) => {
                    if add_de_idx.is_some() {
                        loop_clean = false;
                        break;
                    }
                    let ireg = if *r == Reg16::IX {
                        IndexReg::IX
                    } else {
                        IndexReg::IY
                    };
                    add_de_idx = Some((idx, ireg));
                }
                LirItem::Inst(
                    LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
                ) => {
                    if let Some(&tpos) = label_pos.get(target.as_str()) {
                        if tpos < hdr || tpos > djnz_pos {
                            loop_clean = false;
                            break;
                        }
                    } else {
                        loop_clean = false;
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some((strided_step_pos, strided_reg)) = add_de_idx else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if !loop_clean {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let unit_reg = match strided_reg {
            IndexReg::IX => IndexReg::IY,
            IndexReg::IY => IndexReg::IX,
        };
        let strided_r16 = match strided_reg {
            IndexReg::IX => Reg16::IX,
            IndexReg::IY => Reg16::IY,
        };
        let unit_r16 = match unit_reg {
            IndexReg::IX => Reg16::IX,
            IndexReg::IY => Reg16::IY,
        };

        // Also allow `ld de, <stride>` immediately before `add strided_reg, de` inside the loop
        // when it was not hoisted to the preheader (#734).
        let in_loop_de_init: Option<(usize, SymExpr)> = if strided_step_pos > hdr + 1
            && let LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val,
            }) = &lines[strided_step_pos - 1].item
        {
            Some((strided_step_pos - 1, val.clone()))
        } else {
            None
        };
        let in_loop_de_pos = in_loop_de_init.as_ref().map(|(p, _)| *p);

        // Verify DE is untouched in the loop except `add strided_reg, de` (and optional `ld de, stride`).
        let de_mask = RegSet::r16(Reg16::DE);
        let de_only_at_add = ((hdr + 1)..=djnz_pos).all(|idx| {
            if idx == strided_step_pos || Some(idx) == in_loop_de_pos {
                return true;
            }
            if let LirItem::Inst(inst) = &lines[idx].item {
                let eff = inst.effects();
                !eff.reads.intersects(de_mask) && !eff.writes.intersects(de_mask)
            } else {
                true
            }
        });
        if !de_only_at_add {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Locate the immediate preheader basic block `(pre_start..hdr)` preceding `hdr`,
        // allowing arbitrary straight-line / branching code earlier in the function (#710).
        let mut pre_start = start;
        for idx in (start + 1..hdr).rev() {
            match &lines[idx].item {
                LirItem::Label(_) => {
                    pre_start = idx;
                    break;
                }
                LirItem::Inst(inst) if inst.effects().flow != ControlFlow::Next => {
                    pre_start = idx;
                    break;
                }
                _ => {}
            }
        }
        // Scan `(pre_start..hdr)` for:
        // - `ld de, stride`
        // - `ld strided_r16, init_strided`
        // - `ld unit_r16, init_unit`
        // - `ld hl, init_spill; ld (spill_sym), hl` (with `spill_sym` in `in_priv`)
        let mut pre_ok = true;
        let mut de_init_pos: Option<(usize, SymExpr)> = None;
        let mut strided_init_pos: Option<usize> = None;
        let mut unit_init_pos: Option<usize> = None;
        let mut spill_init: Option<(usize, usize, SymExpr, SymExpr)> = None;
        let mut last_hl_imm: Option<(usize, SymExpr)> = None;
        for (idx, line) in lines.iter().enumerate().take(hdr).skip(pre_start + 1) {
            match &line.item {
                LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val,
                }) => {
                    de_init_pos = Some((idx, val.clone()));
                }
                LirItem::Inst(LirInst::Ld16Imm { dst, .. }) if *dst == strided_r16 => {
                    strided_init_pos = Some(idx);
                }
                LirItem::Inst(LirInst::Ld16Imm { dst, .. }) if *dst == unit_r16 => {
                    unit_init_pos = Some(idx);
                }
                LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val,
                }) => {
                    last_hl_imm = Some((idx, val.clone()));
                }
                LirItem::Inst(LirInst::St16Mem {
                    addr,
                    src: Reg16::HL,
                }) if in_priv(addr) => {
                    if let Some((hl_pos, hl_val)) = last_hl_imm.take()
                        && spill_init.is_none()
                    {
                        spill_init = Some((hl_pos, idx, hl_val, addr.clone()));
                    } else {
                        pre_ok = false;
                        break;
                    }
                }
                LirItem::Inst(inst) => {
                    let eff = inst.effects();
                    if eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                        last_hl_imm = None;
                    }
                }
                _ => {}
            }
        }
        let (
            Some(s_init_pos),
            Some(u_init_pos),
            Some((sp_hl_pos, sp_st_pos, spill_init_val, spill_sym)),
        ) = (strided_init_pos, unit_init_pos, spill_init)
        else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let Some((de_pos, stride_val, de_in_preheader)) = (match (de_init_pos, in_loop_de_init) {
            (Some((p, v)), _) => Some((p, v, true)),
            (None, Some((_, v))) => Some((sp_hl_pos, v, false)),
            (None, None) => None,
        }) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        // Ensure no other instruction in the preheader after each init clobbers its new register.
        let pre_interfere = |from: usize, mask: RegSet| -> bool {
            ((from + 1)..hdr).any(|idx| {
                if idx == sp_hl_pos
                    || idx == sp_st_pos
                    || (de_in_preheader && idx == de_pos)
                    || idx == s_init_pos
                    || idx == u_init_pos
                {
                    return false;
                }
                if let LirItem::Inst(inst) = &lines[idx].item {
                    let eff = inst.effects();
                    eff.reads.intersects(mask) || eff.writes.intersects(mask)
                } else {
                    false
                }
            })
        };
        if !pre_ok
            || pre_interfere(u_init_pos, RegSet::r16(Reg16::HL))
            || pre_interfere(s_init_pos, RegSet::r16(Reg16::IX))
            || pre_interfere(de_pos, RegSet::r16(Reg16::DE))
        {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Ensure `HL` and `DE` are dead after the loop, and neither `IX`/`IY` is read after the loop
        // (only `pop ix`/`pop iy`).
        let hl_de_dead = is_dead_at(
            lines,
            &kinds,
            end,
            &label_pos,
            djnz_pos + 1,
            RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE),
            FlagSet::NONE,
        );
        let idx_dead_after = ((djnz_pos + 1)..end).all(|idx| match &lines[idx].item {
            LirItem::Inst(LirInst::Pop(Reg16::IX | Reg16::IY)) => true,
            LirItem::Inst(inst) => {
                let eff = inst.effects();
                !eff.reads
                    .intersects(RegSet::r16(Reg16::IX) | RegSet::r16(Reg16::IY))
            }
            _ => true,
        });
        let spill_unused_outside = (start..end).all(|idx| {
            if idx == sp_st_pos || (idx > hdr && idx <= djnz_pos) {
                return true;
            }
            // The three cursor initializers (`ld iy/ix/hl, base`) are verified dead after the loop
            // and only walk their own non-private arrays, so they cannot alias the private spill.
            if (idx == sp_hl_pos || idx == s_init_pos || idx == u_init_pos)
                && matches!(
                    &lines[idx].item,
                    LirItem::Inst(LirInst::Ld16Imm { val, .. }) if !in_priv(val)
                )
            {
                return true;
            }
            !overlaps_sym(&lines[idx], &spill_sym, 2, Some(uchiguri_base))
        });
        if !hl_de_dead || !idx_dead_after || !spill_unused_outside {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Classify every `HL` / `spill_sym` use inside the loop.
        enum SpillAction {
            Delete,
            Replace(Vec<LirInst>),
        }
        let mut spill_actions: HashMap<usize, SpillAction> = HashMap::new();
        let hl_mask = RegSet::r16(Reg16::HL);
        let mut body_ok = true;
        let mut idx = hdr + 1;
        while idx <= djnz_pos {
            if let LirItem::Inst(LirInst::Ld16Mem {
                dst: Reg16::HL,
                addr,
            }) = &lines[idx].item
                && addr == &spill_sym
            {
                // Pattern A: `ld hl, (spill); inc/dec hl; ld (spill), hl` -> `inc/dec de`
                if idx + 2 <= djnz_pos
                    && let LirItem::Inst(
                        step @ (LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL)),
                    ) = &lines[idx + 1].item
                    && matches!(
                        &lines[idx + 2].item,
                        LirItem::Inst(LirInst::St16Mem {
                            addr: a2,
                            src: Reg16::HL,
                        }) if a2 == &spill_sym
                    )
                {
                    let de_step = if matches!(step, LirInst::Inc16(_)) {
                        LirInst::Inc16(Reg16::DE)
                    } else {
                        LirInst::Dec16(Reg16::DE)
                    };
                    spill_actions.insert(idx, SpillAction::Replace(vec![de_step]));
                    spill_actions.insert(idx + 1, SpillAction::Delete);
                    spill_actions.insert(idx + 2, SpillAction::Delete);
                    idx += 3;
                    continue;
                }
                // Pattern B: `ld hl, (spill); ld (hl), imm` -> `xor a / ld a, imm; ld (de), a`
                if idx < djnz_pos {
                    match &lines[idx + 1].item {
                        LirItem::Inst(LirInst::StHlInd8 { src: Op8::Imm(v) })
                            if is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                idx + 2,
                                RegSet::r8(Reg8::A),
                                FlagSet::ALL,
                            ) =>
                        {
                            let load_a = if *v == 0 {
                                LirInst::Alu8 {
                                    op: AluOp8::Xor,
                                    src: Op8::Reg(Reg8::A),
                                }
                            } else {
                                LirInst::Ld8 {
                                    dst: Reg8::A,
                                    src: Op8::Imm(*v),
                                }
                            };
                            spill_actions.insert(idx, SpillAction::Delete);
                            spill_actions.insert(
                                idx + 1,
                                SpillAction::Replace(vec![load_a, LirInst::StInd16A(Reg16::DE)]),
                            );
                            idx += 2;
                            continue;
                        }
                        LirItem::Inst(LirInst::StHlInd8 {
                            src: Op8::Reg(Reg8::A),
                        }) => {
                            spill_actions.insert(idx, SpillAction::Delete);
                            spill_actions.insert(
                                idx + 1,
                                SpillAction::Replace(vec![LirInst::StInd16A(Reg16::DE)]),
                            );
                            idx += 2;
                            continue;
                        }
                        LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src: Op8::HlInd,
                        }) => {
                            spill_actions.insert(idx, SpillAction::Delete);
                            spill_actions.insert(
                                idx + 1,
                                SpillAction::Replace(vec![LirInst::LdAInd16(Reg16::DE)]),
                            );
                            idx += 2;
                            continue;
                        }
                        _ => {}
                    }
                }
                body_ok = false;
                break;
            }
            if overlaps_sym(&lines[idx], &spill_sym, 2, Some(uchiguri_base)) {
                body_ok = false;
                break;
            }
            if let LirItem::Inst(inst) = &lines[idx].item {
                let eff = inst.effects();
                if eff.reads.intersects(hl_mask) || eff.writes.intersects(hl_mask) {
                    body_ok = false;
                    break;
                }
                if idx != strided_step_pos
                    && (rewrite_inst_index_reg(inst, strided_reg, IndexReg::IX).is_none()
                        || rewrite_inst_unit_to_hl(inst, unit_reg).is_none())
                {
                    body_ok = false;
                    break;
                }
            }
            idx += 1;
        }
        if !body_ok || spill_actions.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Emit transformed function!
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if Some(idx) == in_loop_de_pos {
                continue;
            }
            if idx == de_pos {
                out.push(LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: spill_init_val.clone(),
                }));
                continue;
            }
            if idx == sp_hl_pos || idx == sp_st_pos {
                continue;
            }
            if idx == s_init_pos {
                if let LirItem::Inst(LirInst::Ld16Imm { val, .. }) = &line.item {
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::IX,
                        val: val.clone(),
                    }));
                }
                continue;
            }
            if idx == u_init_pos {
                if let LirItem::Inst(LirInst::Ld16Imm { val, .. }) = &line.item {
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val: val.clone(),
                    }));
                }
                continue;
            }
            if idx == strided_step_pos {
                if let SymExpr::Addr(s) = stride_val
                    && (1..=3).contains(&s)
                {
                    for _ in 0..s {
                        out.push(LirLine::from(LirInst::Inc16(Reg16::IX)));
                    }
                } else {
                    out.push(LirLine::from(LirInst::Push(Reg16::BC)));
                    out.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::BC,
                        val: stride_val.clone(),
                    }));
                    out.push(LirLine::from(LirInst::Add16 {
                        dst: Reg16::IX,
                        src: Reg16::BC,
                    }));
                    out.push(LirLine::from(LirInst::Pop(Reg16::BC)));
                }
                continue;
            }
            if let Some(action) = spill_actions.get(&idx) {
                match action {
                    SpillAction::Delete => {}
                    SpillAction::Replace(repl) => {
                        for inst in repl {
                            out.push(LirLine::from(inst.clone()));
                        }
                    }
                }
                continue;
            }
            if idx > hdr
                && idx <= djnz_pos
                && let LirItem::Inst(inst) = &line.item
            {
                let mut cur = inst.clone();
                if unit_reg == IndexReg::IX {
                    cur = rewrite_inst_unit_to_hl(&cur, IndexReg::IX).unwrap();
                    cur = rewrite_inst_index_reg(&cur, IndexReg::IY, IndexReg::IX).unwrap();
                } else {
                    cur = rewrite_inst_unit_to_hl(&cur, IndexReg::IY).unwrap();
                }
                out.push(LirLine::from(cur));
                continue;
            }
            out.push(line.clone());
        }
    }
    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_private_aun_ram_global_de_spill_is_not_deleted() {
        let asm = "\
__aun_ram = 0xC000
foo:
    ld (__aun_ram + 0), de
    ld a, 1
    ld de, (__aun_ram + 0)
    ret ; @live=de,a
";
        let lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
        // Function's private RAM starts at 0xC010; 0xC000..0xC002 is a non-banked static mut global.
        let priv_ranges = HashMap::from([("foo".to_string(), vec![(0xC010u16, 0xC020u16)])]);
        let out = simplify_ex_de_hl_and_de_spill(&lines, &priv_ranges);
        let got = LirLine::into_legacy_lines(out.into_vec()).join("\n");
        assert!(
            got.contains("ld (__aun_ram + 0), de"),
            "non-private global store at __aun_ram + 0 must be preserved:\n{got}"
        );

        // Conversely, when 0xC000..0xC002 IS inside private ranges, the dead roundtrip IS removed.
        let priv_hit = HashMap::from([("foo".to_string(), vec![(0xC000u16, 0xC020u16)])]);
        let out2 = simplify_ex_de_hl_and_de_spill(&lines, &priv_hit);
        let got2 = LirLine::into_legacy_lines(out2.into_vec()).join("\n");
        assert!(
            !got2.contains("ld (__aun_ram + 0), de"),
            "private spill roundtrip should still be elided:\n{got2}"
        );
    }

    #[test]
    fn overlaps_sym_is_typed_and_avoids_prefix_false_matches() {
        let line_10 = LirLine::from(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: SymExpr::SymOffset("__aun_ram".into(), 10),
        });
        let sym_1 = SymExpr::SymOffset("__aun_ram".into(), 1);
        assert!(
            !overlaps_sym(&line_10, &sym_1, 1, Some(0xC000)),
            "__aun_ram + 10 must not falsely overlap __aun_ram + 1"
        );
        let ld_ix = LirLine::from(LirInst::Ld16Imm {
            dst: Reg16::IX,
            val: SymExpr::SymOffset("__aun_ram".into(), 6),
        });
        let sym_5 = SymExpr::SymOffset("__aun_ram".into(), 5);
        assert!(
            overlaps_sym(&ld_ix, &sym_5, 1, Some(0xC000)),
            "ld ix, __aun_ram + 6 must overlap __aun_ram + 5 via negative index displacement"
        );
    }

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
