//! Extended Z80 size peepholes for #459 and #460:
//! - #459.1a: Fold consecutive `add a, c1; add a, c2` -> `add a, (c1+c2)&0xFF`
//! - #459.1b: Eliminate intra-BB loop-counter spills (`ld a, r; inc/dec a; ld (S), a ... ld a, (S); ld r, a`)
//! - #459.2: Eliminate dead `HL -> BC -> HL` round-trips across `ld a, r; or a; jr cc, L`
//! - #459.3: Replace `0xHH00 + r + k2` recomputation with `inc l` / `dec l` when `HL` already holds `0xHH00 + r + k1`
//! - #460.1: `ld a, (ADDR); inc/dec a; ld (ADDR), a` -> `ld hl, ADDR; inc/dec (hl)` with `@live=`-aware liveness
//! - #460.2: Carry-preserving direct low-word store in `u32 += u32` (`push hl; ... ex de, hl; pop hl; ld (LO), hl; ex de, hl; ld (HI), hl`)
//! - #460.3: Hoist `ld hl, ADDR` across test-and-set + adjacent `ld hl, BASE + N±1` -> `inc/dec hl`
//! - #460.4: Eliminate dead `xor a` across flag-neutral stores/loads + `ld d, h; ld e, l; call F` -> `ex de, hl`

use super::buffer::LineBuffer;
use crate::lir::LirLine;
use std::collections::{HashMap, HashSet};

/// Applies all #459 and #460 Z80 size peepholes to a Z80 `LineBuffer`.
pub(super) fn optimize_z80_size_peepholes_ext2(
    buf: &LineBuffer,
    multi_fn_ram_syms: Option<&HashSet<String>>,
) -> (LineBuffer, bool) {
    let mut lines: Vec<LirLine> = buf.to_vec();
    let any_changed = optimize_lines(&mut lines, multi_fn_ram_syms);
    (LineBuffer::from(lines), any_changed)
}

/// #504: steps `ld hl, BASE + N` to an adjacent address via `inc hl` / `dec hl`. This hides
/// the address from the RAM-slot passes in the fixed-point loop (dead-store elimination and
/// spill promotion see only direct `(ADDR)` / `ld rr, ADDR` references), so it runs once,
/// after that loop has converged.
pub(super) fn fold_adjacent_hl_sym_addrs_final(buf: &LineBuffer) -> LineBuffer {
    use crate::lir::{ControlFlow, LirInst, LirItem, Reg16, RegSet, SymExpr};

    let sym_base_off = |expr: &SymExpr| -> Option<(String, i32)> {
        match expr {
            SymExpr::Sym(s) => Some((s.clone(), 0)),
            SymExpr::SymOffset(s, off) => Some((s.clone(), i32::from(*off))),
            SymExpr::Addr(_) => None,
        }
    };

    let mut out: Vec<LirLine> = Vec::with_capacity(buf.len());
    let mut hl_addr: Option<(String, i32)> = None;
    let mut changed = false;

    for line in buf.iter() {
        if line.inline_asm || line.annotations.barrier || line.annotations.region.is_some() {
            hl_addr = None;
            out.push(line.clone());
            continue;
        }
        match &line.item {
            LirItem::Blank | LirItem::Comment(_) => {
                out.push(line.clone());
            }
            LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val,
            }) => {
                if let Some((base, off)) = sym_base_off(val) {
                    if let Some((ref cur_base, cur_off)) = hl_addr
                        && cur_base == &base
                    {
                        let delta = off - cur_off;
                        if (-2..=2).contains(&delta) {
                            let step = if delta > 0 {
                                LirInst::Inc16(Reg16::HL)
                            } else {
                                LirInst::Dec16(Reg16::HL)
                            };
                            for _ in 0..delta.abs() {
                                out.push(LirLine::from(step.clone()));
                            }
                            hl_addr = Some((base, off));
                            changed = true;
                            continue;
                        }
                    }
                    hl_addr = Some((base, off));
                } else {
                    hl_addr = None;
                }
                out.push(line.clone());
            }
            LirItem::Inst(LirInst::Inc16(Reg16::HL)) => {
                if let Some((_, ref mut off)) = hl_addr {
                    *off += 1;
                }
                out.push(line.clone());
            }
            LirItem::Inst(LirInst::Dec16(Reg16::HL)) => {
                if let Some((_, ref mut off)) = hl_addr {
                    *off -= 1;
                }
                out.push(line.clone());
            }
            LirItem::Inst(inst) => {
                let eff = inst.effects();
                let cond_br = matches!(
                    eff.flow,
                    ControlFlow::Branch {
                        conditional: true,
                        ..
                    }
                );
                if eff.is_reg_opaque()
                    || (!cond_br && eff.flow != ControlFlow::Next)
                    || eff.writes.intersects(RegSet::r16(Reg16::HL))
                {
                    hl_addr = None;
                }
                out.push(line.clone());
            }
            _ => {
                hl_addr = None;
                out.push(line.clone());
            }
        }
    }

    if !changed {
        return LineBuffer::from(buf.to_vec());
    }
    LineBuffer::from(out)
}

/// #560: coalesces consecutive `pop rr; <middle>; push rr` save/restore boundaries for `BC`/`DE`
/// across back-to-back calls in the same basic block.
///
/// Removing both `pop rr` and `push rr` keeps the previously pushed value of `rr` on top of the
/// stack across `<middle>` without restoring it into `rr` yet. This is sound when:
/// 1. `<middle>` never reads or writes `rr`, never transfers control, never observes `SP` directly,
///    and keeps `SP` balanced (`sp_depth >= 0` throughout and `0` at `push rr`); and
/// 2. Every sub-register of `rr` is dead immediately after `push rr` (overwritten before any read,
///    with `call` instructions checked against their `@uses=` annotation).
pub(super) fn coalesce_pop_push_pairs(buf: &LineBuffer) -> (LineBuffer, bool) {
    use crate::lir::{ControlFlow, LirInst, LirItem, Reg16, RegSet, StackEffect};

    let mut lines: Vec<LirLine> = buf.to_vec();
    let mut any_changed = false;

    for _ in 0..8 {
        let n = lines.len();
        let mut deleted = vec![false; n];
        let mut pass_changed = false;
        let mut i = 0usize;
        while i < n {
            if deleted[i] || lines[i].inline_asm || lines[i].annotations.barrier {
                i += 1;
                continue;
            }
            // Eliminate adjacent no-op `push rr; pop rr` pairs (e.g. `push af; pop af` left behind
            // after dead-store elimination removes an intervening instruction, #597).
            if lines[i].annotations.region.is_none()
                && let LirItem::Inst(LirInst::Push(r_push)) = lines[i].item
            {
                let mut j = i + 1;
                while j < n {
                    if deleted[j] {
                        j += 1;
                        continue;
                    }
                    if lines[j].inline_asm
                        || lines[j].annotations.barrier
                        || lines[j].annotations.region.is_some()
                    {
                        break;
                    }
                    match lines[j].item {
                        LirItem::Comment(_) | LirItem::Blank => {
                            j += 1;
                        }
                        LirItem::Inst(LirInst::Pop(r_pop)) if r_pop == r_push => {
                            deleted[i] = true;
                            deleted[j] = true;
                            pass_changed = true;
                            any_changed = true;
                            break;
                        }
                        _ => break,
                    }
                }
                if deleted[i] {
                    i += 1;
                    continue;
                }
            }
            let reg = match lines[i].item {
                LirItem::Inst(LirInst::Pop(r @ (Reg16::BC | Reg16::DE))) => r,
                _ => {
                    i += 1;
                    continue;
                }
            };
            let reg_bits = RegSet::r16(reg);
            let sp_bits = RegSet::r16(Reg16::SP);

            let mut sp_depth: i32 = 0;
            let mut matched_push: Option<usize> = None;
            for (k, line) in lines.iter().enumerate().skip(i + 1) {
                if deleted[k] {
                    continue;
                }
                if line.inline_asm || line.annotations.barrier || line.annotations.region.is_some()
                {
                    break;
                }
                match &line.item {
                    LirItem::Comment(_) | LirItem::Blank => continue,
                    LirItem::Inst(inst) => {
                        if matches!(inst, LirInst::Push(r2) if *r2 == reg) && sp_depth == 0 {
                            matched_push = Some(k);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque() || eff.flow != ControlFlow::Next {
                            break;
                        }
                        if eff.reads.intersects(reg_bits) || eff.writes.intersects(reg_bits) {
                            break;
                        }
                        if matches!(inst, LirInst::ExSpHl | LirInst::ExSpIndex(_)) {
                            break;
                        }
                        match inst {
                            LirInst::Push(_) => {
                                sp_depth += 2;
                            }
                            LirInst::Pop(_) => {
                                if sp_depth < 2 {
                                    break;
                                }
                                sp_depth -= 2;
                            }
                            _ => {
                                if eff.stack != StackEffect::Adjust(0)
                                    || eff.reads.intersects(sp_bits)
                                    || eff.writes.intersects(sp_bits)
                                {
                                    break;
                                }
                            }
                        }
                    }
                    _ => break,
                }
            }

            if let Some(push_idx) = matched_push {
                // Verify every sub-register of `reg` is overwritten before being read after `push_idx`.
                let mut need = reg_bits;
                let mut dead = false;
                for (m, line) in lines.iter().enumerate().skip(push_idx + 1) {
                    if deleted[m] {
                        continue;
                    }
                    if line.inline_asm
                        || line.annotations.barrier
                        || line.annotations.region.is_some()
                    {
                        break;
                    }
                    match &line.item {
                        LirItem::Comment(_) | LirItem::Blank => continue,
                        LirItem::Inst(LirInst::Call { target, cond: None }) => {
                            if line.annotations.stack_args
                                || super::liveness::is_stack_arg_runtime_helper(target)
                            {
                                break;
                            }
                            let Some(uses) = &line.annotations.uses else {
                                break;
                            };
                            let mut call_reads = RegSet::NONE;
                            for &r8 in uses {
                                call_reads |= RegSet::r8(r8);
                            }
                            if call_reads.intersects(need) {
                                break;
                            }
                        }
                        LirItem::Inst(inst) => {
                            let eff = inst.effects();
                            if eff.is_reg_opaque() || eff.flow != ControlFlow::Next {
                                break;
                            }
                            if eff.reads.intersects(need) {
                                break;
                            }
                            need = need.without(eff.writes);
                            if need == RegSet::NONE {
                                dead = true;
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                if dead {
                    deleted[i] = true;
                    deleted[push_idx] = true;
                    pass_changed = true;
                    i = push_idx + 1;
                    continue;
                }
            }
            i += 1;
        }

        if !pass_changed {
            break;
        }
        any_changed = true;
        lines = lines
            .into_iter()
            .enumerate()
            .filter_map(|(idx, line)| (!deleted[idx]).then_some(line))
            .collect();
    }

    (LineBuffer::from(lines), any_changed)
}

fn optimize_lines(lines: &mut Vec<LirLine>, multi_fn_ram_syms: Option<&HashSet<String>>) -> bool {
    let mut any_changed = false;

    if fold_consecutive_add_a_imm(lines) {
        any_changed = true;
    }
    if fold_loop_counter_spill(lines, multi_fn_ram_syms) {
        any_changed = true;
    }
    if fold_hl_bc_hl_roundtrip(lines) {
        any_changed = true;
    }
    if fold_hl_page_offset_step(lines) {
        any_changed = true;
    }
    if fold_u32_carry_preserving_direct_store(lines) {
        any_changed = true;
    }
    if fold_hoist_hl_test_and_set(lines) {
        any_changed = true;
    }
    if fold_dead_xor_a_and_ex_de_hl_call(lines) {
        any_changed = true;
    }
    if fold_hoist_ptr_inc_across_gap(lines) {
        any_changed = true;
    }
    if fold_two_sided_u8_clamp_in_a(lines) {
        any_changed = true;
    }
    if fold_de_imm_add_hl_ldir_wrappers(lines) {
        any_changed = true;
    }

    any_changed
}

// ---------------------------------------------------------------------------
// Typed LIR helpers
// ---------------------------------------------------------------------------

use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, Op8, Reg8, Reg16, RegSet, SymExpr,
};

fn is_blank_or_comment(line: &LirLine) -> bool {
    matches!(line.item, LirItem::Blank | LirItem::Comment(_))
}

fn next_code(lines: &[LirLine], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        if !is_blank_or_comment(&lines[i]) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn next_live_code(lines: &[LirLine], deleted: &[bool], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        if !deleted[i] && !is_blank_or_comment(&lines[i]) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn label_of(line: &LirLine) -> Option<&str> {
    match &line.item {
        LirItem::Label(l) => Some(l.as_str()),
        _ => None,
    }
}

fn inst_of(line: &LirLine) -> Option<&LirInst> {
    match &line.item {
        LirItem::Inst(inst) => Some(inst),
        _ => None,
    }
}

fn is_aun_ram_sym(sym: &SymExpr) -> bool {
    matches!(sym, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s == "__aun_ram")
}

fn build_label_map(lines: &[LirLine]) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(lbl) = label_of(line) {
            map.insert(lbl.to_string(), i);
        }
    }
    map
}

fn reg_dead_after(lines: &[LirLine], start: usize, regs: RegSet, flags: FlagSet) -> bool {
    if start >= lines.len() {
        return false;
    }
    let kinds: Vec<super::RuleKind> = lines.iter().map(super::rule_view).collect();
    let fn_spans = super::liveness::collect_fn_spans(lines, &kinds);
    let (fn_s, fn_e) = fn_spans
        .iter()
        .copied()
        .find(|&(s, e)| start >= s && start < e)
        .unwrap_or((0, lines.len()));
    let label_pos = super::liveness::build_label_pos(&kinds, fn_s, fn_e);
    super::liveness::is_dead_at(lines, &kinds, fn_e, &label_pos, start, regs, flags)
}

fn reg_dead_after_abi(lines: &[LirLine], start: usize, regs: RegSet) -> bool {
    if start >= lines.len() {
        return false;
    }
    let kinds: Vec<super::RuleKind> = lines.iter().map(super::rule_view).collect();
    let fn_spans = super::liveness::collect_fn_spans(lines, &kinds);
    let (fn_s, fn_e) = fn_spans
        .iter()
        .copied()
        .find(|&(s, e)| start >= s && start < e)
        .unwrap_or((0, lines.len()));
    let label_pos = super::liveness::build_label_pos(&kinds, fn_s, fn_e);
    super::liveness::is_dead_at_for_bc_removal(
        lines,
        &kinds,
        fn_e,
        &label_pos,
        start,
        regs,
        FlagSet::NONE,
    )
}

fn inst_reads_hl(line: &LirLine) -> bool {
    match &line.item {
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || matches!(
                    eff.flow,
                    ControlFlow::Call { .. } | ControlFlow::Unknown | ControlFlow::Indirect { .. }
                )
                || eff.reads.intersects(RegSet::r16(Reg16::HL))
        }
        _ => false,
    }
}

fn inst_touches_reg8(line: &LirLine, reg: Reg8) -> bool {
    match &line.item {
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || eff.flow != ControlFlow::Next
                || (eff.reads | eff.writes).intersects(RegSet::r8(reg))
        }
        _ => false,
    }
}

fn inst_writes_hl(line: &LirLine) -> bool {
    match &line.item {
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || eff.flow != ControlFlow::Next
                || eff.writes.intersects(RegSet::r16(Reg16::HL))
        }
        _ => false,
    }
}

fn retain_non_deleted(lines: &mut Vec<LirLine>, deleted: &[bool]) {
    let mut idx = 0usize;
    lines.retain(|_| {
        let keep = !deleted[idx];
        idx += 1;
        keep
    });
}

fn fold_de_imm_add_hl_ldir_wrappers(lines: &mut Vec<LirLine>) -> bool {
    let mut changed = false;
    let mut out = Vec::with_capacity(lines.len() + 8);
    let mut i = 0usize;
    let n = lines.len();

    while i < n {
        // 1. Page-aligned `0xHH00 + r` via `#599` `ld de, 0xHH00; add hl, de; ex de, hl` (-4 B).
        if let Some(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(r @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
        }) = inst_of(&lines[i])
            && let Some(i1) = next_code(lines, i + 1)
            && matches!(
                inst_of(&lines[i1]),
                Some(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(0)
                })
            )
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(base_u16),
            }) = inst_of(&lines[i2])
            && (*base_u16 & 0x00FF) == 0
            && let Some(i3) = next_code(lines, i2 + 1)
            && matches!(
                inst_of(&lines[i3]),
                Some(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE
                })
            )
            && let Some(i4) = next_code(lines, i3 + 1)
            && matches!(inst_of(&lines[i4]), Some(LirInst::ExDeHl))
            && !lines[i..=i4].iter().any(|l| l.annotations.region.is_some())
            && reg_dead_after(lines, i4 + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
        {
            let hi = (*base_u16 >> 8) as u8;
            if *r == Reg8::D {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Reg(Reg8::D),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Imm(hi),
                }));
            } else {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Imm(hi),
                }));
                if *r != Reg8::E {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(*r),
                    }));
                }
            }
            changed = true;
            i = i4 + 1;
            continue;
        }

        // 2. Leaf `ldir` wrapper (`#422.3`) after `#599` puts `BASE` in `DE` directly.
        if let Some(LirInst::StMem8 {
            addr: m_pos,
            src: Reg8::A,
        }) = inst_of(&lines[i])
            && is_aun_ram_sym(m_pos)
            && let Some(i1) = next_code(lines, i + 1)
            && matches!(
                inst_of(&lines[i1]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C)
                })
            )
            && let Some(i2) = next_code(lines, i1 + 1)
            && matches!(
                inst_of(&lines[i2]),
                Some(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A)
                })
            )
            && let Some(i3) = next_code(lines, i2 + 1)
            && matches!(inst_of(&lines[i3]), Some(LirInst::Ret(Some(Cond::Z))))
            && let Some(i4) = next_code(lines, i3 + 1)
        {
            let parsed: Option<(&SymExpr, &SymExpr, usize)> =
                if matches!(inst_of(&lines[i4]), Some(LirInst::ExDeHl))
                    && let Some(i5) = next_code(lines, i4 + 1)
                    && let Some(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: base_sym,
                    }) = inst_of(&lines[i5])
                    && let Some(i6) = next_code(lines, i5 + 1)
                    && let Some(LirInst::St16Mem {
                        addr: m_src,
                        src: Reg16::HL,
                    }) = inst_of(&lines[i6])
                    && is_aun_ram_sym(m_src)
                    && let Some(i7) = next_code(lines, i6 + 1)
                    && let Some(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: m_pos2,
                    }) = inst_of(&lines[i7])
                    && m_pos2 == m_pos
                    && let Some(i8) = next_code(lines, i7 + 1)
                    && matches!(
                        inst_of(&lines[i8]),
                        Some(LirInst::Ld8 {
                            dst: Reg8::L,
                            src: Op8::Reg(Reg8::A)
                        })
                    )
                    && let Some(i9) = next_code(lines, i8 + 1)
                    && matches!(
                        inst_of(&lines[i9]),
                        Some(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm(0)
                        })
                    )
                    && let Some(i10) = next_code(lines, i9 + 1)
                    && matches!(
                        inst_of(&lines[i10]),
                        Some(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::DE
                        })
                    )
                    && let Some(i11) = next_code(lines, i10 + 1)
                    && matches!(inst_of(&lines[i11]), Some(LirInst::ExDeHl))
                {
                    Some((m_src, base_sym, i11))
                } else {
                    let src_spill = if let Some(LirInst::St16Mem {
                        addr: m_src,
                        src: Reg16::DE,
                    }) = inst_of(&lines[i4])
                        && is_aun_ram_sym(m_src)
                    {
                        Some((m_src, i4))
                    } else if matches!(inst_of(&lines[i4]), Some(LirInst::ExDeHl))
                        && let Some(i5) = next_code(lines, i4 + 1)
                        && let Some(LirInst::St16Mem {
                            addr: m_src,
                            src: Reg16::HL,
                        }) = inst_of(&lines[i5])
                        && is_aun_ram_sym(m_src)
                    {
                        Some((m_src, i5))
                    } else {
                        None
                    };
                    if let Some((m_src, isrc)) = src_spill
                        && let Some(i5) = next_code(lines, isrc + 1)
                        && let Some(LirInst::LdMem8 {
                            dst: Reg8::A,
                            addr: m_pos2,
                        }) = inst_of(&lines[i5])
                        && m_pos2 == m_pos
                        && let Some(i6) = next_code(lines, i5 + 1)
                        && matches!(
                            inst_of(&lines[i6]),
                            Some(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(Reg8::A)
                            })
                        )
                        && let Some(i7) = next_code(lines, i6 + 1)
                        && matches!(
                            inst_of(&lines[i7]),
                            Some(LirInst::Ld8 {
                                dst: Reg8::H,
                                src: Op8::Imm(0)
                            })
                        )
                        && let Some(i8) = next_code(lines, i7 + 1)
                        && let Some(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: base_sym,
                        }) = inst_of(&lines[i8])
                        && let Some(i9) = next_code(lines, i8 + 1)
                        && matches!(
                            inst_of(&lines[i9]),
                            Some(LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::DE
                            })
                        )
                        && let Some(i10) = next_code(lines, i9 + 1)
                        && matches!(inst_of(&lines[i10]), Some(LirInst::ExDeHl))
                    {
                        Some((m_src, base_sym, i10))
                    } else {
                        None
                    }
                };
            if let Some((m_src, base_sym, i_end)) = parsed
                && let Some(mut nxt) = next_code(lines, i_end + 1)
            {
                if matches!(
                    inst_of(&lines[nxt]),
                    Some(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C)
                    })
                ) && let Some(nn) = next_code(lines, nxt + 1)
                {
                    nxt = nn;
                }
                if let Some(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr: m_src2,
                }) = inst_of(&lines[nxt])
                    && m_src2 == m_src
                    && let Some(i_b0) = next_code(lines, nxt + 1)
                    && matches!(
                        inst_of(&lines[i_b0]),
                        Some(LirInst::Ld8 {
                            dst: Reg8::B,
                            src: Op8::Imm(0)
                        })
                    )
                    && let Some(i_ldir) = next_code(lines, i_b0 + 1)
                    && matches!(inst_of(&lines[i_ldir]), Some(LirInst::Ldir))
                    && let Some(i_ret) = next_code(lines, i_ldir + 1)
                    && matches!(inst_of(&lines[i_ret]), Some(LirInst::Ret(None)))
                {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Imm(0),
                    }));
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    }));
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(Reg8::C),
                    }));
                    out.push(LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    }));
                    out.push(lines[i3].clone());
                    if let SymExpr::Addr(u) = base_sym
                        && (*u & 0x00FF) == 0
                    {
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm((*u >> 8) as u8),
                        }));
                        out.push(LirLine::from(LirInst::ExDeHl));
                    } else {
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Imm(0),
                        }));
                        out.push(LirLine::from(LirInst::Push(Reg16::DE)));
                        out.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: base_sym.clone(),
                        }));
                        out.push(LirLine::from(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::DE,
                        }));
                        out.push(LirLine::from(LirInst::ExDeHl));
                        out.push(LirLine::from(LirInst::Pop(Reg16::HL)));
                    }
                    out.push(LirLine::from(LirInst::Ldir));
                    out.push(lines[i_ret].clone());
                    changed = true;
                    i = i_ret + 1;
                    continue;
                }
            }
        }

        out.push(lines[i].clone());
        i += 1;
    }
    if changed {
        *lines = out;
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 1 (#459.1a): Consecutive `add a, c1; add a, c2` -> `add a, (c1+c2)&0xFF`
// ---------------------------------------------------------------------------

fn fold_consecutive_add_a_imm(lines: &mut Vec<LirLine>) -> bool {
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        if let Some(LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Imm(c1),
        }) = inst_of(&lines[i])
            && let Some(n1) = next_code(lines, i + 1)
            && let Some(LirInst::Alu8 {
                op: AluOp8::Add,
                src: Op8::Imm(c2),
            }) = inst_of(&lines[n1])
            && reg_dead_after(lines, n1 + 1, RegSet::NONE, FlagSet::ALL)
        {
            let sum = c1.wrapping_add(*c2);
            if sum == 0 {
                deleted[i] = true;
                deleted[n1] = true;
            } else {
                lines[i] = LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Add,
                    src: Op8::Imm(sum),
                });
                deleted[n1] = true;
            }
            changed = true;
            i = n1 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 2 (#459.1b): Eliminate intra-BB loop-counter spill
// ---------------------------------------------------------------------------

fn fold_loop_counter_spill(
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
                && is_aun_ram_sym(sym)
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
        if !is_aun_ram_sym(slot) {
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
                || super::line_overlaps_ram_span(&lines[cur], &slot, 1, None)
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

// ---------------------------------------------------------------------------
// Pattern 3 (#459.2): Eliminate dead `HL -> BC -> HL` round-trips
// ---------------------------------------------------------------------------

fn is_hl_to_bc(l0: &LirLine, l1: &LirLine) -> bool {
    matches!(
        (inst_of(l0), inst_of(l1)),
        (
            Some(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Reg(Reg8::H)
            }),
            Some(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Reg(Reg8::L)
            })
        ) | (
            Some(LirInst::Ld8 {
                dst: Reg8::C,
                src: Op8::Reg(Reg8::L)
            }),
            Some(LirInst::Ld8 {
                dst: Reg8::B,
                src: Op8::Reg(Reg8::H)
            })
        )
    )
}

fn is_bc_to_hl(l0: &LirLine, l1: &LirLine) -> bool {
    matches!(
        (inst_of(l0), inst_of(l1)),
        (
            Some(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::B)
            }),
            Some(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::C)
            })
        ) | (
            Some(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(Reg8::C)
            }),
            Some(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Reg(Reg8::B)
            })
        )
    )
}

fn cond_branch_target(line: &LirLine) -> Option<(Cond, &str)> {
    match inst_of(line)? {
        LirInst::Jr {
            cond: Some(c),
            target,
        }
        | LirInst::Jp {
            cond: Some(c),
            target,
        } => Some((*c, target.as_str())),
        _ => None,
    }
}

fn fold_hl_bc_hl_roundtrip(lines: &mut Vec<LirLine>) -> bool {
    let label_pos = build_label_map(lines);
    let mut ref_count: HashMap<String, usize> = HashMap::new();
    for line in lines.iter() {
        if let Some(
            LirInst::Jr { target, .. }
            | LirInst::Jp { target, .. }
            | LirInst::Djnz(target)
            | LirInst::Call { target, .. },
        ) = inst_of(line)
        {
            *ref_count.entry(target.clone()).or_default() += 1;
        }
    }

    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        let Some(i1) = next_code(lines, i + 1) else {
            break;
        };
        if !is_hl_to_bc(&lines[i], &lines[i1]) {
            i += 1;
            continue;
        }
        let mut cur = i1 + 1;
        let mut branch_idx = None;
        let mut target_lbl = String::new();
        for _ in 0..4 {
            let Some(ni) = next_code(lines, cur) else {
                break;
            };
            if let Some((_, tgt)) = cond_branch_target(&lines[ni]) {
                branch_idx = Some(ni);
                target_lbl = tgt.to_string();
                break;
            }
            if !matches!(lines[ni].item, LirItem::Inst(_))
                || inst_touches_reg8(&lines[ni], Reg8::H)
                || inst_touches_reg8(&lines[ni], Reg8::L)
                || inst_touches_reg8(&lines[ni], Reg8::B)
                || inst_touches_reg8(&lines[ni], Reg8::C)
            {
                break;
            }
            cur = ni + 1;
        }
        let Some(br_i) = branch_idx else {
            i += 1;
            continue;
        };
        let Some(ft0) = next_code(lines, br_i + 1) else {
            i += 1;
            continue;
        };
        let Some(ft1) = next_code(lines, ft0 + 1) else {
            i += 1;
            continue;
        };
        if !is_bc_to_hl(&lines[ft0], &lines[ft1])
            || !reg_dead_after(lines, ft1 + 1, RegSet::r16(Reg16::BC), FlagSet::NONE)
        {
            i += 1;
            continue;
        }
        if ref_count.get(&target_lbl).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        let Some(&t_lbl_idx) = label_pos.get(&target_lbl) else {
            i += 1;
            continue;
        };
        let prev_is_barrier = (0..t_lbl_idx)
            .rev()
            .find(|&p| !is_blank_or_comment(&lines[p]))
            .is_some_and(|p| {
                matches!(
                    inst_of(&lines[p]),
                    Some(
                        LirInst::Ret(None)
                            | LirInst::Jp { cond: None, .. }
                            | LirInst::Jr { cond: None, .. }
                    )
                )
            });
        if !prev_is_barrier {
            i += 1;
            continue;
        }

        let Some(t0) = next_code(lines, t_lbl_idx + 1) else {
            i += 1;
            continue;
        };
        let Some(t1) = next_code(lines, t0 + 1) else {
            i += 1;
            continue;
        };
        if is_bc_to_hl(&lines[t0], &lines[t1])
            && reg_dead_after(lines, t1 + 1, RegSet::r16(Reg16::BC), FlagSet::NONE)
        {
            deleted[i] = true;
            deleted[i1] = true;
            deleted[ft0] = true;
            deleted[ft1] = true;
            deleted[t0] = true;
            deleted[t1] = true;
            changed = true;
            i = ft1 + 1;
            continue;
        }
        let is_bc_zero_test = matches!(
            (inst_of(&lines[t0]), inst_of(&lines[t1])),
            (
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::B)
                }),
                Some(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::C)
                })
            ) | (
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::C)
                }),
                Some(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::B)
                })
            )
        );
        if is_bc_zero_test
            && let Some(t2) = next_code(lines, t1 + 1)
            && let Some((_, l4)) = cond_branch_target(&lines[t2])
            && let Some(&l4_idx) = label_pos.get(l4)
            && reg_dead_after(lines, l4_idx + 1, RegSet::r16(Reg16::BC), FlagSet::NONE)
            && let Some(t3) = next_code(lines, t2 + 1)
            && let Some(t4) = next_code(lines, t3 + 1)
            && is_bc_to_hl(&lines[t3], &lines[t4])
            && reg_dead_after(lines, t4 + 1, RegSet::r16(Reg16::BC), FlagSet::NONE)
        {
            deleted[i] = true;
            deleted[i1] = true;
            deleted[ft0] = true;
            deleted[ft1] = true;
            lines[t0] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(Reg8::H),
            });
            lines[t1] = LirLine::from(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::L),
            });
            deleted[t3] = true;
            deleted[t4] = true;
            changed = true;
            i = ft1 + 1;
            continue;
        }
        i += 1;
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 4 (#459.3): `0xHH00 + r + k1` -> `0xHH00 + r + k2` via `inc l` / `dec l`
// ---------------------------------------------------------------------------

fn match_hl_page_expr(lines: &[LirLine], i: usize) -> Option<(usize, u8, Reg8, u8)> {
    let LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Reg(reg @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
    } = inst_of(&lines[i])?
    else {
        return None;
    };
    let i1 = next_code(lines, i + 1)?;
    let (off, l_idx) = match inst_of(&lines[i1])? {
        LirInst::Alu8 {
            op: AluOp8::Add,
            src: Op8::Imm(off),
        } => (*off, next_code(lines, i1 + 1)?),
        LirInst::Inc8(Op8::Reg(Reg8::A)) => (1, next_code(lines, i1 + 1)?),
        LirInst::Dec8(Op8::Reg(Reg8::A)) => (0xFF, next_code(lines, i1 + 1)?),
        _ => (0, i1),
    };
    if !matches!(
        inst_of(&lines[l_idx]),
        Some(LirInst::Ld8 {
            dst: Reg8::L,
            src: Op8::Reg(Reg8::A)
        })
    ) {
        return None;
    }
    let h_idx = next_code(lines, l_idx + 1)?;
    let LirInst::Ld8 {
        dst: Reg8::H,
        src: Op8::Imm(hi),
    } = inst_of(&lines[h_idx])?
    else {
        return None;
    };
    Some((h_idx, *hi, *reg, off))
}

fn fold_hl_page_offset_step(lines: &mut Vec<LirLine>) -> bool {
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut hl_state: Option<(u8, Reg8, u8)> = None;
    let mut i = 0;

    while i < lines.len() {
        if is_blank_or_comment(&lines[i]) {
            i += 1;
            continue;
        }
        if !matches!(lines[i].item, LirItem::Inst(_)) {
            hl_state = None;
            i += 1;
            continue;
        }

        if let Some((last_idx, hi, reg, off)) = match_hl_page_expr(lines, i) {
            if let Some((cur_hi, cur_reg, cur_off)) = hl_state
                && cur_hi == hi
                && cur_reg == reg
                && reg_dead_after(lines, last_idx + 1, RegSet::r8(Reg8::A), FlagSet::ALL)
            {
                let delta = off.wrapping_sub(cur_off) as i8;
                if (-2..=2).contains(&delta) {
                    for del in deleted.iter_mut().take(last_idx + 1).skip(i) {
                        *del = true;
                    }
                    match delta {
                        1 => {
                            deleted[i] = false;
                            lines[i] = LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L)));
                        }
                        -1 => {
                            deleted[i] = false;
                            lines[i] = LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::L)));
                        }
                        2 => {
                            deleted[i] = false;
                            deleted[i + 1] = false;
                            lines[i] = LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L)));
                            lines[i + 1] = LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L)));
                        }
                        -2 => {
                            deleted[i] = false;
                            deleted[i + 1] = false;
                            lines[i] = LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::L)));
                            lines[i + 1] = LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::L)));
                        }
                        _ => {}
                    }
                    hl_state = Some((hi, reg, off));
                    changed = true;
                    i = last_idx + 1;
                    continue;
                }
            }
            hl_state = Some((hi, reg, off));
            i = last_idx + 1;
            continue;
        }

        if let Some((hi, reg, off)) = hl_state {
            match inst_of(&lines[i]) {
                Some(LirInst::Inc8(Op8::Reg(Reg8::L))) => {
                    hl_state = Some((hi, reg, off.wrapping_add(1)));
                }
                Some(LirInst::Dec8(Op8::Reg(Reg8::L))) => {
                    hl_state = Some((hi, reg, off.wrapping_sub(1)));
                }
                Some(inst) => {
                    let eff = inst.effects();
                    if inst_writes_hl(&lines[i]) || eff.writes.intersects(RegSet::r8(reg)) {
                        hl_state = None;
                    }
                }
                None => hl_state = None,
            }
        }
        i += 1;
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 6 (#460.2): Carry-preserving direct low-word store in `u32 += u32`
// ---------------------------------------------------------------------------

fn fold_u32_carry_preserving_direct_store(lines: &mut Vec<LirLine>) -> bool {
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        if matches!(
            inst_of(&lines[i]),
            Some(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE | Reg16::BC
            })
        ) && let Some(i1) = next_code(lines, i + 1)
            && matches!(inst_of(&lines[i1]), Some(LirInst::Push(Reg16::HL)))
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some(hl_mem_opt) = match inst_of(&lines[i2]) {
                Some(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr,
                }) => Some(Some(addr)),
                Some(LirInst::Ld16Imm { dst: Reg16::HL, .. }) => Some(None),
                _ => None,
            }
            && let Some(i3) = next_code(lines, i2 + 1)
            && let Some(de_mem_opt) = match inst_of(&lines[i3]) {
                Some(LirInst::Ld16Mem {
                    dst: Reg16::DE,
                    addr,
                }) => Some(Some(addr)),
                Some(LirInst::Ld16Imm { dst: Reg16::DE, .. }) => Some(None),
                _ => None,
            }
            && let Some(i4) = next_code(lines, i3 + 1)
            && matches!(inst_of(&lines[i4]), Some(LirInst::AdcHl { src: Reg16::DE }))
            && let Some(i5) = next_code(lines, i4 + 1)
            && matches!(inst_of(&lines[i5]), Some(LirInst::ExDeHl))
            && let Some(i6) = next_code(lines, i5 + 1)
            && matches!(inst_of(&lines[i6]), Some(LirInst::Pop(Reg16::HL)))
            && let Some(i7) = next_code(lines, i6 + 1)
            && let Some(LirInst::St16Mem {
                addr: dst_lo,
                src: Reg16::HL,
            }) = inst_of(&lines[i7])
            && let Some(i8) = next_code(lines, i7 + 1)
            && matches!(inst_of(&lines[i8]), Some(LirInst::ExDeHl))
            && let Some(i9) = next_code(lines, i8 + 1)
            && let Some(LirInst::St16Mem {
                addr: dst_hi,
                src: Reg16::HL,
            }) = inst_of(&lines[i9])
            && hl_mem_opt != Some(dst_lo)
            && de_mem_opt != Some(dst_lo)
            && reg_dead_after(lines, i9 + 1, RegSet::r16(Reg16::DE), FlagSet::NONE)
        {
            let dst_lo = dst_lo.clone();
            let dst_hi = dst_hi.clone();
            lines[i1] = LirLine::from(LirInst::St16Mem {
                addr: dst_lo,
                src: Reg16::HL,
            });
            lines[i5] = LirLine::from(LirInst::St16Mem {
                addr: dst_hi,
                src: Reg16::HL,
            });
            deleted[i6] = true;
            deleted[i7] = true;
            deleted[i8] = true;
            deleted[i9] = true;
            changed = true;
            i = i9 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 7a (#460.3): Hoist `ld hl, ADDR` across test-and-set
// ---------------------------------------------------------------------------

fn fold_hoist_hl_test_and_set(lines: &mut Vec<LirLine>) -> bool {
    let label_pos = build_label_map(lines);
    let mut inserts_before: HashMap<usize, LirLine> = HashMap::new();
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;
    while i < lines.len() {
        if let Some(LirInst::LdMem8 { dst: Reg8::A, addr }) = inst_of(&lines[i])
            && let Some(i1) = next_code(lines, i + 1)
            && let Some(LirInst::Alu8 {
                op: AluOp8::And | AluOp8::Or | AluOp8::Xor | AluOp8::Cp,
                src,
            }) = inst_of(&lines[i1])
            && *src != Op8::HlInd
            && !inst_writes_hl(&lines[i1])
            && let Some(i2) = next_code(lines, i1 + 1)
            && let Some((_, tgt)) = cond_branch_target(&lines[i2])
            && let Some(&tgt_idx) = label_pos.get(tgt)
            && reg_dead_after(lines, tgt_idx + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
            && let Some(i3) = next_code(lines, i2 + 1)
            && let Some(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val,
            }) = inst_of(&lines[i3])
            && val == addr
            && let Some(i4) = next_code(lines, i3 + 1)
            && matches!(
                inst_of(&lines[i4]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            )
        {
            let addr = addr.clone();
            inserts_before.insert(
                i,
                LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: addr,
                }),
            );
            lines[i] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            });
            deleted[i3] = true;
            changed = true;
            i = i4 + 1;
            continue;
        }
        i += 1;
    }
    if changed {
        let mut out = Vec::with_capacity(lines.len() + inserts_before.len());
        for (idx, line) in lines.drain(..).enumerate() {
            if let Some(ins) = inserts_before.remove(&idx) {
                out.push(ins);
            }
            if !deleted[idx] {
                out.push(line);
            }
        }
        *lines = out;
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 8 (#460.4): Dead `xor a` + `ld d, h; ld e, l; call F` -> `ex de, hl`
// ---------------------------------------------------------------------------

fn fold_dead_xor_a_and_ex_de_hl_call(lines: &mut Vec<LirLine>) -> bool {
    let mut deleted = vec![false; lines.len()];
    let mut changed = false;
    let mut i = 0;

    while i < lines.len() {
        // 8a: Dead `xor a` when both `A` and `flags` are dead immediately after it.
        if matches!(
            inst_of(&lines[i]),
            Some(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A)
            })
        ) && reg_dead_after(lines, i + 1, RegSet::r8(Reg8::A), FlagSet::ALL)
        {
            deleted[i] = true;
            changed = true;
            i += 1;
            continue;
        }

        // 8b: `ld d, h; ld e, l` (or `ld e, l; ld d, h`) -> `ex de, hl` when `HL` is dead after.
        // Leave `djnz`-tail `HL -> DE` copies to `pair_copy`/`loop_hl` (#823).
        if let Some(i1) = next_code(lines, i + 1) {
            let is_hl_to_de = matches!(
                (inst_of(&lines[i]), inst_of(&lines[i1])),
                (
                    Some(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::H)
                    }),
                    Some(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::L)
                    })
                ) | (
                    Some(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::L)
                    }),
                    Some(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Reg(Reg8::H)
                    })
                )
            );
            let before_djnz = next_code(lines, i1 + 1)
                .is_some_and(|n| matches!(inst_of(&lines[n]), Some(LirInst::Djnz(_))));
            if is_hl_to_de
                && !before_djnz
                && reg_dead_after(lines, i1 + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
            {
                lines[i] = LirLine::from(LirInst::ExDeHl);
                deleted[i1] = true;
                changed = true;
                i = i1 + 1;
                continue;
            }
        }
        i += 1;
    }

    if changed {
        retain_non_deleted(lines, &deleted);
    }
    changed
}

// ---------------------------------------------------------------------------
// Pattern 9 (#473.5): Hoist `inc hl; ld (MEM), hl` right after `ld hl, (MEM); ld a, (hl)`
// ---------------------------------------------------------------------------

fn fold_hoist_ptr_inc_across_gap(lines: &mut Vec<LirLine>) -> bool {
    let mut changed = false;
    let mut i = 0usize;

    while i < lines.len() {
        if let Some(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: mem,
        }) = inst_of(&lines[i])
            && let Some(i1) = next_code(lines, i + 1)
            && matches!(
                inst_of(&lines[i1]),
                Some(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            )
        {
            let mem = mem.clone();
            let mut k = i1 + 1;
            let mut steps = 0usize;
            let mut found = None;
            while steps < 8
                && let Some(cur) = next_code(lines, k)
            {
                if !matches!(lines[cur].item, LirItem::Inst(_)) {
                    break;
                }
                if let Some(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr,
                }) = inst_of(&lines[cur])
                    && addr == &mem
                    && let Some(c_inc) = next_code(lines, cur + 1)
                    && matches!(inst_of(&lines[c_inc]), Some(LirInst::Inc16(Reg16::HL)))
                    && let Some(c_st) = next_code(lines, c_inc + 1)
                    && let Some(LirInst::St16Mem {
                        addr: st_addr,
                        src: Reg16::HL,
                    }) = inst_of(&lines[c_st])
                    && st_addr == &mem
                {
                    found = Some((cur, c_inc, c_st));
                    break;
                }
                if inst_writes_hl(&lines[cur])
                    || inst_reads_hl(&lines[cur])
                    || super::line_overlaps_ram_span(&lines[cur], &mem, 2, None)
                {
                    break;
                }
                k = cur + 1;
                steps += 1;
            }
            if let Some((cur, c_inc, c_st)) = found
                && reg_dead_after(lines, c_st + 1, RegSet::r16(Reg16::HL), FlagSet::NONE)
            {
                let mut out = Vec::with_capacity(lines.len());
                for (idx, line) in lines.drain(..).enumerate() {
                    if idx == cur || idx == c_inc || idx == c_st {
                        continue;
                    }
                    out.push(line);
                    if idx == i1 {
                        out.push(LirLine::from(LirInst::Inc16(Reg16::HL)));
                        out.push(LirLine::from(LirInst::St16Mem {
                            addr: mem.clone(),
                            src: Reg16::HL,
                        }));
                    }
                }
                *lines = out;
                changed = true;
                i += 3;
                continue;
            }
        }
        i += 1;
    }

    changed
}

/// #571 / #580: Folds scratch-register and direct-store two-sided `u8` clamps into a compact
/// `A`-register clamp.
fn fold_two_sided_u8_clamp_in_a(lines: &mut Vec<LirLine>) -> bool {
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for line in lines.iter() {
        if let Some(
            LirInst::Jr { target, .. } | LirInst::Jp { target, .. } | LirInst::Djnz(target),
        ) = inst_of(line)
        {
            *ref_counts.entry(target.clone()).or_default() += 1;
        }
    }

    let parse_cp_imm = |line: &LirLine| -> Option<u8> {
        match inst_of(line)? {
            LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Imm(v),
            } => Some(*v),
            _ => None,
        }
    };
    let parse_ld_r_imm = |line: &LirLine, r: Reg8| -> Option<u8> {
        match inst_of(line)? {
            LirInst::Ld8 {
                dst,
                src: Op8::Imm(v),
            } if *dst == r => Some(*v),
            _ => None,
        }
    };
    fn uncond_jr_jp(line: &LirLine) -> Option<&str> {
        match inst_of(line)? {
            LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target } => {
                Some(target.as_str())
            }
            _ => None,
        }
    }
    let is_store_a = |line: &LirLine| -> bool {
        matches!(
            inst_of(line),
            Some(
                LirInst::Ld8 {
                    dst: Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L,
                    src: Op8::Reg(Reg8::A)
                } | LirInst::StMem8 { src: Reg8::A, .. }
                    | LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A)
                    }
                    | LirInst::LdInd8 {
                        src: Op8::Reg(Reg8::A),
                        ..
                    }
                    | LirInst::StInd16A(_)
            )
        )
    };

    let n = lines.len();
    let mut deleted = vec![false; n];
    let mut changed = false;
    let mut i = 0usize;
    while i < n {
        if deleted[i] {
            i += 1;
            continue;
        }

        // Form 2 (#580.2): Direct-store two-sided clamp duplicating `ld <dst>, a`.
        if let Some(c1) = parse_cp_imm(&lines[i]) {
            let mut idxs = [0usize; 12];
            idxs[0] = i;
            let mut ok_seq = true;
            for slot in 1..12 {
                if let Some(nk) = next_live_code(lines, &deleted, idxs[slot - 1] + 1) {
                    idxs[slot] = nk;
                } else {
                    ok_seq = false;
                    break;
                }
            }
            if ok_seq
                && let Some((cc1, l_mid)) = cond_branch_target(&lines[idxs[1]])
                && let Some(c2) = parse_cp_imm(&lines[idxs[2]])
                && let Some((cc2, l_st)) = cond_branch_target(&lines[idxs[3]])
                && let Some(v_fall) = parse_ld_r_imm(&lines[idxs[4]], Reg8::A)
                && let Some(lbl5) = label_of(&lines[idxs[5]])
                && is_store_a(&lines[idxs[6]])
                && let Some(l_jmp) = uncond_jr_jp(&lines[idxs[7]])
                && let Some(lbl8) = label_of(&lines[idxs[8]])
                && let Some(v_mid) = parse_ld_r_imm(&lines[idxs[9]], Reg8::A)
                && inst_of(&lines[idxs[10]]) == inst_of(&lines[idxs[6]])
                && let Some(lbl11) = label_of(&lines[idxs[11]])
                && lbl5 == l_st
                && lbl8 == l_mid
                && lbl11 == l_jmp
                && l_mid != l_st
                && l_mid != l_jmp
                && l_st != l_jmp
                && ref_counts.get(l_mid).copied().unwrap_or(0) == 1
                && ref_counts.get(l_st).copied().unwrap_or(0) == 1
            {
                let bounds = if cc1 == Cond::C
                    && cc2 == Cond::C
                    && v_mid == c1
                    && c1 > 0
                    && v_fall < 255
                    && c2 == v_fall + 1
                    && c1 <= v_fall
                {
                    Some((c1, v_fall))
                } else if cc1 == Cond::NC
                    && cc2 == Cond::NC
                    && v_fall == c2
                    && c2 > 0
                    && v_mid < 255
                    && c1 == v_mid + 1
                    && c2 <= v_mid
                {
                    Some((c2, v_mid))
                } else {
                    None
                };
                if let Some((lo, hi)) = bounds {
                    let hi_plus_1 = hi + 1;
                    let l_mid_s = l_mid.to_string();
                    let l_st_s = l_st.to_string();
                    let l_mid_line = lines[idxs[8]].clone();
                    let l_st_line = lines[idxs[5]].clone();
                    let store_line = lines[idxs[6]].clone();
                    lines[idxs[0]] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Cp,
                        src: Op8::Imm(lo),
                    });
                    lines[idxs[1]] = LirLine::from(LirInst::Jr {
                        cond: Some(Cond::NC),
                        target: l_mid_s,
                    });
                    lines[idxs[2]] = LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Imm(lo),
                    });
                    lines[idxs[3]] = l_mid_line;
                    lines[idxs[4]] = LirLine::from(LirInst::Alu8 {
                        op: AluOp8::Cp,
                        src: Op8::Imm(hi_plus_1),
                    });
                    lines[idxs[5]] = LirLine::from(LirInst::Jr {
                        cond: Some(Cond::C),
                        target: l_st_s,
                    });
                    lines[idxs[6]] = LirLine::from(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Imm(hi),
                    });
                    lines[idxs[7]] = l_st_line;
                    lines[idxs[8]] = store_line;
                    deleted[idxs[9]] = true;
                    deleted[idxs[10]] = true;
                    changed = true;
                    i = idxs[11] + 1;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        // Form 1 (#571, #580.1): Scratch-register two-sided clamp entered via `ld r, a` or `ld a, r`.
        let (r, entry_from_reg) = match inst_of(&lines[i]) {
            Some(LirInst::Ld8 {
                dst: r @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L),
                src: Op8::Reg(Reg8::A),
            }) => (*r, false),
            Some(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L)),
            }) => (*r, true),
            _ => {
                i += 1;
                continue;
            }
        };
        let mut idxs = [0usize; 11];
        idxs[0] = i;
        let mut ok_seq = true;
        for slot in 1..11 {
            if let Some(nk) = next_live_code(lines, &deleted, idxs[slot - 1] + 1) {
                idxs[slot] = nk;
            } else {
                ok_seq = false;
                break;
            }
        }
        if !ok_seq {
            break;
        }
        let (
            Some(c1),
            Some((cc1, l_mid)),
            Some(c2),
            Some((cc2, l_done)),
            Some(v_fall),
            Some(l_jump),
            Some(lbl7),
            Some(v_mid),
            Some(lbl9),
        ) = (
            parse_cp_imm(&lines[idxs[1]]),
            cond_branch_target(&lines[idxs[2]]),
            parse_cp_imm(&lines[idxs[3]]),
            cond_branch_target(&lines[idxs[4]]),
            parse_ld_r_imm(&lines[idxs[5]], r),
            uncond_jr_jp(&lines[idxs[6]]),
            label_of(&lines[idxs[7]]),
            parse_ld_r_imm(&lines[idxs[8]], r),
            label_of(&lines[idxs[9]]),
        )
        else {
            i += 1;
            continue;
        };
        if l_jump != l_done
            || lbl7 != l_mid
            || lbl9 != l_done
            || l_mid == l_done
            || ref_counts.get(l_mid).copied().unwrap_or(0) != 1
            || ref_counts.get(l_done).copied().unwrap_or(0) != 2
        {
            i += 1;
            continue;
        }
        let bounds = if cc1 == Cond::C
            && cc2 == Cond::C
            && v_mid == c1
            && c1 > 0
            && v_fall < 255
            && c2 == v_fall + 1
            && c1 <= v_fall
        {
            Some((c1, v_fall))
        } else if cc1 == Cond::NC
            && cc2 == Cond::NC
            && v_fall == c2
            && c2 > 0
            && v_mid < 255
            && c1 == v_mid + 1
            && c2 <= v_mid
        {
            Some((c2, v_mid))
        } else {
            None
        };
        let Some((lo, hi)) = bounds else {
            i += 1;
            continue;
        };

        let Some(LirInst::Ld8 {
            dst: dst10 @ (Reg8::A | Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L),
            src: Op8::Reg(src10),
        }) = inst_of(&lines[idxs[10]])
        else {
            i += 1;
            continue;
        };
        if *src10 != r || !reg_dead_after_abi(lines, idxs[10] + 1, RegSet::r8(r)) {
            i += 1;
            continue;
        }
        let dst10 = *dst10;
        let hi_plus_1 = hi + 1;
        let l_mid_s = l_mid.to_string();
        let l_done_s = l_done.to_string();
        let l_mid_line = lines[idxs[7]].clone();
        let l_done_line = lines[idxs[9]].clone();

        let base = usize::from(entry_from_reg);
        lines[idxs[base]] = LirLine::from(LirInst::Alu8 {
            op: AluOp8::Cp,
            src: Op8::Imm(lo),
        });
        lines[idxs[base + 1]] = LirLine::from(LirInst::Jr {
            cond: Some(Cond::NC),
            target: l_mid_s,
        });
        lines[idxs[base + 2]] = LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(lo),
        });
        lines[idxs[base + 3]] = l_mid_line;
        lines[idxs[base + 4]] = LirLine::from(LirInst::Alu8 {
            op: AluOp8::Cp,
            src: Op8::Imm(hi_plus_1),
        });
        lines[idxs[base + 5]] = LirLine::from(LirInst::Jr {
            cond: Some(Cond::C),
            target: l_done_s,
        });
        lines[idxs[base + 6]] = LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(hi),
        });
        lines[idxs[base + 7]] = l_done_line;
        for del_slot in (base + 8)..10 {
            deleted[idxs[del_slot]] = true;
        }
        if dst10 == Reg8::A {
            deleted[idxs[10]] = true;
        } else {
            lines[idxs[10]] = LirLine::from(LirInst::Ld8 {
                dst: dst10,
                src: Op8::Reg(Reg8::A),
            });
        }
        changed = true;
        i = idxs[10] + 1;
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
pub(super) fn forward_spilled_reg_reloads(lines: &mut Vec<LirLine>) -> bool {
    use crate::lir::{ControlFlow, LirRegion, MemoryKind, Reg16, RegSet, SymExpr};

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

#[cfg(test)]
#[path = "size_peep_ext2_tests.rs"]
mod tests;
