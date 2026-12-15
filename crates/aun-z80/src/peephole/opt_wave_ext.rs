//! Extended Z80 LIR peephole passes for `#622` (`push af / pop af` elimination via
//! `HL`-indirect RAM loads or free scratch registers with commutative ALU fusion).

use super::buffer::LineBuffer;
use super::index_copy::is_dead_at;
use super::opt_wave::{
    inst_of, is_barrier_comment, next_inst_idx, partition_fn_spans, split_walk_addr,
    summarize_straight_line_slice,
};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, ControlFlow, FlagSet, LirInst, LirLine, LirRegion, MemoryAddress, MemoryKind, Op8,
    Reg8, Reg16, RegSet, SymExpr,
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
}
