use super::index_copy::{collect_fn_spans, is_dead_at, is_dead_at_for_bc_removal};
use super::{LineBuffer, LirLine, LirRegion, RuleKind, rule_view};
use crate::lir::{ControlFlow, FlagSet, LirInst, LirItem, MemoryKind, Reg8, Reg16, RegSet};
use std::collections::{HashMap, HashSet};

fn is_pair_copy(
    k0: &RuleKind,
    k1: &RuleKind,
    dst_hi: &str,
    dst_lo: &str,
    src_hi: &str,
    src_lo: &str,
) -> bool {
    let RuleKind::Inst {
        mnemonic: m0,
        ops: o0,
        ..
    } = k0
    else {
        return false;
    };
    let RuleKind::Inst {
        mnemonic: m1,
        ops: o1,
        ..
    } = k1
    else {
        return false;
    };
    if m0 != "ld" || m1 != "ld" || o0.len() != 2 || o1.len() != 2 {
        return false;
    }
    let hi_first = o0[0].eq_ignore_ascii_case(dst_hi)
        && o0[1].eq_ignore_ascii_case(src_hi)
        && o1[0].eq_ignore_ascii_case(dst_lo)
        && o1[1].eq_ignore_ascii_case(src_lo);
    let lo_first = o0[0].eq_ignore_ascii_case(dst_lo)
        && o0[1].eq_ignore_ascii_case(src_lo)
        && o1[0].eq_ignore_ascii_case(dst_hi)
        && o1[1].eq_ignore_ascii_case(src_hi);
    hi_first || lo_first
}

fn is_hl_to_bc(k0: &RuleKind, k1: &RuleKind) -> bool {
    is_pair_copy(k0, k1, "b", "c", "h", "l")
}

fn is_bc_to_hl(k0: &RuleKind, k1: &RuleKind) -> bool {
    is_pair_copy(k0, k1, "h", "l", "b", "c")
}

fn is_de_to_bc(k0: &RuleKind, k1: &RuleKind) -> bool {
    is_pair_copy(k0, k1, "b", "c", "d", "e")
}

fn is_hl_to_de(k0: &RuleKind, k1: &RuleKind) -> bool {
    is_pair_copy(k0, k1, "d", "e", "h", "l")
}

fn is_de_to_hl(k0: &RuleKind, k1: &RuleKind) -> bool {
    is_pair_copy(k0, k1, "h", "l", "d", "e")
}

fn next_inst_in_block(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    mut p: usize,
) -> Option<usize> {
    while p < end {
        match &kinds[p] {
            RuleKind::EmptyOrComment => {
                if lines[p].is_barrier() {
                    return None;
                }
                p += 1;
            }
            RuleKind::Inst { .. } => return Some(p),
            RuleKind::Label(_) | RuleKind::Directive => return None,
        }
    }
    None
}

fn prev_inst_in_block(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    mut p: usize,
) -> Option<usize> {
    while p > start {
        p -= 1;
        match &kinds[p] {
            RuleKind::EmptyOrComment => {
                if lines[p].is_barrier() {
                    return None;
                }
            }
            RuleKind::Inst { .. } => return Some(p),
            RuleKind::Label(_) | RuleKind::Directive => return None,
        }
    }
    None
}

fn parse_lines_checked(texts: &[String]) -> Option<Vec<LirLine>> {
    let parsed = LirLine::parse_legacy_lines(texts);
    if parsed.len() == texts.len()
        && parsed
            .iter()
            .all(|l| !matches!(l.item, LirItem::Inst(LirInst::Raw(_))))
    {
        Some(parsed)
    } else {
        None
    }
}

/// Checks whether `operand` (an 8-bit load source) is safe to redirect from `B`/`C` into `H`/`L`
/// without clobbering or reading `H`/`L` or memory through `(hl)`.
fn is_non_hl_byte_src(op: &str) -> bool {
    let low = op.trim().to_ascii_lowercase();
    if matches!(low.as_str(), "h" | "l" | "(hl)") {
        return false;
    }
    // Reject indirect memory expressions containing `hl`, allow imm / GP reg / `(ix+d)` / `(iy+d)`.
    !low.contains("hl")
}

/// Eliminates redundant `HL <-> BC` round-trips, coalesces CFG-join `BC/DE -> HL` phi copies,
/// shrinks dead-source `HL <-> DE` 2-byte copies into 1-byte `ex de, hl` (#549), folds
/// `push hl; ex de, hl; ld (nn), hl; pop hl` into native `ld (nn), de`, and forwards
/// stored static bytes held in 8-bit registers (#567).
pub(super) fn optimize_pair_copies(lines: &[LirLine]) -> (LineBuffer, bool) {
    let (s1, c1) = fold_intra_block_bc_hl_roundtrips(lines);
    let (s2, c2) = coalesce_cfg_join_bc_to_hl(&s1);
    let (s3, c3) = coalesce_cfg_join_de_to_hl(&s2);
    let (s4, c4) = fold_native_ld_mem_de(&s3);
    let (s5, c5) = shrink_dead_source_de_hl_copies(&s4);
    let (s6, c6) = fold_srl_bit0_extract(&s5);
    let (s7, c7) = fold_page_aligned_ldir_pos_spill(&s6);
    let (s8, c8) = forward_stored_static_reg8(&s7);
    let (s9, c9) = super::index_copy::fold_ld_hl_to_pair(&s8);
    let (s10, c10) = super::index_copy::propagate_dead_8bit_copy_chain(&s9);
    (
        s10,
        c1 || c2 || c3 || c4 || c5 || c6 || c7 || c8 || c9 || c10,
    )
}

/// Pass 1: Within a single fall-through sequence (may cross conditional `jr`/`jp`/`ret cc`
/// that do not modify `HL` or `BC`):
/// - `ld b, h; ld c, l; <safe>; ld h, b; ld l, c` -> drop `ld h, b; ld l, c` (and drop
///   `ld b, h; ld c, l` too if `BC` is dead along every side exit and after `ld l, c`).
/// - `ld b, d; ld c, e; <safe>; ld h, b; ld l, c` (when `BC` is dead along every side exit
///   and after `ld l, c`) -> drop `ld b, d; ld c, e` and rewrite `ld h, b; ld l, c` to
///   `ld h, d; ld l, e` (which Pass 3 then shrinks to `ex de, hl` if `DE` is dead).
fn fold_intra_block_bc_hl_roundtrips(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut idx = start;
        let mut in_asm = false;
        while idx < end {
            if lines[idx].annotations.region == Some(LirRegion::AsmBegin) {
                in_asm = true;
                idx += 1;
                continue;
            }
            if lines[idx].annotations.region == Some(LirRegion::AsmEnd) {
                in_asm = false;
                idx += 1;
                continue;
            }
            if in_asm {
                idx += 1;
                continue;
            }

            if let Some(i1) = next_inst_in_block(lines, &kinds, end, idx + 1) {
                let from_hl = is_hl_to_bc(&kinds[idx], &kinds[i1]);
                let from_de = !from_hl && is_de_to_bc(&kinds[idx], &kinds[i1]);
                // #805: Also match split `ld c, <src_lo>; ld h, <src_hi>; ld b, h` (which an
                // earlier pass folded from `ld l, <src_lo>; ld h, <src_hi>; ld b, h; ld c, l`)
                // followed by a non-clobbering test (e.g. `bit 7, h; jr nz, neg`) and
                // `ld h, b; ld l, c`. Redirecting `ld c, <src_lo>` -> `ld l, <src_lo>` and
                // dropping `ld b, h` + `ld h, b; ld l, c` keeps the value directly in `HL`.
                let split_c_via_h: Option<(usize, String)> = if !from_hl
                    && !from_de
                    && let Some(i2) = next_inst_in_block(lines, &kinds, end, i1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m0,
                        ops: o0,
                        ..
                    } = &kinds[idx]
                    && m0 == "ld"
                    && o0.len() == 2
                    && o0[0].as_str() == "c"
                    && is_non_hl_byte_src(&o0[1])
                    && !matches!(o0[1].as_str(), "ixh" | "ixl" | "iyh" | "iyl")
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: o1,
                        ..
                    } = &kinds[i1]
                    && m1 == "ld"
                    && o1.len() == 2
                    && o1[0].as_str() == "h"
                    && is_non_hl_byte_src(&o1[1])
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: o2,
                        ..
                    } = &kinds[i2]
                    && m2 == "ld"
                    && o2.len() == 2
                    && o2[0].as_str() == "b"
                    && o2[1].as_str() == "h"
                {
                    Some((i2, o0[1].to_string()))
                } else {
                    None
                };
                if from_hl || from_de || split_c_via_h.is_some() {
                    let mut scan = split_c_via_h.as_ref().map_or(i1 + 1, |(i2, _)| i2 + 1);
                    let mut steps = 0usize;
                    let mut bc_dead_on_side_exits = true;
                    let mut matched_restore: Option<(usize, usize)> = None;
                    let watch_writes = if from_hl || split_c_via_h.is_some() {
                        RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::BC)
                    } else {
                        RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::BC) | RegSet::r16(Reg16::DE)
                    };

                    while steps < 12 {
                        let Some(k0) = next_inst_in_block(lines, &kinds, end, scan) else {
                            break;
                        };
                        if let Some(k1) = next_inst_in_block(lines, &kinds, end, k0 + 1)
                            && is_bc_to_hl(&kinds[k0], &kinds[k1])
                        {
                            matched_restore = Some((k0, k1));
                            break;
                        }
                        let RuleKind::Inst { mnemonic, ops, .. } = &kinds[k0] else {
                            break;
                        };
                        let LirItem::Inst(ref inst) = lines[k0].item else {
                            break;
                        };
                        let eff = inst.effects();
                        if matches!(
                            eff.flow,
                            ControlFlow::Unknown | ControlFlow::Indirect { .. }
                        ) || matches!(
                            mnemonic.as_str(),
                            "call" | "rst" | "reti" | "retn" | "halt"
                        ) || (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1)
                            || (mnemonic == "ret" && ops.is_empty())
                        {
                            break;
                        }
                        if eff.writes.intersects(watch_writes)
                            || (split_c_via_h.is_some()
                                && eff.reads.intersects(RegSet::r8(Reg8::L)))
                        {
                            break;
                        }
                        if eff.reads.intersects(RegSet::r16(Reg16::BC)) {
                            bc_dead_on_side_exits = false;
                        }
                        // Check conditional exits for BC (and L for split_c_via_h) liveness.
                        if mnemonic == "ret" && ops.len() == 1 {
                            let live_side =
                                lines[k0].annotations.live.as_ref().is_none_or(|regs| {
                                    regs.iter().any(|&r| {
                                        matches!(r, Reg8::B | Reg8::C)
                                            || (split_c_via_h.is_some() && r == Reg8::L)
                                    })
                                });
                            if live_side {
                                bc_dead_on_side_exits = false;
                            }
                        } else if matches!(mnemonic.as_str(), "jr" | "jp" | "djnz") {
                            if mnemonic == "djnz" {
                                break;
                            }
                            if let Some(tgt) = ops.last()
                                && let Some(&tp) = label_pos.get(tgt.as_str())
                            {
                                let bc_dead = is_dead_at_for_bc_removal(
                                    lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    tp,
                                    RegSet::r16(Reg16::BC),
                                    FlagSet::NONE,
                                );
                                let l_dead = split_c_via_h.is_none()
                                    || is_dead_at(
                                        lines,
                                        &kinds,
                                        end,
                                        &label_pos,
                                        tp,
                                        RegSet::r8(Reg8::L),
                                        FlagSet::NONE,
                                    );
                                if !bc_dead || !l_dead {
                                    bc_dead_on_side_exits = false;
                                }
                            } else {
                                bc_dead_on_side_exits = false;
                            }
                        }
                        scan = k0 + 1;
                        steps += 1;
                    }

                    if let Some((r0, r1)) = matched_restore {
                        let bc_dead_after = bc_dead_on_side_exits
                            && is_dead_at_for_bc_removal(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                r1 + 1,
                                RegSet::r16(Reg16::BC),
                                FlagSet::NONE,
                            );
                        if let Some((i2, ref src_lo)) = split_c_via_h {
                            if bc_dead_after
                                && let Some(parsed) =
                                    parse_lines_checked(&[format!("    ld l, {src_lo}")])
                            {
                                replace_spans.insert(idx, (idx + 1, parsed));
                                replace_spans.insert(i2, (i2 + 1, Vec::new()));
                                replace_spans.insert(r0, (r1 + 1, Vec::new()));
                                changed = true;
                                idx = r1 + 1;
                                continue;
                            }
                        } else if from_hl {
                            if bc_dead_after {
                                replace_spans.insert(idx, (i1 + 1, Vec::new()));
                            }
                            replace_spans.insert(r0, (r1 + 1, Vec::new()));
                            changed = true;
                            idx = r1 + 1;
                            continue;
                        } else if from_de && bc_dead_after {
                            let repl_texts =
                                vec!["    ld h, d".to_string(), "    ld l, e".to_string()];
                            if let Some(parsed) = parse_lines_checked(&repl_texts) {
                                replace_spans.insert(idx, (i1 + 1, Vec::new()));
                                replace_spans.insert(r0, (r1 + 1, parsed));
                                changed = true;
                                idx = r1 + 1;
                                continue;
                            }
                        }
                    }
                }
            }

            idx += 1;
        }

        let mut i = start;
        while i < end {
            if let Some((after, repl)) = replace_spans.remove(&i) {
                for l in repl {
                    out.push(l);
                }
                i = after;
            } else {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

enum PredBcRewrite {
    Noop,
    Delete(usize, usize),
    Replace(usize, usize, Vec<String>),
}

fn is_ex_de_hl(kind: &RuleKind) -> bool {
    matches!(
        kind,
        RuleKind::Inst { mnemonic, ops, .. }
            if mnemonic == "ex"
                && ops.len() == 2
                && ((ops[0].eq_ignore_ascii_case("de") && ops[1].eq_ignore_ascii_case("hl"))
                    || (ops[0].eq_ignore_ascii_case("hl") && ops[1].eq_ignore_ascii_case("de")))
    )
}

fn is_direct_mem_operand(op: &str) -> bool {
    let t = op.trim();
    if !(t.starts_with('(') && t.ends_with(')')) {
        return false;
    }
    let inner = t[1..t.len() - 1].trim().to_ascii_lowercase();
    !inner.is_empty()
        && !matches!(inner.as_str(), "hl" | "de" | "bc" | "sp" | "ix" | "iy")
        && !inner.starts_with("ix")
        && !inner.starts_with("iy")
        && !inner.contains("hl")
        && !inner.contains("de")
        && !inner.contains("bc")
        && !inner.contains("sp")
}

/// Scans backward from `edge_pos` in `[p_start, edge_pos)` to plan how a predecessor block can
/// deliver the join value in `HL` instead of `BC`.
fn plan_bc_pred_to_hl(
    lines: &[LirLine],
    kinds: &[RuleKind],
    p_start: usize,
    edge_pos: usize,
    is_uncond: bool,
    claimed: &HashSet<usize>,
) -> Option<PredBcRewrite> {
    let hl_set = RegSet::r16(Reg16::HL);
    let bc_set = RegSet::r16(Reg16::BC);
    let mut cursor = edge_pos;
    let mut inter_reads_bc = false;
    let mut inter_touches_hl = false;

    for _ in 0..8 {
        let last1 = prev_inst_in_block(lines, kinds, p_start, cursor)?;
        if claimed.contains(&last1) {
            return None;
        }
        let LirItem::Inst(ref inst1) = lines[last1].item else {
            return None;
        };
        let eff1 = inst1.effects();

        // Check 2-instruction `HL <-> BC` copy (works on both conditional and unconditional edges
        // when no intervening instruction wrote HL or BC).
        if let Some(last0) = prev_inst_in_block(lines, kinds, p_start, last1)
            && !claimed.contains(&last0)
        {
            if is_hl_to_bc(&kinds[last0], &kinds[last1]) {
                if is_uncond && !inter_reads_bc {
                    return Some(PredBcRewrite::Delete(last0, last1 + 1));
                }
                return Some(PredBcRewrite::Noop);
            }
            if is_bc_to_hl(&kinds[last0], &kinds[last1]) {
                return Some(PredBcRewrite::Noop);
            }
        }

        // Unconditional-only rewrites of the BC definition require HL not to be touched after it
        // and BC not to be read after it.
        if is_uncond && !inter_reads_bc && !inter_touches_hl {
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[last1] {
                if mnemonic == "ld" && ops.len() == 2 && ops[0].eq_ignore_ascii_case("bc") {
                    let src = ops[1].trim();
                    if !src.to_ascii_lowercase().contains("hl") {
                        return Some(PredBcRewrite::Replace(
                            last1,
                            last1 + 1,
                            vec![format!("    ld hl, {src}")],
                        ));
                    }
                } else if mnemonic == "pop" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("bc") {
                    return Some(PredBcRewrite::Replace(
                        last1,
                        last1 + 1,
                        vec!["    pop hl".to_string()],
                    ));
                }
            }
            if let Some(last0) = prev_inst_in_block(lines, kinds, p_start, last1)
                && !claimed.contains(&last0)
            {
                if is_de_to_bc(&kinds[last0], &kinds[last1]) {
                    return Some(PredBcRewrite::Replace(
                        last0,
                        last1 + 1,
                        vec!["    ld h, d".to_string(), "    ld l, e".to_string()],
                    ));
                }
                if let (
                    RuleKind::Inst {
                        mnemonic: m0,
                        ops: o0,
                        ..
                    },
                    RuleKind::Inst {
                        mnemonic: m1,
                        ops: o1,
                        ..
                    },
                ) = (&kinds[last0], &kinds[last1])
                    && m0 == "ld"
                    && m1 == "ld"
                    && o0.len() == 2
                    && o1.len() == 2
                    && ((o0[0].eq_ignore_ascii_case("b") && o1[0].eq_ignore_ascii_case("c"))
                        || (o0[0].eq_ignore_ascii_case("c") && o1[0].eq_ignore_ascii_case("b")))
                    && is_non_hl_byte_src(&o0[1])
                    && is_non_hl_byte_src(&o1[1])
                    && !o0[1].eq_ignore_ascii_case("b")
                    && !o0[1].eq_ignore_ascii_case("c")
                    && !o1[1].eq_ignore_ascii_case("b")
                    && !o1[1].eq_ignore_ascii_case("c")
                {
                    let d0 = if o0[0].eq_ignore_ascii_case("b") {
                        "h"
                    } else {
                        "l"
                    };
                    let d1 = if o1[0].eq_ignore_ascii_case("b") {
                        "h"
                    } else {
                        "l"
                    };
                    return Some(PredBcRewrite::Replace(
                        last0,
                        last1 + 1,
                        vec![
                            format!("    ld {d0}, {}", o0[1].trim()),
                            format!("    ld {d1}, {}", o1[1].trim()),
                        ],
                    ));
                }
            }
        }

        // Cannot scan past anything that modifies HL or BC or transfers/branches control (calls,
        // conditional returns/branches, indirect/unknown flow).
        if eff1.unknown || eff1.flow != ControlFlow::Next || eff1.writes.intersects(hl_set | bc_set)
        {
            return None;
        }
        if eff1.reads.intersects(bc_set) {
            inter_reads_bc = true;
        }
        if eff1.reads.intersects(hl_set) || eff1.writes.intersects(hl_set) {
            inter_touches_hl = true;
        }
        cursor = last1;
    }
    None
}

/// Scans backward from `edge_pos` in `[p_start, edge_pos)` to plan how a predecessor block can
/// deliver the join value in `HL` instead of `DE` (#567).
fn plan_de_pred_to_hl(
    lines: &[LirLine],
    kinds: &[RuleKind],
    p_start: usize,
    edge_pos: usize,
    is_uncond: bool,
    claimed: &HashSet<usize>,
) -> Option<PredBcRewrite> {
    let hl_set = RegSet::r16(Reg16::HL);
    let de_set = RegSet::r16(Reg16::DE);
    let mut cursor = edge_pos;
    let mut inter_reads_de = false;
    let mut inter_touches_hl = false;

    for _ in 0..8 {
        let last1 = prev_inst_in_block(lines, kinds, p_start, cursor)?;
        if claimed.contains(&last1) {
            return None;
        }
        let LirItem::Inst(ref inst1) = lines[last1].item else {
            return None;
        };
        let eff1 = inst1.effects();

        // Check 2-instruction `HL <-> DE` copy (works on both conditional and unconditional edges).
        if let Some(last0) = prev_inst_in_block(lines, kinds, p_start, last1)
            && !claimed.contains(&last0)
        {
            if is_hl_to_de(&kinds[last0], &kinds[last1]) {
                if is_uncond && !inter_reads_de {
                    return Some(PredBcRewrite::Delete(last0, last1 + 1));
                }
                return Some(PredBcRewrite::Noop);
            }
            if is_de_to_hl(&kinds[last0], &kinds[last1]) {
                return Some(PredBcRewrite::Noop);
            }
        }

        if is_uncond && !inter_reads_de && !inter_touches_hl {
            if is_ex_de_hl(&kinds[last1]) {
                return Some(PredBcRewrite::Delete(last1, last1 + 1));
            }
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[last1] {
                if mnemonic == "ld" && ops.len() == 2 && ops[0].eq_ignore_ascii_case("de") {
                    let src = ops[1].trim();
                    if !src.to_ascii_lowercase().contains("hl") {
                        return Some(PredBcRewrite::Replace(
                            last1,
                            last1 + 1,
                            vec![format!("    ld hl, {src}")],
                        ));
                    }
                } else if mnemonic == "pop" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("de") {
                    return Some(PredBcRewrite::Replace(
                        last1,
                        last1 + 1,
                        vec!["    pop hl".to_string()],
                    ));
                }
            }
            if let Some(last0) = prev_inst_in_block(lines, kinds, p_start, last1)
                && !claimed.contains(&last0)
            {
                if is_pair_copy(&kinds[last0], &kinds[last1], "d", "e", "b", "c") {
                    return Some(PredBcRewrite::Replace(
                        last0,
                        last1 + 1,
                        vec!["    ld h, b".to_string(), "    ld l, c".to_string()],
                    ));
                }
                if let (
                    RuleKind::Inst {
                        mnemonic: m0,
                        ops: o0,
                        ..
                    },
                    RuleKind::Inst {
                        mnemonic: m1,
                        ops: o1,
                        ..
                    },
                ) = (&kinds[last0], &kinds[last1])
                    && m0 == "ld"
                    && m1 == "ld"
                    && o0.len() == 2
                    && o1.len() == 2
                    && ((o0[0].eq_ignore_ascii_case("d") && o1[0].eq_ignore_ascii_case("e"))
                        || (o0[0].eq_ignore_ascii_case("e") && o1[0].eq_ignore_ascii_case("d")))
                    && is_non_hl_byte_src(&o0[1])
                    && is_non_hl_byte_src(&o1[1])
                    && !o0[1].eq_ignore_ascii_case("d")
                    && !o0[1].eq_ignore_ascii_case("e")
                    && !o1[1].eq_ignore_ascii_case("d")
                    && !o1[1].eq_ignore_ascii_case("e")
                {
                    let d0 = if o0[0].eq_ignore_ascii_case("d") {
                        "h"
                    } else {
                        "l"
                    };
                    let d1 = if o1[0].eq_ignore_ascii_case("d") {
                        "h"
                    } else {
                        "l"
                    };
                    return Some(PredBcRewrite::Replace(
                        last0,
                        last1 + 1,
                        vec![
                            format!("    ld {d0}, {}", o0[1].trim()),
                            format!("    ld {d1}, {}", o1[1].trim()),
                        ],
                    ));
                }
            }
        }

        if eff1.unknown || eff1.flow != ControlFlow::Next || eff1.writes.intersects(hl_set | de_set)
        {
            return None;
        }
        if eff1.reads.intersects(de_set) {
            inter_reads_de = true;
        }
        if eff1.reads.intersects(hl_set) || eff1.writes.intersects(hl_set) {
            inter_touches_hl = true;
        }
        cursor = last1;
    }
    None
}

/// Pass 2: CFG join `BC -> HL` phi coalescing.
/// When a join label `L:` begins with `ld h, b; ld l, c` (with `BC` dead immediately after)
/// and every CFG predecessor reaches `L:` via an unconditional edge (`jp L`, `jr L`, or
/// fall-through) whose trailing `BC` materialization can be rewritten directly to `HL`
/// (or dropped if already `ld b, h; ld c, l`), eliminate the `BC` round-trip across the join.
fn coalesce_cfg_join_bc_to_hl(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        // Bail out conservatively on functions with inline asm, volatile barriers, or indirect jumps.
        let unsafe_fn = (start..end).any(|k| {
            matches!(
                lines[k].annotations.region,
                Some(LirRegion::AsmBegin | LirRegion::VolatileBegin)
            ) || matches!(&kinds[k], RuleKind::Inst { inst, .. }
                if matches!(inst.effects().flow, ControlFlow::Unknown | ControlFlow::Indirect { .. }))
        });
        if unsafe_fn {
            for l in &lines[start..end] {
                out.push(l.clone());
            }
            continue;
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        // Track labels referenced outside direct branch targets (e.g. jump tables / `ld hl, lbl`).
        let mut non_branch_refs: HashSet<&str> = HashSet::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind {
                let is_br = matches!(mnemonic.as_str(), "jp" | "jr" | "djnz");
                for (oi, op) in ops.iter().enumerate() {
                    if !(is_br && oi + 1 == ops.len()) && label_pos.contains_key(op.as_str()) {
                        non_branch_refs.insert(op.as_str());
                    }
                }
            }
        }

        // Partition `start..end` into basic blocks.
        let mut block_starts: Vec<usize> = vec![start];
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            match kind {
                RuleKind::Label(_) if idx > start => block_starts.push(idx),
                RuleKind::Inst { mnemonic, .. } => {
                    if matches!(
                        mnemonic.as_str(),
                        "ret" | "reti" | "retn" | "halt" | "jp" | "jr" | "djnz"
                    ) && idx + 1 < end
                    {
                        block_starts.push(idx + 1);
                    }
                }
                _ => {}
            }
        }
        block_starts.sort_unstable();
        block_starts.dedup();
        let nb = block_starts.len();
        let mut pos_to_bb: HashMap<usize, usize> = HashMap::with_capacity(nb);
        for (bi, &bs) in block_starts.iter().enumerate() {
            pos_to_bb.insert(bs, bi);
        }
        let bb_end = |bi: usize| -> usize {
            if bi + 1 < nb {
                block_starts[bi + 1]
            } else {
                end
            }
        };

        // Incoming edges to each block: `(pred_bb, is_unconditional, edge_inst_or_end)`.
        let mut in_edges: Vec<Vec<(usize, bool, usize)>> = vec![Vec::new(); nb];
        for bi in 0..nb {
            let b_start = block_starts[bi];
            let b_end = bb_end(bi);
            let last_inst = (b_start..b_end)
                .rev()
                .find(|&k| matches!(kinds[k], RuleKind::Inst { .. }));
            let mut falls_through = true;
            let mut fallthrough_uncond = true;
            if let Some(li) = last_inst
                && let RuleKind::Inst { mnemonic, ops, .. } = &kinds[li]
            {
                let is_uncond_jmp = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                    && let Some(t) = ops.last()
                    && let Some(&tp) = label_pos.get(t.as_str())
                    && let Some(&tbb) = pos_to_bb.get(&tp)
                {
                    if mnemonic != "djnz" {
                        in_edges[tbb].push((bi, is_uncond_jmp, li));
                    } else {
                        // `djnz` decrements B, so HL != BC on the taken edge; mark as unrewritable.
                        in_edges[tbb].push((bi, false, b_start));
                    }
                }
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz" | "ret") && !ops.is_empty() {
                    fallthrough_uncond = false;
                }
                falls_through = !(matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                    && ops.is_empty()
                    || is_uncond_jmp);
            }
            if falls_through && bi + 1 < nb {
                in_edges[bi + 1].push((bi, fallthrough_uncond, b_end));
            }
        }

        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut claimed: HashSet<usize> = HashSet::new();

        for bi in 1..nb {
            let b_start = block_starts[bi];
            let RuleKind::Label(lbl) = &kinds[b_start] else {
                continue;
            };
            if non_branch_refs.contains(lbl.as_str()) || in_edges[bi].is_empty() {
                continue;
            }
            let Some(j0) = next_inst_in_block(lines, &kinds, bb_end(bi), b_start + 1) else {
                continue;
            };
            let Some(j1) = next_inst_in_block(lines, &kinds, bb_end(bi), j0 + 1) else {
                continue;
            };
            if !is_bc_to_hl(&kinds[j0], &kinds[j1]) {
                continue;
            }
            if !super::index_copy::is_dead_at_for_bc_removal(
                lines,
                &kinds,
                end,
                &label_pos,
                j1 + 1,
                RegSet::r16(Reg16::BC),
                FlagSet::NONE,
            ) {
                continue;
            }
            if claimed.contains(&j0) || claimed.contains(&j1) {
                continue;
            }

            // Every predecessor edge must deliver the join value in HL (either already equal via
            // an earlier HL<->BC copy, or by rewriting its trailing BC def on unconditional edges).
            let mut pred_plans: Vec<PredBcRewrite> = Vec::new();
            let mut all_ok = true;
            for &(pbb, is_uncond, edge_pos) in &in_edges[bi] {
                if pbb == bi {
                    all_ok = false;
                    break;
                }
                let p_start = block_starts[pbb];
                if let Some(plan) =
                    plan_bc_pred_to_hl(lines, &kinds, p_start, edge_pos, is_uncond, &claimed)
                {
                    pred_plans.push(plan);
                } else {
                    all_ok = false;
                    break;
                }
            }

            if !all_ok || pred_plans.is_empty() {
                continue;
            }

            // Parse all replacements before committing.
            let mut parsed_plans: Vec<(usize, usize, Vec<LirLine>)> = Vec::new();
            for plan in pred_plans {
                match plan {
                    PredBcRewrite::Noop => {}
                    PredBcRewrite::Delete(s, e) => parsed_plans.push((s, e, Vec::new())),
                    PredBcRewrite::Replace(s, e, texts) => {
                        if let Some(parsed) = parse_lines_checked(&texts) {
                            parsed_plans.push((s, e, parsed));
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                }
            }
            if !all_ok {
                continue;
            }
            // Ensure no two plans touch overlapping lines (e.g. duplicate edges).
            let mut local_touch: HashSet<usize> = HashSet::new();
            local_touch.insert(j0);
            local_touch.insert(j1);
            for &(s, e, _) in &parsed_plans {
                for k in s..e {
                    if !local_touch.insert(k) {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok {
                    break;
                }
            }
            if !all_ok {
                continue;
            }

            claimed.extend(local_touch);
            replace_spans.insert(j0, (j1 + 1, Vec::new()));
            for (s, e, repl) in parsed_plans {
                replace_spans.insert(s, (e, repl));
            }
            changed = true;
        }

        let mut i = start;
        while i < end {
            if let Some((after, repl)) = replace_spans.remove(&i) {
                for l in repl {
                    out.push(l);
                }
                i = after;
            } else {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

/// Pass 2b: CFG join `DE -> HL` phi coalescing (#567).
/// When a join label `L:` begins with `ex de, hl` or `ld h, d; ld l, e` (with `DE` dead
/// immediately after) and every predecessor delivers or can be rewritten to deliver the join value
/// directly in `HL`, drop the join copy and rewrite predecessors accordingly.
fn coalesce_cfg_join_de_to_hl(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let unsafe_fn = (start..end).any(|k| {
            matches!(
                lines[k].annotations.region,
                Some(LirRegion::AsmBegin | LirRegion::VolatileBegin)
            ) || matches!(&kinds[k], RuleKind::Inst { inst, .. }
                if matches!(inst.effects().flow, ControlFlow::Unknown | ControlFlow::Indirect { .. }))
        });
        if unsafe_fn {
            for l in &lines[start..end] {
                out.push(l.clone());
            }
            continue;
        }

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        let mut non_branch_refs: HashSet<&str> = HashSet::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind {
                let is_br = matches!(mnemonic.as_str(), "jp" | "jr" | "djnz");
                for (oi, op) in ops.iter().enumerate() {
                    if !(is_br && oi + 1 == ops.len()) && label_pos.contains_key(op.as_str()) {
                        non_branch_refs.insert(op.as_str());
                    }
                }
            }
        }

        let mut block_starts: Vec<usize> = vec![start];
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            match kind {
                RuleKind::Label(_) if idx > start => block_starts.push(idx),
                RuleKind::Inst { mnemonic, .. } => {
                    if matches!(
                        mnemonic.as_str(),
                        "ret" | "reti" | "retn" | "halt" | "jp" | "jr" | "djnz"
                    ) && idx + 1 < end
                    {
                        block_starts.push(idx + 1);
                    }
                }
                _ => {}
            }
        }
        block_starts.sort_unstable();
        block_starts.dedup();
        let nb = block_starts.len();
        let mut pos_to_bb: HashMap<usize, usize> = HashMap::with_capacity(nb);
        for (bi, &bs) in block_starts.iter().enumerate() {
            pos_to_bb.insert(bs, bi);
        }
        let bb_end = |bi: usize| -> usize {
            if bi + 1 < nb {
                block_starts[bi + 1]
            } else {
                end
            }
        };

        let mut in_edges: Vec<Vec<(usize, bool, usize)>> = vec![Vec::new(); nb];
        for bi in 0..nb {
            let b_start = block_starts[bi];
            let b_end = bb_end(bi);
            let last_inst = (b_start..b_end)
                .rev()
                .find(|&k| matches!(kinds[k], RuleKind::Inst { .. }));
            let mut falls_through = true;
            let mut fallthrough_uncond = true;
            if let Some(li) = last_inst
                && let RuleKind::Inst { mnemonic, ops, .. } = &kinds[li]
            {
                let is_uncond_jmp = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                    && let Some(t) = ops.last()
                    && let Some(&tp) = label_pos.get(t.as_str())
                    && let Some(&tbb) = pos_to_bb.get(&tp)
                {
                    if mnemonic != "djnz" {
                        in_edges[tbb].push((bi, is_uncond_jmp, li));
                    } else {
                        // `djnz` decrements B, so HL != BC on the taken edge; mark as unrewritable.
                        in_edges[tbb].push((bi, false, b_start));
                    }
                }
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz" | "ret") && !ops.is_empty() {
                    fallthrough_uncond = false;
                }
                falls_through = !(matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                    && ops.is_empty()
                    || is_uncond_jmp);
            }
            if falls_through && bi + 1 < nb {
                in_edges[bi + 1].push((bi, fallthrough_uncond, b_end));
            }
        }

        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut claimed: HashSet<usize> = HashSet::new();

        for bi in 1..nb {
            let b_start = block_starts[bi];
            let RuleKind::Label(lbl) = &kinds[b_start] else {
                continue;
            };
            if non_branch_refs.contains(lbl.as_str()) || in_edges[bi].is_empty() {
                continue;
            }
            let Some(j0) = next_inst_in_block(lines, &kinds, bb_end(bi), b_start + 1) else {
                continue;
            };
            let join_end = if is_ex_de_hl(&kinds[j0]) {
                j0 + 1
            } else if let Some(j1) = next_inst_in_block(lines, &kinds, bb_end(bi), j0 + 1)
                && is_de_to_hl(&kinds[j0], &kinds[j1])
            {
                j1 + 1
            } else {
                continue;
            };
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                join_end,
                RegSet::r16(Reg16::DE),
                FlagSet::NONE,
            ) {
                continue;
            }
            if (j0..join_end).any(|k| claimed.contains(&k)) {
                continue;
            }

            let mut pred_plans: Vec<PredBcRewrite> = Vec::new();
            let mut all_ok = true;
            for &(pbb, is_uncond, edge_pos) in &in_edges[bi] {
                if pbb == bi {
                    all_ok = false;
                    break;
                }
                let p_start = block_starts[pbb];
                if let Some(plan) =
                    plan_de_pred_to_hl(lines, &kinds, p_start, edge_pos, is_uncond, &claimed)
                {
                    pred_plans.push(plan);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if !all_ok || pred_plans.is_empty() {
                continue;
            }

            let mut parsed_plans: Vec<(usize, usize, Vec<LirLine>)> = Vec::new();
            for plan in pred_plans {
                match plan {
                    PredBcRewrite::Noop => {}
                    PredBcRewrite::Delete(s, e) => parsed_plans.push((s, e, Vec::new())),
                    PredBcRewrite::Replace(s, e, texts) => {
                        if let Some(parsed) = parse_lines_checked(&texts) {
                            parsed_plans.push((s, e, parsed));
                        } else {
                            all_ok = false;
                            break;
                        }
                    }
                }
            }
            if !all_ok {
                continue;
            }

            let mut local_touch: HashSet<usize> = HashSet::new();
            for k in j0..join_end {
                local_touch.insert(k);
            }
            for &(s, e, _) in &parsed_plans {
                for k in s..e {
                    if !local_touch.insert(k) {
                        all_ok = false;
                        break;
                    }
                }
                if !all_ok {
                    break;
                }
            }
            if !all_ok {
                continue;
            }

            claimed.extend(local_touch);
            replace_spans.insert(j0, (join_end, Vec::new()));
            for (s, e, repl) in parsed_plans {
                replace_spans.insert(s, (e, repl));
            }
            changed = true;
        }

        let mut i = start;
        while i < end {
            if let Some((after, repl)) = replace_spans.remove(&i) {
                for l in repl {
                    out.push(l);
                }
                i = after;
            } else {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

/// Pass 2c: Replaces `push hl; ex de, hl; ld (M), hl [...]; [ld de, ...]; pop hl` and
/// `ex de, hl; ld (M), hl [...]; ex de, hl` / `ld h, d; ld l, e` with native Z80 `ld (M), de`
/// stores (#567), avoiding stack traffic and saving both bytes and cycles.
fn fold_native_ld_mem_de(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut idx = start;
        let mut in_asm = false;
        while idx < end {
            if lines[idx].annotations.region == Some(LirRegion::AsmBegin) {
                in_asm = true;
                idx += 1;
                continue;
            }
            if lines[idx].annotations.region == Some(LirRegion::AsmEnd) {
                in_asm = false;
                idx += 1;
                continue;
            }
            if in_asm {
                idx += 1;
                continue;
            }

            // Pattern A: `push hl; ex de, hl; (ld (M), hl){1..=3}; [ld de, <non-HL,non-DE>]; pop hl`
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                && mnemonic == "push"
                && ops.len() == 1
                && ops[0].eq_ignore_ascii_case("hl")
                && let Some(i_ex) = next_inst_in_block(lines, &kinds, end, idx + 1)
                && is_ex_de_hl(&kinds[i_ex])
            {
                let mut stores: Vec<String> = Vec::new();
                let mut cur = i_ex + 1;
                let mut trailing_ld_de: Option<usize> = None;
                let mut pop_idx: Option<usize> = None;
                while let Some(ni) = next_inst_in_block(lines, &kinds, end, cur) {
                    if let RuleKind::Inst {
                        mnemonic: m,
                        ops: o,
                        ..
                    } = &kinds[ni]
                    {
                        if trailing_ld_de.is_none()
                            && m == "ld"
                            && o.len() == 2
                            && o[1].eq_ignore_ascii_case("hl")
                            && is_direct_mem_operand(&o[0])
                        {
                            stores.push(o[0].trim().to_string());
                            cur = ni + 1;
                            continue;
                        }
                        if trailing_ld_de.is_none()
                            && !stores.is_empty()
                            && m == "ld"
                            && o.len() == 2
                            && o[0].eq_ignore_ascii_case("de")
                            && !o[1].to_ascii_lowercase().contains("hl")
                            && !o[1].to_ascii_lowercase().contains("de")
                        {
                            trailing_ld_de = Some(ni);
                            cur = ni + 1;
                            continue;
                        }
                        if !stores.is_empty()
                            && m == "pop"
                            && o.len() == 1
                            && o[0].eq_ignore_ascii_case("hl")
                        {
                            pop_idx = Some(ni);
                        }
                    }
                    break;
                }
                if let Some(p_i) = pop_idx
                    && (1..=3).contains(&stores.len())
                {
                    let de_ok = trailing_ld_de.is_some()
                        || is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            p_i + 1,
                            RegSet::r16(Reg16::DE),
                            FlagSet::NONE,
                        );
                    if de_ok {
                        let repl_texts: Vec<String> =
                            stores.iter().map(|m| format!("    ld {m}, de")).collect();
                        if let Some(mut parsed) = parse_lines_checked(&repl_texts) {
                            if let Some(ti) = trailing_ld_de {
                                parsed.push(lines[ti].clone());
                            }
                            replace_spans.insert(idx, (p_i + 1, parsed));
                            changed = true;
                            idx = p_i + 1;
                            continue;
                        }
                    }
                }
            }

            // Pattern B/C: `ex de, hl; (ld (M), hl){1..=2}; (ex de, hl | ld h, d; ld l, e)`
            if is_ex_de_hl(&kinds[idx]) {
                let mut stores: Vec<String> = Vec::new();
                let mut cur = idx + 1;
                let mut end_after: Option<(usize, bool)> = None;
                while let Some(ni) = next_inst_in_block(lines, &kinds, end, cur) {
                    if let RuleKind::Inst {
                        mnemonic: m,
                        ops: o,
                        ..
                    } = &kinds[ni]
                        && m == "ld"
                        && o.len() == 2
                        && o[1].eq_ignore_ascii_case("hl")
                        && is_direct_mem_operand(&o[0])
                    {
                        stores.push(o[0].trim().to_string());
                        cur = ni + 1;
                        continue;
                    }
                    if !stores.is_empty() {
                        if is_ex_de_hl(&kinds[ni]) {
                            // `ex de, hl; ld (M), hl; ex de, hl` preserves both HL and DE!
                            end_after = Some((ni + 1, false));
                        } else if let Some(n2) = next_inst_in_block(lines, &kinds, end, ni + 1)
                            && is_de_to_hl(&kinds[ni], &kinds[n2])
                        {
                            // `ex de, hl; ld (M), hl; ld h, d; ld l, e` leaves HL=orig HL, DE=orig HL;
                            // `ld (M), de` leaves HL=orig HL, DE=orig DE -> valid iff DE is dead after.
                            end_after = Some((n2 + 1, true));
                        }
                    }
                    break;
                }
                if let Some((after_i, need_de_dead)) = end_after
                    && (1..=2).contains(&stores.len())
                {
                    let de_ok = !need_de_dead
                        || is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            after_i,
                            RegSet::r16(Reg16::DE),
                            FlagSet::NONE,
                        );
                    if de_ok {
                        let repl_texts: Vec<String> =
                            stores.iter().map(|m| format!("    ld {m}, de")).collect();
                        if let Some(parsed) = parse_lines_checked(&repl_texts) {
                            replace_spans.insert(idx, (after_i, parsed));
                            changed = true;
                            idx = after_i;
                            continue;
                        }
                    }
                }
            }

            idx += 1;
        }

        let mut i = start;
        while i < end {
            if let Some((after, repl)) = replace_spans.remove(&i) {
                for l in repl {
                    out.push(l);
                }
                i = after;
            } else {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

/// Pass 3: Rewrites 2-byte `ld d, h; ld e, l` (when `HL` is dead after) and
/// `ld h, d; ld l, e` (when `DE` is dead after) into 1-byte `ex de, hl` (#549).
fn shrink_dead_source_de_hl_copies(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut idx = start;
        let mut in_asm = false;
        while idx < end {
            if lines[idx].annotations.region == Some(LirRegion::AsmBegin) {
                in_asm = true;
                idx += 1;
                continue;
            }
            if lines[idx].annotations.region == Some(LirRegion::AsmEnd) {
                in_asm = false;
                idx += 1;
                continue;
            }
            if in_asm {
                idx += 1;
                continue;
            }

            if let Some(i1) = next_inst_in_block(lines, &kinds, end, idx + 1) {
                let src_dead_reg = if is_hl_to_de(&kinds[idx], &kinds[i1]) {
                    Some(RegSet::r16(Reg16::HL))
                } else if is_de_to_hl(&kinds[idx], &kinds[i1]) {
                    Some(RegSet::r16(Reg16::DE))
                } else {
                    None
                };
                if let Some(src_reg) = src_dead_reg
                    && is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        i1 + 1,
                        src_reg,
                        FlagSet::NONE,
                    )
                    && let Some(parsed) = parse_lines_checked(&["    ex de, hl".to_string()])
                {
                    replace_spans.insert(idx, (i1 + 1, parsed));
                    changed = true;
                    idx = i1 + 1;
                    continue;
                }
            }
            idx += 1;
        }

        let mut i = start;
        while i < end {
            if let Some((after, repl)) = replace_spans.remove(&i) {
                for l in repl {
                    out.push(l);
                }
                i = after;
            } else {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

/// Pass 4: Exploits the carry bit shifted out by `srl a` (`CF = x & 1`) when `x` was saved
/// immediately before `srl a` and later reloaded solely for `and 0x01` across flag-neutral
/// instructions (#551):
/// `ld <src>, a; [ld a, <src>]; srl a; <flag-neutral>; ld a, <src>; and 0x01`
/// -> replaces `ld a, <src>; and 0x01` with 3-byte `ld a, 0x00; rla` when flags are dead after.
fn fold_srl_bit0_extract(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut idx = start;
        let mut in_asm = false;
        while idx < end {
            if lines[idx].annotations.region == Some(LirRegion::AsmBegin) {
                in_asm = true;
                idx += 1;
                continue;
            }
            if lines[idx].annotations.region == Some(LirRegion::AsmEnd) {
                in_asm = false;
                idx += 1;
                continue;
            }
            if in_asm {
                idx += 1;
                continue;
            }

            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                && mnemonic == "ld"
                && ops.len() == 2
                && ops[1].eq_ignore_ascii_case("a")
            {
                let saved_loc = ops[0].trim();
                let is_gp8 = matches!(
                    saved_loc.to_ascii_lowercase().as_str(),
                    "b" | "c" | "d" | "e" | "h" | "l"
                );
                let is_direct_mem = saved_loc.starts_with('(')
                    && saved_loc.ends_with(')')
                    && !saved_loc.to_ascii_lowercase().contains("hl")
                    && !saved_loc.to_ascii_lowercase().contains("de")
                    && !saved_loc.to_ascii_lowercase().contains("bc")
                    && !saved_loc.to_ascii_lowercase().contains("ix")
                    && !saved_loc.to_ascii_lowercase().contains("iy");
                if is_gp8 || is_direct_mem {
                    let mut cur = next_inst_in_block(lines, &kinds, end, idx + 1);
                    if let Some(c0) = cur
                        && let RuleKind::Inst {
                            mnemonic: m0,
                            ops: o0,
                            ..
                        } = &kinds[c0]
                        && m0 == "ld"
                        && o0.len() == 2
                        && o0[0].eq_ignore_ascii_case("a")
                        && o0[1].trim().eq_ignore_ascii_case(saved_loc)
                    {
                        cur = next_inst_in_block(lines, &kinds, end, c0 + 1);
                    }
                    if let Some(srl_idx) = cur
                        && let RuleKind::Inst {
                            mnemonic: ms,
                            ops: os,
                            ..
                        } = &kinds[srl_idx]
                        && ms == "srl"
                        && os.len() == 1
                        && os[0].eq_ignore_ascii_case("a")
                    {
                        let mut scan = srl_idx + 1;
                        let mut matched_end: Option<usize> = None;
                        for _ in 0..5 {
                            let Some(k0) = next_inst_in_block(lines, &kinds, end, scan) else {
                                break;
                            };
                            if let RuleKind::Inst {
                                mnemonic: mk,
                                ops: ok,
                                ..
                            } = &kinds[k0]
                                && mk == "ld"
                                && ok.len() == 2
                                && ok[0].eq_ignore_ascii_case("a")
                                && ok[1].trim().eq_ignore_ascii_case(saved_loc)
                                && let Some(k1) = next_inst_in_block(lines, &kinds, end, k0 + 1)
                                && let RuleKind::Inst {
                                    mnemonic: ma,
                                    ops: oa,
                                    ..
                                } = &kinds[k1]
                                && ma == "and"
                                && oa.len() == 1
                                && oa[0].immediate() == Some(1)
                                && is_dead_at(
                                    lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    k1 + 1,
                                    RegSet::NONE,
                                    FlagSet::ALL,
                                )
                            {
                                let repl_texts =
                                    vec!["    ld a, 0x00".to_string(), "    rla".to_string()];
                                if let Some(parsed) = parse_lines_checked(&repl_texts) {
                                    replace_spans.insert(k0, (k1 + 1, parsed));
                                    changed = true;
                                    matched_end = Some(k1 + 1);
                                    break;
                                }
                            }
                            let LirItem::Inst(ref inst) = lines[k0].item else {
                                break;
                            };
                            let eff = inst.effects();
                            if eff.unknown
                                || eff.flow != ControlFlow::Next
                                || eff.flags_written != FlagSet::NONE
                                || eff.flags_read != FlagSet::NONE
                            {
                                break;
                            }
                            if let RuleKind::Inst {
                                mnemonic: mk,
                                ops: ok,
                                ..
                            } = &kinds[k0]
                                && mk == "ld"
                                && ok.len() == 2
                                && ok[0].trim().eq_ignore_ascii_case(saved_loc)
                            {
                                break;
                            }
                            scan = k0 + 1;
                        }
                        if let Some(next_i) = matched_end {
                            idx = next_i;
                            continue;
                        }
                    }
                }
            }
            idx += 1;
        }

        let mut i = start;
        while i < end {
            if let Some((after, repl)) = replace_spans.remove(&i) {
                for l in repl {
                    out.push(l);
                }
                i = after;
            } else {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

/// Pass 5: Eliminates the remaining single-byte position spill in page-aligned `ldir` copy
/// helpers after `m_src`/`m_len` have already been promoted to registers (#422, #551):
/// `ld (M), a; ld a, c; or a; ret z; ex de, hl; ld a, (M); ld d, 0xHH; ld e, a; ld b, 0x00; ldir; ret`
/// -> `ld l, a; ld a, c; or a; ret z; ld h, 0xHH; ex de, hl; ld b, 0x00; ldir; ret` (-6 B, 0 RAM spills).
fn fold_page_aligned_ldir_pos_spill(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut mem_refs: HashMap<&str, usize> = HashMap::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { ops, .. } = kind {
                for op in ops {
                    let t = op.trim();
                    if t.starts_with("(__aun_ram") {
                        *mem_refs.entry(t).or_insert(0) += 1;
                    }
                }
            }
        }

        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        let mut idx = start;
        let mut in_asm = false;
        while idx < end {
            if lines[idx].annotations.region == Some(LirRegion::AsmBegin) {
                in_asm = true;
                idx += 1;
                continue;
            }
            if lines[idx].annotations.region == Some(LirRegion::AsmEnd) {
                in_asm = false;
                idx += 1;
                continue;
            }
            if in_asm {
                idx += 1;
                continue;
            }

            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                && mnemonic == "ld"
                && ops.len() == 2
                && ops[0].trim().starts_with("(__aun_ram")
                && ops[1].eq_ignore_ascii_case("a")
                && mem_refs.get(ops[0].trim()).copied() == Some(2)
            {
                let m_pos = ops[0].trim();
                let mut seq: [usize; 7] = [0; 7];
                let mut ok = true;
                let mut cur = idx;
                for slot in &mut seq {
                    if let Some(ni) = next_inst_in_block(lines, &kinds, end, cur + 1) {
                        *slot = ni;
                        cur = ni;
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok
                    && matches!(&kinds[seq[0]], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "ld" && o.len() == 2 && o[0].eq_ignore_ascii_case("a") && o[1].eq_ignore_ascii_case("c"))
                    && matches!(&kinds[seq[1]], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "or" && o.len() == 1 && o[0].eq_ignore_ascii_case("a"))
                    && matches!(&kinds[seq[2]], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "ret" && o.len() == 1 && o[0].eq_ignore_ascii_case("z"))
                    && lines[seq[2]]
                        .annotations
                        .live
                        .as_ref()
                        .is_none_or(|regs| !regs.iter().any(|&r| matches!(r, Reg8::H | Reg8::L)))
                    && matches!(&kinds[seq[3]], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "ex" && o.len() == 2 && o[0].eq_ignore_ascii_case("de") && o[1].eq_ignore_ascii_case("hl"))
                    && matches!(&kinds[seq[4]], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "ld" && o.len() == 2 && o[0].eq_ignore_ascii_case("a") && o[1].trim() == m_pos)
                    && let RuleKind::Inst {
                        mnemonic: md,
                        ops: od,
                        ..
                    } = &kinds[seq[5]]
                    && md == "ld"
                    && od.len() == 2
                    && od[0].eq_ignore_ascii_case("d")
                    && od[1].immediate().is_some_and(|v| v <= 0xFF)
                    && matches!(&kinds[seq[6]], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "ld" && o.len() == 2 && o[0].eq_ignore_ascii_case("e") && o[1].eq_ignore_ascii_case("a"))
                    && let Some(mut i_b0) = next_inst_in_block(lines, &kinds, end, seq[6] + 1)
                {
                    // Skip optional dead `ld a, c` before `ld b, 0x00; ldir; ret`.
                    if matches!(&kinds[i_b0], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "ld" && o.len() == 2 && o[0].eq_ignore_ascii_case("a") && o[1].eq_ignore_ascii_case("c"))
                        && let Some(ni) = next_inst_in_block(lines, &kinds, end, i_b0 + 1)
                    {
                        i_b0 = ni;
                    }
                    if matches!(&kinds[i_b0], RuleKind::Inst { mnemonic: m, ops: o, .. }
                        if m == "ld" && o.len() == 2 && o[0].eq_ignore_ascii_case("b") && o[1].immediate() == Some(0))
                        && let Some(i_ldir) = next_inst_in_block(lines, &kinds, end, i_b0 + 1)
                        && matches!(&kinds[i_ldir], RuleKind::Inst { mnemonic: m, ops: o, .. }
                            if m == "ldir" && o.is_empty())
                        && let Some(i_ret) = next_inst_in_block(lines, &kinds, end, i_ldir + 1)
                        && matches!(&kinds[i_ret], RuleKind::Inst { mnemonic: m, ops: o, .. }
                            if m == "ret" && o.is_empty())
                        && lines[i_ret].annotations.live.as_ref().is_none_or(|regs| {
                            !regs.iter().any(|&r| matches!(r, Reg8::H | Reg8::L))
                        })
                    {
                        let hi_str = od[1].trim().to_string();
                        let repl_texts = vec![
                            "    ld l, a".to_string(),
                            "    ld a, c".to_string(),
                            "    or a".to_string(),
                        ];
                        let mid_texts =
                            vec![format!("    ld h, {hi_str}"), "    ex de, hl".to_string()];
                        if let (Some(mut parsed), Some(mid_parsed)) = (
                            parse_lines_checked(&repl_texts),
                            parse_lines_checked(&mid_texts),
                        ) {
                            parsed.push(lines[seq[2]].clone());
                            parsed.extend(mid_parsed);
                            parsed.push(lines[i_b0].clone());
                            parsed.push(lines[i_ldir].clone());
                            parsed.push(lines[i_ret].clone());
                            replace_spans.insert(idx, (i_ret + 1, parsed));
                            changed = true;
                            idx = i_ret + 1;
                            continue;
                        }
                    }
                }
            }
            idx += 1;
        }

        let mut i = start;
        while i < end {
            if let Some((after, repl)) = replace_spans.remove(&i) {
                for l in repl {
                    out.push(l);
                }
                i = after;
            } else {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum NormStaticAddr {
    Abs(u16),
    SymOff(String, i32),
}

fn parse_u16_lit(s: &str) -> Option<u16> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else if let Some(hex) = t.strip_prefix('$') {
        u16::from_str_radix(hex, 16).ok()
    } else if t.chars().all(|c| c.is_ascii_digit()) && !t.is_empty() {
        t.parse::<u16>().ok()
    } else {
        None
    }
}

fn parse_norm_static_addr_expr(expr: &str) -> Option<NormStaticAddr> {
    let t = expr.trim();
    if t.is_empty() {
        return None;
    }
    if let Some(v) = parse_u16_lit(t) {
        return Some(NormStaticAddr::Abs(v));
    }
    if let Some((base, rest)) = t.split_once('+') {
        let base = base.trim();
        let off = parse_u16_lit(rest.trim())? as i32;
        if !base.is_empty()
            && base
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        {
            return Some(NormStaticAddr::SymOff(base.to_string(), off));
        }
        return None;
    }
    if t.chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        && !matches!(
            t.to_ascii_lowercase().as_str(),
            "a" | "b"
                | "c"
                | "d"
                | "e"
                | "h"
                | "l"
                | "af"
                | "bc"
                | "de"
                | "hl"
                | "ix"
                | "iy"
                | "sp"
        )
    {
        return Some(NormStaticAddr::SymOff(t.to_string(), 0));
    }
    None
}

fn parse_direct_mem_addr(op: &str) -> Option<NormStaticAddr> {
    let t = op.trim();
    if !(t.starts_with('(') && t.ends_with(')')) {
        return None;
    }
    parse_norm_static_addr_expr(&t[1..t.len() - 1])
}

fn static_addrs_may_alias(a: &NormStaticAddr, wa: i32, b: &NormStaticAddr, wb: i32) -> bool {
    match (a, b) {
        (NormStaticAddr::Abs(x), NormStaticAddr::Abs(y)) => {
            let x0 = *x as i32;
            let y0 = *y as i32;
            x0 < y0 + wb && y0 < x0 + wa
        }
        (NormStaticAddr::SymOff(s1, o1), NormStaticAddr::SymOff(s2, o2)) => {
            s1 == s2 && *o1 < *o2 + wb && *o2 < *o1 + wa
        }
        (NormStaticAddr::SymOff(s, _), NormStaticAddr::Abs(_))
        | (NormStaticAddr::Abs(_), NormStaticAddr::SymOff(s, _)) => s != "__aun_ram",
    }
}

fn gp8_idx(name: &str) -> Option<usize> {
    match name.trim().to_ascii_lowercase().as_str() {
        "b" => Some(0),
        "c" => Some(1),
        "d" => Some(2),
        "e" => Some(3),
        "h" => Some(4),
        "l" => Some(5),
        _ => None,
    }
}

const GP8_NAMES: [&str; 6] = ["b", "c", "d", "e", "h", "l"];

#[derive(Clone, Default)]
struct StaticR8State {
    hl_addr: Option<NormStaticAddr>,
    a_mem: Option<NormStaticAddr>,
    r8_mem: [Option<NormStaticAddr>; 6],
}

impl StaticR8State {
    fn clear(&mut self) {
        self.hl_addr = None;
        self.a_mem = None;
        self.r8_mem = Default::default();
    }

    fn clear_mem_vals(&mut self) {
        self.a_mem = None;
        self.r8_mem = Default::default();
    }

    fn invalidate_addr(&mut self, addr: &NormStaticAddr, width: i32) {
        if let Some(ref cur) = self.a_mem
            && static_addrs_may_alias(cur, 1, addr, width)
        {
            self.a_mem = None;
        }
        for slot in &mut self.r8_mem {
            if let Some(ref cur) = *slot
                && static_addrs_may_alias(cur, 1, addr, width)
            {
                *slot = None;
            }
        }
    }

    fn invalidate_written_regs(&mut self, writes: RegSet) {
        if writes.contains(RegSet::r8(Reg8::A)) {
            self.a_mem = None;
        }
        let regs = [Reg8::B, Reg8::C, Reg8::D, Reg8::E, Reg8::H, Reg8::L];
        for (i, r) in regs.into_iter().enumerate() {
            if writes.contains(RegSet::r8(r)) {
                self.r8_mem[i] = None;
            }
        }
        if writes.contains(RegSet::r8(Reg8::H)) || writes.contains(RegSet::r8(Reg8::L)) {
            self.hl_addr = None;
        }
    }

    fn intersect_with(&mut self, other: &StaticR8State) {
        if self.hl_addr != other.hl_addr {
            self.hl_addr = None;
        }
        if self.a_mem != other.a_mem {
            self.a_mem = None;
        }
        for i in 0..6 {
            if self.r8_mem[i] != other.r8_mem[i] {
                self.r8_mem[i] = None;
            }
        }
    }
}

/// Pass 6: Forwards static byte values already held in 8-bit registers (`B`/`C`/`D`/`E`/`H`/`L`)
/// across non-aliasing loads/compares/forward branches (#567):
/// `ld hl, 0xEC89; ...; ld (hl), a; ld d, a; ld a, (0xF02E); cp d; jr nc, L; ld a, (0xEC89)`
/// -> rewrites `ld a, (0xEC89)` (3 B / 13 T) to `ld a, d` (1 B / 4 T), preserving all flags.
fn forward_stored_static_reg8(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        // Identify back-edge targets and non-branch label references so forward propagation stays
        // strictly acyclic and 100% sound in a single linear pass.
        let mut unsafe_labels: HashSet<&str> = HashSet::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind {
                let is_br = matches!(mnemonic.as_str(), "jp" | "jr" | "djnz");
                for (oi, op) in ops.iter().enumerate() {
                    if let Some(&tp) = label_pos.get(op.as_str())
                        && (!(is_br && oi + 1 == ops.len()) || tp <= idx)
                    {
                        unsafe_labels.insert(op.as_str());
                    }
                }
            }
        }

        let mut incoming_label_state: HashMap<&str, StaticR8State> = HashMap::new();
        let mut state = StaticR8State::default();
        let mut reachable = true;
        let mut in_protected_region = false;
        let mut replace_lines: HashMap<usize, LirLine> = HashMap::new();

        for idx in start..end {
            match lines[idx].annotations.region {
                Some(LirRegion::AsmBegin | LirRegion::VolatileBegin) => {
                    in_protected_region = true;
                    state.clear();
                    continue;
                }
                Some(LirRegion::AsmEnd | LirRegion::VolatileEnd) => {
                    in_protected_region = false;
                    state.clear();
                    continue;
                }
                _ => {}
            }
            if lines[idx].is_barrier() {
                state.clear();
                continue;
            }
            if in_protected_region {
                continue;
            }

            match &kinds[idx] {
                RuleKind::Label(lbl) => {
                    if idx == start || unsafe_labels.contains(lbl.as_str()) {
                        state.clear();
                    } else if let Some(inc) = incoming_label_state.remove(lbl.as_str()) {
                        if reachable {
                            state.intersect_with(&inc);
                        } else {
                            state = inc;
                        }
                    } else if !reachable {
                        state.clear();
                    }
                    reachable = true;
                    continue;
                }
                RuleKind::Directive => {
                    state.clear();
                    continue;
                }
                RuleKind::EmptyOrComment => continue,
                RuleKind::Inst { .. } => {}
            }

            if !reachable {
                continue;
            }

            let RuleKind::Inst {
                mnemonic,
                ops,
                inst,
                ..
            } = &kinds[idx]
            else {
                continue;
            };
            let eff = inst.effects();

            // Rewrite `ld a, (M)` -> `ld a, r` if an 8-bit GP register already holds `(M)`.
            if mnemonic == "ld"
                && ops.len() == 2
                && ops[0].eq_ignore_ascii_case("a")
                && let Some(addr) = parse_direct_mem_addr(&ops[1])
            {
                if let Some((ri, _)) = state
                    .r8_mem
                    .iter()
                    .enumerate()
                    .find(|(_, slot)| slot.as_ref() == Some(&addr))
                {
                    let repl_text = format!("    ld a, {}", GP8_NAMES[ri]);
                    if let Some(parsed) = parse_lines_checked(&[repl_text]) {
                        replace_lines.insert(idx, parsed.into_iter().next().unwrap());
                        changed = true;
                        state.a_mem = Some(addr);
                        continue;
                    }
                }
                state.a_mem = Some(addr);
                continue;
            }

            // Propagate state along forward branch edges before updating control flow.
            if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                if let Some(tgt) = ops.last()
                    && !unsafe_labels.contains(tgt.as_str())
                    && label_pos.contains_key(tgt.as_str())
                {
                    let mut edge_state = state.clone();
                    if mnemonic == "djnz" {
                        edge_state.r8_mem[0] = None;
                    }
                    incoming_label_state
                        .entry(tgt.as_str())
                        .and_modify(|s| s.intersect_with(&edge_state))
                        .or_insert(edge_state);
                }
                if mnemonic == "djnz" {
                    state.r8_mem[0] = None;
                } else if ops.len() == 1 {
                    reachable = false;
                    state.clear();
                }
                continue;
            }

            if matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt") {
                if ops.is_empty() {
                    reachable = false;
                    state.clear();
                }
                continue;
            }

            if eff.unknown
                || matches!(
                    eff.flow,
                    ControlFlow::Unknown | ControlFlow::Indirect { .. }
                )
                || matches!(
                    mnemonic.as_str(),
                    "call" | "rst" | "ldir" | "lddr" | "ldi" | "ldd"
                )
            {
                state.clear();
                continue;
            }

            // Track specific `ld` transfers accurately.
            if mnemonic == "ld" && ops.len() == 2 {
                let dst = ops[0].trim();
                let src = ops[1].trim();
                if dst.eq_ignore_ascii_case("hl") {
                    state.invalidate_written_regs(eff.writes);
                    state.hl_addr = parse_norm_static_addr_expr(src);
                    continue;
                }
                if let Some(addr) = parse_direct_mem_addr(dst) {
                    let width = if src.eq_ignore_ascii_case("a") { 1 } else { 2 };
                    state.invalidate_addr(&addr, width);
                    if src.eq_ignore_ascii_case("a") {
                        state.a_mem = Some(addr);
                    }
                    continue;
                }
                if dst.eq_ignore_ascii_case("(hl)") {
                    if let Some(hl_a) = state.hl_addr.clone() {
                        state.invalidate_addr(&hl_a, 1);
                        if src.eq_ignore_ascii_case("a") {
                            state.a_mem = Some(hl_a);
                        } else if let Some(si) = gp8_idx(src) {
                            state.r8_mem[si] = Some(hl_a);
                        }
                    } else {
                        state.clear_mem_vals();
                    }
                    continue;
                }
                if dst.eq_ignore_ascii_case("a") && src.eq_ignore_ascii_case("(hl)") {
                    state.a_mem = state.hl_addr.clone();
                    continue;
                }
                if let Some(di) = gp8_idx(dst)
                    && src.eq_ignore_ascii_case("(hl)")
                {
                    let val = state.hl_addr.clone();
                    state.invalidate_written_regs(eff.writes);
                    state.r8_mem[di] = val;
                    continue;
                }
                if let Some(di) = gp8_idx(dst)
                    && src.eq_ignore_ascii_case("a")
                {
                    let val = state.a_mem.clone();
                    state.invalidate_written_regs(eff.writes);
                    state.r8_mem[di] = val;
                    continue;
                }
                if dst.eq_ignore_ascii_case("a")
                    && let Some(si) = gp8_idx(src)
                {
                    state.a_mem = state.r8_mem[si].clone();
                    continue;
                }
                if let (Some(di), Some(si)) = (gp8_idx(dst), gp8_idx(src)) {
                    let val = state.r8_mem[si].clone();
                    state.invalidate_written_regs(eff.writes);
                    state.r8_mem[di] = val;
                    continue;
                }
            }

            let is_stack_only = matches!(mnemonic.as_str(), "push" | "pop");
            let writes_mem = eff
                .memory
                .iter()
                .flatten()
                .any(|m| matches!(m.kind, MemoryKind::Write | MemoryKind::ReadWrite));
            if writes_mem && !is_stack_only {
                state.clear_mem_vals();
            }
            state.invalidate_written_regs(eff.writes);
        }

        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(repl) = replace_lines.remove(&idx) {
                out.push(repl);
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_pair_opt(asm: &str) -> String {
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(ToString::to_string).collect::<Vec<_>>());
        let (out, _) = optimize_pair_copies(&lines);
        out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn issue549_eliminates_intra_block_hl_bc_hl_roundtrip_across_ret_z() {
        let src = "\
f_roundtrip:
    ld b, h
    ld c, l
    bit 7, h
    ret z ; @live=h,l
    ld h, b
    ld l, c
    add hl, hl
    ret ; @live=h,l";
        let got = run_pair_opt(src);
        assert!(
            !got.contains("ld b, h") && !got.contains("ld h, b"),
            "HL->BC->HL round-trip should be completely removed:\n{got}"
        );
    }

    #[test]
    fn issue549_coalesces_cfg_join_bc_to_hl_phi_copies() {
        let src = "\
f_phi:
    or a
    jr z, f_phi_bb2
    ld b, h
    ld c, l
    jr f_phi_bb3
f_phi_bb2:
    ld bc, 0x0040
f_phi_bb3:
    ld h, b
    ld l, c
    ret ; @live=h,l";
        let got = run_pair_opt(src);
        assert!(
            !got.contains("ld b, h") && !got.contains("ld h, b"),
            "CFG join BC->HL phi copies should be coalesced:\n{got}"
        );
        assert!(
            got.contains("ld hl, 0x0040"),
            "imm BC predecessor should rewrite to ld hl, 0x0040:\n{got}"
        );
    }

    #[test]
    fn issue549_shrinks_both_de_hl_and_hl_de_copies_to_ex_de_hl_when_source_dead() {
        let src = "\
f_ex:
    ld h, d
    ld l, e
    ret ; @live=b,c,h,l";
        let got = run_pair_opt(src);
        assert!(
            got.contains("ex de, hl") && !got.contains("ld h, d"),
            "DE->HL with DE dead at ret should become 1-byte ex de, hl:\n{got}"
        );

        let src_live = "\
f_keep:
    ld h, d
    ld l, e
    add hl, de
    ret ; @live=b,c,h,l";
        let got_live = run_pair_opt(src_live);
        assert!(
            got_live.contains("ld h, d") && !got_live.contains("ex de, hl"),
            "DE->HL with DE still live must NOT become ex de, hl:\n{got_live}"
        );
    }

    #[test]
    fn issue549_folds_de_bc_hl_chain_into_single_ex_de_hl() {
        let src = "\
f_chain:
    ld b, d
    ld c, e
    ld h, b
    ld l, c
    ret ; @live=h,l";
        let got = run_pair_opt(src);
        assert!(
            got.contains("ex de, hl") && !got.contains("ld b, d") && !got.contains("ld h, b"),
            "DE->BC->HL chain with BC and DE dead should collapse to ex de, hl:\n{got}"
        );
    }

    #[test]
    fn issue551_folds_srl_bit0_extract_using_carry_flag() {
        let src = "\
f_bits:
    ld (__aun_ram + 808), a
    srl a
    ld l, a
    ld a, (__aun_ram + 808)
    and 0x01
    ld (__aun_ram + 808), a
    ld a, l
    or a
    ret ; @live=a";
        let got = run_pair_opt(src);
        assert!(
            got.contains("ld a, 0x00\n    rla") && !got.contains("and 0x01"),
            "expected srl carry bit0 extraction via ld a, 0x00; rla:\n{got}"
        );
    }

    #[test]
    fn issue551_folds_page_aligned_ldir_pos_spill() {
        let src = "\
hud_put_str_fixed:
    ld (__aun_ram + 42), a
    ld a, c
    or a
    ret z
    ex de, hl
    ld a, (__aun_ram + 42)
    ld d, 0xF1
    ld e, a
    ld b, 0x00
    ldir
    ret";
        let got = run_pair_opt(src);
        assert!(
            got.contains("ld l, a") && got.contains("ld h, 0xF1") && !got.contains("__aun_ram"),
            "expected page-aligned ldir pos spill to fold:\n{got}"
        );
    }

    #[test]
    fn issue567_uses_native_ld_mem_de_instead_of_push_hl_ex_de_hl_pop_hl() {
        let src = "\
s3_update_one_bit:
    ld l, (ix + 0)
    ld h, 0x00
    push hl
    ex de, hl
    ld (__aun_ram + 566), hl
    ld (__aun_ram + 554), hl
    ld de, (__aun_ram + 571)
    pop hl
    add hl, de
    ret ; @live=h,l";
        let got = run_pair_opt(src);
        assert!(
            got.contains("ld (__aun_ram + 566), de")
                && got.contains("ld (__aun_ram + 554), de")
                && got.contains("ld de, (__aun_ram + 571)")
                && !got.contains("push hl")
                && !got.contains("pop hl")
                && !got.contains("ex de, hl"),
            "expected native ld (nn), de without push/ex/pop:\n{got}"
        );

        // Negative case: without `ld de, ...`, if DE is live after `pop hl`, do NOT rewrite
        // because original `ex de, hl; pop hl` left original HL in DE.
        let src_live_de = "\
f_live_de:
    push hl
    ex de, hl
    ld (__aun_ram + 566), hl
    pop hl
    add hl, de
    ret ; @live=h,l";
        let got_live = run_pair_opt(src_live_de);
        assert!(
            got_live.contains("push hl") && !got_live.contains("ld (__aun_ram + 566), de"),
            "must preserve push/ex/pop when DE is live after pop hl:\n{got_live}"
        );
    }

    #[test]
    fn issue567_eliminates_join_block_bc_and_de_to_hl_copies() {
        // Case 2a: conditional edge with HL == BC already holding + fallthrough `ld b, h; ld c, l`
        let src_bc = "\
score_bc:
    ld b, h
    ld c, l
    ld a, (0xF056)
    or a
    jr z, score_bc_bb13
    add hl, bc
    ld b, h
    ld c, l
score_bc_bb13:
    ld l, c
    ld h, b
    ld de, (0xF055)
    call __aun_mul16
    ret ; @live=h,l";
        let got_bc = run_pair_opt(src_bc);
        assert!(
            !got_bc.contains("ld l, c") && !got_bc.contains("ld h, b"),
            "join-block BC->HL copy should be eliminated:\n{got_bc}"
        );
        assert_eq!(
            got_bc.matches("ld b, h").count(),
            1,
            "trailing fallthrough ld b, h; ld c, l should also be dropped:\n{got_bc}"
        );

        // Case 2b: DE->HL join with `ex de, hl; ld (S), hl; ld h, d; ld l, e; jr tail`
        let src_de = "\
score_de:
    or a
    jr z, score_de_bb2
    ex de, hl
    ld (__aun_ram + 580), hl
    ld h, d
    ld l, e
    jr score_de_bb3
score_de_bb2:
    ld d, h
    ld e, l
score_de_bb3:
    ex de, hl
    ret ; @live=h,l";
        let got_de = run_pair_opt(src_de);
        assert!(
            !got_de.contains("ex de, hl")
                && !got_de.contains("ld d, h")
                && !got_de.contains("ld h, d")
                && got_de.contains("ld (__aun_ram + 580), de"),
            "join-block DE->HL copy and ex/ld/copy should collapse to native ld (nn), de:\n{got_de}"
        );
    }

    #[test]
    fn issue567_forwards_stored_static_byte_held_in_d_instead_of_reloading() {
        let src = "\
stage_common_add_score_raw:
    ld hl, 0xEC89
    ld a, (hl)
    add a, 0x01
    sbc a, 0x00
    ld (hl), a
    ld d, a
    ld a, (0xF02E)
    cp d
    jr nc, stage_common_add_score_raw_bb7
    ld a, (0xEC89)
    ld (0xF02E), a
stage_common_add_score_raw_bb7:
    ret ; @live=a";
        let got = run_pair_opt(src);
        assert!(
            got.contains("ld a, d") && !got.contains("ld a, (0xEC89)"),
            "expected ld a, (0xEC89) to forward from D as ld a, d:\n{got}"
        );

        // Negative case: volatile region must NOT forward or elide reload.
        let src_vol = "\
f_vol:
    ; @aun:volatile_begin
    ld hl, 0xEC89
    ld (hl), a
    ld d, a
    ld a, (0xEC89)
    ; @aun:volatile_end
    ret ; @live=a";
        let got_vol = run_pair_opt(src_vol);
        assert!(
            got_vol.contains("ld a, (0xEC89)"),
            "volatile reload must be preserved:\n{got_vol}"
        );
    }
}
