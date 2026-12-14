use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{LineBuffer, LirLine, LirRegion, RuleKind, rule_view};
use crate::lir::{ControlFlow, FlagSet, LirInst, LirItem, Reg8, Reg16, RegSet};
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

/// Eliminates redundant `HL <-> BC` round-trips, coalesces CFG-join `BC -> HL` phi copies,
/// and shrinks dead-source `HL <-> DE` 2-byte copies into 1-byte `ex de, hl` (#549).
pub(super) fn optimize_pair_copies(lines: &[LirLine]) -> (LineBuffer, bool) {
    let (s1, c1) = fold_intra_block_bc_hl_roundtrips(lines);
    let (s2, c2) = coalesce_cfg_join_bc_to_hl(&s1);
    let (s3, c3) = shrink_dead_source_de_hl_copies(&s2);
    (s3, c1 || c2 || c3)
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
                if from_hl || from_de {
                    let mut scan = i1 + 1;
                    let mut steps = 0usize;
                    let mut bc_dead_on_side_exits = true;
                    let mut matched_restore: Option<(usize, usize)> = None;
                    let watch_writes = if from_hl {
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
                        if eff.writes.intersects(watch_writes) {
                            break;
                        }
                        if eff.reads.intersects(RegSet::r16(Reg16::BC)) {
                            bc_dead_on_side_exits = false;
                        }
                        // Check conditional exits for BC liveness.
                        if mnemonic == "ret" && ops.len() == 1 {
                            let live_bc = lines[k0].annotations.live.as_ref().is_none_or(|regs| {
                                regs.iter().any(|&r| matches!(r, Reg8::B | Reg8::C))
                            });
                            if live_bc {
                                bc_dead_on_side_exits = false;
                            }
                        } else if matches!(mnemonic.as_str(), "jr" | "jp" | "djnz") {
                            if mnemonic == "djnz" {
                                break;
                            }
                            if let Some(tgt) = ops.last()
                                && let Some(&tp) = label_pos.get(tgt.as_str())
                            {
                                if !is_dead_at(
                                    lines,
                                    &kinds,
                                    end,
                                    &label_pos,
                                    tp,
                                    RegSet::r16(Reg16::BC),
                                    FlagSet::NONE,
                                ) {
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
                            && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                r1 + 1,
                                RegSet::r16(Reg16::BC),
                                FlagSet::NONE,
                            );
                        if from_hl {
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
    Delete(usize, usize),
    Replace(usize, usize, Vec<String>),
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
            if let Some(li) = last_inst
                && let RuleKind::Inst { mnemonic, ops, .. } = &kinds[li]
            {
                let is_uncond_jmp = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                    && let Some(t) = ops.last()
                    && let Some(&tp) = label_pos.get(t.as_str())
                    && let Some(&tbb) = pos_to_bb.get(&tp)
                {
                    in_edges[tbb].push((bi, is_uncond_jmp, li));
                }
                falls_through = !(matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                    || is_uncond_jmp);
            }
            if falls_through && bi + 1 < nb {
                in_edges[bi + 1].push((bi, true, b_end));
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
            if !is_dead_at(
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

            // Every predecessor edge must be unconditional and end with a rewritable BC def.
            let mut pred_plans: Vec<PredBcRewrite> = Vec::new();
            let mut all_ok = true;
            for &(pbb, is_uncond, edge_pos) in &in_edges[bi] {
                if !is_uncond || pbb == bi {
                    all_ok = false;
                    break;
                }
                let p_start = block_starts[pbb];
                let Some(last1) = prev_inst_in_block(lines, &kinds, p_start, edge_pos) else {
                    all_ok = false;
                    break;
                };
                if claimed.contains(&last1) {
                    all_ok = false;
                    break;
                }
                // Check 1-instruction `ld bc, <imm/(mem)>`.
                if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[last1]
                    && mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("bc")
                {
                    let src = ops[1].trim();
                    if !src.to_ascii_lowercase().contains("hl") {
                        pred_plans.push(PredBcRewrite::Replace(
                            last1,
                            last1 + 1,
                            vec![format!("    ld hl, {src}")],
                        ));
                        continue;
                    }
                }
                // Check 2-instruction `ld b, ...; ld c, ...` (either order).
                let Some(last0) = prev_inst_in_block(lines, &kinds, p_start, last1) else {
                    all_ok = false;
                    break;
                };
                if claimed.contains(&last0) {
                    all_ok = false;
                    break;
                }
                if is_hl_to_bc(&kinds[last0], &kinds[last1]) {
                    pred_plans.push(PredBcRewrite::Delete(last0, last1 + 1));
                } else if is_de_to_bc(&kinds[last0], &kinds[last1]) {
                    pred_plans.push(PredBcRewrite::Replace(
                        last0,
                        last1 + 1,
                        vec!["    ld h, d".to_string(), "    ld l, e".to_string()],
                    ));
                } else if let (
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
                    pred_plans.push(PredBcRewrite::Replace(
                        last0,
                        last1 + 1,
                        vec![
                            format!("    ld {d0}, {}", o0[1].trim()),
                            format!("    ld {d1}, {}", o1[1].trim()),
                        ],
                    ));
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
}
