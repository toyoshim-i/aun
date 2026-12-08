use super::{
    LineBuffer, LirLine, LirRegion, RuleKind, is_intra_fn_label, next_non_comment, rule_view,
};
use crate::lir::{IndexReg, LirInst, LirItem, Reg16, RegSet};
use std::collections::{HashMap, HashSet};

/// Eliminates redundant `push iy; pop ix` (or `push ix; pop iy`) register copies when
/// every reachable path before `dst` is overwritten (`ld dst, ...` / `pop dst`) preserves `src`,
/// only uses `dst` via `(dst + d)` indexed operands, and all rewritten blocks are dominated by
/// the copy (no external entry into a rewritten block) (#250).
pub(super) fn eliminate_redundant_index_reg_copies(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    // Partition into function spans on non-intra-function labels and directives.
    let mut fn_spans: Vec<(usize, usize)> = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_fn: Option<&str> = None;
    let mut in_asm = false;
    for (idx, kind) in kinds.iter().enumerate() {
        let region = lines[idx].annotations.region;
        if region == Some(LirRegion::AsmBegin) {
            in_asm = true;
            continue;
        }
        if region == Some(LirRegion::AsmEnd) {
            in_asm = false;
            continue;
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

    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + idx);
            }
        }
        // Precompute incoming edges to each label within `start..end`.
        let mut label_preds: HashMap<usize, Vec<usize>> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            match kind {
                RuleKind::Inst { mnemonic, ops, .. } => {
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                        && let Some(t) = ops.last()
                        && let Some(&tp) = label_pos.get(t.as_str())
                    {
                        label_preds.entry(tp).or_default().push(idx);
                    }
                    let falls_through =
                        !(matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                            || (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1));
                    if falls_through
                        && let Some(nxt) = next_non_comment(&kinds, idx + 1)
                        && nxt < end
                        && matches!(kinds[nxt], RuleKind::Label(_))
                    {
                        label_preds.entry(nxt).or_default().push(idx);
                    }
                }
                RuleKind::Label(_) => {
                    if let Some(nxt) = next_non_comment(&kinds, idx + 1)
                        && nxt < end
                        && matches!(kinds[nxt], RuleKind::Label(_))
                    {
                        label_preds.entry(nxt).or_default().push(idx);
                    }
                }
                _ => {}
            }
        }

        let mut drop_set: HashSet<usize> = HashSet::new();
        let mut rewrite_map: HashMap<usize, LirLine> = HashMap::new();
        let mut in_guard = false;

        let mut i = start;
        while i < end {
            if matches!(kinds[i], RuleKind::EmptyOrComment) {
                let t = lines[i].annotations.region;
                if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
                    in_guard = true;
                } else if t == Some(LirRegion::VolatileEnd) || t == Some(LirRegion::AsmEnd) {
                    in_guard = false;
                }
                i += 1;
                continue;
            }
            if in_guard || drop_set.contains(&i) || rewrite_map.contains_key(&i) {
                i += 1;
                continue;
            }
            let copy_pair = if let RuleKind::Inst {
                mnemonic: m1,
                ops: ops1,
                ..
            } = &kinds[i]
                && m1 == "push"
                && ops1.len() == 1
                && let Some(j) = next_non_comment(&kinds, i + 1)
                && j < end
                && !lines[i + 1..j].iter().any(|l| l.is_barrier())
                && let RuleKind::Inst {
                    mnemonic: m2,
                    ops: ops2,
                    ..
                } = &kinds[j]
                && m2 == "pop"
                && ops2.len() == 1
            {
                if ops1[0].eq_ignore_ascii_case("iy") && ops2[0].eq_ignore_ascii_case("ix") {
                    Some((
                        j,
                        IndexReg::IY,
                        IndexReg::IX,
                        "iy",
                        "ix",
                        RegSet::r16(Reg16::IY),
                        RegSet::r16(Reg16::IX),
                    ))
                } else if ops1[0].eq_ignore_ascii_case("ix") && ops2[0].eq_ignore_ascii_case("iy") {
                    Some((
                        j,
                        IndexReg::IX,
                        IndexReg::IY,
                        "ix",
                        "iy",
                        RegSet::r16(Reg16::IX),
                        RegSet::r16(Reg16::IY),
                    ))
                } else {
                    None
                }
            } else {
                None
            };

            let Some((j, src_reg, dst_reg, src_name, dst_name, src_set, dst_set)) = copy_pair
            else {
                i += 1;
                continue;
            };

            let mut visited: HashSet<(usize, bool)> = HashSet::new();
            let mut visited_lines: HashSet<usize> = HashSet::new();
            let mut rewrite_indices: Vec<usize> = Vec::new();
            let mut work: Vec<(usize, bool)> = vec![(j + 1, false)];
            let mut ok = true;
            let mut budget = 256usize;

            while let Some((k, src_clobbered)) = work.pop() {
                if k >= end {
                    ok = false;
                    break;
                }
                if !visited.insert((k, src_clobbered)) {
                    continue;
                }
                visited_lines.insert(k);
                if budget == 0 {
                    ok = false;
                    break;
                }
                budget -= 1;

                if drop_set.contains(&k) || rewrite_map.contains_key(&k) {
                    ok = false;
                    break;
                }

                match &kinds[k] {
                    RuleKind::EmptyOrComment => {
                        if lines[k].is_barrier() {
                            ok = false;
                            break;
                        }
                        work.push((k + 1, src_clobbered));
                    }
                    RuleKind::Label(_) => {
                        work.push((k + 1, src_clobbered));
                    }
                    RuleKind::Directive => {
                        ok = false;
                        break;
                    }
                    RuleKind::Inst {
                        mnemonic,
                        ops,
                        inst,
                    } => {
                        let effects = inst.effects();
                        // Full overwrite of `dst` terminates this path cleanly.
                        if (mnemonic == "pop"
                            && ops.len() == 1
                            && ops[0].eq_ignore_ascii_case(dst_name))
                            || (mnemonic == "ld"
                                && ops.len() == 2
                                && ops[0].eq_ignore_ascii_case(dst_name)
                                && !effects.reads.contains(dst_set))
                        {
                            continue;
                        }
                        if matches!(
                            mnemonic.as_str(),
                            "call" | "rst" | "ret" | "reti" | "retn" | "halt" | "exx"
                        ) {
                            ok = false;
                            break;
                        }
                        if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                            let Some(target) = ops.last() else {
                                ok = false;
                                break;
                            };
                            if target.trim().starts_with('(') {
                                ok = false;
                                break;
                            }
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                ok = false;
                                break;
                            };
                            work.push((tp, src_clobbered));
                            if ops.len() == 2 || mnemonic == "djnz" {
                                work.push((k + 1, src_clobbered));
                            }
                            continue;
                        }
                        if effects.unknown || effects.writes.contains(dst_set) {
                            ok = false;
                            break;
                        }
                        if effects.reads.contains(dst_set) {
                            if src_clobbered {
                                ok = false;
                                break;
                            }
                            let has_indexed = ops.iter().any(|op| op.indexed(dst_reg).is_some());
                            let has_direct = ops
                                .iter()
                                .any(|op| op.trim().eq_ignore_ascii_case(dst_name));
                            if !has_indexed || has_direct {
                                ok = false;
                                break;
                            }
                            rewrite_indices.push(k);
                        }
                        let next_clob = src_clobbered || effects.writes.contains(src_set);
                        work.push((k + 1, next_clob));
                    }
                }
            }

            if ok && !rewrite_indices.is_empty() {
                // Verify every rewritten instruction's enclosing block has no external incoming
                // edges that bypass `push src; pop dst`.
                for &rk in &rewrite_indices {
                    let mut scan = rk;
                    while scan > j {
                        scan -= 1;
                        if matches!(kinds[scan], RuleKind::Label(_)) {
                            if let Some(preds) = label_preds.get(&scan)
                                && preds.iter().any(|p| !visited_lines.contains(p))
                            {
                                ok = false;
                            }
                            break;
                        }
                    }
                    if !ok {
                        break;
                    }
                }
            }

            if ok {
                let mut rewrites: Vec<(usize, LirLine)> = Vec::with_capacity(rewrite_indices.len());
                let from_pat = format!("({dst_name}");
                let to_pat = format!("({src_name}");
                for &rk in &rewrite_indices {
                    let text: &str = &lines[rk];
                    let replaced = text.replace(&from_pat, &to_pat);
                    if replaced == text {
                        ok = false;
                        break;
                    }
                    let Some(mut new_line) = LirLine::parse_legacy_lines(&[replaced]).pop() else {
                        ok = false;
                        break;
                    };
                    if matches!(new_line.item, LirItem::Inst(LirInst::Raw(_))) {
                        ok = false;
                        break;
                    }
                    new_line.annotations = lines[rk].annotations.clone();
                    rewrites.push((rk, new_line));
                }
                if ok {
                    let _ = src_reg;
                    drop_set.insert(i);
                    drop_set.insert(j);
                    for (rk, nl) in rewrites {
                        rewrite_map.insert(rk, nl);
                    }
                    changed = true;
                    i = j + 1;
                    continue;
                }
            }

            i += 1;
        }

        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if drop_set.contains(&idx) {
                continue;
            }
            if let Some(repl) = rewrite_map.remove(&idx) {
                out.push(repl);
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}
