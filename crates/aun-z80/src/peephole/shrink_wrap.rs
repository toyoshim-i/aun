use super::{LineBuffer, LirLine, LirRegion, RuleKind, is_intra_fn_label, rule_view};
use crate::lir::{LirInst, LirItem, Reg16, RegSet};
use std::collections::{HashMap, HashSet, VecDeque};

/// Shrink-wraps function-entry `push ix` / epilogue `pop ix` pairs into a cold region when the
/// fast entry path up to an early return never touches `IX` (or calls any function), saving
/// 29 T-states (`push ix` 15T + `pop ix` 14T) on every fast-path return (#649).
pub(super) fn shrink_wrap_cold_push_pop_ix(lines: &[LirLine]) -> (LineBuffer, bool) {
    if !lines
        .iter()
        .any(|l| matches!(l.item, LirItem::Inst(LirInst::Push(Reg16::IX))))
    {
        return (lines.to_vec().into(), false);
    }
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let mut fn_spans: Vec<(usize, usize, Option<&str>)> = Vec::new();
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
                fn_spans.push((cur_start, idx, cur_fn));
            }
            cur_start = idx;
            cur_fn = match kind {
                RuleKind::Label(lbl) => Some(lbl.as_str()),
                _ => None,
            };
        }
    }
    if cur_start < lines.len() {
        fn_spans.push((cur_start, lines.len(), cur_fn));
    }

    let mut out = LineBuffer::with_capacity(lines.len() + 8);
    let mut any_changed = false;

    for (start, end, fn_name_opt) in fn_spans {
        let Some(fn_name) = fn_name_opt else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if fn_name.ends_with("__ix") {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        if let Some(rewritten) = try_shrink_wrap_fn(&lines[start..end], &kinds[start..end], fn_name)
        {
            out.extend(rewritten);
            any_changed = true;
        } else {
            out.extend_from_slice(&lines[start..end]);
        }
    }

    (out, any_changed)
}

fn next_inst(kinds: &[RuleKind], mut idx: usize) -> Option<usize> {
    while idx < kinds.len() {
        match kinds[idx] {
            RuleKind::Inst { .. } => return Some(idx),
            RuleKind::EmptyOrComment | RuleKind::Label(_) => idx += 1,
            RuleKind::Directive => return None,
        }
    }
    None
}

fn is_push_ix(kind: &RuleKind) -> bool {
    matches!(
        kind,
        RuleKind::Inst { mnemonic, ops, .. }
            if mnemonic == "push" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("ix")
    )
}

fn is_pop_ix(kind: &RuleKind) -> bool {
    matches!(
        kind,
        RuleKind::Inst { mnemonic, ops, .. }
            if mnemonic == "pop" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("ix")
    )
}

fn try_shrink_wrap_fn(
    lines: &[LirLine],
    kinds: &[RuleKind],
    fn_name: &str,
) -> Option<Vec<LirLine>> {
    let n = lines.len();
    let entry_push = next_inst(kinds, 1)?;
    if !is_push_ix(&kinds[entry_push]) {
        return None;
    }

    // Collect intra-function labels and reject any function with inline asm, volatile regions,
    // directives, unknown instructions, SP arithmetic, indirect jumps, or abnormal returns.
    let mut label_pos: HashMap<&str, usize> = HashMap::new();
    for i in 0..n {
        if lines[i].is_barrier() {
            return None;
        }
        match &kinds[i] {
            RuleKind::Label(lbl) => {
                label_pos.insert(lbl.as_str(), i);
            }
            RuleKind::Directive => return None,
            RuleKind::EmptyOrComment => {}
            RuleKind::Inst {
                mnemonic,
                ops,
                inst,
            } => {
                let eff = inst.effects();
                if eff.is_reg_opaque() {
                    return None;
                }
                if matches!(mnemonic.as_str(), "rst" | "reti" | "retn" | "halt" | "exx") {
                    return None;
                }
                if ops.iter().any(|op| {
                    let t = op.trim();
                    t.eq_ignore_ascii_case("sp") || t.eq_ignore_ascii_case("(sp)")
                }) {
                    return None;
                }
                if mnemonic == "ret" && !ops.is_empty() {
                    return None;
                }
                if mnemonic == "jp" && ops.last().is_some_and(|t| t.trim().starts_with('(')) {
                    return None;
                }
            }
        }
    }

    // Reject if any intra-function jump targets the function entry or a label at/before `entry_push`.
    for kind in kinds {
        if let RuleKind::Inst { mnemonic, ops, .. } = kind
            && matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
            && let Some(target) = ops.last()
            && let Some(&tp) = label_pos.get(target.as_str())
            && tp <= entry_push
        {
            return None;
        }
    }

    // Compute exact instruction-level CFG and stack depth relative to entry before `entry_push`.
    let after_push = next_inst(kinds, entry_push + 1)?;
    let mut depth: Vec<Option<i32>> = vec![None; n];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut is_tail_exit = vec![false; n];
    let mut work: VecDeque<(usize, i32)> = VecDeque::new();
    depth[entry_push] = Some(0);
    succs[entry_push].push(after_push);
    work.push_back((after_push, 2));

    while let Some((k, d)) = work.pop_front() {
        if let Some(prev) = depth[k] {
            if prev != d {
                return None;
            }
            continue;
        }
        depth[k] = Some(d);
        let RuleKind::Inst { mnemonic, ops, .. } = &kinds[k] else {
            return None;
        };
        let is_uncond_ret = mnemonic == "ret" && ops.is_empty();
        let is_external_uncond_jp =
            mnemonic == "jp" && ops.len() == 1 && !label_pos.contains_key(ops[0].as_str());

        if is_uncond_ret || is_external_uncond_jp {
            if d != 0 {
                return None;
            }
            is_tail_exit[k] = true;
            continue;
        }
        if d < 2 {
            return None;
        }
        if mnemonic == "push" && ops.len() == 1 {
            let nxt = next_inst(kinds, k + 1)?;
            succs[k].push(nxt);
            work.push_back((nxt, d + 2));
        } else if mnemonic == "pop" && ops.len() == 1 {
            let nxt = next_inst(kinds, k + 1)?;
            succs[k].push(nxt);
            work.push_back((nxt, d - 2));
        } else if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
            let target = ops.last()?.as_str();
            let &tp = label_pos.get(target)?;
            let target_inst = next_inst(kinds, tp)?;
            succs[k].push(target_inst);
            work.push_back((target_inst, d));
            if ops.len() == 2 || mnemonic == "djnz" {
                let nxt = next_inst(kinds, k + 1)?;
                succs[k].push(nxt);
                work.push_back((nxt, d));
            }
        } else {
            let nxt = next_inst(kinds, k + 1)?;
            succs[k].push(nxt);
            work.push_back((nxt, d));
        }
    }

    // Identify epilogue `pop ix` instructions (every instruction transitioning depth 2 -> 0).
    let mut epilogue_pops: HashSet<usize> = HashSet::new();
    for k in 0..n {
        if depth[k] == Some(2) && succs[k].len() == 1 && depth[succs[k][0]] == Some(0) {
            if !is_pop_ix(&kinds[k]) || !is_tail_exit[succs[k][0]] {
                return None;
            }
            epilogue_pops.insert(k);
        }
    }
    if epilogue_pops.is_empty() {
        return None;
    }

    // Mark instructions that read/write IX or perform calls (conservative: treat all calls as
    // potentially touching IX).
    let mut touches_ix = vec![false; n];
    let mut any_ix_touch = false;
    let ix_set = RegSet::r16(Reg16::IX);
    for k in 0..n {
        if depth[k].is_none() || k == entry_push || epilogue_pops.contains(&k) || is_tail_exit[k] {
            continue;
        }
        if let RuleKind::Inst { mnemonic, inst, .. } = &kinds[k] {
            let eff = inst.effects();
            if eff.reads.intersects(ix_set) || eff.writes.intersects(ix_set) || mnemonic == "call" {
                touches_ix[k] = true;
                any_ix_touch = true;
            }
        }
    }
    if !any_ix_touch {
        // IX is never touched anywhere: simply strip `entry_push` and all `epilogue_pops`.
        let mut out = Vec::with_capacity(n);
        for (i, line) in lines.iter().enumerate() {
            if i == entry_push || epilogue_pops.contains(&i) {
                continue;
            }
            out.push(line.clone());
        }
        return Some(out);
    }

    // Find the best intra-function label `cold_lbl_idx` whose first instruction `cold_first`
    // cleanly dominates all IX-touching instructions while leaving a fast early-return path.
    struct BestCold {
        cold_first: usize,
        fast_vis: HashSet<usize>,
        cold_vis: HashSet<usize>,
    }
    let mut best: Option<BestCold> = None;

    for lbl_idx in (entry_push + 1)..n {
        if !matches!(kinds[lbl_idx], RuleKind::Label(_)) {
            continue;
        }
        let Some(cold_first) = next_inst(kinds, lbl_idx) else {
            continue;
        };
        if cold_first == after_push
            || depth[cold_first] != Some(2)
            || epilogue_pops.contains(&cold_first)
            || is_tail_exit[cold_first]
        {
            continue;
        }
        // Only consider the first label at `cold_first` (avoid duplicate checks on stacked labels).
        if (entry_push + 1..lbl_idx).any(|prev| {
            matches!(kinds[prev], RuleKind::Label(_)) && next_inst(kinds, prev) == Some(cold_first)
        }) {
            continue;
        }

        // 1. Forward BFS from `after_push`, stopping before `cold_first`.
        let mut fast_vis: HashSet<usize> = HashSet::new();
        let mut q: VecDeque<usize> = VecDeque::new();
        fast_vis.insert(after_push);
        q.push_back(after_push);
        let mut fast_ok = true;
        let mut has_fast_exit = false;
        while let Some(u) = q.pop_front() {
            if touches_ix[u] {
                fast_ok = false;
                break;
            }
            if epilogue_pops.contains(&u) {
                has_fast_exit = true;
                continue;
            }
            if is_tail_exit[u] {
                continue;
            }
            for &v in &succs[u] {
                if v == cold_first {
                    continue;
                }
                if fast_vis.insert(v) {
                    q.push_back(v);
                }
            }
        }
        if !fast_ok || !has_fast_exit {
            continue;
        }

        // 2. Forward BFS from `cold_first` across the full CFG.
        //    Verify cold region never loops back to `cold_first` and never re-enters `fast_vis`
        //    (except at `epilogue_pops` and their `is_tail_exit` successors).
        let mut cold_vis: HashSet<usize> = HashSet::new();
        q.clear();
        cold_vis.insert(cold_first);
        q.push_back(cold_first);
        let mut cold_ok = true;
        while let Some(u) = q.pop_front() {
            for &v in &succs[u] {
                if v == cold_first {
                    cold_ok = false;
                    break;
                }
                if fast_vis.contains(&v) && !epilogue_pops.contains(&v) && !is_tail_exit[v] {
                    cold_ok = false;
                    break;
                }
                if cold_vis.insert(v) {
                    q.push_back(v);
                }
            }
            if !cold_ok {
                break;
            }
        }
        if !cold_ok {
            continue;
        }

        // 3. Verify every reachable `touches_ix` instruction is inside `cold_vis`.
        if (0..n).any(|k| touches_ix[k] && !cold_vis.contains(&k)) {
            continue;
        }

        // 4. Verify shared epilogues (`p` in both `fast_vis` and `cold_vis`) are only entered
        //    from `fast_vis` via explicit branches (not fallthrough).
        let mut epilogue_ok = true;
        for &p in &epilogue_pops {
            if fast_vis.contains(&p) && cold_vis.contains(&p) {
                for &u in &fast_vis {
                    if epilogue_pops.contains(&u) || is_tail_exit[u] || !succs[u].contains(&p) {
                        continue;
                    }
                    // `u` must jump explicitly to a label resolving to `p`, and must not also
                    // fall through into `p`.
                    let falls_through_to_p = next_inst(kinds, u + 1) == Some(p)
                        && !matches!(
                            &kinds[u],
                            RuleKind::Inst { mnemonic, ops, .. }
                                if matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1
                        );
                    let jumps_to_p = matches!(
                        &kinds[u],
                        RuleKind::Inst { mnemonic, ops, .. }
                            if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                                && ops
                                    .last()
                                    .and_then(|t| label_pos.get(t.as_str()))
                                    .and_then(|&tp| next_inst(kinds, tp))
                                    == Some(p)
                    );
                    if falls_through_to_p || !jumps_to_p {
                        epilogue_ok = false;
                        break;
                    }
                }
            }
            if !epilogue_ok {
                break;
            }
        }
        if !epilogue_ok {
            continue;
        }

        let better = match &best {
            None => true,
            Some(prev) => (fast_vis.len(), cold_first) > (prev.fast_vis.len(), prev.cold_first),
        };
        if better {
            best = Some(BestCold {
                cold_first,
                fast_vis,
                cold_vis,
            });
        }
    }

    let chosen = best?;

    // Assign fresh intra-function labels for shared epilogue exits (placed right before `ret`/tail `jp`).
    let base_name = fn_name.strip_suffix("__ix").unwrap_or(fn_name);
    let mut shared_fast_lbl: HashMap<usize, String> = HashMap::new();
    let mut insert_label_before: HashMap<usize, String> = HashMap::new();
    let mut next_lbl_id = 0usize;
    let mut sorted_epilogues: Vec<usize> = epilogue_pops.iter().copied().collect();
    sorted_epilogues.sort_unstable();
    for p in sorted_epilogues {
        if chosen.fast_vis.contains(&p) && chosen.cold_vis.contains(&p) {
            let p_exit = succs[p][0];
            let lbl = loop {
                let cand = format!("{base_name}_ixret_{next_lbl_id}");
                next_lbl_id += 1;
                if !label_pos.contains_key(cand.as_str()) {
                    break cand;
                }
            };
            shared_fast_lbl.insert(p, lbl.clone());
            insert_label_before.insert(p_exit, lbl);
        }
    }

    // Rewrite lines:
    // - Delete `entry_push`.
    // - Delete fast-only `epilogue_pops`.
    // - Insert `push ix` right before `chosen.cold_first`.
    // - Insert fresh fast-return label right before each shared epilogue's exit instruction.
    // - Retarget fast-path branches aiming at a shared `epilogue_pop` to its fast-return label.
    let mut out = Vec::with_capacity(n + 4);
    for (i, line) in lines.iter().enumerate() {
        if i == entry_push {
            continue;
        }
        if epilogue_pops.contains(&i) && !chosen.cold_vis.contains(&i) {
            continue;
        }
        if i == chosen.cold_first {
            out.push(LirLine::from(LirInst::Push(Reg16::IX)));
        }
        if let Some(lbl) = insert_label_before.get(&i) {
            out.push(line.insert_label(lbl.clone()));
        }
        if chosen.fast_vis.contains(&i)
            && !chosen.cold_vis.contains(&i)
            && let LirItem::Inst(inst) = &line.item
        {
            let target_opt = match inst {
                LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target) => {
                    Some(target.as_str())
                }
                _ => None,
            };
            if let Some(target) = target_opt
                && let Some(&tp) = label_pos.get(target)
                && let Some(p) = next_inst(kinds, tp)
                && let Some(new_lbl) = shared_fast_lbl.get(&p)
            {
                let new_inst = match inst {
                    LirInst::Jp { cond, .. } => LirInst::Jp {
                        cond: *cond,
                        target: new_lbl.clone(),
                    },
                    LirInst::Jr { cond, .. } => LirInst::Jr {
                        cond: *cond,
                        target: new_lbl.clone(),
                    },
                    LirInst::Djnz(_) => LirInst::Djnz(new_lbl.clone()),
                    _ => unreachable!(),
                };
                out.push(LirLine::from(new_inst));
                continue;
            }
        }
        out.push(line.clone());
    }

    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(asm: &str) -> (String, bool) {
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = shrink_wrap_cold_push_pop_ix(&lines);
        (
            LirLine::into_legacy_lines(out.into_vec()).join("\n"),
            changed,
        )
    }

    #[test]
    fn sinks_push_ix_past_fast_early_return_into_cold_path() {
        let asm = "\
sync_ant:
    push ix
    ld a, (0xC000)
    or a
    jr z, sync_ant_bb15
    ld a, (0xC001)
    cp 0x99
    jr z, sync_ant_bb13
sync_ant_bb15:
    ld ix, 0xC000
    call erase_ant
sync_ant_bb13:
    pop ix
    ret";
        let (got, changed) = run(asm);
        assert!(changed, "expected push/pop ix shrink-wrap:\n{got}");
        let fn_body = &got[..got.find("sync_ant_bb15:").unwrap()];
        assert!(
            !fn_body.contains("push ix"),
            "fast path must not push ix:\n{got}"
        );
        assert!(
            got.contains("jr z, sync_ant_ixret_0"),
            "fast early return must jump past pop ix:\n{got}"
        );
        assert!(
            got.contains("sync_ant_bb15:\n    push ix\n"),
            "cold block must push ix at entry:\n{got}"
        );
        assert!(
            got.contains("sync_ant_bb13:\n    pop ix\nsync_ant_ixret_0:\n    ret"),
            "shared epilogue must place fast return label right before ret:\n{got}"
        );
    }

    #[test]
    fn skips_when_fast_path_reads_ix_or_cold_block_is_in_loop() {
        let fast_uses_ix = "\
f_ix:
    push ix
    ld a, (ix + 0)
    or a
    jr z, f_ix_bb1
    ret
f_ix_bb1:
    call helper
    pop ix
    ret";
        assert!(!run(fast_uses_ix).1);

        let cold_in_loop = "\
f_loop:
    push ix
    ld a, (0xC000)
    or a
    jr z, f_loop_ret
f_loop_body:
    ld a, (ix + 0)
    dec b
    jr nz, f_loop_body
f_loop_ret:
    pop ix
    ret";
        assert!(!run(cold_in_loop).1);
    }
}
