use super::{
    LineBuffer, LirLine, LirRegion, RuleKind, is_intra_fn_label, next_non_comment, rule_view,
};
use crate::lir::{ControlFlow, FlagSet, IndexReg, LirInst, LirItem, Reg16, RegSet};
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

#[derive(Debug, Clone, PartialEq, Eq)]
enum IdxMemFact {
    Top,
    Known(String),
    Bottom,
}

impl IdxMemFact {
    fn meet(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::Top, x) | (x, Self::Top) => x.clone(),
            (Self::Known(a), Self::Known(b)) if a == b => Self::Known(a.clone()),
            _ => Self::Bottom,
        }
    }
}

fn parse_direct_mem_key(op: &str) -> Option<(String, u16)> {
    let s = op.trim();
    let inner = s.strip_prefix('(')?.strip_suffix(')')?.trim();
    if inner.contains("ix") || inner.contains("iy") || matches!(inner, "hl" | "de" | "bc" | "sp") {
        return None;
    }
    if let Some((base, off_s)) = inner.split_once('+') {
        let off = parse_u16_imm(off_s.trim())?;
        return Some((base.trim().to_string(), off));
    }
    if let Some(addr) = parse_u16_imm(inner) {
        return Some(("__abs__".to_string(), addr));
    }
    Some((inner.to_string(), 0))
}

fn parse_u16_imm(s: &str) -> Option<u16> {
    let s = s.trim().trim_start_matches('#');
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else {
        s.parse::<u16>().ok()
    }
}

fn direct_mems_may_overlap(a: &str, b: &str) -> bool {
    match (parse_direct_mem_key(a), parse_direct_mem_key(b)) {
        (Some((ba, oa)), Some((bb, ob))) => ba == bb && oa.abs_diff(ob) < 2,
        _ => true,
    }
}

fn is_dead_at(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
) -> bool {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: Vec<(usize, RegSet, FlagSet)> = vec![(from_idx, reg_mask, flag_mask)];
    while let Some((mut cur, mut rem_regs, mut rem_flags)) = work.pop() {
        while cur < end {
            if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                break;
            }
            if !visited.insert(cur) {
                // Conservatively treat revisited loop/join with remaining live requirements as live.
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment => {
                    if matches!(
                        lines[cur].annotations.region,
                        Some(LirRegion::AsmBegin | LirRegion::VolatileBegin)
                    ) {
                        return false;
                    }
                    cur += 1;
                    continue;
                }
                RuleKind::Label(_) => {
                    cur += 1;
                    continue;
                }
                RuleKind::Directive => return false,
                RuleKind::Inst { mnemonic, ops, .. } => {
                    if let LirItem::Inst(ref inst) = lines[cur].item {
                        let eff = inst.effects();
                        if matches!(
                            eff.flow,
                            ControlFlow::Unknown | ControlFlow::Indirect { .. }
                        ) {
                            return false;
                        }
                        if eff.reads.intersects(rem_regs) || eff.flags_read.intersects(rem_flags) {
                            return false;
                        }
                        rem_regs = rem_regs.without(eff.writes);
                        rem_flags = rem_flags.without(eff.flags_written);
                        if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                            break;
                        }
                    } else {
                        return false;
                    }
                    match mnemonic.as_str() {
                        "ret" | "reti" | "retn" | "halt" => {
                            // Flags are never returned by Aun Z80 ABI; registers may be return values.
                            if rem_regs != RegSet::NONE {
                                return false;
                            }
                            break;
                        }
                        "jp" | "jr" if ops.len() == 1 => {
                            if let Some(&tp) = label_pos.get(ops[0].as_str()) {
                                work.push((tp, rem_regs, rem_flags));
                                break;
                            }
                            return false;
                        }
                        "jp" | "jr" | "djnz" => {
                            if let Some(t) = ops.last()
                                && let Some(&tp) = label_pos.get(t.as_str())
                            {
                                work.push((tp, rem_regs, rem_flags));
                                cur += 1;
                                continue;
                            }
                            return false;
                        }
                        "call" | "rst" => return false,
                        _ => {
                            cur += 1;
                            continue;
                        }
                    }
                }
            }
        }
        if cur >= end && (rem_regs != RegSet::NONE || rem_flags != FlagSet::NONE) {
            return false;
        }
    }
    true
}

/// Rewrites reloads of a spilled pointer (`ld hl, (M); ld de, #k; add hl, de; ...`) to indexed
/// `(ix + k)` / `(iy + k)` accesses whenever `IX` / `IY` is proven on all incoming CFG paths to
/// still hold the exact pointer value stored in `M` (#547).
pub(super) fn rewrite_live_ix_ram_reloads(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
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
        // Build block starts within `start..end`.
        let mut block_starts: Vec<usize> = vec![start];
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            match kind {
                RuleKind::Label(_) if idx > start => block_starts.push(idx),
                RuleKind::Inst { mnemonic, ops, .. } => {
                    let is_term = matches!(
                        mnemonic.as_str(),
                        "ret" | "reti" | "retn" | "halt" | "jp" | "jr" | "djnz"
                    ) || (mnemonic == "jp" && ops.len() == 1);
                    if is_term && idx + 1 < end {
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
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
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
                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                    && let Some(t) = ops.last()
                    && let Some(&tp) = label_pos.get(t.as_str())
                    && let Some(&tbb) = pos_to_bb.get(&tp)
                {
                    preds[tbb].push(bi);
                }
                falls_through = !(matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                    || (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1));
            }
            if falls_through && bi + 1 < nb {
                preds[bi + 1].push(bi);
            }
        }

        // Helper: step `(ix_fact, iy_fact, hl_mem)` across one instruction.
        let step_inst = |idx: usize,
                         ix_f: &mut IdxMemFact,
                         iy_f: &mut IdxMemFact,
                         hl_mem: &mut Option<String>,
                         pushed_hl_mem: &mut Option<String>| {
            if matches!(kinds[idx], RuleKind::EmptyOrComment) {
                if matches!(
                    lines[idx].annotations.region,
                    Some(LirRegion::AsmBegin | LirRegion::VolatileBegin)
                ) {
                    *ix_f = IdxMemFact::Bottom;
                    *iy_f = IdxMemFact::Bottom;
                    *hl_mem = None;
                    *pushed_hl_mem = None;
                }
                return;
            }
            let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx] else {
                return;
            };
            let prev_pushed = pushed_hl_mem.take();
            if mnemonic == "push" && ops.len() == 1 && ops[0].as_str() == "hl" {
                *pushed_hl_mem = hl_mem.clone();
                return;
            }
            if mnemonic == "pop" && ops.len() == 1 && ops[0].as_str() == "ix" {
                *ix_f = match prev_pushed {
                    Some(m) => IdxMemFact::Known(m),
                    None => IdxMemFact::Bottom,
                };
                return;
            }
            if mnemonic == "pop" && ops.len() == 1 && ops[0].as_str() == "iy" {
                *iy_f = match prev_pushed {
                    Some(m) => IdxMemFact::Known(m),
                    None => IdxMemFact::Bottom,
                };
                return;
            }
            if mnemonic == "ld" && ops.len() == 2 {
                let (dst, src) = (ops[0].as_str(), ops[1].as_str());
                if dst == "hl" && parse_direct_mem_key(src).is_some() {
                    *hl_mem = Some(src.to_string());
                    return;
                }
                if dst == "ix" && parse_direct_mem_key(src).is_some() {
                    *ix_f = IdxMemFact::Known(src.to_string());
                    return;
                }
                if dst == "iy" && parse_direct_mem_key(src).is_some() {
                    *iy_f = IdxMemFact::Known(src.to_string());
                    return;
                }
                if parse_direct_mem_key(dst).is_some() {
                    if let IdxMemFact::Known(m) = ix_f
                        && direct_mems_may_overlap(m, dst)
                    {
                        *ix_f = IdxMemFact::Bottom;
                    }
                    if let IdxMemFact::Known(m) = iy_f
                        && direct_mems_may_overlap(m, dst)
                    {
                        *iy_f = IdxMemFact::Bottom;
                    }
                    if let Some(m) = hl_mem.as_deref()
                        && direct_mems_may_overlap(m, dst)
                    {
                        *hl_mem = None;
                    }
                    if src == "hl" {
                        *hl_mem = Some(dst.to_string());
                    } else if src == "ix" {
                        *ix_f = IdxMemFact::Known(dst.to_string());
                    } else if src == "iy" {
                        *iy_f = IdxMemFact::Known(dst.to_string());
                    }
                    return;
                }
            }
            // Generic clobber checks via typed instruction effects.
            let LirItem::Inst(ref inst) = lines[idx].item else {
                return;
            };
            let eff = inst.effects();
            if matches!(
                eff.flow,
                ControlFlow::Unknown | ControlFlow::Indirect { .. }
            ) || matches!(mnemonic.as_str(), "call" | "rst" | "ldir" | "lddr")
            {
                *ix_f = IdxMemFact::Bottom;
                *iy_f = IdxMemFact::Bottom;
                *hl_mem = None;
                return;
            }
            if eff.writes.intersects(RegSet::r16(Reg16::IX)) {
                *ix_f = IdxMemFact::Bottom;
            }
            if eff.writes.intersects(RegSet::r16(Reg16::IY)) {
                *iy_f = IdxMemFact::Bottom;
            }
            if eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                *hl_mem = None;
            }
            // Indirect memory writes via (hl)/(de)/(bc) may alias a direct RAM slot.
            let indirect_mem_write = ops
                .first()
                .is_some_and(|o| matches!(o.as_str(), "(hl)" | "(de)" | "(bc)"));
            if indirect_mem_write {
                *ix_f = IdxMemFact::Bottom;
                *iy_f = IdxMemFact::Bottom;
                *hl_mem = None;
            }
        };

        // Fixed-point forward dataflow for `ix_in[bi]` / `iy_in[bi]`.
        let mut ix_in = vec![IdxMemFact::Top; nb];
        let mut iy_in = vec![IdxMemFact::Top; nb];
        let mut ix_out = vec![IdxMemFact::Top; nb];
        let mut iy_out = vec![IdxMemFact::Top; nb];
        if nb > 0 {
            ix_in[0] = IdxMemFact::Bottom;
            iy_in[0] = IdxMemFact::Bottom;
        }
        for _ in 0..16 {
            let mut df_changed = false;
            for bi in 0..nb {
                let (mut cur_ix, mut cur_iy) = if bi == 0 {
                    (IdxMemFact::Bottom, IdxMemFact::Bottom)
                } else {
                    let mut m_ix = IdxMemFact::Top;
                    let mut m_iy = IdxMemFact::Top;
                    for &p in &preds[bi] {
                        m_ix = m_ix.meet(&ix_out[p]);
                        m_iy = m_iy.meet(&iy_out[p]);
                    }
                    if preds[bi].is_empty() {
                        (IdxMemFact::Bottom, IdxMemFact::Bottom)
                    } else {
                        (m_ix, m_iy)
                    }
                };
                if cur_ix != ix_in[bi] || cur_iy != iy_in[bi] {
                    ix_in[bi] = cur_ix.clone();
                    iy_in[bi] = cur_iy.clone();
                    df_changed = true;
                }
                let mut hl_mem: Option<String> = None;
                let mut pushed_hl: Option<String> = None;
                for idx in block_starts[bi]..bb_end(bi) {
                    step_inst(idx, &mut cur_ix, &mut cur_iy, &mut hl_mem, &mut pushed_hl);
                }
                if cur_ix != ix_out[bi] || cur_iy != iy_out[bi] {
                    ix_out[bi] = cur_ix;
                    iy_out[bi] = cur_iy;
                    df_changed = true;
                }
            }
            if !df_changed {
                break;
            }
        }

        // Second pass: rewrite matching `ld hl, (M); [offset]; load/store` sequences.
        let mut replace_spans: HashMap<usize, (usize, Vec<LirLine>)> = HashMap::new();
        for bi in 0..nb {
            let mut cur_ix = ix_in[bi].clone();
            let mut cur_iy = iy_in[bi].clone();
            let mut hl_mem: Option<String> = None;
            let mut pushed_hl: Option<String> = None;
            let b_end = bb_end(bi);
            let mut idx = block_starts[bi];
            while idx < b_end {
                let matched_reg = if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                    && mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].as_str() == "hl"
                    && parse_direct_mem_key(ops[1].as_str()).is_some()
                {
                    let mem = ops[1].as_str();
                    if matches!(&cur_ix, IdxMemFact::Known(m) if m == mem) {
                        Some("ix")
                    } else if matches!(&cur_iy, IdxMemFact::Known(m) if m == mem) {
                        Some("iy")
                    } else {
                        None
                    }
                } else {
                    None
                };

                if let Some(idx_reg) = matched_reg {
                    // Collect up to 7 non-comment instructions in this block starting at `idx`.
                    let mut seq: Vec<usize> = Vec::with_capacity(8);
                    let mut k = idx;
                    while k < b_end && seq.len() < 8 {
                        if matches!(kinds[k], RuleKind::EmptyOrComment) {
                            if matches!(
                                lines[k].annotations.region,
                                Some(LirRegion::AsmBegin | LirRegion::VolatileBegin)
                            ) {
                                break;
                            }
                            k += 1;
                            continue;
                        }
                        if matches!(kinds[k], RuleKind::Label(_) | RuleKind::Directive) {
                            break;
                        }
                        seq.push(k);
                        k += 1;
                    }
                    // Parse optional offset after `ld hl, (M)`:
                    //   either `ld de, #off; add hl, de` (clobbers DE)
                    //   or 0..=3 consecutive `inc hl`.
                    let mut pos = 1usize;
                    let mut off: i32 = 0;
                    let mut used_de = false;
                    if pos + 1 < seq.len()
                        && let RuleKind::Inst {
                            mnemonic: m1,
                            ops: o1,
                            ..
                        } = &kinds[seq[pos]]
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: o2,
                            ..
                        } = &kinds[seq[pos + 1]]
                        && m1 == "ld"
                        && o1.len() == 2
                        && o1[0].as_str() == "de"
                        && m2 == "add"
                        && o2.len() == 2
                        && o2[0].as_str() == "hl"
                        && o2[1].as_str() == "de"
                        && let Some(k_imm) = parse_u16_imm(o1[1].as_str())
                        && k_imm <= 127
                    {
                        off = k_imm as i32;
                        pos += 2;
                        used_de = true;
                    } else {
                        while pos < seq.len() && off < 127 {
                            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[seq[pos]]
                                && mnemonic == "inc"
                                && ops.len() == 1
                                && ops[0].as_str() == "hl"
                            {
                                off += 1;
                                pos += 1;
                            } else {
                                break;
                            }
                        }
                    }

                    let is_op2 = |k: usize, mnem: &str, a: &str, b: &str| -> bool {
                        matches!(&kinds[k], RuleKind::Inst { mnemonic, ops, .. }
                            if mnemonic == mnem && ops.len() == 2 && ops[0].as_str() == a && ops[1].as_str() == b)
                    };
                    let is_op1 = |k: usize, mnem: &str, a: &str| -> bool {
                        matches!(&kinds[k], RuleKind::Inst { mnemonic, ops, .. }
                            if mnemonic == mnem && ops.len() == 1 && ops[0].as_str() == a)
                    };
                    let flag_req = if used_de { FlagSet::ALL } else { FlagSet::NONE };

                    // Pattern 1: 16-bit load into HL (`ld e,(hl); inc hl; ld d,(hl); ex de,hl`)
                    let mut replacement: Option<(usize, Vec<String>)> = None;
                    if off <= 126
                        && pos + 3 < seq.len()
                        && is_op2(seq[pos], "ld", "e", "(hl)")
                        && is_op1(seq[pos + 1], "inc", "hl")
                        && is_op2(seq[pos + 2], "ld", "d", "(hl)")
                        && is_op2(seq[pos + 3], "ex", "de", "hl")
                    {
                        let after = seq[pos + 3] + 1;
                        if is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            after,
                            RegSet::r16(Reg16::DE),
                            flag_req,
                        ) {
                            replacement = Some((
                                after,
                                vec![
                                    format!("    ld l, ({idx_reg} + {off})"),
                                    format!("    ld h, ({idx_reg} + {})", off + 1),
                                ],
                            ));
                        }
                    } else if off <= 126
                        && pos + 2 < seq.len()
                        && is_op2(seq[pos], "ld", "e", "(hl)")
                        && is_op1(seq[pos + 1], "inc", "hl")
                        && is_op2(seq[pos + 2], "ld", "d", "(hl)")
                    {
                        // Pattern 2: 16-bit load into DE
                        let after = seq[pos + 2] + 1;
                        if is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            after,
                            RegSet::r16(Reg16::HL),
                            flag_req,
                        ) {
                            replacement = Some((
                                after,
                                vec![
                                    format!("    ld e, ({idx_reg} + {off})"),
                                    format!("    ld d, ({idx_reg} + {})", off + 1),
                                ],
                            ));
                        }
                    } else if off <= 127 && pos < seq.len() && is_op2(seq[pos], "ld", "a", "(hl)") {
                        // Pattern 3: 8-bit load into A
                        let after = seq[pos] + 1;
                        let reg_req = if used_de {
                            RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE)
                        } else {
                            RegSet::r16(Reg16::HL)
                        };
                        if is_dead_at(lines, &kinds, end, &label_pos, after, reg_req, flag_req) {
                            replacement =
                                Some((after, vec![format!("    ld a, ({idx_reg} + {off})")]));
                        }
                    } else if off <= 127 && pos < seq.len() && is_op2(seq[pos], "ld", "(hl)", "a") {
                        // Pattern 4: 8-bit store from A
                        let after = seq[pos] + 1;
                        let reg_req = if used_de {
                            RegSet::r16(Reg16::HL) | RegSet::r16(Reg16::DE)
                        } else {
                            RegSet::r16(Reg16::HL)
                        };
                        if is_dead_at(lines, &kinds, end, &label_pos, after, reg_req, flag_req) {
                            replacement =
                                Some((after, vec![format!("    ld ({idx_reg} + {off}), a")]));
                        }
                    }

                    if let Some((after_idx, texts)) = replacement {
                        let parsed = LirLine::parse_legacy_lines(&texts);
                        if parsed.len() == texts.len()
                            && parsed
                                .iter()
                                .all(|l| !matches!(l.item, LirItem::Inst(LirInst::Raw(_))))
                        {
                            replace_spans.insert(idx, (after_idx, parsed));
                            changed = true;
                            for step_k in idx..after_idx {
                                step_inst(
                                    step_k,
                                    &mut cur_ix,
                                    &mut cur_iy,
                                    &mut hl_mem,
                                    &mut pushed_hl,
                                );
                            }
                            idx = after_idx;
                            continue;
                        }
                    }
                }

                step_inst(idx, &mut cur_ix, &mut cur_iy, &mut hl_mem, &mut pushed_hl);
                idx += 1;
            }
        }

        let mut idx = start;
        while idx < end {
            if let Some((after_idx, repl)) = replace_spans.remove(&idx) {
                for l in repl {
                    out.push(l);
                }
                idx = after_idx;
            } else {
                out.push(lines[idx].clone());
                idx += 1;
            }
        }
    }

    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_live_ix(asm: &str) -> String {
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(ToString::to_string).collect::<Vec<_>>());
        let (out, _) = rewrite_live_ix_ram_reloads(&lines);
        out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn issue547_rewrites_live_ix_ram_reload_16bit_field_load() {
        let src = "\
s3_step_snipe_laser:
    ld (__aun_ram + 758), hl
    push hl
    pop ix
    ld a, (ix + 0)
    or a
    jr z, s3_step_snipe_laser_bb95
    ld a, (ix + 12)
    or a
    jr nz, s3_step_snipe_laser_bb95
s3_step_snipe_laser_bb48:
    ld hl, (__aun_ram + 758)
    ld de, 0x000A
    add hl, de
    ld e, (hl)
    inc hl
    ld d, (hl)
    ex de, hl
    ld de, 0x0000
    ret
s3_step_snipe_laser_bb95:
    ld hl, 0x0000
    ret";
        let got = run_live_ix(src);
        assert!(
            got.contains("ld l, (ix + 10)") && got.contains("ld h, (ix + 11)"),
            "expected live IX field reload:\n{got}"
        );
        assert!(
            !got.contains("ld hl, (__aun_ram + 758)"),
            "spilled pointer reload should be eliminated:\n{got}"
        );
    }

    #[test]
    fn issue547_preserves_reload_after_call_or_ix_mutation() {
        let src = "\
f_clobber:
    ld (__aun_ram + 758), hl
    push hl
    pop ix
    call helper
    ld hl, (__aun_ram + 758)
    ld de, 0x000A
    add hl, de
    ld e, (hl)
    inc hl
    ld d, (hl)
    ex de, hl
    ld de, 0x0000
    ret";
        let got = run_live_ix(src);
        assert!(
            got.contains("ld hl, (__aun_ram + 758)"),
            "call must invalidate live IX tracking:\n{got}"
        );
    }
}
