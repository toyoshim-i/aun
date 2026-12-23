use super::{
    LineBuffer, LirLine, LirRegion, RuleKind, is_intra_fn_label, next_non_comment, rule_view,
};
use crate::lir::{ControlFlow, FlagSet, IndexReg, LirInst, LirItem, Reg8, Reg16, RegSet};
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
                        !((matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                            && ops.is_empty())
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

/// Returns `(reads, clobbers)` for Aun compiler-emitted arithmetic runtime helpers whose exact
/// register contracts are fixed in `codegen/runtime/{mul,div}.rs` (#567).
pub(super) fn known_runtime_call_abi(target: &str) -> Option<(RegSet, RegSet)> {
    let a = RegSet::r8(Reg8::A);
    let b = RegSet::r8(Reg8::B);
    let d = RegSet::r8(Reg8::D);
    let e = RegSet::r8(Reg8::E);
    let bc = RegSet::r16(Reg16::BC);
    let de = RegSet::r16(Reg16::DE);
    let hl = RegSet::r16(Reg16::HL);
    match target {
        "__aun_mul16" => Some((de | hl, a | bc | hl)),
        "__aun_udiv16" | "__aun_urem16" | "__aun_sdiv16" | "__aun_srem16" => {
            Some((de | hl, a | bc | de | hl))
        }
        "__aun_sdiv8" | "__aun_srem8" => Some((a | e, a | bc | de)),
        "__aun_udiv8" | "__aun_urem8" | "__aun_mul8" => Some((a | e, a | b | d | e)),
        _ => None,
    }
}

pub(super) fn is_dead_at(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
) -> bool {
    is_dead_at_impl(
        lines, kinds, end, label_pos, from_idx, reg_mask, flag_mask, false,
    )
}

/// Like [`is_dead_at`], but treats compiler-annotated `ret` instructions as not reading `BC`.
/// Safe when *removing* `BC` writes (e.g. `coalesce_cfg_join_bc_to_hl`), because Aun's Z80 ABI
/// never returns a value in `BC` (`@live=b` only protects callers from newly introduced clobbers).
pub(super) fn is_dead_at_for_bc_removal(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
) -> bool {
    is_dead_at_impl(
        lines, kinds, end, label_pos, from_idx, reg_mask, flag_mask, true,
    )
}

#[allow(clippy::too_many_arguments)]
fn is_dead_at_impl(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
    ignore_ret_bc: bool,
) -> bool {
    let mut visited: HashSet<(usize, u16, u8)> = HashSet::new();
    let mut work: Vec<(usize, RegSet, FlagSet)> = vec![(from_idx, reg_mask, flag_mask)];
    while let Some((mut cur, mut rem_regs, mut rem_flags)) = work.pop() {
        while cur < end {
            if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                break;
            }
            if !visited.insert((cur, rem_regs.bits(), rem_flags.bits())) {
                break;
            }
            if visited.len() > 512 {
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment => {
                    // #811: `VolatileBegin`/`VolatileEnd` only guard volatile memory ops from
                    // deletion/reordering; register and flag reads/writes inside the region are
                    // still modeled accurately by `LirInst::effects()`.
                    if let Some(LirRegion::AsmBegin) = lines[cur].annotations.region {
                        // #623 / #884: Allow liveness to see through an annotated `AsmBegin` when
                        // only GPR8/HL/DE/BC/A regs (no IX/IY) are tracked. When flags are also
                        // tracked, require `A` (i.e. `af`) in clobbers and verify no instruction
                        // inside the asm body reads flags before the first flag-writing op.
                        if rem_regs.intersects(RegSet::r16(Reg16::IX) | RegSet::r16(Reg16::IY)) {
                            return false;
                        }
                        let Some(uses) = &lines[cur].annotations.uses else {
                            return false;
                        };
                        let use_set = uses
                            .iter()
                            .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                        if use_set.intersects(rem_regs) {
                            return false;
                        }
                        if rem_flags != FlagSet::NONE {
                            let clobbers_af = lines[cur]
                                .annotations
                                .clobbers
                                .as_ref()
                                .is_some_and(|c| c.contains(&Reg8::A));
                            if !clobbers_af {
                                return false;
                            }
                            let mut scan_f = cur + 1;
                            let mut flags_safe = false;
                            while scan_f < end {
                                if lines[scan_f].annotations.region == Some(LirRegion::AsmEnd) {
                                    flags_safe = true;
                                    break;
                                }
                                if let LirItem::Inst(ref inst) = lines[scan_f].item {
                                    let eff = inst.effects();
                                    if !matches!(eff.flow, ControlFlow::Next)
                                        || eff.flags_read.intersects(rem_flags)
                                    {
                                        break;
                                    }
                                    rem_flags = rem_flags.without(eff.flags_written);
                                    if rem_flags == FlagSet::NONE {
                                        flags_safe = true;
                                        break;
                                    }
                                } else if !matches!(kinds[scan_f], RuleKind::EmptyOrComment) {
                                    break;
                                }
                                scan_f += 1;
                            }
                            if !flags_safe {
                                return false;
                            }
                            rem_flags = FlagSet::NONE;
                        }
                        if let Some(clobs) = &lines[cur].annotations.clobbers {
                            let clob_set = clobs
                                .iter()
                                .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                            rem_regs = rem_regs.without(clob_set);
                            if rem_regs == RegSet::NONE && rem_flags == FlagSet::NONE {
                                break;
                            }
                        }
                        // For any remaining tracked regs not explicitly clobbered, skip to
                        // matching `AsmEnd` only if the asm body has no non-call branches/rets.
                        let mut scan = cur + 1;
                        let mut asm_end = None;
                        while scan < end {
                            if lines[scan].annotations.region == Some(LirRegion::AsmEnd) {
                                asm_end = Some(scan);
                                break;
                            }
                            match &kinds[scan] {
                                RuleKind::EmptyOrComment => {}
                                RuleKind::Label(_) | RuleKind::Directive => {
                                    asm_end = None;
                                    break;
                                }
                                RuleKind::Inst { .. } => {
                                    let ok = if let LirItem::Inst(ref inst) = lines[scan].item {
                                        matches!(
                                            inst.effects().flow,
                                            ControlFlow::Next | ControlFlow::Call { .. }
                                        )
                                    } else {
                                        false
                                    };
                                    if !ok {
                                        asm_end = None;
                                        break;
                                    }
                                }
                            }
                            scan += 1;
                        }
                        let Some(ae) = asm_end else {
                            return false;
                        };
                        cur = ae + 1;
                        continue;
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
                        // `xor a` / `sub a` unconditionally zero `A` without depending on its input value.
                        let eff_reads = if matches!(mnemonic.as_str(), "xor" | "sub")
                            && ops.len() == 1
                            && ops[0].eq_ignore_ascii_case("a")
                        {
                            eff.reads.without(RegSet::r8(Reg8::A))
                        } else {
                            eff.reads
                        };
                        if eff_reads.intersects(rem_regs) || eff.flags_read.intersects(rem_flags) {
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
                        "ret" => {
                            // Flags are never returned by Aun Z80 ABI; respect `live` annotations on `ret`.
                            let live_set = lines[cur].annotations.live.as_ref().map(|regs| {
                                regs.iter()
                                    .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r))
                            });
                            let reg_live = match live_set {
                                Some(ls) => {
                                    let eff_ls = if ignore_ret_bc {
                                        ls.without(RegSet::r16(Reg16::BC))
                                    } else {
                                        ls
                                    };
                                    eff_ls.intersects(rem_regs)
                                }
                                None => rem_regs != RegSet::NONE,
                            };
                            if reg_live {
                                return false;
                            }
                            if ops.is_empty() {
                                break;
                            }
                            cur += 1;
                            continue;
                        }
                        "reti" | "retn" | "halt" => {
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
                            if ops[0].starts_with("__aun_bank_exit_") && rem_regs == RegSet::NONE {
                                // `__aun_bank_exit_*` never reads flags.
                                break;
                            }
                            if (rem_flags == FlagSet::NONE
                                || ops[0].starts_with("__aun_bank_exit_"))
                                && let Some(uses) = lines[cur].annotations.uses.as_ref().or(lines
                                    [cur]
                                    .annotations
                                    .live
                                    .as_ref())
                            {
                                let use_set = uses
                                    .iter()
                                    .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                                if !use_set.intersects(rem_regs) {
                                    break;
                                }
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
                        "call" if ops.len() == 1 => {
                            if ops[0].starts_with("__aun_bank_exit_") {
                                // `__aun_bank_exit_*` only clobbers A/flags and never reads regs/flags.
                                rem_regs = rem_regs.without(RegSet::r8(Reg8::A));
                                rem_flags = FlagSet::NONE;
                                cur += 1;
                                continue;
                            }
                            if let Some((reads, clobbers)) = known_runtime_call_abi(ops[0].as_str())
                            {
                                if rem_flags != FlagSet::NONE {
                                    // All known arithmetic runtime helpers clobber flags without
                                    // reading them.
                                    rem_flags = FlagSet::NONE;
                                }
                                if reads.intersects(rem_regs) {
                                    return false;
                                }
                                rem_regs = rem_regs.without(clobbers);
                                if rem_regs == RegSet::NONE {
                                    break;
                                }
                                cur += 1;
                                continue;
                            }
                            // Aun ABI calls (annotated with `@uses=...`) never take CPU flags as
                            // inputs and may clobber flags, so flags are dead at the call site.
                            if let Some(ref uses) = lines[cur].annotations.uses {
                                rem_flags = FlagSet::NONE;
                                let uses_set = uses
                                    .iter()
                                    .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                                if !uses_set.intersects(rem_regs) {
                                    if rem_regs == RegSet::NONE {
                                        break;
                                    }
                                    cur += 1;
                                    continue;
                                }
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

pub(super) fn collect_fn_spans(lines: &[LirLine], kinds: &[RuleKind]) -> Vec<(usize, usize)> {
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
    fn_spans
}

/// Rewrites reloads of a spilled pointer (`ld hl, (M); ld de, #k; add hl, de; ...`) to indexed
/// `(ix + k)` / `(iy + k)` accesses whenever `IX` / `IY` is proven on all incoming CFG paths to
/// still hold the exact pointer value stored in `M` (#547).
pub(super) fn rewrite_live_ix_ram_reloads(lines: &[LirLine]) -> (LineBuffer, bool) {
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
                falls_through = !((matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                    && ops.is_empty())
                    || (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1));
            }
            if falls_through && bi + 1 < nb {
                preds[bi + 1].push(bi);
            }
        }

        // Helper: step `(ix_fact, iy_fact, hl_mem, hl_from_idx)` across one instruction.
        let step_inst = |idx: usize,
                         ix_f: &mut IdxMemFact,
                         iy_f: &mut IdxMemFact,
                         hl_mem: &mut Option<String>,
                         pushed_hl_mem: &mut Option<String>,
                         hl_from_idx: &mut Option<IndexReg>,
                         pushed_idx: &mut Option<IndexReg>| {
            if matches!(kinds[idx], RuleKind::EmptyOrComment) {
                if matches!(
                    lines[idx].annotations.region,
                    Some(LirRegion::AsmBegin | LirRegion::VolatileBegin)
                ) {
                    *ix_f = IdxMemFact::Bottom;
                    *iy_f = IdxMemFact::Bottom;
                    *hl_mem = None;
                    *pushed_hl_mem = None;
                    *hl_from_idx = None;
                    *pushed_idx = None;
                }
                return;
            }
            let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx] else {
                return;
            };
            let prev_pushed = pushed_hl_mem.take();
            let prev_pushed_idx = pushed_idx.take();
            if mnemonic == "push" && ops.len() == 1 && ops[0].as_str() == "hl" {
                *pushed_hl_mem = hl_mem.clone();
                return;
            }
            if mnemonic == "push" && ops.len() == 1 && ops[0].as_str() == "ix" {
                *pushed_idx = Some(IndexReg::IX);
                return;
            }
            if mnemonic == "push" && ops.len() == 1 && ops[0].as_str() == "iy" {
                *pushed_idx = Some(IndexReg::IY);
                return;
            }
            if mnemonic == "pop" && ops.len() == 1 && ops[0].as_str() == "hl" {
                *hl_mem = None;
                *hl_from_idx = prev_pushed_idx;
                return;
            }
            if mnemonic == "pop" && ops.len() == 1 && ops[0].as_str() == "ix" {
                *ix_f = match prev_pushed {
                    Some(m) => IdxMemFact::Known(m),
                    None => IdxMemFact::Bottom,
                };
                if *hl_from_idx == Some(IndexReg::IX) {
                    *hl_from_idx = None;
                }
                return;
            }
            if mnemonic == "pop" && ops.len() == 1 && ops[0].as_str() == "iy" {
                *iy_f = match prev_pushed {
                    Some(m) => IdxMemFact::Known(m),
                    None => IdxMemFact::Bottom,
                };
                if *hl_from_idx == Some(IndexReg::IY) {
                    *hl_from_idx = None;
                }
                return;
            }
            if mnemonic == "ld" && ops.len() == 2 {
                let (dst, src) = (ops[0].as_str(), ops[1].as_str());
                if dst == "hl" && parse_direct_mem_key(src).is_some() {
                    *hl_mem = Some(src.to_string());
                    *hl_from_idx = None;
                    return;
                }
                if dst == "ix" && parse_direct_mem_key(src).is_some() {
                    *ix_f = IdxMemFact::Known(src.to_string());
                    if *hl_from_idx == Some(IndexReg::IX) {
                        *hl_from_idx = None;
                    }
                    return;
                }
                if dst == "iy" && parse_direct_mem_key(src).is_some() {
                    *iy_f = IdxMemFact::Known(src.to_string());
                    if *hl_from_idx == Some(IndexReg::IY) {
                        *hl_from_idx = None;
                    }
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
                        match *hl_from_idx {
                            Some(IndexReg::IX) => *ix_f = IdxMemFact::Known(dst.to_string()),
                            Some(IndexReg::IY) => *iy_f = IdxMemFact::Known(dst.to_string()),
                            None => {}
                        }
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
                *hl_from_idx = None;
                return;
            }
            if eff.writes.intersects(RegSet::r16(Reg16::IX)) {
                *ix_f = IdxMemFact::Bottom;
                if *hl_from_idx == Some(IndexReg::IX) {
                    *hl_from_idx = None;
                }
            }
            if eff.writes.intersects(RegSet::r16(Reg16::IY)) {
                *iy_f = IdxMemFact::Bottom;
                if *hl_from_idx == Some(IndexReg::IY) {
                    *hl_from_idx = None;
                }
            }
            if eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                *hl_mem = None;
                *hl_from_idx = None;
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
                let mut hl_from_idx: Option<IndexReg> = None;
                let mut pushed_idx: Option<IndexReg> = None;
                for idx in block_starts[bi]..bb_end(bi) {
                    step_inst(
                        idx,
                        &mut cur_ix,
                        &mut cur_iy,
                        &mut hl_mem,
                        &mut pushed_hl,
                        &mut hl_from_idx,
                        &mut pushed_idx,
                    );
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
            let mut hl_from_idx: Option<IndexReg> = None;
            let mut pushed_idx: Option<IndexReg> = None;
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
                                    &mut hl_from_idx,
                                    &mut pushed_idx,
                                );
                            }
                            idx = after_idx;
                            continue;
                        }
                    }
                }

                step_inst(
                    idx,
                    &mut cur_ix,
                    &mut cur_iy,
                    &mut hl_mem,
                    &mut pushed_hl,
                    &mut hl_from_idx,
                    &mut pushed_idx,
                );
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

fn invert_cond_str(cc: &str) -> Option<&'static str> {
    match cc.to_ascii_lowercase().as_str() {
        "z" => Some("nz"),
        "nz" => Some("z"),
        "c" => Some("nc"),
        "nc" => Some("c"),
        "pe" => Some("po"),
        "po" => Some("pe"),
        "p" => Some("m"),
        "m" => Some("p"),
        _ => None,
    }
}

fn canonical_cond_str(cc: &str) -> Option<&'static str> {
    match cc.to_ascii_lowercase().as_str() {
        "z" => Some("z"),
        "nz" => Some("nz"),
        "c" => Some("c"),
        "nc" => Some("nc"),
        "pe" => Some("pe"),
        "po" => Some("po"),
        "p" => Some("p"),
        "m" => Some("m"),
        _ => None,
    }
}

fn parse_gp_reg8(s: &str) -> Option<Reg8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "b" => Some(Reg8::B),
        "c" => Some(Reg8::C),
        "d" => Some(Reg8::D),
        "e" => Some(Reg8::E),
        "h" => Some(Reg8::H),
        "l" => Some(Reg8::L),
        _ => None,
    }
}

/// Fuses materialized 0/1 boolean sequences immediately followed by `or a; jr|jp z|nz, tgt`
/// back into a direct conditional branch whenever `A` (and any optional single-register copy)
/// and flags are dead along both successor paths (#548):
/// - Form A: `ld a, 1; jr|jp <cc>, L; xor a; L: [ld r, a]; or a; jr|jp z|nz, tgt`
/// - Form B: `[ccf]; ld a, 0; rla; [ld r, a]; or a; jr|jp z|nz, tgt` (with `cp 1` / `add a, 0xFF` simplification)
pub(super) fn fuse_bool_materialization_branches(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);

    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        let mut label_refs: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            match kind {
                RuleKind::Label(lbl) => {
                    label_pos.insert(lbl.as_str(), start + idx);
                }
                RuleKind::Inst { ops, .. } => {
                    for op in ops {
                        *label_refs.entry(op.as_str()).or_insert(0) += 1;
                    }
                }
                _ => {}
            }
        }

        let next_non_comment = |mut p: usize| -> Option<usize> {
            while p < end {
                match &kinds[p] {
                    RuleKind::EmptyOrComment => {
                        if lines[p].is_barrier() {
                            return None;
                        }
                        p += 1;
                    }
                    _ => return Some(p),
                }
            }
            None
        };
        let prev_non_comment = |mut p: usize| -> Option<usize> {
            while p > start {
                p -= 1;
                match &kinds[p] {
                    RuleKind::EmptyOrComment => {
                        if lines[p].is_barrier() {
                            return None;
                        }
                    }
                    RuleKind::Inst { .. } => return Some(p),
                    _ => return None,
                }
            }
            None
        };
        let is_ld_a_imm = |i: usize, want: u16| -> bool {
            matches!(&kinds[i], RuleKind::Inst { mnemonic, ops, .. }
                if mnemonic == "ld" && ops.len() == 2 && ops[0].eq_ignore_ascii_case("a")
                && parse_u16_imm(&ops[1]) == Some(want))
        };
        let is_or_a = |i: usize| -> bool {
            matches!(&kinds[i], RuleKind::Inst { mnemonic, ops, .. }
                if mnemonic == "or" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("a"))
        };
        let is_xor_a = |i: usize| -> bool {
            matches!(&kinds[i], RuleKind::Inst { mnemonic, ops, .. }
                if mnemonic == "xor" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("a"))
        };
        let is_op0 = |i: usize, m: &str| -> bool {
            matches!(&kinds[i], RuleKind::Inst { mnemonic, ops, .. }
                if mnemonic == m && ops.is_empty())
        };
        struct TailBranch<'a> {
            or_idx: usize,
            br_idx: usize,
            dst_reg: Option<Reg8>,
            br_mnem: &'a str,
            br_cc: &'a str,
            tgt: &'a str,
        }
        let match_tail_branch = |start_after: usize| -> Option<TailBranch<'_>> {
            let mut cur = next_non_comment(start_after)?;
            let mut dst_reg: Option<Reg8> = None;
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[cur]
                && mnemonic == "ld"
                && ops.len() == 2
                && ops[1].eq_ignore_ascii_case("a")
                && let Some(r) = parse_gp_reg8(&ops[0])
            {
                dst_reg = Some(r);
                cur = next_non_comment(cur + 1)?;
            }
            if !is_or_a(cur) {
                return None;
            }
            let or_idx = cur;
            let br_idx = next_non_comment(or_idx + 1)?;
            let RuleKind::Inst { mnemonic, ops, .. } = &kinds[br_idx] else {
                return None;
            };
            if !matches!(mnemonic.as_str(), "jr" | "jp") || ops.len() != 2 {
                return None;
            }
            let br_cc = ops[0].as_str();
            if !br_cc.eq_ignore_ascii_case("z") && !br_cc.eq_ignore_ascii_case("nz") {
                return None;
            }
            let tgt = ops[1].as_str();
            if !label_pos.contains_key(tgt) {
                return None;
            }
            Some(TailBranch {
                or_idx,
                br_idx,
                dst_reg,
                br_mnem: mnemonic.as_str(),
                br_cc,
                tgt,
            })
        };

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

            // Form A: `ld a, 1; jr|jp <cc>, L; xor a; L: [ld r, a]; or a; jr|jp z|nz, tgt`
            if is_ld_a_imm(idx, 1)
                && let Some(j_idx) = next_non_comment(idx + 1)
                && let RuleKind::Inst {
                    mnemonic: j_mnem,
                    ops: j_ops,
                    ..
                } = &kinds[j_idx]
                && matches!(j_mnem.as_str(), "jr" | "jp")
                && j_ops.len() == 2
                && let Some(cc) = canonical_cond_str(&j_ops[0])
                && let Some(xor_idx) = next_non_comment(j_idx + 1)
                && is_xor_a(xor_idx)
                && let Some(lbl_idx) = next_non_comment(xor_idx + 1)
                && let RuleKind::Label(lbl) = &kinds[lbl_idx]
                && lbl.as_str() == j_ops[1].as_str()
                && label_refs.get(lbl.as_str()).copied() == Some(1)
                && let Some(TailBranch {
                    or_idx,
                    br_idx,
                    dst_reg,
                    br_mnem,
                    br_cc,
                    tgt,
                }) = match_tail_branch(lbl_idx + 1)
            {
                let tgt_pos = label_pos[tgt];
                let fall_pos = br_idx + 1;
                let need_regs =
                    dst_reg.map_or(RegSet::r8(Reg8::A), |r| RegSet::r8(Reg8::A) | RegSet::r8(r));
                let eff_cc = if br_cc.eq_ignore_ascii_case("nz") {
                    Some(cc)
                } else {
                    invert_cond_str(cc)
                };
                if let Some(eff_cc) = eff_cc
                    && is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        tgt_pos,
                        need_regs,
                        FlagSet::ALL,
                    )
                    && is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        fall_pos,
                        need_regs,
                        FlagSet::ALL,
                    )
                {
                    let out_mnem = if br_mnem == "jr" && matches!(eff_cc, "pe" | "po" | "p" | "m") {
                        "jp"
                    } else {
                        br_mnem
                    };
                    let text = format!("    {out_mnem} {eff_cc}, {tgt}");
                    let parsed = LirLine::parse_legacy_lines(&[text]);
                    if parsed.len() == 1
                        && !matches!(parsed[0].item, LirItem::Inst(LirInst::Raw(_)))
                    {
                        replace_spans.insert(idx, (br_idx + 1, parsed));
                        changed = true;
                        idx = br_idx + 1;
                        continue;
                    }
                } else if cc == "nz"
                    && is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        tgt_pos,
                        RegSet::NONE,
                        FlagSet::ALL,
                    )
                    && is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        fall_pos,
                        RegSet::NONE,
                        FlagSet::ALL,
                    )
                {
                    // `jr nz, L` leaves Z=0, `xor a` leaves Z=1, and `ld r, a` preserves Z;
                    // drop the redundant `or a` before `jr|jp z|nz, tgt`.
                    replace_spans.insert(or_idx, (or_idx + 1, Vec::new()));
                    changed = true;
                    idx = br_idx + 1;
                    continue;
                }
            }

            // Form B: `[ccf]; ld a, 0; rla; [ld r, a]; or a; jr|jp z|nz, tgt`
            let form_b = if is_op0(idx, "ccf") {
                next_non_comment(idx + 1)
                    .filter(|&ld0| is_ld_a_imm(ld0, 0))
                    .map(|ld0| (true, ld0))
            } else if is_ld_a_imm(idx, 0) {
                Some((false, idx))
            } else {
                None
            };
            if let Some((has_ccf, ld0_idx)) = form_b
                && let Some(rla_idx) = next_non_comment(ld0_idx + 1)
                && is_op0(rla_idx, "rla")
                && let Some(TailBranch {
                    br_idx,
                    dst_reg,
                    br_mnem,
                    br_cc,
                    tgt,
                    ..
                }) = match_tail_branch(rla_idx + 1)
            {
                let tgt_pos = label_pos[tgt];
                let fall_pos = br_idx + 1;
                let need_regs =
                    dst_reg.map_or(RegSet::r8(Reg8::A), |r| RegSet::r8(Reg8::A) | RegSet::r8(r));
                if is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    tgt_pos,
                    need_regs,
                    FlagSet::ALL,
                ) && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    fall_pos,
                    need_regs,
                    FlagSet::ALL,
                ) {
                    let want_c = br_cc.eq_ignore_ascii_case("nz") ^ has_ccf;
                    let eff_cc = if want_c { "c" } else { "nc" };
                    let mut span_start = idx;
                    let mut repl_texts = vec![format!("    {br_mnem} {eff_cc}, {tgt}")];
                    // If preceded by `cp 0x01` or `add a, 0xFF` (from branchless zero-bool lowering),
                    // fold the pair into the shorter 1-byte `or a; jr|jp z|nz, tgt`.
                    if !has_ccf
                        && let Some(prev_idx) = prev_non_comment(idx)
                        && !replace_spans.contains_key(&prev_idx)
                        && let RuleKind::Inst { mnemonic, ops, .. } = &kinds[prev_idx]
                    {
                        if mnemonic == "cp" && ops.len() == 1 && parse_u16_imm(&ops[0]) == Some(1) {
                            let z_cc = if want_c { "z" } else { "nz" };
                            span_start = prev_idx;
                            repl_texts = vec![
                                "    or a".to_string(),
                                format!("    {br_mnem} {z_cc}, {tgt}"),
                            ];
                        } else if mnemonic == "add"
                            && ops.len() == 2
                            && ops[0].eq_ignore_ascii_case("a")
                            && parse_u16_imm(&ops[1]) == Some(0xFF)
                        {
                            let z_cc = if want_c { "nz" } else { "z" };
                            span_start = prev_idx;
                            repl_texts = vec![
                                "    or a".to_string(),
                                format!("    {br_mnem} {z_cc}, {tgt}"),
                            ];
                        }
                    }
                    let parsed = LirLine::parse_legacy_lines(&repl_texts);
                    if parsed.len() == repl_texts.len()
                        && parsed
                            .iter()
                            .all(|l| !matches!(l.item, LirItem::Inst(LirInst::Raw(_))))
                    {
                        replace_spans.insert(span_start, (br_idx + 1, parsed));
                        changed = true;
                        idx = br_idx + 1;
                        continue;
                    }
                }
            }

            idx += 1;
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

/// Folds `ld hl, IMM/SYM/(nn); ld b, h; ld c, l` (or `ld d, h; ld e, l`, either byte order)
/// directly into `ld bc, IMM/SYM/(nn)` / `ld de, IMM/SYM/(nn)` when `HL` is dead afterward,
/// and folds `ld hl, IMM/SYM; ex de, hl` into `ld de, IMM/SYM` when `HL` is dead (#600).
pub(super) fn fold_ld_hl_to_pair(lines: &[LirLine]) -> (LineBuffer, bool) {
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
        let next_inst = |mut p: usize| -> Option<usize> {
            while p < end {
                if lines[p].inline_asm
                    || lines[p].annotations.barrier
                    || lines[p].annotations.region.is_some()
                {
                    return None;
                }
                match &kinds[p] {
                    RuleKind::EmptyOrComment => p += 1,
                    RuleKind::Inst { .. } => return Some(p),
                    RuleKind::Label(_) | RuleKind::Directive => return None,
                }
            }
            None
        };

        let mut idx = start;
        let mut in_asm = false;
        let mut in_vol = false;
        while idx < end {
            match lines[idx].annotations.region {
                Some(LirRegion::AsmBegin) => in_asm = true,
                Some(LirRegion::AsmEnd) => in_asm = false,
                Some(LirRegion::VolatileBegin) => in_vol = true,
                Some(LirRegion::VolatileEnd) => in_vol = false,
                None => {}
            }
            if !in_asm
                && !in_vol
                && !lines[idx].inline_asm
                && !lines[idx].annotations.barrier
                && lines[idx].annotations.region.is_none()
            {
                let is_hl_imm_or_mem = matches!(
                    &lines[idx].item,
                    LirItem::Inst(
                        LirInst::Ld16Imm { dst: Reg16::HL, .. }
                            | LirInst::Ld16Mem { dst: Reg16::HL, .. }
                    )
                );
                if is_hl_imm_or_mem && let Some(c1) = next_inst(idx + 1) {
                    // Check `ld hl, IMM/SYM; ex de, hl` -> `ld de, IMM/SYM` (when HL is dead).
                    if let LirItem::Inst(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val,
                    }) = &lines[idx].item
                        && matches!(lines[c1].item, LirItem::Inst(LirInst::ExDeHl))
                        && is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            c1 + 1,
                            RegSet::r16(Reg16::HL),
                            FlagSet::NONE,
                        )
                    {
                        out.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: val.clone(),
                        }));
                        changed = true;
                        idx = c1 + 1;
                        continue;
                    }
                    // Check `ld hl, X; ld b, h; ld c, l` (or `ld d, h; ld e, l`).
                    if let Some(c2) = next_inst(c1 + 1) {
                        use crate::lir::Op8;
                        let dst_pair = match (&lines[c1].item, &lines[c2].item) {
                            (
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::B,
                                    src: Op8::Reg(Reg8::H),
                                }),
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::C,
                                    src: Op8::Reg(Reg8::L),
                                }),
                            )
                            | (
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::C,
                                    src: Op8::Reg(Reg8::L),
                                }),
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::B,
                                    src: Op8::Reg(Reg8::H),
                                }),
                            ) => Some(Reg16::BC),
                            (
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::D,
                                    src: Op8::Reg(Reg8::H),
                                }),
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::E,
                                    src: Op8::Reg(Reg8::L),
                                }),
                            )
                            | (
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::E,
                                    src: Op8::Reg(Reg8::L),
                                }),
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: Reg8::D,
                                    src: Op8::Reg(Reg8::H),
                                }),
                            ) => Some(Reg16::DE),
                            _ => None,
                        };
                        if let Some(target_pair) = dst_pair
                            && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                c2 + 1,
                                RegSet::r16(Reg16::HL),
                                FlagSet::NONE,
                            )
                        {
                            let new_inst = match &lines[idx].item {
                                LirItem::Inst(LirInst::Ld16Imm { val, .. }) => LirInst::Ld16Imm {
                                    dst: target_pair,
                                    val: val.clone(),
                                },
                                LirItem::Inst(LirInst::Ld16Mem { addr, .. }) => LirInst::Ld16Mem {
                                    dst: target_pair,
                                    addr: addr.clone(),
                                },
                                _ => unreachable!(),
                            };
                            out.push(LirLine::from(new_inst));
                            changed = true;
                            idx = c2 + 1;
                            continue;
                        }
                    }
                }
            }
            out.push(lines[idx].clone());
            idx += 1;
        }
    }

    (out, changed)
}

/// Copy-propagates 8-bit straight-line copy chains `ld r1, src; <insns not touching r1 or r2>;
/// ld r2, r1` into `ld r2, src; <insns>` when `r1` is dead after `ld r2, r1` (#602).
pub(super) fn propagate_dead_8bit_copy_chain(lines: &[LirLine]) -> (LineBuffer, bool) {
    use crate::lir::Op8;

    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (i, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + i);
            }
        }

        let mut replace: HashMap<usize, LirLine> = HashMap::new();
        let mut delete: HashSet<usize> = HashSet::new();
        let mut min_next_idx = start;

        for idx in start..end {
            if idx < min_next_idx
                || delete.contains(&idx)
                || replace.contains_key(&idx)
                || lines[idx].is_barrier()
            {
                continue;
            }
            let LirItem::Inst(LirInst::Ld8 { dst: r1, src }) = &lines[idx].item else {
                continue;
            };
            let src = *src;
            let r1_mask = RegSet::r8(*r1);
            let mut touched = RegSet::NONE;
            let mut steps = 0usize;
            for j in (idx + 1)..end {
                if delete.contains(&j) || replace.contains_key(&j) || lines[j].is_barrier() {
                    break;
                }
                match &kinds[j] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst { mnemonic, inst, .. } => {
                        if matches!(inst, LirInst::Raw(_))
                            || matches!(
                                mnemonic.as_str(),
                                "call"
                                    | "rst"
                                    | "ret"
                                    | "reti"
                                    | "retn"
                                    | "jp"
                                    | "jr"
                                    | "djnz"
                                    | "exx"
                            )
                        {
                            break;
                        }
                        if let LirInst::Ld8 {
                            dst: r2,
                            src: Op8::Reg(s),
                        } = inst
                            && *s == *r1
                            && *r2 != *r1
                            && src != Op8::Reg(*r2)
                            && !touched.intersects(RegSet::r8(*r2))
                            && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                j + 1,
                                r1_mask,
                                FlagSet::NONE,
                            )
                        {
                            replace.insert(idx, LirLine::from(LirInst::Ld8 { dst: *r2, src }));
                            delete.insert(j);
                            min_next_idx = j + 1;
                            changed = true;
                            break;
                        }
                        let eff = inst.effects();
                        if eff.reads.intersects(r1_mask) || eff.writes.intersects(r1_mask) {
                            break;
                        }
                        touched |= eff.reads | eff.writes;
                        steps += 1;
                        if steps > 12 {
                            break;
                        }
                    }
                }
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if delete.contains(&i) {
                continue;
            }
            if let Some(rep) = replace.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}

/// #798: Folds `ld d, b; ld e, c; [safe]; sbc/add/adc hl, de` -> `[safe]; sbc/add/adc hl, bc`
/// when `DE` is dead immediately after the `HL` arithmetic instruction (-2 B, -8 T per site).
pub(super) fn fold_bc_to_de_hl_arith(lines: &[LirLine]) -> (LineBuffer, bool) {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let de_set = RegSet::r16(Reg16::DE);
    let bc_set = RegSet::r16(Reg16::BC);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    let next_inst = |end: usize, mut p: usize| -> Option<usize> {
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
    };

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
        let mut drop_idx: HashSet<usize> = HashSet::new();
        let mut rewrite_idx: HashMap<usize, LirInst> = HashMap::new();

        for i in start..end {
            if drop_idx.contains(&i) {
                continue;
            }
            let Some(i1) = next_inst(end, i + 1) else {
                continue;
            };
            if drop_idx.contains(&i1) {
                continue;
            }
            let is_bc_to_de = matches!(
                (&lines[i].item, &lines[i1].item),
                (
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: crate::lir::Op8::Reg(Reg8::B)
                    }),
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: crate::lir::Op8::Reg(Reg8::C)
                    })
                ) | (
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: crate::lir::Op8::Reg(Reg8::C)
                    }),
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: crate::lir::Op8::Reg(Reg8::B)
                    })
                )
            );
            if !is_bc_to_de {
                continue;
            }
            let mut cur = i1 + 1;
            for _ in 0..4 {
                let Some(k) = next_inst(end, cur) else {
                    break;
                };
                if rewrite_idx.contains_key(&k) {
                    break;
                }
                let LirItem::Inst(ref inst) = lines[k].item else {
                    break;
                };
                let replacement = match inst {
                    LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    } => Some(LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::BC,
                    }),
                    LirInst::SbcHl { src: Reg16::DE } => Some(LirInst::SbcHl { src: Reg16::BC }),
                    LirInst::AdcHl { src: Reg16::DE } => Some(LirInst::AdcHl { src: Reg16::BC }),
                    _ => None,
                };
                if let Some(repl) = replacement {
                    if is_dead_at(lines, &kinds, end, &label_pos, k + 1, de_set, FlagSet::NONE) {
                        drop_idx.insert(i);
                        drop_idx.insert(i1);
                        rewrite_idx.insert(k, repl);
                        changed = true;
                    }
                    break;
                }
                let eff = inst.effects();
                if eff.unknown
                    || eff.flow != ControlFlow::Next
                    || eff.reads.intersects(de_set)
                    || eff.writes.intersects(de_set | bc_set)
                {
                    break;
                }
                cur = k + 1;
            }
        }
        for (k, line) in lines.iter().enumerate().take(end).skip(start) {
            if drop_idx.contains(&k) {
                continue;
            }
            if let Some(repl) = rewrite_idx.remove(&k) {
                let mut nl = LirLine::from(repl);
                nl.annotations = line.annotations.clone();
                out.push(nl);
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

    fn run_live_ix(asm: &str) -> String {
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(ToString::to_string).collect::<Vec<_>>());
        let (out, _) = rewrite_live_ix_ram_reloads(&lines);
        out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    fn run_fuse_bool(asm: &str) -> String {
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(ToString::to_string).collect::<Vec<_>>());
        let (out, _) = fuse_bool_materialization_branches(&lines);
        out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n")
    }

    #[test]
    fn issue548_fuses_branching_bool_materialization_into_direct_branch() {
        let src = "\
f_test:
    or a
    ld a, 0x01
    jr nz, f_test_cmp_0
    xor a
f_test_cmp_0:
    or a
    jr z, f_test_bb2
    ld a, 0x05
    ret ; live: a
f_test_bb2:
    xor a
    ret ; live: a";
        let got = run_fuse_bool(src);
        assert!(
            got.contains("jr z, f_test_bb2"),
            "expected direct branch:\n{got}"
        );
        assert!(
            !got.contains("f_test_cmp_0"),
            "dead bool label should be eliminated:\n{got}"
        );
    }

    #[test]
    fn issue548_fuses_rla_zero_bool_with_cp1_into_or_a_branch() {
        let src = "\
f_test:
    cp 0x01
    ld a, 0x00
    rla
    or a
    jr z, f_test_bb2
    ld a, 0x01
    ret ; live: a
f_test_bb2:
    ld a, 0x02
    ret ; live: a";
        let got = run_fuse_bool(src);
        assert!(
            got.contains("or a\n    jr nz, f_test_bb2"),
            "expected cp 1 + rla + jr z to fold to or a; jr nz:\n{got}"
        );
        assert!(!got.contains("rla"), "rla should be fused away:\n{got}");
    }

    #[test]
    fn issue548_preserves_bool_when_a_is_live_after_branch() {
        let src = "\
f_keep:
    cp 0x01
    ld a, 0x00
    rla
    or a
    jr z, f_keep_bb2
    ret ; live: a
f_keep_bb2:
    ret ; live: a";
        let got = run_fuse_bool(src);
        assert!(
            got.contains("rla"),
            "must preserve bool materialization when A is live at ret:\n{got}"
        );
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

    #[test]
    fn issue798_folds_bc_to_de_hl_sbc_and_add_when_de_dead() {
        let src = "\
f_sbc:
    ld hl, 0x0400
    ld d, b
    ld e, c
    or a
    sbc hl, de
    ret ; @live=h,l
f_live_de:
    ld hl, 0x0400
    ld d, b
    ld e, c
    add hl, de
    ex de, hl
    ret ; @live=h,l";
        let lines =
            LirLine::parse_legacy_lines(&src.lines().map(ToString::to_string).collect::<Vec<_>>());
        let (out, changed) = fold_bc_to_de_hl_arith(&lines);
        assert!(changed);
        let text = out.iter().map(|l| &**l).collect::<Vec<_>>().join("\n");
        let (f1, f2) = text.split_once("f_live_de:").expect("both functions");
        assert!(
            f1.contains("sbc hl, bc") && !f1.contains("ld d, b") && !f1.contains("ld e, c"),
            "issue #798: dead DE copy before sbc hl, de must fold to sbc hl, bc:\n{f1}"
        );
        assert!(
            f2.contains("ld d, b") && f2.contains("add hl, de"),
            "issue #798: live DE after add hl, de must NOT fold:\n{f2}"
        );
    }
}
