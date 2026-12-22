mod dead_store;
mod entry_hl;

pub(super) use dead_store::*;
pub(super) use entry_hl::*;

use super::*;
use crate::lir::builder as b;

fn immediate_value(op: &Operand) -> Option<u16> {
    op.immediate()
}

fn reg_byte_width(op: &Operand) -> u16 {
    if matches!(op.value, OperandValue::Reg16(_)) {
        2
    } else {
        1
    }
}

fn mem_ranges_overlap(a0: MemAddr, w0: u16, a1: MemAddr, w1: u16) -> bool {
    use crate::lir::{MemoryAccess, MemoryAddress, MemoryKind, MemorySize, SymExpr};
    let (x, y) = match (a0, a1) {
        (MemAddr::Fixed(x), MemAddr::Fixed(y)) | (MemAddr::Uchiguri(x), MemAddr::Uchiguri(y)) => {
            (x, y)
        }
        _ => return false,
    };
    let (x, y) = (SymExpr::Addr(x), SymExpr::Addr(y));
    MemoryAccess {
        address: MemoryAddress::Fixed(&x),
        size: MemorySize::Bytes(w0),
        kind: MemoryKind::Read,
    }
    .may_overlap(MemoryAccess {
        address: MemoryAddress::Fixed(&y),
        size: MemorySize::Bytes(w1),
        kind: MemoryKind::Read,
    })
}

fn inst_touches_mem_range_sz(kind: &RuleKind, addr: MemAddr, sz: u16) -> bool {
    fixed_memory_accesses(kind).any(|(other, size, _)| match size {
        crate::lir::MemorySize::Bytes(width) => mem_ranges_overlap(other, width, addr, sz),
        _ => true,
    })
}

fn addr_in_sb(addr: MemAddr, uchiguri_base: Option<u16>, sz: u16, lo: u16, hi: u16) -> bool {
    let resolved = match (addr, uchiguri_base) {
        (MemAddr::Uchiguri(off), Some(base)) => base.wrapping_add(off),
        (MemAddr::Fixed(a), None) => a,
        _ => return false,
    };
    resolved >= lo && (resolved as u32) + (sz as u32) <= (hi as u32)
}

/// Verifies `[addr, addr + sz)` is not read again after `load_idx` before overwrite or IR BB end.
fn sb_slot_dead_after_load(
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    load_idx: usize,
    end: usize,
    addr: MemAddr,
    sz: u16,
) -> bool {
    let mut saw_branch_or_synth = false;
    let mut max_fwd_target = load_idx;
    for (k, kind_k) in kinds[..end].iter().enumerate().skip(load_idx + 1) {
        match kind_k {
            RuleKind::EmptyOrComment => {}
            RuleKind::Label(lbl) => {
                if is_bb_label(lbl) && k >= max_fwd_target {
                    return true;
                }
                if is_bb_label(lbl) {
                    return false;
                }
                saw_branch_or_synth = true;
            }
            RuleKind::Directive => return k >= max_fwd_target,
            RuleKind::Inst {
                mnemonic: km,
                ops: kops,
                ..
            } => {
                if matches!(km.as_str(), "ret" | "reti" | "halt") && kops.is_empty() {
                    if k >= max_fwd_target {
                        return true;
                    }
                    continue;
                }
                if matches!(km.as_str(), "jp" | "jr") && kops.len() == 1 {
                    if is_bb_label(&kops[0]) {
                        if k >= max_fwd_target {
                            return true;
                        }
                        continue;
                    }
                    if let Some(&tp) = label_pos.get(kops[0].as_str())
                        && tp > k
                        && tp < end
                    {
                        max_fwd_target = max_fwd_target.max(tp);
                        saw_branch_or_synth = true;
                        continue;
                    }
                    return false;
                }
                if km == "ret" && kops.len() == 1 {
                    continue;
                }
                if matches!(km.as_str(), "jp" | "jr" | "djnz") {
                    if kops.last().is_some_and(|t| is_bb_label(t)) {
                        continue;
                    }
                    if let Some(t) = kops.last()
                        && let Some(&tp) = label_pos.get(t.as_str())
                        && tp > k
                        && tp < end
                    {
                        max_fwd_target = max_fwd_target.max(tp);
                        saw_branch_or_synth = true;
                        continue;
                    }
                    return false;
                }
                if km == "ld" && kops.len() == 2 {
                    if let Some(ra) = memory_address(&kops[1])
                        && mem_ranges_overlap(ra, reg_byte_width(&kops[0]), addr, sz)
                    {
                        return false;
                    }
                    if !saw_branch_or_synth
                        && let Some(wa) = memory_address(&kops[0])
                        && wa == addr
                        && reg_byte_width(&kops[1]) >= sz
                    {
                        return true;
                    }
                }
            }
        }
    }
    true
}

/// Returns `true` if both `H` and `L` are overwritten before being read across `[start..end)`.
fn hl_overwritten_before_read(lines: &[LirLine], start: usize, end: usize) -> bool {
    let mut h_dead = false;
    let mut l_dead = false;
    for raw in &lines[start..end] {
        let line = rule_view(raw);
        let (rh, wh) = inst_reads_writes_reg8(&line, 'h');
        let (rl, wl) = inst_reads_writes_reg8(&line, 'l');
        if (rh && !h_dead) || (rl && !l_dead) {
            return false;
        }
        if wh {
            h_dead = true;
        }
        if wl {
            l_dead = true;
        }
        if h_dead && l_dead {
            return true;
        }
    }
    false
}

/// Promotes single-block scratch spills (`ld (addr), hl` -> `ld de/hl, (addr)` and
/// `ld (addr), a` -> `ld r, (addr)`) in `fn_sb_ranges` (or function-unique private slots
/// in `fn_private_ranges`) to `DE`, `E`, or `D` when the target register(s) are untouched
/// in between and safe afterward.
#[cfg(test)]
pub(super) fn promote_single_block_spills_to_de(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    promote_single_block_spills_to_regs(lines, fn_private_ranges, fn_sb_ranges, &[], None)
}

/// Verifies a non-escaped 1-byte private Uchiguri slot `addr` is dead on every CFG path
/// starting at `from_idx` (overwritten by `ld (addr), a` or reaching function exit before any
/// read, #574).
fn priv_byte_dead_after(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    start: usize,
    end: usize,
    from_idx: usize,
    addr: MemAddr,
) -> bool {
    let mut visited: HashSet<usize> = HashSet::new();
    let mut work: Vec<usize> = vec![from_idx];
    while let Some(mut cur) = work.pop() {
        while cur < end {
            if !visited.insert(cur) {
                break;
            }
            if visited.len() > 256 {
                return false;
            }
            match &kinds[cur] {
                RuleKind::EmptyOrComment => {
                    if matches!(
                        lines[cur].annotations.region,
                        Some(LirRegion::AsmBegin | LirRegion::AsmEnd)
                    ) {
                        return false;
                    }
                    cur += 1;
                }
                RuleKind::Label(_) => {
                    cur += 1;
                }
                RuleKind::Directive => return false,
                RuleKind::Inst { mnemonic, ops, .. } => {
                    if mnemonic == "ld" && ops.len() == 2 && memory_address(&ops[0]) == Some(addr) {
                        // Direct overwrite kills the old value on this path.
                        break;
                    }
                    if inst_touches_mem_range_sz(&kinds[cur], addr, 1) {
                        return false;
                    }
                    match mnemonic.as_str() {
                        "ret" | "reti" | "retn" | "halt" => {
                            if ops.is_empty() {
                                break;
                            }
                            cur += 1;
                        }
                        "jp" | "jr" if ops.len() == 1 => {
                            if let Some(&tp) = label_pos.get(ops[0].as_str())
                                && tp >= start
                                && tp < end
                            {
                                work.push(tp);
                                break;
                            }
                            // Tail call to another function: private frame is dead at tail exit.
                            if !ops[0].trim().starts_with('(') {
                                break;
                            }
                            return false;
                        }
                        "jp" | "jr" | "djnz" => {
                            if let Some(t) = ops.last()
                                && let Some(&tp) = label_pos.get(t.as_str())
                                && tp >= start
                                && tp < end
                            {
                                work.push(tp);
                                cur += 1;
                            } else {
                                return false;
                            }
                        }
                        _ => {
                            cur += 1;
                        }
                    }
                }
            }
        }
    }
    true
}

pub(super) fn promote_single_block_spills_to_regs(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    extra_8bit_regs: &[char],
    no_bc_fns: Option<&HashSet<String>>,
) -> (LineBuffer, bool) {
    let (sunk_buf, sunk_changed) =
        entry_hl::sink_private_hl_spill_to_single_pred_target(lines, fn_private_ranges);
    let lines: &[LirLine] = if sunk_changed { &sunk_buf } else { lines };
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let mut combined_ranges: HashMap<String, Vec<(u16, u16)>> = fn_private_ranges.clone();
    for (k, &r) in fn_sb_ranges {
        combined_ranges.entry(k.clone()).or_insert_with(|| vec![r]);
    }
    let fn_spans = partition_fn_spans(lines, &kinds, &combined_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = sunk_changed;

    for (start, end, _) in fn_spans {
        let sb_range = if let RuleKind::Label(lbl) = &kinds[start] {
            fn_sb_ranges.get(lbl).copied()
        } else {
            None
        };
        let priv_ranges = if let RuleKind::Label(lbl) = &kinds[start] {
            fn_private_ranges.get(lbl).map(Vec::as_slice)
        } else {
            None
        };
        if sb_range.is_none() && priv_ranges.is_none_or(|r| r.is_empty()) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let is_no_bc =
            no_bc_fns.is_some_and(|s| matches!(&kinds[start], RuleKind::Label(l) if s.contains(l)));

        let mut ref_count: HashMap<MemAddr, usize> = HashMap::new();
        let mut ref16_count: HashMap<MemAddr, usize> = HashMap::new();
        let mut addr_imm_taken: HashSet<MemAddr> = HashSet::new();
        let mut span_label_refs: HashMap<String, (usize, usize)> = HashMap::new();
        let mut non_branch_labels: HashSet<String> = HashSet::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            let abs_idx = start + idx;
            if let RuleKind::Inst { mnemonic, ops, .. } = kind {
                if mnemonic == "ld" && ops.len() == 2 {
                    let is_16 = ops.iter().any(|op| {
                        matches!(
                            op.trim().to_ascii_lowercase().as_str(),
                            "hl" | "de" | "bc" | "ix" | "iy" | "sp"
                        )
                    });
                    for op in ops {
                        if let Some(a) = memory_address(op) {
                            *ref_count.entry(a).or_insert(0) += 1;
                            if is_16 {
                                *ref16_count.entry(a).or_insert(0) += 1;
                            }
                        } else if uchiguri_base.is_none() {
                            if let Some(imm) = immediate_value(op) {
                                addr_imm_taken.insert(MemAddr::Fixed(imm));
                            }
                        } else if let Some(off) = uchiguri_immediate(op) {
                            addr_imm_taken.insert(MemAddr::Uchiguri(off));
                        }
                    }
                    for op in ops {
                        if label_pos.contains_key(op.as_str()) {
                            non_branch_labels.insert(op.to_string());
                        }
                    }
                } else if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz" | "call")
                    && let Some(t) = ops.last()
                    && label_pos.contains_key(t.as_str())
                {
                    span_label_refs
                        .entry(t.to_string())
                        .and_modify(|(mn, mx)| {
                            *mn = (*mn).min(abs_idx);
                            *mx = (*mx).max(abs_idx);
                        })
                        .or_insert((abs_idx, abs_idx));
                } else {
                    for op in ops {
                        if label_pos.contains_key(op.as_str()) {
                            non_branch_labels.insert(op.to_string());
                        }
                    }
                }
            }
        }

        let mut replace: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let fn_uses_ix_unit = (start..end).any(|k| {
            matches!(
                &lines[k].item,
                crate::lir::LirItem::Inst(crate::lir::LirInst::Inc16(crate::lir::Reg16::IX))
            )
        });
        let fn_uses_iy_unit = (start..end).any(|k| {
            matches!(
                &lines[k].item,
                crate::lir::LirItem::Inst(crate::lir::LirInst::Inc16(crate::lir::Reg16::IY))
            )
        });
        let mut in_guarded = false;
        let mut i = start;
        while i < end {
            if matches!(kinds[i], RuleKind::EmptyOrComment) {
                let t = lines[i].annotations.region;
                if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
                    in_guarded = true;
                } else if t == Some(LirRegion::VolatileEnd) || t == Some(LirRegion::AsmEnd) {
                    in_guarded = false;
                }
                i += 1;
                continue;
            }
            if in_guarded {
                i += 1;
                continue;
            }
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[i]
                && mnemonic == "ld"
                && ops.len() == 2
                && let Some(addr) = memory_address(&ops[0])
            {
                let is_sb16 =
                    sb_range.is_some_and(|(lo, hi)| addr_in_sb(addr, uchiguri_base, 2, lo, hi));
                let is_priv16_unique = priv_ranges.is_some_and(|r| {
                    in_private_ranges(addr, uchiguri_base, r)
                        && ref_count.get(&addr).copied() == Some(2)
                        && ref_count.get(&addr.add(1)).copied().unwrap_or(0) == 0
                        && addr
                            .sub_one()
                            .is_none_or(|p| ref_count.get(&p).copied().unwrap_or(0) == 0)
                });
                let is_sb8 =
                    sb_range.is_some_and(|(lo, hi)| addr_in_sb(addr, uchiguri_base, 1, lo, hi));
                let is_priv8_byte = priv_ranges.is_some_and(|r| {
                    in_private_ranges(addr, uchiguri_base, r) && !addr_imm_taken.contains(&addr)
                });
                let no_16bit_alias = ref16_count.get(&addr).copied().unwrap_or(0) == 0
                    && addr
                        .sub_one()
                        .is_none_or(|p| ref16_count.get(&p).copied().unwrap_or(0) == 0);
                let is_priv8_unique =
                    is_priv8_byte && no_16bit_alias && ref_count.get(&addr).copied() == Some(2);
                if ops[1].eq_ignore_ascii_case("hl") && (is_sb16 || is_priv16_unique) {
                    let mut found_16: Option<(usize, String)> = None;
                    let mut crossed_syn: Vec<String> = Vec::new();
                    let mut in_vol = false;
                    for j in (i + 1)..end {
                        match &kinds[j] {
                            RuleKind::EmptyOrComment => match lines[j].annotations.region {
                                Some(LirRegion::AsmBegin | LirRegion::AsmEnd) => break,
                                Some(LirRegion::VolatileBegin) => in_vol = true,
                                Some(LirRegion::VolatileEnd) => in_vol = false,
                                _ => {}
                            },
                            RuleKind::Label(lbl) => {
                                if is_bb_label(lbl)
                                    || span_label_refs.get(lbl).is_some_and(|&(mn, _)| mn <= i)
                                {
                                    break;
                                }
                                crossed_syn.push(lbl.clone());
                            }
                            RuleKind::Directive => break,
                            RuleKind::Inst { .. } if in_vol => {
                                if inst_touches_mem_range_sz(&kinds[j], addr, 2) {
                                    break;
                                }
                            }
                            RuleKind::Inst {
                                mnemonic: m2,
                                ops: ops2,
                                ..
                            } => {
                                if m2 == "ld"
                                    && ops2.len() == 2
                                    && let Some(ra) = memory_address(&ops2[1])
                                    && (ra == addr
                                        || (ra == addr.add(1) && ops2[0].eq_ignore_ascii_case("a")))
                                {
                                    let dst = ops2[0].trim().to_ascii_lowercase();
                                    let is_8_ok = dst == "a" && (ra == addr || ra == addr.add(1));
                                    let tag = if ra == addr.add(1) {
                                        "a_hi".to_string()
                                    } else {
                                        dst
                                    };
                                    if (matches!(tag.as_str(), "de" | "hl") || is_8_ok)
                                        && crossed_syn.iter().all(|l| {
                                            span_label_refs
                                                .get(l)
                                                .is_none_or(|&(mn, mx)| mn > i && mx < j)
                                        })
                                    {
                                        found_16 = Some((j, tag));
                                    }
                                    break;
                                }
                                if matches!(
                                    m2.as_str(),
                                    "call"
                                        | "rst"
                                        | "jp"
                                        | "jr"
                                        | "djnz"
                                        | "ret"
                                        | "reti"
                                        | "retn"
                                        | "halt"
                                        | "exx"
                                ) {
                                    break;
                                }
                                if inst_touches_mem_range_sz(&kinds[j], addr, 2) {
                                    break;
                                }
                                if inst_reads_writes_reg8(&kinds[j], 'd') != (false, false)
                                    || inst_reads_writes_reg8(&kinds[j], 'e') != (false, false)
                                {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((load_idx, load_dst)) = found_16
                        && (is_priv16_unique
                            || sb_slot_dead_after_load(&kinds, &label_pos, load_idx, end, addr, 2))
                    {
                        if load_dst == "a" || load_dst == "a_hi" {
                            let src_hl = if load_dst == "a_hi" { 'h' } else { 'l' };
                            let mut did_promote = false;
                            for r in ['e', 'd'] {
                                let untouched = ((i + 1)..load_idx).all(|k| {
                                    inst_reads_writes_reg8(&kinds[k], r) == (false, false)
                                });
                                if untouched && reg8_dead_after(lines, start, end, load_idx + 1, r)
                                {
                                    replace.insert(
                                        i,
                                        vec![LirLine::from(b::build(
                                            b::Opcode::Ld,
                                            vec![b::arg(&(r)), b::arg(&(src_hl))],
                                        ))],
                                    );
                                    replace.insert(
                                        load_idx,
                                        vec![LirLine::from(b::build(
                                            b::Opcode::Ld,
                                            vec![b::Arg::R8(crate::lir::Reg8::A), b::arg(&(r))],
                                        ))],
                                    );
                                    changed = true;
                                    did_promote = true;
                                    break;
                                }
                            }
                            if did_promote {
                                i = load_idx + 1;
                                continue;
                            }
                        } else if load_dst == "de" {
                            let store_repl = if hl_overwritten_before_read(lines, i + 1, load_idx) {
                                vec![LirLine::from(b::build(
                                    b::Opcode::Ex,
                                    vec![
                                        b::Arg::R16(crate::lir::Reg16::DE),
                                        b::Arg::R16(crate::lir::Reg16::HL),
                                    ],
                                ))]
                            } else {
                                vec![
                                    LirLine::from(b::build(
                                        b::Opcode::Ld,
                                        vec![
                                            b::Arg::R8(crate::lir::Reg8::D),
                                            b::Arg::R8(crate::lir::Reg8::H),
                                        ],
                                    )),
                                    LirLine::from(b::build(
                                        b::Opcode::Ld,
                                        vec![
                                            b::Arg::R8(crate::lir::Reg8::E),
                                            b::Arg::R8(crate::lir::Reg8::L),
                                        ],
                                    )),
                                ]
                            };
                            replace.insert(i, store_repl);
                            replace.insert(load_idx, Vec::new());
                            changed = true;
                            i = load_idx + 1;
                            continue;
                        } else if load_dst == "hl"
                            && reg_pair_dead_after(lines, start, end, load_idx + 1, 'd', 'e')
                        {
                            let store_repl = if hl_overwritten_before_read(lines, i + 1, load_idx) {
                                vec![LirLine::from(b::build(
                                    b::Opcode::Ex,
                                    vec![
                                        b::Arg::R16(crate::lir::Reg16::DE),
                                        b::Arg::R16(crate::lir::Reg16::HL),
                                    ],
                                ))]
                            } else {
                                vec![
                                    LirLine::from(b::build(
                                        b::Opcode::Ld,
                                        vec![
                                            b::Arg::R8(crate::lir::Reg8::D),
                                            b::Arg::R8(crate::lir::Reg8::H),
                                        ],
                                    )),
                                    LirLine::from(b::build(
                                        b::Opcode::Ld,
                                        vec![
                                            b::Arg::R8(crate::lir::Reg8::E),
                                            b::Arg::R8(crate::lir::Reg8::L),
                                        ],
                                    )),
                                ]
                            };
                            replace.insert(i, store_repl);
                            replace.insert(
                                load_idx,
                                vec![LirLine::from(b::build(
                                    b::Opcode::Ex,
                                    vec![
                                        b::Arg::R16(crate::lir::Reg16::DE),
                                        b::Arg::R16(crate::lir::Reg16::HL),
                                    ],
                                ))],
                            );
                            changed = true;
                            i = load_idx + 1;
                            continue;
                        }
                    }
                } else if ops[1].eq_ignore_ascii_case("a") && (is_sb8 || is_priv8_byte) {
                    let total_refs = ref_count.get(&addr).copied().unwrap_or(0);
                    let mut loads_8: Vec<(usize, char)> = Vec::new();
                    let mut crossed_syn: Vec<(usize, String)> = Vec::new();
                    let mut crossed_bb_diamond_at: Option<usize> = None;
                    let mut fwd_targets: Vec<(usize, usize)> = Vec::new();
                    let mut in_vol = false;
                    let mut crossed_vol_at: Option<usize> = None;
                    for j in (i + 1)..end {
                        match &kinds[j] {
                            RuleKind::EmptyOrComment => match lines[j].annotations.region {
                                Some(LirRegion::AsmBegin | LirRegion::AsmEnd) => break,
                                Some(LirRegion::VolatileBegin) => {
                                    in_vol = true;
                                    crossed_vol_at.get_or_insert(j);
                                }
                                Some(LirRegion::VolatileEnd) => in_vol = false,
                                _ => {}
                            },
                            RuleKind::Label(lbl) => {
                                if non_branch_labels.contains(lbl) {
                                    break;
                                }
                                let refs_inside_after_i =
                                    span_label_refs.get(lbl).is_some_and(|&(mn, _)| mn > i);
                                if is_bb_label(lbl) {
                                    // Allow crossing a self-contained forward diamond BB label
                                    // for private byte spills (#574, #713).
                                    if !is_priv8_byte || !refs_inside_after_i {
                                        break;
                                    }
                                    crossed_bb_diamond_at.get_or_insert(j);
                                } else if span_label_refs.get(lbl).is_some_and(|&(mn, _)| mn <= i) {
                                    break;
                                }
                                crossed_syn.push((j, lbl.clone()));
                            }
                            RuleKind::Directive => break,
                            RuleKind::Inst { .. } if in_vol => {
                                if inst_touches_mem_range_sz(&kinds[j], addr, 1)
                                    || matches!(
                                        &lines[j].item,
                                        crate::lir::LirItem::Inst(
                                            crate::lir::LirInst::LdMem8 { .. }
                                                | crate::lir::LirInst::Ld16Mem { .. }
                                        )
                                    )
                                {
                                    break;
                                }
                            }
                            RuleKind::Inst {
                                mnemonic: m2,
                                ops: ops2,
                                ..
                            } => {
                                if m2 == "ld"
                                    && ops2.len() == 2
                                    && memory_address(&ops2[1]) == Some(addr)
                                {
                                    let dst = ops2[0].trim().to_ascii_lowercase();
                                    if dst.len() == 1
                                        && matches!(
                                            dst.as_str(),
                                            "a" | "b" | "c" | "d" | "e" | "h" | "l"
                                        )
                                    {
                                        loads_8.push((j, dst.chars().next().unwrap()));
                                        if !is_priv8_byte || loads_8.len() + 1 >= total_refs {
                                            break;
                                        }
                                        continue;
                                    }
                                    loads_8.clear();
                                    break;
                                }
                                // Allow forward branches inside a self-contained call-free diamond
                                // for private 1-byte spills (#574, #713).
                                if is_priv8_byte
                                    && matches!(m2.as_str(), "jr" | "jp")
                                    && let Some(t) = ops2.last()
                                    && !non_branch_labels.contains(t.as_str())
                                    && let Some(&tp) = label_pos.get(t.as_str())
                                    && tp > j
                                    && tp < end
                                {
                                    fwd_targets.push((j, tp));
                                    crossed_bb_diamond_at.get_or_insert(j);
                                    continue;
                                }
                                if matches!(
                                    m2.as_str(),
                                    "call"
                                        | "rst"
                                        | "jp"
                                        | "jr"
                                        | "djnz"
                                        | "ret"
                                        | "reti"
                                        | "retn"
                                        | "halt"
                                        | "exx"
                                ) {
                                    break;
                                }
                                if inst_touches_mem_range_sz(&kinds[j], addr, 1) {
                                    break;
                                }
                            }
                        }
                    }
                    let crossed_bb_diamond = loads_8
                        .last()
                        .is_some_and(|&(ll, _)| crossed_bb_diamond_at.is_some_and(|p| p < ll));
                    let multi_all_accounted = is_priv8_byte
                        && !loads_8.is_empty()
                        && ((no_16bit_alias && loads_8.len() + 1 == total_refs)
                            || (priv_byte_dead_after(
                                lines,
                                &kinds,
                                &label_pos,
                                start,
                                end,
                                loads_8.last().unwrap().0 + 1,
                                addr,
                            ) && fwd_targets.iter().all(|&(src_p, tp)| {
                                src_p >= loads_8.last().unwrap().0
                                    || tp <= loads_8.last().unwrap().0
                                    || priv_byte_dead_after(
                                        lines, &kinds, &label_pos, start, end, tp, addr,
                                    )
                            })));
                    let fwd_dead_for_single = |load_idx: usize| -> bool {
                        fwd_targets.iter().all(|&(src_p, tp)| {
                            src_p >= load_idx
                                || tp <= load_idx
                                || priv_byte_dead_after(
                                    lines, &kinds, &label_pos, start, end, tp, addr,
                                )
                        })
                    };
                    let single_load_ok = loads_8.len() == 1 && {
                        let load_idx = loads_8[0].0;
                        is_priv8_unique
                            || (!crossed_bb_diamond
                                && is_sb8
                                && sb_slot_dead_after_load(
                                    &kinds, &label_pos, load_idx, end, addr, 1,
                                ))
                            || (is_priv8_byte
                                && priv_byte_dead_after(
                                    lines,
                                    &kinds,
                                    &label_pos,
                                    start,
                                    end,
                                    load_idx + 1,
                                    addr,
                                )
                                && fwd_dead_for_single(load_idx))
                    };
                    if let Some(&(last_load, last_dst)) = loads_8.last()
                        && (single_load_ok || multi_all_accounted)
                        && crossed_syn.iter().all(|(pos, l)| {
                            *pos >= last_load
                                || span_label_refs
                                    .get(l)
                                    .is_none_or(|&(mn, mx)| mn > i && mx < last_load)
                        })
                    {
                        let mut reg_order: Vec<char> = if last_dst == 'd' {
                            vec!['d', 'e']
                        } else {
                            vec!['e', 'd']
                        };
                        if extra_8bit_regs.contains(&last_dst)
                            && (!matches!(last_dst, 'b' | 'c') || !is_no_bc)
                            && !reg_order.contains(&last_dst)
                        {
                            reg_order.insert(0, last_dst);
                        }
                        for &er in extra_8bit_regs {
                            if (matches!(er, 'b' | 'c') && is_no_bc) || reg_order.contains(&er) {
                                continue;
                            }
                            reg_order.push(er);
                        }
                        // Preserve free `HL`/`DE` for `loop_hl`'s unit-stride `IX -> HL` /
                        // `IY -> DE` demotion (#672, #683, #686, #694).
                        let _ = crossed_vol_at;
                        if fn_uses_ix_unit {
                            let hl_untouched = ((i + 1)..=last_load).all(|k| {
                                matches!(kinds[k], RuleKind::Label(_))
                                    || (inst_reads_writes_reg8(&kinds[k], 'h') == (false, false)
                                        && inst_reads_writes_reg8(&kinds[k], 'l') == (false, false))
                            });
                            if hl_untouched {
                                reg_order.retain(|r| !matches!(r, 'h' | 'l'));
                            }
                        }
                        if fn_uses_iy_unit {
                            let de_untouched = ((i + 1)..=last_load).all(|k| {
                                matches!(kinds[k], RuleKind::Label(_))
                                    || (inst_reads_writes_reg8(&kinds[k], 'd') == (false, false)
                                        && inst_reads_writes_reg8(&kinds[k], 'e') == (false, false))
                            });
                            if de_untouched {
                                reg_order.retain(|r| !matches!(r, 'd' | 'e'));
                            }
                        }
                        let load_set: HashSet<usize> =
                            loads_8.iter().map(|&(idx, _)| idx).collect();
                        let mut promoted = false;
                        for r in reg_order {
                            let untouched = ((i + 1)..=last_load).all(|k| {
                                if load_set.contains(&k) {
                                    return true;
                                }
                                matches!(kinds[k], RuleKind::Label(_))
                                    || inst_reads_writes_reg8(&kinds[k], r) == (false, false)
                            });
                            let early_exits_dead = fwd_targets.iter().all(|&(src_p, tp)| {
                                src_p >= last_load
                                    || tp <= last_load
                                    || reg8_dead_after(lines, start, end, tp, r)
                            });
                            if untouched
                                && early_exits_dead
                                && ((loads_8.len() == 1 && last_dst == r)
                                    || reg8_dead_after(lines, start, end, last_load + 1, r))
                            {
                                replace.insert(
                                    i,
                                    vec![LirLine::from(b::build(
                                        b::Opcode::Ld,
                                        vec![b::arg(&(r)), b::Arg::R8(crate::lir::Reg8::A)],
                                    ))],
                                );
                                for &(l_idx, l_dst) in &loads_8 {
                                    replace.insert(
                                        l_idx,
                                        if l_dst == r {
                                            Vec::new()
                                        } else {
                                            vec![LirLine::from(b::build(
                                                b::Opcode::Ld,
                                                vec![b::arg(&(l_dst)), b::arg(&(r))],
                                            ))]
                                        },
                                    );
                                }
                                changed = true;
                                i = last_load + 1;
                                promoted = true;
                                break;
                            }
                        }
                        if promoted {
                            continue;
                        }
                    }
                }
            }
            i += 1;
        }

        for (idx, line) in lines[..end].iter().enumerate().skip(start) {
            if let Some(repl) = replace.remove(&idx) {
                out.extend(repl);
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}

/// Promotes a single-write / single-read 16-bit private RAM spill (`ld (S), hl` ... `ld hl/de/bc, (S)`)
/// within the same basic block to `BC` (`ld b, h; ld c, l` ... `ld h, b; ld l, c`) whenever
/// `BC` is untouched in between, `BC` is dead afterward (or overwritten by `ld bc, (S)`),
/// and `S` is referenced nowhere else in the function (or is single-block scratch dead after load).
pub(super) fn promote_single_block_spills_to_bc(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
    no_bc_fns: &HashSet<String>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let is_no_bc = matches!(&kinds[start], RuleKind::Label(l) if no_bc_fns.contains(l));
        let sb_range = if let RuleKind::Label(lbl) = &kinds[start] {
            fn_sb_ranges.get(lbl).copied()
        } else {
            None
        };

        // Count all memory references (reads and writes) to each address in this function.
        let mut ref_count: HashMap<MemAddr, usize> = HashMap::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && mnemonic == "ld"
                && ops.len() == 2
            {
                for op in ops {
                    if let Some(a) = memory_address(op) {
                        *ref_count.entry(a).or_insert(0) += 1;
                    }
                }
            }
        }

        // Map line indices to replacement lines when a pair is promoted.
        let mut replace: HashMap<usize, Vec<LirLine>> = HashMap::new();
        let mut in_guarded = false;
        let mut i = start;
        while i < end {
            if matches!(kinds[i], RuleKind::EmptyOrComment) {
                let t = lines[i].annotations.region;
                if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
                    in_guarded = true;
                } else if t == Some(LirRegion::VolatileEnd) || t == Some(LirRegion::AsmEnd) {
                    in_guarded = false;
                }
                i += 1;
                continue;
            }
            if in_guarded {
                i += 1;
                continue;
            }
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[i]
                && mnemonic == "ld"
                && ops.len() == 2
                && let Some(addr) = memory_address(&ops[0])
                && ops[1].eq_ignore_ascii_case("hl")
                && in_private_ranges(addr, uchiguri_base, ranges)
                && ref_count.get(&addr.add(1)).copied().unwrap_or(0) == 0
                && addr
                    .sub_one()
                    .is_none_or(|prev| ref_count.get(&prev).copied().unwrap_or(0) == 0)
            {
                let is_sb =
                    sb_range.is_some_and(|(lo, hi)| addr_in_sb(addr, uchiguri_base, 2, lo, hi));
                let is_fn_unique = ref_count.get(&addr).copied() == Some(2);
                if is_sb || is_fn_unique {
                    // Scan forward in the same basic block for the matching `ld hl/de/bc, (addr)`
                    let mut found_read: Option<(usize, String)> = None;
                    for j in (i + 1)..end {
                        match &kinds[j] {
                            RuleKind::Label(_) | RuleKind::Directive => break,
                            RuleKind::EmptyOrComment => {
                                if lines[j].is_barrier() {
                                    break;
                                }
                            }
                            RuleKind::Inst {
                                mnemonic: m2,
                                ops: ops2,
                                ..
                            } => {
                                if m2 == "ld"
                                    && ops2.len() == 2
                                    && memory_address(&ops2[1]) == Some(addr)
                                {
                                    let dst = ops2[0].trim().to_ascii_lowercase();
                                    if matches!(dst.as_str(), "hl" | "de" | "bc") {
                                        found_read = Some((j, dst));
                                    }
                                    break;
                                }
                                if matches!(
                                    m2.as_str(),
                                    "call"
                                        | "rst"
                                        | "jp"
                                        | "jr"
                                        | "djnz"
                                        | "ret"
                                        | "reti"
                                        | "retn"
                                        | "halt"
                                        | "exx"
                                ) {
                                    break;
                                }
                                if inst_reads_writes_reg8(&kinds[j], 'b') != (false, false)
                                    || inst_reads_writes_reg8(&kinds[j], 'c') != (false, false)
                                {
                                    break;
                                }
                                if inst_touches_mem_range_sz(&kinds[j], addr, 2) {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((j, load_dst)) = found_read
                        && (load_dst == "bc" || !is_no_bc)
                        && (is_fn_unique
                            || sb_slot_dead_after_load(&kinds, &label_pos, j, end, addr, 2))
                        && (load_dst == "bc"
                            || reg_pair_dead_after(lines, start, end, j + 1, 'b', 'c'))
                    {
                        replace.insert(
                            i,
                            vec![
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::B),
                                        b::Arg::R8(crate::lir::Reg8::H),
                                    ],
                                )),
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::C),
                                        b::Arg::R8(crate::lir::Reg8::L),
                                    ],
                                )),
                            ],
                        );
                        let load_repl = match load_dst.as_str() {
                            "bc" => Vec::new(),
                            "hl" => vec![
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::H),
                                        b::Arg::R8(crate::lir::Reg8::B),
                                    ],
                                )),
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::L),
                                        b::Arg::R8(crate::lir::Reg8::C),
                                    ],
                                )),
                            ],
                            "de" => vec![
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::D),
                                        b::Arg::R8(crate::lir::Reg8::B),
                                    ],
                                )),
                                LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![
                                        b::Arg::R8(crate::lir::Reg8::E),
                                        b::Arg::R8(crate::lir::Reg8::C),
                                    ],
                                )),
                            ],
                            _ => unreachable!(),
                        };
                        replace.insert(j, load_repl);
                        changed = true;
                        i = j + 1;
                        continue;
                    }
                }
            }
            i += 1;
        }

        for (idx, line) in lines[..end].iter().enumerate().skip(start) {
            if let Some(repl) = replace.remove(&idx) {
                out.extend(repl);
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}

#[derive(Clone, Copy)]
enum StackSpillKind {
    Reg16(&'static str),
    RegA,
}

impl StackSpillKind {
    fn from_reg(op: &str) -> Option<Self> {
        if op.eq_ignore_ascii_case("hl") {
            Some(Self::Reg16("hl"))
        } else if op.eq_ignore_ascii_case("de") {
            Some(Self::Reg16("de"))
        } else if op.eq_ignore_ascii_case("bc") {
            Some(Self::Reg16("bc"))
        } else if op.eq_ignore_ascii_case("a") {
            Some(Self::RegA)
        } else {
            None
        }
    }

    fn width(self) -> u16 {
        match self {
            Self::Reg16(_) => 2,
            Self::RegA => 1,
        }
    }

    fn lo_reg8(self) -> &'static str {
        match self {
            Self::Reg16("hl") => "l",
            Self::Reg16("de") => "e",
            Self::Reg16("bc") => "c",
            _ => "a",
        }
    }

    fn push_lines(self) -> Vec<LirLine> {
        match self {
            Self::Reg16(r) => vec![LirLine::from(b::build(b::Opcode::Push, vec![b::arg(&(r))]))],
            Self::RegA => vec![LirLine::from(b::build(
                b::Opcode::Push,
                vec![b::Arg::R16(crate::lir::Reg16::AF)],
            ))],
        }
    }

    fn pop_lines(self) -> Vec<LirLine> {
        match self {
            Self::Reg16(r) => vec![LirLine::from(b::build(b::Opcode::Pop, vec![b::arg(&(r))]))],
            Self::RegA => vec![LirLine::from(b::build(
                b::Opcode::Pop,
                vec![b::Arg::R16(crate::lir::Reg16::AF)],
            ))],
        }
    }
}

/// Returns `true` if `pop af` at `load_idx` cannot observe/corrupt live CPU flags.
fn pop_af_flags_safe(kinds: &[RuleKind], start: usize) -> bool {
    let mut k = start;
    while k < kinds.len() {
        match &kinds[k] {
            RuleKind::EmptyOrComment => k += 1,
            RuleKind::Label(_) | RuleKind::Directive => return false,
            kind @ RuleKind::Inst { mnemonic, ops, .. } => {
                if reads_flags(kind)
                    || (mnemonic == "ex"
                        && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("af")))
                {
                    return false;
                }
                if clobbers_all_flags(kind) {
                    return true;
                }
                if (matches!(mnemonic.as_str(), "ret" | "reti") && ops.is_empty())
                    || (matches!(mnemonic.as_str(), "call") && ops.len() == 1)
                    || (matches!(mnemonic.as_str(), "jp" | "jr")
                        && ops.len() == 1
                        && is_bb_label(&ops[0]))
                {
                    return true;
                }
                if matches!(
                    mnemonic.as_str(),
                    "ld" | "push" | "pop" | "ex" | "nop" | "di" | "ei" | "out" | "inc" | "dec"
                ) {
                    k += 1;
                    continue;
                }
                return false;
            }
        }
    }
    false
}

/// Promotes remaining balanced, LIFO-nested single-block scratch spills (`ld (nn), hl/de/bc/a`
/// ... `ld hl/de/bc/a, (nn)`) in `fn_sb_ranges` and function-unique private locals to `push`/`pop`
/// (including 16-bit store -> 8-bit load spills via `push af`/`pop af` or `push rr`/`pop af`).
pub(super) fn promote_single_block_spills_to_stack(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let mut combined_ranges: HashMap<String, Vec<(u16, u16)>> = fn_private_ranges.clone();
    for (k, &r) in fn_sb_ranges {
        combined_ranges.entry(k.clone()).or_insert_with(|| vec![r]);
    }
    let fn_spans = partition_fn_spans(lines, &kinds, &combined_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end, _) in fn_spans {
        let sb_range = if let RuleKind::Label(lbl) = &kinds[start] {
            fn_sb_ranges.get(lbl).copied()
        } else {
            None
        };
        let priv_ranges = if let RuleKind::Label(lbl) = &kinds[start] {
            fn_private_ranges.get(lbl).map(Vec::as_slice)
        } else {
            None
        };
        if sb_range.is_none() && priv_ranges.is_none_or(|r| r.is_empty()) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut ref_count: HashMap<MemAddr, usize> = HashMap::new();
        let mut imm_taken_ranges: Vec<(u16, u16)> = Vec::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && mnemonic == "ld"
                && ops.len() == 2
            {
                for op in ops {
                    if let Some(a) = memory_address(op) {
                        *ref_count.entry(a).or_insert(0) += 1;
                    }
                }
                if let Some(pr) = priv_ranges {
                    let abs_imm = if uchiguri_base.is_none() {
                        immediate_value(&ops[1]).filter(|&imm| in_ranges(imm, pr))
                    } else {
                        uchiguri_base.and_then(|base| {
                            uchiguri_immediate(&ops[1])
                                .map(|off| base.wrapping_add(off))
                                .filter(|&imm| in_ranges(imm, pr))
                        })
                    };
                    if let Some(imm) = abs_imm {
                        for &(rlo, rhi) in pr {
                            if imm >= rlo && imm < rhi {
                                imm_taken_ranges.push((rlo, rhi));
                            }
                        }
                    }
                }
            }
        }

        let mut replace: HashMap<usize, Vec<LirLine>> = HashMap::new();
        // Partition the function into straight-line intra-block regions separated by labels/directives.
        let mut reg_start = start;
        while reg_start < end {
            if matches!(kinds[reg_start], RuleKind::Label(_) | RuleKind::Directive) {
                reg_start += 1;
                continue;
            }
            let mut reg_end = reg_start;
            while reg_end < end
                && !matches!(kinds[reg_end], RuleKind::Label(_) | RuleKind::Directive)
            {
                reg_end += 1;
            }

            #[derive(Clone)]
            struct StackCand {
                store_idx: usize,
                load_idx: usize,
                push: Vec<LirLine>,
                pop: Vec<LirLine>,
            }
            let mut cands: Vec<StackCand> = Vec::new();

            for i in reg_start..reg_end {
                let RuleKind::Inst { mnemonic, ops, .. } = &kinds[i] else {
                    continue;
                };
                if mnemonic != "ld" || ops.len() != 2 {
                    continue;
                }
                let Some(addr) = memory_address(&ops[0]) else {
                    continue;
                };
                let Some(store_kind) = StackSpillKind::from_reg(&ops[1]) else {
                    continue;
                };
                let sz = store_kind.width();
                let is_sb =
                    sb_range.is_some_and(|(lo, hi)| addr_in_sb(addr, uchiguri_base, sz, lo, hi));
                let is_priv_safe = priv_ranges.is_some_and(|pr| {
                    in_private_ranges(addr, uchiguri_base, pr)
                        && !in_private_ranges(addr, uchiguri_base, &imm_taken_ranges)
                        && addr
                            .sub_one()
                            .is_none_or(|p| ref_count.get(&p).copied().unwrap_or(0) == 0)
                });
                if !is_sb && !is_priv_safe {
                    continue;
                }

                let mut depth: isize = 0;
                let mut found: Option<(usize, StackSpillKind, bool)> = None;
                for (j, kind_j) in kinds[..reg_end].iter().enumerate().skip(i + 1) {
                    let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = kind_j
                    else {
                        continue;
                    };
                    // Abort on any branch, jump, return, or SP mutation.
                    if matches!(
                        m2.as_str(),
                        "jp" | "jr" | "djnz" | "ret" | "reti" | "retn" | "halt" | "rst"
                    ) {
                        break;
                    }
                    if m2 == "call" && ops2.len() != 1 {
                        break; // conditional call
                    }
                    if m2 == "ld" && ops2.first().is_some_and(|o| o.eq_ignore_ascii_case("sp")) {
                        break;
                    }
                    if ops2.iter().any(|o| o.eq_ignore_ascii_case("(sp)"))
                        || ((m2 == "add" || m2 == "inc" || m2 == "dec")
                            && ops2.first().is_some_and(|o| o.eq_ignore_ascii_case("sp")))
                    {
                        break;
                    }

                    if m2 == "push" {
                        depth += 1;
                        continue;
                    }
                    if m2 == "pop" {
                        depth -= 1;
                        if depth < 0 {
                            break;
                        }
                        continue;
                    }

                    if m2 == "ld" && ops2.len() == 2 {
                        if let Some(load_addr) = memory_address(&ops2[1])
                            && mem_ranges_overlap(load_addr, reg_byte_width(&ops2[0]), addr, sz)
                        {
                            if depth == 0
                                && let Some(lk) = StackSpillKind::from_reg(&ops2[0])
                            {
                                if load_addr == addr && lk.width() == sz {
                                    found = Some((j, lk, false));
                                } else if sz == 2
                                    && matches!(lk, StackSpillKind::RegA)
                                    && (load_addr == addr || load_addr == addr.add(1))
                                {
                                    found = Some((j, lk, load_addr == addr.add(1)));
                                }
                            }
                            break;
                        }
                        if let Some(st_addr) = memory_address(&ops2[0])
                            && mem_ranges_overlap(st_addr, reg_byte_width(&ops2[1]), addr, sz)
                        {
                            break;
                        }
                    }
                }

                let Some((load_idx, load_kind, is_hi_byte)) = found else {
                    continue;
                };

                let is_fn_unique = is_priv_safe
                    && if is_hi_byte {
                        ref_count.get(&addr).copied() == Some(1)
                            && ref_count.get(&addr.add(1)).copied() == Some(1)
                    } else {
                        ref_count.get(&addr).copied() == Some(2)
                            && (sz == 1 || ref_count.get(&addr.add(1)).copied().unwrap_or(0) == 0)
                    };
                if !is_sb && !is_fn_unique {
                    continue;
                }

                // Verify `[addr, addr + sz)` is not read again after `load_idx` before overwrite or BB end.
                if is_sb && !sb_slot_dead_after_load(&kinds, &label_pos, load_idx, end, addr, sz) {
                    continue;
                }

                if matches!(load_kind, StackSpillKind::RegA)
                    && !pop_af_flags_safe(&kinds[..reg_end], load_idx + 1)
                {
                    continue;
                }

                let (push_lines, pop_lines) =
                    if sz == 2 && matches!(load_kind, StackSpillKind::RegA) {
                        if is_hi_byte {
                            (
                                store_kind.push_lines(),
                                vec![LirLine::from(b::build(
                                    b::Opcode::Pop,
                                    vec![b::Arg::R16(crate::lir::Reg16::AF)],
                                ))],
                            )
                        } else {
                            if !reg_a_dead_after(&kinds[..reg_end], &label_pos, i + 1) {
                                continue;
                            }
                            (
                                vec![
                                    LirLine::from(b::build(
                                        b::Opcode::Ld,
                                        vec![
                                            b::Arg::R8(crate::lir::Reg8::A),
                                            b::arg(&(store_kind.lo_reg8())),
                                        ],
                                    )),
                                    LirLine::from(b::build(
                                        b::Opcode::Push,
                                        vec![b::Arg::R16(crate::lir::Reg16::AF)],
                                    )),
                                ],
                                vec![LirLine::from(b::build(
                                    b::Opcode::Pop,
                                    vec![b::Arg::R16(crate::lir::Reg16::AF)],
                                ))],
                            )
                        }
                    } else {
                        (store_kind.push_lines(), load_kind.pop_lines())
                    };

                cands.push(StackCand {
                    store_idx: i,
                    load_idx,
                    push: push_lines,
                    pop: pop_lines,
                });
            }

            // Select a maximal strictly LIFO-nested / disjoint subset (innermost first).
            cands.sort_by_key(|c| (c.load_idx - c.store_idx, c.store_idx));
            let mut chosen: Vec<(usize, usize)> = Vec::new();
            for c in cands {
                let compatible = chosen.iter().all(|&(cs, cl)| {
                    c.load_idx < cs
                        || cl < c.store_idx
                        || (cs < c.store_idx && c.load_idx < cl)
                        || (c.store_idx < cs && cl < c.load_idx)
                });
                if compatible {
                    chosen.push((c.store_idx, c.load_idx));
                    replace.insert(c.store_idx, c.push);
                    replace.insert(c.load_idx, c.pop);
                    changed = true;
                }
            }

            reg_start = reg_end;
        }

        for (idx, line) in lines[..end].iter().enumerate().skip(start) {
            if let Some(repl) = replace.remove(&idx) {
                out.extend(repl);
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}

/// Forward store-to-store copy coalescing for single-block scratch spills (#67-4):
///
/// Rewrites:
/// ```asm
///     ld (S1), a          ; S1 is a single-block scratch slot
///     ...                 ; straight-line, does not touch S1 or S2 (and no aliasing write)
///     ld a, (S1)          ; last read of S1
///     ld (S2), a
/// ```
/// Hoists `ld b, 0x00` and replaces `ld h, 0` / `ld d, 0` with `ld h, b` / `ld d, b` (1 B, 4 T
/// vs 2 B, 7 T) when `B` is completely untouched and at least 3 zero-high-byte loads appear in a
/// function (or straight-line span) whose `BC` is already clobbered (`!no_bc_fns`) (#194).
pub(super) fn hoist_zero_reg_b(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);
    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len() + 16);

    let inst_touches_b = |kind: &RuleKind| -> bool {
        match kind {
            RuleKind::Inst {
                mnemonic,
                ops,
                inst,
            } => {
                if matches!(inst, LirInst::Raw(_)) {
                    return true;
                }
                if matches!(
                    mnemonic.as_str(),
                    "djnz"
                        | "ldir"
                        | "lddr"
                        | "ldi"
                        | "ldd"
                        | "cpir"
                        | "cpdr"
                        | "cpi"
                        | "cpd"
                        | "inir"
                        | "indr"
                        | "ini"
                        | "ind"
                        | "otir"
                        | "otdr"
                        | "outi"
                        | "outd"
                        | "exx"
                        | "reti"
                        | "retn"
                        | "rst"
                        | "di"
                        | "ei"
                ) {
                    return true;
                }
                if matches!(mnemonic.as_str(), "in" | "out")
                    && ops.iter().any(|op| op.trim().eq_ignore_ascii_case("(c)"))
                {
                    return true;
                }
                ops.iter().any(|op| {
                    let t = op.trim();
                    t.eq_ignore_ascii_case("b")
                        || t.eq_ignore_ascii_case("bc")
                        || t.eq_ignore_ascii_case("(bc)")
                })
            }
            RuleKind::Directive => true,
            _ => false,
        }
    };

    let zero_hi_reg = |kind: &RuleKind| -> Option<crate::lir::Reg8> {
        if let RuleKind::Inst { mnemonic, ops, .. } = kind
            && mnemonic == "ld"
            && ops.len() == 2
            && is_zero_imm(&ops[1])
        {
            match ops[0].trim() {
                "h" => Some(crate::lir::Reg8::H),
                "d" => Some(crate::lir::Reg8::D),
                _ => None,
            }
        } else {
            None
        }
    };

    let ld_b_0 = || {
        LirLine::from(b::build(
            b::Opcode::Ld,
            vec![b::r8(crate::lir::Reg8::B), b::imm(0)],
        ))
    };
    let ld_r_b = |r: crate::lir::Reg8| {
        LirLine::from(b::build(
            b::Opcode::Ld,
            vec![b::r8(r), b::r8(crate::lir::Reg8::B)],
        ))
    };

    for (start, end, range_opt) in fn_spans {
        let fn_lbl = match &kinds[start] {
            RuleKind::Label(l) => Some(l.as_str()),
            _ => None,
        };
        let eligible_fn = fn_lbl.is_some_and(|l| {
            range_opt.is_some()
                && !no_bc_fns.contains(l)
                && !l.starts_with("__aun_")
                && !l.contains("_disp_")
                && !l.contains("_vtbl_")
        });
        if !eligible_fn {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Case A: whole-function hoist when B is never touched and every call preserves BC.
        let mut any_touches_b = false;
        let mut any_clobber_call = false;
        let mut zero_hi_count = 0usize;
        for kind in &kinds[start + 1..end] {
            if inst_touches_b(kind) {
                any_touches_b = true;
            }
            if let RuleKind::Inst { mnemonic, ops, .. } = kind {
                if mnemonic == "call" {
                    let target = ops.last().map(|s| s.trim()).unwrap_or("");
                    if !no_bc_fns.contains(target) {
                        any_clobber_call = true;
                    }
                } else if mnemonic == "jp" && ops.first().is_some_and(|o| o.trim().starts_with('('))
                {
                    any_clobber_call = true;
                }
            }
            if zero_hi_reg(kind).is_some() {
                zero_hi_count += 1;
            }
        }

        if any_touches_b {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        if !any_clobber_call && zero_hi_count >= 3 {
            out.push(lines[start].clone());
            out.push(ld_b_0());
            for i in start + 1..end {
                if let Some(r) = zero_hi_reg(&kinds[i]) {
                    out.push(ld_r_b(r));
                } else {
                    out.push(lines[i].clone());
                }
            }
            continue;
        }

        // Case B: per-straight-line-span hoist between labels, calls, and branches.
        let mut i = start;
        while i < end {
            if !matches!(kinds[i], RuleKind::Inst { .. }) {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            let span_start = i;
            let mut span_touches_b = false;
            let mut first_zero: Option<usize> = None;
            let mut span_zeros = 0usize;
            while i < end {
                match &kinds[i] {
                    RuleKind::Inst { mnemonic, .. } => {
                        let is_cf = matches!(
                            mnemonic.as_str(),
                            "call" | "jp" | "jr" | "ret" | "reti" | "retn" | "djnz" | "rst"
                        );
                        if is_cf {
                            break;
                        }
                        if inst_touches_b(&kinds[i]) {
                            span_touches_b = true;
                        }
                        if zero_hi_reg(&kinds[i]).is_some() {
                            if first_zero.is_none() {
                                first_zero = Some(i);
                            }
                            span_zeros += 1;
                        }
                        i += 1;
                    }
                    RuleKind::EmptyOrComment => {
                        i += 1;
                    }
                    _ => break,
                }
            }
            let span_end = i;
            if !span_touches_b
                && span_zeros >= 3
                && let Some(fz) = first_zero
            {
                for j in span_start..span_end {
                    if j == fz {
                        out.push(ld_b_0());
                    }
                    if let Some(r) = zero_hi_reg(&kinds[j]) {
                        out.push(ld_r_b(r));
                    } else {
                        out.push(lines[j].clone());
                    }
                }
            } else {
                out.extend_from_slice(&lines[span_start..span_end]);
            }
            if i < end && matches!(kinds[i], RuleKind::Inst { .. }) {
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }
    out
}

/// Promotes 1-byte private scratch spills (e.g. call-free leaf-loop accumulators like `mask`)
/// into completely free `L` / `H` registers (#592).
///
/// Only runs on call-free leaf functions whose `ret` annotations confirm `H`/`L` are not live
/// return registers, and where EVERY use of `HL` in the function is a straight-line
/// `ld hl, <priv_addr>` + `(hl)` 8-bit op sequence on promoted 1-byte private slots.
pub(super) fn promote_leaf_u8_spills_to_hl(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> (LineBuffer, bool) {
    use crate::lir::{ControlFlow, LirInst, LirItem, Reg8, Reg16, RegSet};
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);
    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    let rewrite_hl_ind_op = |kind: &RuleKind, reg: Reg8| -> Option<LirLine> {
        let RuleKind::Inst { mnemonic, ops, .. } = kind else {
            return None;
        };
        let is_hl_ind = |op: &Operand| op.trim().eq_ignore_ascii_case("(hl)");
        let is_reg8_non_hl = |op: &Operand| -> Option<Reg8> {
            match op.trim().to_ascii_lowercase().as_str() {
                "a" => Some(Reg8::A),
                "b" => Some(Reg8::B),
                "c" => Some(Reg8::C),
                "d" => Some(Reg8::D),
                "e" => Some(Reg8::E),
                _ => None,
            }
        };
        match (mnemonic.as_str(), ops.as_slice()) {
            ("ld", [dst, src]) if is_hl_ind(src) => {
                let d = is_reg8_non_hl(dst)?;
                Some(LirLine::from(b::build(
                    b::Opcode::Ld,
                    vec![b::r8(d), b::r8(reg)],
                )))
            }
            ("ld", [dst, src]) if is_hl_ind(dst) => {
                if let Some(s) = is_reg8_non_hl(src) {
                    Some(LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![b::r8(reg), b::r8(s)],
                    )))
                } else {
                    immediate_value(src).map(|imm| {
                        LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![b::r8(reg), b::imm(imm & 0xFF)],
                        ))
                    })
                }
            }
            ("inc", [op]) if is_hl_ind(op) => {
                Some(LirLine::from(b::build(b::Opcode::Inc, vec![b::r8(reg)])))
            }
            ("dec", [op]) if is_hl_ind(op) => {
                Some(LirLine::from(b::build(b::Opcode::Dec, vec![b::r8(reg)])))
            }
            ("add", [a, src]) if a.trim().eq_ignore_ascii_case("a") && is_hl_ind(src) => Some(
                LirLine::from(b::build(b::Opcode::Add, vec![b::r8(Reg8::A), b::r8(reg)])),
            ),
            ("adc", [a, src]) if a.trim().eq_ignore_ascii_case("a") && is_hl_ind(src) => Some(
                LirLine::from(b::build(b::Opcode::Adc, vec![b::r8(Reg8::A), b::r8(reg)])),
            ),
            ("sbc", [a, src]) if a.trim().eq_ignore_ascii_case("a") && is_hl_ind(src) => Some(
                LirLine::from(b::build(b::Opcode::Sbc, vec![b::r8(Reg8::A), b::r8(reg)])),
            ),
            ("sub", [src]) if is_hl_ind(src) => {
                Some(LirLine::from(b::build(b::Opcode::Sub, vec![b::r8(reg)])))
            }
            ("and", [src]) if is_hl_ind(src) => {
                Some(LirLine::from(b::build(b::Opcode::And, vec![b::r8(reg)])))
            }
            ("xor", [src]) if is_hl_ind(src) => {
                Some(LirLine::from(b::build(b::Opcode::Xor, vec![b::r8(reg)])))
            }
            ("or", [src]) if is_hl_ind(src) => {
                Some(LirLine::from(b::build(b::Opcode::Or, vec![b::r8(reg)])))
            }
            ("cp", [src]) if is_hl_ind(src) => {
                Some(LirLine::from(b::build(b::Opcode::Cp, vec![b::r8(reg)])))
            }
            ("bit" | "set" | "res", [bit_op, dst]) if is_hl_ind(dst) => {
                let bit = immediate_value(bit_op)?;
                let opc = match mnemonic.as_str() {
                    "bit" => b::Opcode::Bit,
                    "set" => b::Opcode::Set,
                    _ => b::Opcode::Res,
                };
                Some(LirLine::from(b::build(opc, vec![b::imm(bit), b::r8(reg)])))
            }
            _ => None,
        }
    };

    for (start, end, range_opt) in fn_spans {
        let Some(priv_ranges) = range_opt else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let eligible_fn = matches!(
            &kinds[start],
            RuleKind::Label(l)
                if !l.starts_with("__aun_") && !l.contains("_disp_") && !l.contains("_vtbl_")
        );
        if !eligible_fn {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let hl_mask = RegSet::r16(Reg16::HL);
        let mut fn_ok = true;
        let mut cur_hl_priv: Option<MemAddr> = None;
        let mut hl_loads: HashMap<usize, MemAddr> = HashMap::new();
        let mut hl_ind_ops: HashMap<usize, MemAddr> = HashMap::new();
        let mut direct_u8_ops: HashMap<usize, (MemAddr, bool)> = HashMap::new(); // (addr, is_store)
        let mut cand_addrs: std::collections::BTreeSet<MemAddr> = std::collections::BTreeSet::new();
        let mut bad_addrs: HashSet<MemAddr> = HashSet::new();

        let mut in_vol = false;
        for i in (start + 1)..end {
            match lines[i].annotations.region {
                Some(LirRegion::AsmBegin | LirRegion::AsmEnd) => {
                    fn_ok = false;
                    break;
                }
                Some(LirRegion::VolatileBegin) => {
                    in_vol = true;
                    continue;
                }
                Some(LirRegion::VolatileEnd) => {
                    in_vol = false;
                    continue;
                }
                _ => {}
            }
            match &kinds[i] {
                RuleKind::EmptyOrComment => {}
                RuleKind::Label(_) => {
                    cur_hl_priv = None;
                }
                RuleKind::Directive => {
                    fn_ok = false;
                    break;
                }
                RuleKind::Inst { inst, .. } if in_vol => {
                    let eff = inst.effects();
                    if eff.reads.intersects(hl_mask) || eff.writes.intersects(hl_mask) {
                        fn_ok = false;
                        break;
                    }
                    cur_hl_priv = None;
                }
                RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } => {
                    if matches!(inst, LirInst::Raw(_))
                        || matches!(
                            mnemonic.as_str(),
                            "call" | "rst" | "reti" | "retn" | "halt" | "exx"
                        )
                    {
                        fn_ok = false;
                        break;
                    }
                    let eff = inst.effects();
                    if matches!(
                        eff.flow,
                        ControlFlow::Unknown | ControlFlow::Indirect { .. }
                    ) {
                        fn_ok = false;
                        break;
                    }
                    if mnemonic == "ret" {
                        let hl_live =
                            lines[i].annotations.live.as_ref().is_none_or(|regs| {
                                regs.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                            });
                        if hl_live {
                            fn_ok = false;
                            break;
                        }
                        if ops.is_empty() {
                            cur_hl_priv = None;
                        }
                        continue;
                    }
                    // Check `ld hl, <priv_addr>` immediate load.
                    if let LirItem::Inst(LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val,
                    }) = &lines[i].item
                    {
                        if let Some(addr) = super::view::expression_address(val)
                            && in_private_ranges(addr, uchiguri_base, priv_ranges)
                        {
                            hl_loads.insert(i, addr);
                            cand_addrs.insert(addr);
                            cur_hl_priv = Some(addr);
                            continue;
                        }
                        fn_ok = false;
                        break;
                    }
                    // Any other immediate taking a private address marks it non-promotable.
                    if let LirItem::Inst(LirInst::Ld16Imm { val, .. }) = &lines[i].item
                        && let Some(addr) = super::view::expression_address(val)
                    {
                        bad_addrs.insert(addr);
                    }
                    if eff.reads.intersects(hl_mask) || eff.writes.intersects(hl_mask) {
                        if let Some(addr) = cur_hl_priv
                            && !eff.writes.intersects(hl_mask)
                            && rewrite_hl_ind_op(&kinds[i], Reg8::L).is_some()
                        {
                            hl_ind_ops.insert(i, addr);
                            continue;
                        }
                        fn_ok = false;
                        break;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                        cur_hl_priv = None;
                        continue;
                    }
                    // Direct 1-byte load/store `ld (addr), a` or `ld a, (addr)`.
                    if mnemonic == "ld" && ops.len() == 2 {
                        if ops[1].trim().eq_ignore_ascii_case("a")
                            && let Some(addr) = memory_address(&ops[0])
                            && in_private_ranges(addr, uchiguri_base, priv_ranges)
                        {
                            direct_u8_ops.insert(i, (addr, true));
                            cand_addrs.insert(addr);
                            continue;
                        }
                        if ops[0].trim().eq_ignore_ascii_case("a")
                            && let Some(addr) = memory_address(&ops[1])
                            && in_private_ranges(addr, uchiguri_base, priv_ranges)
                        {
                            direct_u8_ops.insert(i, (addr, false));
                            cand_addrs.insert(addr);
                            continue;
                        }
                    }
                    // Any other memory access overlapping a candidate invalidates that candidate.
                    for (other_addr, size, _) in fixed_memory_accesses(&kinds[i]) {
                        let w = match size {
                            crate::lir::MemorySize::Bytes(b) => b,
                            _ => 2,
                        };
                        for &ca in &cand_addrs {
                            if mem_ranges_overlap(other_addr, w, ca, 1) {
                                bad_addrs.insert(ca);
                            }
                        }
                    }
                }
            }
        }

        if !fn_ok || cand_addrs.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        // Re-check earlier memory accesses against candidates discovered later.
        for (i, kind) in kinds.iter().enumerate().take(end).skip(start + 1) {
            if hl_loads.contains_key(&i)
                || hl_ind_ops.contains_key(&i)
                || direct_u8_ops.contains_key(&i)
            {
                continue;
            }
            for (other_addr, size, _) in fixed_memory_accesses(kind) {
                let w = match size {
                    crate::lir::MemorySize::Bytes(b) => b,
                    _ => 2,
                };
                for &ca in &cand_addrs {
                    if mem_ranges_overlap(other_addr, w, ca, 1) {
                        bad_addrs.insert(ca);
                    }
                }
            }
        }

        let valid_cands: Vec<MemAddr> = cand_addrs
            .into_iter()
            .filter(|a| !bad_addrs.contains(a))
            .filter(|a| {
                let uses = hl_ind_ops.values().filter(|&&x| x == *a).count()
                    + direct_u8_ops
                        .keys()
                        .filter(|k| direct_u8_ops[k].0 == *a)
                        .count();
                uses >= 2
            })
            .collect();

        // All `hl_loads` in this function must belong to promoted slots so `H`/`L` are 100% free.
        let hl_used_addrs: std::collections::BTreeSet<MemAddr> =
            hl_loads.values().copied().collect();
        if hl_used_addrs.len() > 2 || !hl_used_addrs.iter().all(|a| valid_cands.contains(a)) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let mut promoted: HashMap<MemAddr, Reg8> = HashMap::new();
        let regs = [Reg8::L, Reg8::H];
        let mut next_r = 0usize;
        for &a in &hl_used_addrs {
            promoted.insert(a, regs[next_r]);
            next_r += 1;
        }
        for &a in &valid_cands {
            if next_r >= regs.len() {
                break;
            }
            if let std::collections::hash_map::Entry::Vacant(e) = promoted.entry(a) {
                e.insert(regs[next_r]);
                next_r += 1;
            }
        }
        if promoted.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        changed = true;
        out.push(lines[start].clone());
        for i in (start + 1)..end {
            if let Some(&addr) = hl_loads.get(&i)
                && promoted.contains_key(&addr)
            {
                continue;
            }
            if let Some(&addr) = hl_ind_ops.get(&i)
                && let Some(&reg) = promoted.get(&addr)
            {
                out.push(rewrite_hl_ind_op(&kinds[i], reg).unwrap());
                continue;
            }
            if let Some(&(addr, is_store)) = direct_u8_ops.get(&i)
                && let Some(&reg) = promoted.get(&addr)
            {
                if is_store {
                    out.push(LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![b::r8(reg), b::r8(Reg8::A)],
                    )));
                } else {
                    out.push(LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![b::r8(Reg8::A), b::r8(reg)],
                    )));
                }
                continue;
            }
            out.push(lines[i].clone());
        }
    }
    (out, changed)
}

/// Hoists loop-invariant `ld de, <imm>` preceding `add ix, de` / `add iy, de` into the loop
/// preheader when `DE` is never otherwise read/written inside the loop and is dead on all loop
/// exits (#592).
pub(super) fn hoist_loop_invariant_ix_iy_stride_de(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    use crate::lir::{ControlFlow, LirInst, LirItem, Reg8, Reg16, RegSet, SymExpr};
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);
    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len() + 8);
    let de_mask = RegSet::r16(Reg16::DE);

    for (start, end, _) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (i, kind) in kinds[start..end].iter().enumerate() {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), start + i);
            }
        }
        // Collect all branch/jump edges `(src_idx, target_idx)` within this function.
        let mut edges: Vec<(usize, Option<usize>)> = Vec::new();
        for (i, kind) in kinds.iter().enumerate().take(end).skip(start + 1) {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && matches!(mnemonic.as_str(), "djnz" | "jr" | "jp")
                && let Some(tgt) = ops.last()
                && !tgt.trim().starts_with('(')
            {
                edges.push((i, label_pos.get(tgt.trim()).copied()));
            }
        }

        let mut insert_before: HashMap<usize, u16> = HashMap::new();
        let mut delete_indices: HashSet<usize> = HashSet::new();
        let mut claimed_ranges: Vec<(usize, usize)> = Vec::new();

        for &(be, tgt_opt) in &edges {
            let Some(hdr) = tgt_opt else { continue };
            if !(start < hdr && hdr < be) {
                continue;
            }
            if claimed_ranges.iter().any(|&(a, b)| hdr <= b && a <= be) {
                continue;
            }
            // Verify fallthrough entry into `hdr` (previous real instruction is not unconditional transfer).
            let mut prev = hdr;
            let mut prev_ok = false;
            while prev > start {
                prev -= 1;
                match &kinds[prev] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) => {
                        prev_ok = true;
                        break;
                    }
                    RuleKind::Directive => break,
                    RuleKind::Inst { mnemonic, ops, .. } => {
                        let uncond = (matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1)
                            || (matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt")
                                && ops.is_empty());
                        prev_ok = !uncond;
                        break;
                    }
                }
            }
            if !prev_ok {
                continue;
            }
            // No external branch/jump may enter `hdr..=be`.
            let external_entry = edges.iter().any(|&(src, tgt)| {
                (src < hdr || src > be) && tgt.is_some_and(|t| t >= hdr && t <= be)
            });
            if external_entry {
                continue;
            }

            // Find `ld de, <imm>` immediately followed by `add ix, de` / `add iy, de`, and verify
            // no other instruction in `hdr..=be` touches `D`/`E`/`DE`.
            let mut stride_val: Option<u16> = None;
            let mut stride_loads: Vec<usize> = Vec::new();
            let mut add_idx_sites: HashSet<usize> = HashSet::new();
            let mut loop_ok = true;
            for i in (hdr + 1)..=be {
                let is_vol_region = matches!(
                    lines[i].item,
                    LirItem::Region(
                        crate::lir::LirRegion::VolatileBegin | crate::lir::LirRegion::VolatileEnd
                    )
                );
                if lines[i].is_barrier() && !is_vol_region {
                    loop_ok = false;
                    break;
                }
                match &kinds[i] {
                    RuleKind::EmptyOrComment | RuleKind::Label(_) => {}
                    RuleKind::Directive => {
                        loop_ok = false;
                        break;
                    }
                    RuleKind::Inst {
                        mnemonic,
                        ops: _,
                        inst,
                    } => {
                        if matches!(inst, LirInst::Raw(_))
                            || matches!(mnemonic.as_str(), "call" | "rst" | "reti" | "retn" | "exx")
                        {
                            loop_ok = false;
                            break;
                        }
                        if let LirItem::Inst(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val: SymExpr::Addr(k),
                        }) = &lines[i].item
                        {
                            // Check next non-comment line is `add ix, de` or `add iy, de`.
                            let mut nxt = i + 1;
                            while nxt <= be && matches!(kinds[nxt], RuleKind::EmptyOrComment) {
                                nxt += 1;
                            }
                            let next_is_idx_add = nxt <= be
                                && matches!(
                                    &kinds[nxt],
                                    RuleKind::Inst { mnemonic: nm, ops: nops, .. }
                                        if nm == "add"
                                            && nops.len() == 2
                                            && (nops[0].trim().eq_ignore_ascii_case("ix")
                                                || nops[0].trim().eq_ignore_ascii_case("iy")
                                                || nops[0].trim().eq_ignore_ascii_case("hl"))
                                            && nops[1].trim().eq_ignore_ascii_case("de")
                                );
                            if !next_is_idx_add || stride_val.is_some_and(|prev_k| prev_k != *k) {
                                loop_ok = false;
                                break;
                            }
                            stride_val = Some(*k);
                            stride_loads.push(i);
                            add_idx_sites.insert(nxt);
                            continue;
                        }
                        if add_idx_sites.contains(&i) {
                            continue;
                        }
                        let eff = inst.effects();
                        if eff.reads.intersects(de_mask)
                            || eff.writes.intersects(de_mask)
                            || matches!(
                                eff.flow,
                                ControlFlow::Unknown | ControlFlow::Indirect { .. }
                            )
                        {
                            loop_ok = false;
                            break;
                        }
                    }
                }
            }
            let Some(k) = stride_val else { continue };
            if !loop_ok || stride_loads.is_empty() {
                continue;
            }
            // Skip outer loops containing an inner `djnz` so `continue_hl_across_djnz_loops`
            // can still see `ld de, <stride>; add hl, de` directly after the inner loop (#690).
            if ((hdr + 1)..be).any(|idx| {
                matches!(
                    &kinds[idx],
                    RuleKind::Inst {
                        inst: LirInst::Djnz(_),
                        ..
                    }
                )
            }) {
                continue;
            }

            // #870: If `stride_loads[0]` executes unconditionally on every iteration before any
            // loop exit (no branch/jump/ret between `hdr` and `stride_loads[0]`), then every path
            // entering `hdr` already sets `DE = k` before exiting the loop. Hoisting `ld de, k`
            // right before `hdr` leaves `DE` identical on every exit path, even when a `call` or
            // `ex de, hl` follows the loop.
            let first_load = stride_loads[0];
            let load_dominates_exits = !((hdr + 1)..first_load).any(|idx| {
                matches!(
                    &kinds[idx],
                    RuleKind::Inst { mnemonic, .. }
                        if matches!(
                            mnemonic.as_str(),
                            "jp" | "jr" | "djnz" | "ret" | "reti" | "retn" | "halt"
                        )
                )
            });

            // Collect all exit points from `hdr..=be` and verify `DE` is dead on every exit path
            // (only needed when an early exit before `first_load` could bypass `ld de, k`).
            let mut exit_starts: Vec<usize> = Vec::new();
            let mut exit_ok = true;
            if !load_dominates_exits {
                if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[be] {
                    let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1;
                    if !is_uncond && be + 1 < end {
                        exit_starts.push(be + 1);
                    }
                }
                for &(src, tgt) in &edges {
                    if src >= hdr && src <= be {
                        match tgt {
                            Some(t) if t < hdr || t > be => exit_starts.push(t),
                            Some(_) => {}
                            None => {
                                exit_ok = false;
                                break;
                            }
                        }
                    }
                }
                if !exit_ok {
                    continue;
                }
                // Also check any `ret` inside `hdr..=be` has `DE` dead.
                for i in (hdr + 1)..=be {
                    if let RuleKind::Inst { mnemonic, .. } = &kinds[i]
                        && mnemonic == "ret"
                        && lines[i]
                            .annotations
                            .live
                            .as_ref()
                            .is_none_or(|regs| regs.iter().any(|r| matches!(r, Reg8::D | Reg8::E)))
                    {
                        exit_ok = false;
                        break;
                    }
                }
                if !exit_ok {
                    continue;
                }

                // Forward worklist verifying `DE` is dead (overwritten or reaches `ret`) from `exit_starts`.
                let mut visited: HashSet<usize> = HashSet::new();
                let mut work = exit_starts;
                while let Some(mut cur) = work.pop() {
                    while cur < end {
                        if !visited.insert(cur) {
                            break;
                        }
                        let is_vol_region = matches!(
                            lines[cur].item,
                            LirItem::Region(
                                crate::lir::LirRegion::VolatileBegin
                                    | crate::lir::LirRegion::VolatileEnd
                            )
                        );
                        if visited.len() > 256 || (lines[cur].is_barrier() && !is_vol_region) {
                            exit_ok = false;
                            break;
                        }
                        match &kinds[cur] {
                            RuleKind::EmptyOrComment | RuleKind::Label(_) => {
                                cur += 1;
                            }
                            RuleKind::Directive => {
                                exit_ok = false;
                                break;
                            }
                            RuleKind::Inst {
                                mnemonic,
                                ops,
                                inst,
                            } => {
                                if matches!(inst, LirInst::Raw(_))
                                    || matches!(
                                        mnemonic.as_str(),
                                        "call" | "rst" | "reti" | "retn" | "exx"
                                    )
                                {
                                    exit_ok = false;
                                    break;
                                }
                                if mnemonic == "ret" {
                                    if lines[cur].annotations.live.as_ref().is_none_or(|regs| {
                                        regs.iter().any(|r| matches!(r, Reg8::D | Reg8::E))
                                    }) {
                                        exit_ok = false;
                                        break;
                                    }
                                    if ops.is_empty() {
                                        break;
                                    }
                                    cur += 1;
                                    continue;
                                }
                                let eff = inst.effects();
                                if eff.reads.intersects(de_mask) {
                                    exit_ok = false;
                                    break;
                                }
                                if eff.writes.contains(de_mask) {
                                    // Both D and E overwritten before read -> dead on this path.
                                    break;
                                }
                                if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz") {
                                    if let Some(tgt) = ops.last()
                                        && let Some(&tp) = label_pos.get(tgt.trim())
                                    {
                                        work.push(tp);
                                        let is_uncond = matches!(mnemonic.as_str(), "jp" | "jr")
                                            && ops.len() == 1;
                                        if is_uncond {
                                            break;
                                        }
                                        cur += 1;
                                        continue;
                                    }
                                    exit_ok = false;
                                    break;
                                }
                                cur += 1;
                            }
                        }
                    }
                    if !exit_ok {
                        break;
                    }
                }
            }
            if !exit_ok {
                continue;
            }

            insert_before.insert(hdr, k);
            for idx in stride_loads {
                delete_indices.insert(idx);
            }
            claimed_ranges.push((hdr, be));
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if let Some(&k) = insert_before.get(&i) {
                out.push(LirLine::from(b::build(
                    b::Opcode::Ld,
                    vec![b::r16(Reg16::DE), b::imm(k)],
                )));
            }
            if delete_indices.contains(&i) {
                continue;
            }
            out.push(line.clone());
        }
    }
    out
}

#[cfg(test)]
mod memory_effect_tests {
    use super::*;
    use crate::lir::{Reg16, SymExpr};

    #[test]
    fn fixed_memory_queries_take_word_widths_from_shared_effects() {
        for pair in [
            Reg16::BC,
            Reg16::DE,
            Reg16::HL,
            Reg16::IX,
            Reg16::IY,
            Reg16::SP,
        ] {
            for inst in [
                LirInst::St16Mem {
                    addr: SymExpr::Addr(0xffff),
                    src: pair,
                },
                LirInst::Ld16Mem {
                    dst: pair,
                    addr: SymExpr::Addr(0xffff),
                },
            ] {
                let kind = rule_view(&LirLine::from(inst));
                assert!(inst_touches_mem_range_sz(&kind, MemAddr::Fixed(0), 1));
                assert!(!inst_touches_mem_range_sz(&kind, MemAddr::Fixed(1), 1));
            }
        }
    }
}
