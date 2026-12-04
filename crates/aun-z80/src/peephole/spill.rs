use crate::lir::builder as b;
use super::*;

fn reg_byte_width(op: &Operand) -> u16 {
    if matches!(op.value, OperandValue::Reg16(_)) { 2 } else { 1 }
}

fn mem_ranges_overlap(a0: MemAddr, w0: u16, a1: MemAddr, w1: u16) -> bool {
    use crate::lir::{MemoryAccess, MemoryAddress, MemoryKind, MemorySize, SymExpr};
    let (x,y)=match (a0,a1) {
        (MemAddr::Fixed(x),MemAddr::Fixed(y)) | (MemAddr::Uchiguri(x),MemAddr::Uchiguri(y)) => (x,y),
        _=>return false,
    };
    let (x,y)=(SymExpr::Addr(x),SymExpr::Addr(y));
    MemoryAccess { address:MemoryAddress::Fixed(&x),size:MemorySize::Bytes(w0),kind:MemoryKind::Read }
        .may_overlap(MemoryAccess { address:MemoryAddress::Fixed(&y),size:MemorySize::Bytes(w1),kind:MemoryKind::Read })
}

fn inst_touches_mem_range_sz(kind: &RuleKind, addr: MemAddr, sz: u16) -> bool {
    fixed_memory_accesses(kind).any(|(other,size,_)|match size {
        crate::lir::MemorySize::Bytes(width)=>mem_ranges_overlap(other,width,addr,sz),
        _=>true,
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
                ops: kops, .. } => {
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
pub(super) fn promote_single_block_spills_to_de(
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
    let fn_spans = partition_fn_spans(&kinds, &combined_ranges);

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
        let mut span_label_refs: HashMap<String, (usize, usize)> = HashMap::new();
        for (idx, kind) in kinds[start..end].iter().enumerate() {
            let abs_idx = start + idx;
            if let RuleKind::Inst { mnemonic, ops, .. } = kind {
                if mnemonic == "ld" && ops.len() == 2 {
                    for op in ops {
                        if let Some(a) = memory_address(op) {
                            *ref_count.entry(a).or_insert(0) += 1;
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
                }
            }
        }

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
                let is_priv8_unique = priv_ranges.is_some_and(|r| {
                    in_private_ranges(addr, uchiguri_base, r)
                        && ref_count.get(&addr).copied() == Some(2)
                        && addr
                            .sub_one()
                            .is_none_or(|p| ref_count.get(&p).copied().unwrap_or(0) == 0)
                });
                if ops[1].eq_ignore_ascii_case("hl") && (is_sb16 || is_priv16_unique) {
                    let mut found_16: Option<(usize, String)> = None;
                    let mut crossed_syn: Vec<String> = Vec::new();
                    for j in (i + 1)..end {
                        match &kinds[j] {
                            RuleKind::EmptyOrComment => {
                                if lines[j].is_barrier() {
                                    break;
                                }
                            }
                            RuleKind::Label(lbl) => {
                                if is_bb_label(lbl)
                                    || span_label_refs
                                        .get(lbl)
                                        .is_some_and(|&(mn, _)| mn <= i)
                                {
                                    break;
                                }
                                crossed_syn.push(lbl.clone());
                            }
                            RuleKind::Directive => break,
                            RuleKind::Inst {
                                mnemonic: m2,
                                ops: ops2, .. } => {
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
                                    "call" | "rst" | "jp" | "jr" | "djnz" | "ret" | "reti"
                                        | "retn" | "halt" | "exx"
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
                                if untouched
                                    && reg8_dead_after(lines, start, end, load_idx + 1, r)
                                {
                                    replace.insert(i, vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(r)), b::arg(&(src_hl))]))]);
                                    replace.insert(load_idx, vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::A), b::arg(&(r))]))]);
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
                                vec![LirLine::from(b::build(b::Opcode::Ex, vec![b::Arg::R16(crate::lir::Reg16::DE), b::Arg::R16(crate::lir::Reg16::HL)]))]
                            } else {
                                vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::D), b::Arg::R8(crate::lir::Reg8::H)])), LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::E), b::Arg::R8(crate::lir::Reg8::L)]))]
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
                                vec![LirLine::from(b::build(b::Opcode::Ex, vec![b::Arg::R16(crate::lir::Reg16::DE), b::Arg::R16(crate::lir::Reg16::HL)]))]
                            } else {
                                vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::D), b::Arg::R8(crate::lir::Reg8::H)])), LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::E), b::Arg::R8(crate::lir::Reg8::L)]))]
                            };
                            replace.insert(i, store_repl);
                            replace.insert(load_idx, vec![LirLine::from(b::build(b::Opcode::Ex, vec![b::Arg::R16(crate::lir::Reg16::DE), b::Arg::R16(crate::lir::Reg16::HL)]))]);
                            changed = true;
                            i = load_idx + 1;
                            continue;
                        }
                    }
                } else if ops[1].eq_ignore_ascii_case("a") && (is_sb8 || is_priv8_unique) {
                    let mut found_8: Option<(usize, char)> = None;
                    let mut crossed_syn: Vec<String> = Vec::new();
                    for j in (i + 1)..end {
                        match &kinds[j] {
                            RuleKind::EmptyOrComment => {
                                if lines[j].is_barrier() {
                                    break;
                                }
                            }
                            RuleKind::Label(lbl) => {
                                if is_bb_label(lbl)
                                    || span_label_refs
                                        .get(lbl)
                                        .is_some_and(|&(mn, _)| mn <= i)
                                {
                                    break;
                                }
                                crossed_syn.push(lbl.clone());
                            }
                            RuleKind::Directive => break,
                            RuleKind::Inst {
                                mnemonic: m2,
                                ops: ops2, .. } => {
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
                                        && crossed_syn.iter().all(|l| {
                                            span_label_refs
                                                .get(l)
                                                .is_none_or(|&(mn, mx)| mn > i && mx < j)
                                        })
                                    {
                                        found_8 = Some((j, dst.chars().next().unwrap()));
                                    }
                                    break;
                                }
                                if matches!(
                                    m2.as_str(),
                                    "call" | "rst" | "jp" | "jr" | "djnz" | "ret" | "reti"
                                        | "retn" | "halt" | "exx"
                                ) {
                                    break;
                                }
                                if inst_touches_mem_range_sz(&kinds[j], addr, 1) {
                                    break;
                                }
                            }
                        }
                    }
                    if let Some((load_idx, dst_char)) = found_8
                        && (is_priv8_unique
                            || sb_slot_dead_after_load(&kinds, &label_pos, load_idx, end, addr, 1))
                    {
                        let reg_order = if dst_char == 'd' { ['d', 'e'] } else { ['e', 'd'] };
                        let mut promoted = false;
                        for r in reg_order {
                            let untouched = ((i + 1)..load_idx).all(|k| {
                                inst_reads_writes_reg8(&kinds[k], r) == (false, false)
                            });
                            if untouched
                                && (dst_char == r
                                    || reg8_dead_after(lines, start, end, load_idx + 1, r))
                            {
                                replace.insert(i, vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(r)), b::Arg::R8(crate::lir::Reg8::A)]))]);
                                replace.insert(
                                    load_idx,
                                    if dst_char == r {
                                        Vec::new()
                                    } else {
                                        vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(dst_char)), b::arg(&(r))]))]
                                    },
                                );
                                changed = true;
                                i = load_idx + 1;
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
    let fn_spans = partition_fn_spans(&kinds, fn_private_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let is_no_bc = matches!(&kinds[start], RuleKind::Label(l) if no_bc_fns.contains(l));
        if is_no_bc {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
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
                && addr.sub_one().is_none_or(|prev| ref_count.get(&prev).copied().unwrap_or(0) == 0)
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
                                ops: ops2, .. } => {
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
                                    "call" | "rst" | "jp" | "jr" | "djnz" | "ret" | "reti"
                                        | "retn" | "halt" | "exx"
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
                        && (is_fn_unique
                            || sb_slot_dead_after_load(&kinds, &label_pos, j, end, addr, 2))
                        && (load_dst == "bc"
                            || reg_pair_dead_after(lines, start, end, j + 1, 'b', 'c'))
                    {
                        replace.insert(i, vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::B), b::Arg::R8(crate::lir::Reg8::H)])), LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::C), b::Arg::R8(crate::lir::Reg8::L)]))]);
                        let load_repl = match load_dst.as_str() {
                            "bc" => Vec::new(),
                            "hl" => vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::H), b::Arg::R8(crate::lir::Reg8::B)])), LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::L), b::Arg::R8(crate::lir::Reg8::C)]))],
                            "de" => vec![LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::D), b::Arg::R8(crate::lir::Reg8::B)])), LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::E), b::Arg::R8(crate::lir::Reg8::C)]))],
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

use std::collections::BTreeSet;

struct PrivateFnCfg {
    blk_ranges: Vec<(usize, usize)>,
    eff_ends: Vec<usize>,
    succs: Vec<Vec<usize>>,
    hl_rmw_insts: HashMap<usize, MemAddr>,
    safe_ranges: Vec<(u16, u16)>,
}

fn immediate_value(op: &Operand) -> Option<u16> { op.immediate() }

fn build_private_fn_cfg(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    uchiguri_base: Option<u16>,
    ranges: &[(u16, u16)],
) -> Option<PrivateFnCfg> {
    let label_pos = build_label_positions(kinds);
    let mut blk_ranges: Vec<(usize, usize)> = Vec::new();
    let mut label_to_blk: HashMap<String, usize> = HashMap::new();
    let mut cur_blk_start = start;
    let mut dw_targets = false;
    let mut hl_rmw_insts: HashMap<usize, MemAddr> = HashMap::new();
    let mut excluded_range_idxs: HashSet<usize> = HashSet::new();

    for idx in start..end {
        match &kinds[idx] {
            RuleKind::Label(lbl) => {
                if idx > cur_blk_start {
                    blk_ranges.push((cur_blk_start, idx));
                }
                let bid = blk_ranges.len();
                label_to_blk.insert(lbl.clone(), bid);
                cur_blk_start = idx;
            }
            RuleKind::Inst { mnemonic, ops, .. } => {
                if mnemonic == "jp" && ops.len() == 1 && ops[0].trim().starts_with('(') {
                    return None;
                }
                if mnemonic == "ld" && ops.len() == 2 {
                    let priv_imm = if uchiguri_base.is_none() {
                        immediate_value(&ops[1])
                            .filter(|&imm| in_ranges(imm, ranges))
                            .map(|imm| (imm, MemAddr::Fixed(imm)))
                    } else {
                        uchiguri_base.and_then(|base| {
                            uchiguri_immediate(&ops[1])
                                .filter(|&off| in_ranges(base.wrapping_add(off), ranges))
                                .map(|off| (base.wrapping_add(off), MemAddr::Uchiguri(off)))
                        })
                    };
                    if let Some((abs_imm, imm_addr)) = priv_imm {
                        let is_rule_3d2 = ops[0].eq_ignore_ascii_case("hl")
                            && next_non_comment(&kinds[..end], idx + 1).is_some_and(|ni| {
                                matches!(
                                    &kinds[ni],
                                    RuleKind::Inst { mnemonic: nm, ops: nops, .. }
                                        if matches!(nm.as_str(), "inc" | "dec")
                                            && nops.len() == 1
                                            && nops[0].eq_ignore_ascii_case("(hl)")
                                ) && reg_hl_dead_after(&kinds[..end], &label_pos, ni + 1)
                            });
                        if is_rule_3d2 {
                            let ni = next_non_comment(&kinds[..end], idx + 1).unwrap();
                            hl_rmw_insts.insert(ni, imm_addr);
                        } else {
                            for (ri, &(rlo, rhi)) in ranges.iter().enumerate() {
                                if abs_imm >= rlo && abs_imm < rhi {
                                    excluded_range_idxs.insert(ri);
                                }
                            }
                        }
                    }
                }
                if matches!(
                    mnemonic.as_str(),
                    "jp" | "jr" | "djnz" | "ret" | "reti" | "retn" | "halt"
                ) {
                    blk_ranges.push((cur_blk_start, idx + 1));
                    cur_blk_start = idx + 1;
                }
            }
            _ => {
                if matches!(&lines[idx].item, LirItem::DataWords(words) if !words.is_empty()) {
                    dw_targets = true;
                }
            }
        }
    }
    if cur_blk_start < end {
        blk_ranges.push((cur_blk_start, end));
    }
    let safe_ranges: Vec<(u16, u16)> = ranges
        .iter()
        .enumerate()
        .filter_map(|(ri, &r)| (!excluded_range_idxs.contains(&ri)).then_some(r))
        .collect();
    if dw_targets || blk_ranges.is_empty() || safe_ranges.is_empty() {
        return None;
    }

    let nb = blk_ranges.len();
    let mut eff_ends = vec![0usize; nb];
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); nb];
    for (b, &(bs, be)) in blk_ranges.iter().enumerate() {
        let mut falls_through = true;
        let mut blk_end = be;
        for (idx, kind) in kinds[..be].iter().enumerate().skip(bs) {
            let RuleKind::Inst { mnemonic, ops, .. } = kind else {
                continue;
            };
            if matches!(mnemonic.as_str(), "ret" | "reti" | "retn" | "halt") && ops.is_empty() {
                falls_through = false;
                blk_end = idx + 1;
                break;
            }
            if matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1 {
                if let Some(&tgt) = label_to_blk.get(ops[0].as_str()) {
                    succs[b].push(tgt);
                }
                falls_through = false;
                blk_end = idx + 1;
                break;
            }
            if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                && let Some(t) = ops.last()
                && let Some(&tgt) = label_to_blk.get(t.as_str())
            {
                succs[b].push(tgt);
            }
        }
        eff_ends[b] = blk_end;
        if falls_through && b + 1 < nb {
            succs[b].push(b + 1);
        }
    }

    Some(PrivateFnCfg {
        blk_ranges,
        eff_ends,
        succs,
        hl_rmw_insts,
        safe_ranges,
    })
}

fn reg8_slot_index(op: &Operand) -> Option<usize> {
    use crate::lir::Reg8;
    match op.value { OperandValue::Reg8(reg) => Some(match reg { Reg8::A=>0,Reg8::B=>1,Reg8::C=>2,Reg8::D=>3,Reg8::E=>4,Reg8::H=>5,Reg8::L=>6 }), _=>None }
}
fn reg_byte_indices(op: &Operand) -> Option<Vec<(u16, usize)>> {
    use crate::lir::Reg16;
    if let Some(index)=reg8_slot_index(op) { return Some(vec![(0,index)]); }
    match op.value {
        OperandValue::Reg16(Reg16::HL)=>Some(vec![(0,6),(1,5)]),
        OperandValue::Reg16(Reg16::DE)=>Some(vec![(0,4),(1,3)]),
        OperandValue::Reg16(Reg16::BC)=>Some(vec![(0,2),(1,1)]),
        _=>None,
    }
}

#[derive(Clone, Default, PartialEq, Eq)]
struct DupSpillState {
    equiv: HashMap<MemAddr, BTreeSet<MemAddr>>,
    reg_bytes: [BTreeSet<MemAddr>; 7],
}

impl DupSpillState {
    fn clear_regs(&mut self) {
        for r in &mut self.reg_bytes {
            r.clear();
        }
    }

    fn clear_all(&mut self) {
        self.equiv.clear();
        self.clear_regs();
    }

    fn intersect_with(&mut self, other: &Self) {
        self.equiv.retain(|k, set_a| {
            if let Some(set_b) = other.equiv.get(k) {
                set_a.retain(|x| set_b.contains(x));
                !set_a.is_empty()
            } else {
                false
            }
        });
        for (ra, rb) in self.reg_bytes.iter_mut().zip(other.reg_bytes.iter()) {
            ra.retain(|x| rb.contains(x));
        }
    }

    fn kill_addr_byte(&mut self, byte_a: MemAddr) {
        if let Some(partners) = self.equiv.remove(&byte_a) {
            for p in partners {
                if let Some(pset) = self.equiv.get_mut(&p) {
                    pset.remove(&byte_a);
                    if pset.is_empty() {
                        self.equiv.remove(&p);
                    }
                }
            }
        }
        for r in &mut self.reg_bytes {
            r.remove(&byte_a);
        }
    }

    fn link_equiv(&mut self, a: MemAddr, b: MemAddr) {
        if a == b {
            return;
        }
        let mut class = BTreeSet::new();
        class.insert(a);
        class.insert(b);
        if let Some(sa) = self.equiv.get(&a) {
            class.extend(sa.iter().copied());
        }
        if let Some(sb) = self.equiv.get(&b) {
            class.extend(sb.iter().copied());
        }
        for &x in &class {
            let mut others = class.clone();
            others.remove(&x);
            self.equiv.insert(x, others);
        }
    }

    fn step(
        &mut self,
        line: &LirLine,
        kind: &RuleKind,
        uchiguri_base: Option<u16>,
        ranges: &[(u16, u16)],
        fn_name: Option<&str>,
    ) {
        let RuleKind::Inst { mnemonic, ops, .. } = kind else {
            return;
        };
        if mnemonic == "ld" && ops.len() == 2 {
            // Store `ld (addr), reg`
            if let Some(addr) = memory_address(&ops[0]) {
                let w = reg_byte_width(&ops[1]);
                // Any store ends what is known about the bytes it writes, even one outside the
                // tracked ranges: a word store just below a tracked slot overlaps its first byte.
                for off in 0..w {
                    self.kill_addr_byte(addr.add(off));
                }
                if in_private_ranges(addr, uchiguri_base, ranges)
                    && let Some(r_bytes) = reg_byte_indices(&ops[1]) {
                        for (off, r_idx) in r_bytes {
                            let ba = addr.add(off);
                            let existing: Vec<MemAddr> =
                                self.reg_bytes[r_idx].iter().copied().collect();
                            for other in existing {
                                self.link_equiv(ba, other);
                            }
                            self.reg_bytes[r_idx].insert(ba);
                        }
                    }
                return;
            }
            // Load `ld reg, (addr)`
            if let Some(addr) = memory_address(&ops[1]) {
                if let Some(r_bytes) = reg_byte_indices(&ops[0]) {
                    let is_priv = in_private_ranges(addr, uchiguri_base, ranges);
                    for (off, r_idx) in r_bytes {
                        self.reg_bytes[r_idx].clear();
                        if is_priv {
                            let ba = addr.add(off);
                            self.reg_bytes[r_idx].insert(ba);
                            if let Some(partners) = self.equiv.get(&ba) {
                                self.reg_bytes[r_idx].extend(partners.iter().copied());
                            }
                        }
                    }
                } else {
                    self.clear_regs_written_by(line);
                }
                return;
            }
            // Register-to-register `ld r1, r2`
            if let (Some(d), Some(s)) = (reg8_slot_index(&ops[0]), reg8_slot_index(&ops[1])) {
                if d != s {
                    self.reg_bytes[d] = self.reg_bytes[s].clone();
                }
                return;
            }
            self.clear_regs_written_by(line);
            return;
        }
        if mnemonic == "ex"
            && ops.len() == 2
            && ((ops[0].eq_ignore_ascii_case("de") && ops[1].eq_ignore_ascii_case("hl"))
                || (ops[0].eq_ignore_ascii_case("hl") && ops[1].eq_ignore_ascii_case("de")))
        {
            self.reg_bytes.swap(3, 5); // d <-> h
            self.reg_bytes.swap(4, 6); // e <-> l
            return;
        }
        if matches!(mnemonic.as_str(), "push" | "bit" | "cp" | "nop" | "jp" | "jr" | "ret") {
            return;
        }
        if mnemonic == "call" {
            self.clear_regs();
            if ops.len() != 1 || ops.last().map(Operand::as_str) == fn_name {
                self.equiv.clear();
            }
            return;
        }
        if matches!(mnemonic.as_str(), "rst" | "exx" | "reti" | "retn" | "halt") {
            self.clear_all();
            return;
        }
        self.clear_regs_written_by(line);
    }

    fn clear_regs_written_by(&mut self, line: &LirLine) {
        const REGS: [char; 7] = ['a', 'b', 'c', 'd', 'e', 'h', 'l'];
        for (idx, r) in REGS.into_iter().enumerate() {
            if inst_reads_writes_reg8(&rule_view(line), r).1 {
                self.reg_bytes[idx].clear();
            }
        }
    }
}

/// Coalesces duplicate private RAM spills (`ld (S1), hl; ld (S2), hl` or `ld (S1), de; ld (S2), de`)
/// within `fn_private_ranges` by forwarding reads of redundant copies to a canonical private slot,
/// allowing `eliminate_dead_scratch_stores` to delete the redundant spill store.
pub(super) fn coalesce_duplicate_private_spills(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(&kinds, fn_private_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => Some(lbl.as_str()),
            _ => None,
        };
        let Some(cfg) = build_private_fn_cfg(lines, &kinds, start, end, uchiguri_base, ranges)
        else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let safe_ranges = &cfg.safe_ranges;

        let mut guarded = vec![false; end - start];
        let mut in_guard = false;
        for idx in start..end {
            let t = lines[idx].annotations.region;
            if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
                in_guard = true;
            } else if t == Some(LirRegion::VolatileEnd) || t == Some(LirRegion::AsmEnd) {
                in_guard = false;
            }
            guarded[idx - start] = in_guard;
        }

        let nb = cfg.blk_ranges.len();
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); nb];
        for (b, succ_list) in cfg.succs.iter().enumerate() {
            for &s in succ_list {
                preds[s].push(b);
            }
        }

        let mut in_states: Vec<Option<DupSpillState>> = vec![None; nb];
        let mut out_states: Vec<Option<DupSpillState>> = vec![None; nb];
        in_states[0] = Some(DupSpillState::default());

        for _ in 0..(nb * 4 + 4) {
            let mut df_changed = false;
            for b in 0..nb {
                let st_in = if b == 0 {
                    DupSpillState::default()
                } else {
                    let mut acc: Option<DupSpillState> = None;
                    for &p in &preds[b] {
                        if let Some(ref po) = out_states[p] {
                            match &mut acc {
                                None => acc = Some(po.clone()),
                                Some(cur) => cur.intersect_with(po),
                            }
                        }
                    }
                    let Some(s) = acc else { continue };
                    s
                };
                if in_states[b].as_ref() != Some(&st_in) {
                    in_states[b] = Some(st_in.clone());
                }
                let mut cur = st_in;
                let (bs, _) = cfg.blk_ranges[b];
                for idx in bs..cfg.eff_ends[b] {
                    if guarded[idx - start] {
                        cur.clear_all();
                    } else {
                        cur.step(
                            &lines[idx],
                            &kinds[idx],
                            uchiguri_base,
                            safe_ranges,
                            fn_name,
                        );
                    }
                }
                if out_states[b].as_ref() != Some(&cur) {
                    out_states[b] = Some(cur);
                    df_changed = true;
                }
            }
            if !df_changed {
                break;
            }
        }

        // Collect private slot bases `(addr, width)` and check for overlapping byte accesses.
        let mut slot_access_widths: HashMap<MemAddr, BTreeSet<u16>> = HashMap::new();
        for kind in &kinds[start..end] {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && mnemonic == "ld"
                && ops.len() == 2
            {
                if let Some(a) = memory_address(&ops[0])
                    && in_private_ranges(a, uchiguri_base, safe_ranges)
                {
                    slot_access_widths
                        .entry(a)
                        .or_default()
                        .insert(reg_byte_width(&ops[1]));
                }
                if let Some(a) = memory_address(&ops[1])
                    && in_private_ranges(a, uchiguri_base, safe_ranges)
                {
                    slot_access_widths
                        .entry(a)
                        .or_default()
                        .insert(reg_byte_width(&ops[0]));
                }
            }
        }
        let clean_slot = |addr: MemAddr, w: u16| -> bool {
            let Some(ws) = slot_access_widths.get(&addr) else {
                return false;
            };
            if ws.len() != 1 || !ws.contains(&w) {
                return false;
            }
            if w == 2 {
                !slot_access_widths.contains_key(&addr.add(1))
                    && addr
                        .sub_one()
                        .is_none_or(|p| !slot_access_widths.get(&p).is_some_and(|pw| pw.contains(&2)))
            } else {
                addr.sub_one()
                    .is_none_or(|p| !slot_access_widths.get(&p).is_some_and(|pw| pw.contains(&2)))
            }
        };

        // At each private read `ld dst, (X)`, compute equivalent partner bases `Y`.
        let mut read_candidates: HashMap<usize, (MemAddr, u16, Vec<MemAddr>)> = HashMap::new();
        let mut must_keep: HashSet<(MemAddr, u16)> = HashSet::new();

        for (b, &(bs, _)) in cfg.blk_ranges.iter().enumerate() {
            let Some(mut cur) = in_states[b].clone() else {
                continue;
            };
            for idx in bs..cfg.eff_ends[b] {
                if guarded[idx - start] {
                    cur.clear_all();
                    continue;
                }
                if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                    && mnemonic == "ld"
                    && ops.len() == 2
                    && let Some(addr) = memory_address(&ops[1])
                    && in_private_ranges(addr, uchiguri_base, safe_ranges)
                    && reg_byte_indices(&ops[0]).is_some()
                {
                    let w = reg_byte_width(&ops[0]);
                    if clean_slot(addr, w) {
                        let partners: Vec<MemAddr> = if w == 1 {
                            cur.equiv
                                .get(&addr)
                                .into_iter()
                                .flatten()
                                .copied()
                                .filter(|&y| y != addr && clean_slot(y, 1))
                                .collect()
                        } else if let (Some(s0), Some(s1)) =
                            (cur.equiv.get(&addr), cur.equiv.get(&addr.add(1)))
                        {
                            s0.iter()
                                .copied()
                                .filter(|&y| y != addr && s1.contains(&y.add(1)) && clean_slot(y, 2))
                                .collect()
                        } else {
                            Vec::new()
                        };
                        if partners.is_empty() {
                            must_keep.insert((addr, w));
                        } else {
                            read_candidates.insert(idx, (addr, w, partners));
                        }
                    } else {
                        must_keep.insert((addr, w));
                    }
                }
                cur.step(
                    &lines[idx],
                    &kinds[idx],
                    uchiguri_base,
                    safe_ranges,
                    fn_name,
                );
            }
        }

        let is_scratch = |addr: MemAddr| -> bool {
            let Some(scratch_r) = safe_ranges.first() else {
                return false;
            };
            in_private_ranges(addr, uchiguri_base, std::slice::from_ref(scratch_r))
        };
        let addr_ord = |addr: MemAddr| -> u16 {
            match addr {
                MemAddr::Uchiguri(o) => o,
                MemAddr::Fixed(a) => a,
            }
        };
        let is_sb = |addr: MemAddr, w: u16| -> bool {
            fn_name.and_then(|name| fn_sb_ranges.get(name))
                .is_some_and(|&(lo, hi)| addr_in_sb(addr, uchiguri_base, w, lo, hi))
        };
        let rank_slot = |addr: MemAddr, w: u16| -> (u8, u8, u16) {
            (
                u8::from(!must_keep.contains(&(addr, w))),
                u8::from(is_scratch(addr)),
                addr_ord(addr),
            )
        };

        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();
        for (idx, (addr, w, partners)) in read_candidates {
            let my_rank = rank_slot(addr, w);
            if let Some(best_y) = partners
                .into_iter()
                // Do not extend a single-block slot's lifetime across a CFG edge.
                // Later dead-BB-store elimination relies on the original SB metadata.
                .filter(|&y| is_sb(addr, w) || !is_sb(y, w))
                .filter(|&y| rank_slot(y, w) < my_rank)
                .min_by_key(|&y| rank_slot(y, w))
                && let RuleKind::Inst { ops, .. } = &kinds[idx]
            {
                replace_line.insert(idx, LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(ops[0])), b::mem(b::arg(&(best_y.format_imm())))])));
                changed = true;
            }
        }

        for (idx, line) in lines[..end].iter().enumerate().skip(start) {
            if let Some(repl) = replace_line.remove(&idx) {
                out.push(repl);
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}

/// Deletes dead stores `ld (0xXXXX), reg` to the *current function's* own private addresses
/// (scratch slots and non-address-taken locals) via CFG backward dataflow liveness over private
/// byte addresses, along with an immediately preceding pure `ld reg, imm` when the very next
/// surviving instruction overwrites `reg` without reading it.
pub(super) fn eliminate_dead_scratch_stores(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(&kinds, fn_private_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let label_pos = build_label_positions(&kinds);

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let Some(cfg) = build_private_fn_cfg(lines, &kinds, start, end, uchiguri_base, ranges)
        else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        let blk_ranges = cfg.blk_ranges;
        let eff_ends = cfg.eff_ends;
        let succs = cfg.succs;
        let hl_rmw_insts = cfg.hl_rmw_insts;
        let safe_ranges = cfg.safe_ranges;
        let nb = blk_ranges.len();
        let mut use_bytes: Vec<HashSet<MemAddr>> = vec![HashSet::new(); nb];
        let mut kill_bytes: Vec<HashSet<MemAddr>> = vec![HashSet::new(); nb];

        for (b, &(bs, _)) in blk_ranges.iter().enumerate() {
            for (idx, kind) in kinds[..eff_ends[b]].iter().enumerate().skip(bs) {
                let RuleKind::Inst { mnemonic, ops, .. } = kind else {
                    continue;
                };
                if let Some(&addr) = hl_rmw_insts.get(&idx) {
                    if !kill_bytes[b].contains(&addr) {
                        use_bytes[b].insert(addr);
                    }
                    kill_bytes[b].insert(addr);
                }
                if mnemonic == "ld" && ops.len() == 2 {
                    if let Some(addr) = memory_address(&ops[1]) {
                        let w = reg_byte_width(&ops[0]);
                        for off in 0..w {
                            let byte_a = addr.add(off);
                            if !kill_bytes[b].contains(&byte_a) {
                                use_bytes[b].insert(byte_a);
                            }
                        }
                    }
                    if let Some(addr) = memory_address(&ops[0]) {
                        let w = reg_byte_width(&ops[1]);
                        for off in 0..w {
                            kill_bytes[b].insert(addr.add(off));
                        }
                    }
                }
            }
        }

        let mut live_in: Vec<HashSet<MemAddr>> = vec![HashSet::new(); nb];
        let mut live_out: Vec<HashSet<MemAddr>> = vec![HashSet::new(); nb];
        loop {
            let mut df_changed = false;
            for b in (0..nb).rev() {
                let mut lo = HashSet::new();
                for &s in &succs[b] {
                    lo.extend(live_in[s].iter().copied());
                }
                let mut li = use_bytes[b].clone();
                for &byte_a in &lo {
                    if !kill_bytes[b].contains(&byte_a) {
                        li.insert(byte_a);
                    }
                }
                if lo != live_out[b] {
                    live_out[b] = lo;
                    df_changed = true;
                }
                if li != live_in[b] {
                    live_in[b] = li;
                    df_changed = true;
                }
            }
            if !df_changed {
                break;
            }
        }

        let mut drop = vec![false; end - start];
        for (b, &(bs, _)) in blk_ranges.iter().enumerate() {
            let mut live = live_out[b].clone();
            for idx in (bs..eff_ends[b]).rev() {
                let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx] else {
                    continue;
                };
                if let Some(&addr) = hl_rmw_insts.get(&idx) {
                    live.insert(addr);
                    continue;
                }
                if mnemonic == "ld" && ops.len() == 2 {
                    if let Some(addr) = memory_address(&ops[0])
                        && in_private_ranges(addr, uchiguri_base, &safe_ranges)
                    {
                        let w = reg_byte_width(&ops[1]);
                        let any_live = (0..w).any(|off| live.contains(&addr.add(off)));
                        if !any_live {
                            drop[idx - start] = true;
                            changed = true;
                            let reg = ops[1].to_ascii_lowercase();
                            let next_surviving = ((idx + 1)..end).find(|&ni| {
                                !matches!(kinds[ni], RuleKind::EmptyOrComment)
                                    && !drop[ni - start]
                            });
                            let next_overwrites = next_surviving.is_some_and(|ni| {
                                match &kinds[ni] {
                                    RuleKind::Inst {
                                        mnemonic: nm,
                                        ops: nops, .. } => {
                                        (nm == "ld"
                                            && nops.len() == 2
                                            && nops[0].eq_ignore_ascii_case(&reg)
                                            && !nops[1].eq_ignore_ascii_case(&reg)
                                            && !nops[1]
                                                .to_ascii_lowercase()
                                                .contains(&format!("({reg})")))
                                            || (nm == "xor"
                                                && nops.len() == 1
                                                && nops[0].eq_ignore_ascii_case("a")
                                                && reg == "a")
                                    }
                                    _ => false,
                                }
                            });
                            let reg_dead = next_overwrites
                                || match reg.as_str() {
                                    "a" => reg_a_dead_after(&kinds[..end], &label_pos, idx + 1),
                                    "hl" => reg_hl_dead_after(&kinds[..end], &label_pos, idx + 1),
                                    _ => false,
                                };
                            if reg_dead
                                && let Some(prev_inst) = (bs..idx)
                                    .rev()
                                    .find(|&pi| !matches!(kinds[pi], RuleKind::EmptyOrComment))
                                && !drop[prev_inst - start]
                                && let RuleKind::Inst {
                                    mnemonic: pm,
                                    ops: pops, .. } = &kinds[prev_inst]
                                && ((pm == "ld"
                                    && pops.len() == 2
                                    && pops[0].eq_ignore_ascii_case(&reg)
                                    && !pops[1].eq_ignore_ascii_case(&reg)
                                    && (!pops[1].starts_with('(')
                                        || memory_address(&pops[1]).is_some_and(|src_a| {
                                            in_private_ranges(src_a, uchiguri_base, &safe_ranges)
                                        })))
                                    || (pm == "xor"
                                        && pops.len() == 1
                                        && pops[0].eq_ignore_ascii_case("a")
                                        && reg == "a"
                                        && flags_dead_after(&kinds[..end], idx + 1)))
                            {
                                drop[prev_inst - start] = true;
                            }
                            continue;
                        }
                        for off in 0..w {
                            live.remove(&addr.add(off));
                        }
                    } else if let Some(addr) = memory_address(&ops[0]) {
                        let w = reg_byte_width(&ops[1]);
                        for off in 0..w {
                            live.remove(&addr.add(off));
                        }
                    }
                    if let Some(addr) = memory_address(&ops[1]) {
                        let w = reg_byte_width(&ops[0]);
                        for off in 0..w {
                            live.insert(addr.add(off));
                        }
                    }
                }
            }
        }

        for idx in start..end {
            if !drop[idx - start] {
                out.push(lines[idx].clone());
            }
        }
    }
    (out, changed)
}

fn is_pure_bb_branch_stub(
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    target: &str,
    end: usize,
) -> bool {
    if !target.contains("_cmp_ovf_") {
        return false;
    }
    let Some(&pos) = label_pos.get(target) else {
        return false;
    };
    let mut saw_jump = false;
    for kind_k in &kinds[(pos + 1)..end] {
        match kind_k {
            RuleKind::EmptyOrComment => {}
            RuleKind::Label(_) | RuleKind::Directive => break,
            RuleKind::Inst { mnemonic, ops, .. } => {
                if matches!(mnemonic.as_str(), "jp" | "jr")
                    && ops.last().is_some_and(|t| is_bb_label(t))
                {
                    saw_jump = true;
                } else {
                    return false;
                }
            }
        }
    }
    saw_jump
}

/// Per-basic-block backward dead-store elimination for single-block colored scratch slots
/// (`fn_sb_ranges`): because these addresses are provably never live across basic-block
/// boundaries (labels, jumps, returns), any store `ld (addr), reg` whose bytes are not read
/// before the next overwrite or end of the basic block is dead and removed!
pub(super) fn eliminate_dead_bb_scratch_stores(
    lines: &[LirLine],
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let wrapped: HashMap<String, Vec<(u16, u16)>> = fn_sb_ranges
        .iter()
        .map(|(k, &r)| (k.clone(), vec![r]))
        .collect();
    let fn_spans = partition_fn_spans(&kinds, &wrapped);

    let mut drop = vec![false; lines.len()];
    let mut changed = false;

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt else {
            continue;
        };
        let (lo, hi) = ranges[0];
        let mut has_backward_ref: HashSet<String> = HashSet::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Inst { mnemonic, ops, .. } = kind
                && matches!(mnemonic.as_str(), "jp" | "jr" | "djnz")
                && let Some(t) = ops.last()
                && label_pos.get(t.as_str()).is_some_and(|&lp| lp < idx)
            {
                has_backward_ref.insert(t.to_string());
            }
        }

        let mut live_bytes: HashSet<MemAddr> = HashSet::new();
        let mut all_sb_live = false;
        let mut live_at_label: HashMap<String, (HashSet<MemAddr>, bool)> = HashMap::new();

        for idx in (start..end).rev() {
            match &kinds[idx] {
                RuleKind::EmptyOrComment => {}
                RuleKind::Directive => {
                    live_bytes.clear();
                    all_sb_live = false;
                    live_at_label.clear();
                }
                RuleKind::Label(lbl) => {
                    if is_bb_label(lbl) || idx == start {
                        live_bytes.clear();
                        all_sb_live = false;
                        live_at_label.clear();
                    } else if has_backward_ref.contains(lbl.as_str()) {
                        all_sb_live = true;
                        live_at_label.insert(lbl.clone(), (live_bytes.clone(), true));
                    } else {
                        live_at_label.insert(lbl.clone(), (live_bytes.clone(), all_sb_live));
                    }
                }
                RuleKind::Inst { mnemonic, ops, .. } => {
                    if matches!(mnemonic.as_str(), "ret" | "reti" | "halt") && ops.is_empty() {
                        live_bytes.clear();
                        all_sb_live = false;
                        continue;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr") && ops.len() == 1 {
                        if is_bb_label(&ops[0])
                            || is_pure_bb_branch_stub(&kinds, &label_pos, &ops[0], end)
                        {
                            live_bytes.clear();
                            all_sb_live = false;
                        } else if let Some((tl, ta)) = live_at_label.get(ops[0].as_str()) {
                            live_bytes = tl.clone();
                            all_sb_live = *ta;
                        } else {
                            all_sb_live = true;
                        }
                        continue;
                    }
                    if matches!(mnemonic.as_str(), "jp" | "jr" | "djnz" | "ret") {
                        if mnemonic == "ret" {
                            continue;
                        }
                        if let Some(t) = ops.last() {
                            if is_bb_label(t)
                                || is_pure_bb_branch_stub(&kinds, &label_pos, t, end)
                            {
                                continue;
                            } else if let Some((tl, ta)) = live_at_label.get(t.as_str()) {
                                live_bytes.extend(tl.iter().copied());
                                all_sb_live |= *ta;
                                continue;
                            }
                        }
                        all_sb_live = true;
                        continue;
                    }
                    if mnemonic == "ld" && ops.len() == 2 {
                        // Store `ld (addr), reg`
                        if let Some(addr) = memory_address(&ops[0]) {
                            let is_16 = matches!(
                                ops[1].to_ascii_lowercase().as_str(),
                                "hl" | "de" | "bc" | "ix" | "iy" | "sp"
                            );
                            if !all_sb_live && addr_in_sb(addr, uchiguri_base, 1, lo, hi) {
                                let lo_live = live_bytes.contains(&addr);
                                let hi_live = is_16 && live_bytes.contains(&addr.add(1));
                                if !lo_live && !hi_live {
                                    drop[idx] = true;
                                    changed = true;
                                    continue;
                                }
                            }
                            live_bytes.remove(&addr);
                            if is_16 {
                                live_bytes.remove(&addr.add(1));
                            }
                            continue;
                        }
                        // Load `ld reg, (addr)`
                        if let Some(addr) = memory_address(&ops[1]) {
                            let is_16 = matches!(
                                ops[0].to_ascii_lowercase().as_str(),
                                "hl" | "de" | "bc" | "ix" | "iy" | "sp"
                            );
                            live_bytes.insert(addr);
                            if is_16 {
                                live_bytes.insert(addr.add(1));
                            }
                            continue;
                        }
                    }
                }
            }
        }
    }

    if !changed {
        return (lines.to_vec().into(), false);
    }
    let out: LineBuffer = lines
        .iter()
        .enumerate()
        .filter(|&(i, _)| !drop[i])
        .map(|(_, l)| l.clone())
        .collect();
    (out, true)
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
            Self::RegA => vec![LirLine::from(b::build(b::Opcode::Push, vec![b::Arg::R16(crate::lir::Reg16::AF)]))],
        }
    }

    fn pop_lines(self) -> Vec<LirLine> {
        match self {
            Self::Reg16(r) => vec![LirLine::from(b::build(b::Opcode::Pop, vec![b::arg(&(r))]))],
            Self::RegA => vec![LirLine::from(b::build(b::Opcode::Pop, vec![b::Arg::R16(crate::lir::Reg16::AF)]))],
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
                    || (mnemonic == "ex" && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("af")))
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
    let fn_spans = partition_fn_spans(&kinds, &combined_ranges);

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
                        ops: ops2, .. } = kind_j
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

                let (push_lines, pop_lines) = if sz == 2 && matches!(load_kind, StackSpillKind::RegA) {
                    if is_hi_byte {
                        (store_kind.push_lines(), vec![LirLine::from(b::build(b::Opcode::Pop, vec![b::Arg::R16(crate::lir::Reg16::AF)]))])
                    } else {
                        if !reg_a_dead_after(&kinds[..reg_end], &label_pos, i + 1) {
                            continue;
                        }
                        (
                            vec![
                                LirLine::from(b::build(b::Opcode::Ld, vec![b::Arg::R8(crate::lir::Reg8::A), b::arg(&(store_kind.lo_reg8()))])),
                                LirLine::from(b::build(b::Opcode::Push, vec![b::Arg::R16(crate::lir::Reg16::AF)])),
                            ],
                            vec![LirLine::from(b::build(b::Opcode::Pop, vec![b::Arg::R16(crate::lir::Reg16::AF)]))],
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
/// (and the 16-bit `hl` equivalent) into:
/// - `ld (S2), a` at the first store and deletes both `ld a, (S1)` and `ld (S2), a`
///   when `a`/`hl` is dead after the copy (`-6 B`), or
/// - `ld (S2), a` ... `ld a, (S2)` when `a`/`hl` is still live (`-3 B`).
pub(super) fn coalesce_forward_store_copies(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);

    type FnSpan<'a> = (usize, usize, Option<(u16, u16)>, Option<&'a [(u16, u16)]>);
    let mut fn_spans: Vec<FnSpan<'_>> = Vec::new();
    let mut cur_start = 0usize;
    let mut cur_fn: Option<&str> = None;
    let mut cur_sb: Option<(u16, u16)> = None;
    let mut cur_priv: Option<&[(u16, u16)]> = None;
    for (idx, kind) in kinds.iter().enumerate() {
        let is_new_fn = match kind {
            RuleKind::Label(lbl) => {
                cur_fn.is_none()
                    || fn_sb_ranges.contains_key(lbl)
                    || fn_private_ranges.contains_key(lbl)
                    || !is_intra_fn_label(lbl, cur_fn)
            }
            RuleKind::Directive => true,
            _ => false,
        };
        if is_new_fn {
            if idx > cur_start {
                fn_spans.push((cur_start, idx, cur_sb, cur_priv));
            }
            cur_start = idx;
            match kind {
                RuleKind::Label(lbl) => {
                    cur_fn = Some(lbl.as_str());
                    cur_sb = fn_sb_ranges.get(lbl).copied();
                    cur_priv = fn_private_ranges.get(lbl).map(Vec::as_slice);
                }
                _ => {
                    cur_fn = None;
                    cur_sb = None;
                    cur_priv = None;
                }
            }
        }
    }
    if cur_start < lines.len() {
        fn_spans.push((cur_start, lines.len(), cur_sb, cur_priv));
    }

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (start, end, sb_opt, priv_opt) in fn_spans {
        let Some((sb_lo, sb_hi)) = sb_opt else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let priv_ranges = priv_opt.unwrap_or(&[]);

        let mut replace: HashMap<usize, Option<LirLine>> = HashMap::new();
        let mut touched: HashSet<usize> = HashSet::new();
        let mut in_guard = false;

        for idx in start..end {
            let trimmed = lines[idx].annotations.region;
            if trimmed == Some(LirRegion::VolatileBegin) || trimmed == Some(LirRegion::AsmBegin) {
                in_guard = true;
                continue;
            }
            if trimmed == Some(LirRegion::VolatileEnd) || trimmed == Some(LirRegion::AsmEnd) {
                in_guard = false;
                continue;
            }
            if in_guard || touched.contains(&idx) {
                continue;
            }

            let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx] else {
                continue;
            };
            if mnemonic != "ld" || ops.len() != 2 {
                continue;
            }
            let reg_lower = ops[1].trim().to_ascii_lowercase();
            let sz: u16 = match reg_lower.as_str() {
                "a" => 1,
                "hl" => 2,
                _ => continue,
            };
            let Some(s1) = memory_address(&ops[0]) else {
                continue;
            };
            if !addr_in_sb(s1, uchiguri_base, sz, sb_lo, sb_hi) {
                continue;
            }

            // Scan forward within the same straight-line block for `ld r, (S1); ld (S2), r`.
            let mut scan_guard = false;
            let mut found: Option<(usize, usize, MemAddr, Operand)> = None;

            for k in (idx + 1)..end {
                let kt = lines[k].annotations.region;
                if kt == Some(LirRegion::VolatileBegin) || kt == Some(LirRegion::AsmBegin) {
                    scan_guard = true;
                    break;
                }
                if touched.contains(&k) {
                    break;
                }
                match &kinds[k] {
                    RuleKind::EmptyOrComment => continue,
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst {
                        mnemonic: km,
                        ops: kops, .. } => {
                        if matches!(
                            km.as_str(),
                            "jp" | "jr" | "djnz" | "call" | "ret" | "reti" | "retn" | "rst"
                                | "halt" | "in" | "out"
                        ) {
                            break;
                        }
                        if km == "ld"
                            && kops.len() == 2
                            && kops[0].trim().eq_ignore_ascii_case(&reg_lower)
                            && memory_address(&kops[1]) == Some(s1)
                        {
                            // Found `ld r, (S1)`! Check immediately following `ld (S2), r`.
                            if let Some(copy_idx) = next_non_comment(&kinds, k + 1)
                                && copy_idx < end
                                && !touched.contains(&copy_idx)
                                && let RuleKind::Inst {
                                    mnemonic: cm,
                                    ops: cops, .. } = &kinds[copy_idx]
                                && cm == "ld"
                                && cops.len() == 2
                                && cops[1].trim().eq_ignore_ascii_case(&reg_lower)
                                && let Some(s2) = memory_address(&cops[0])
                                && s2 != s1
                                && !mem_ranges_overlap(s1, sz, s2, sz)
                            {
                                found = Some((k, copy_idx, s2, cops[0].clone()));
                            }
                            break;
                        }
                        if inst_touches_mem_range_sz(&kinds[k], s1, sz) {
                            break;
                        }
                    }
                }
            }

            if scan_guard {
                continue;
            }
            let Some((load_idx, copy_idx, s2, s2_text)) = found else {
                continue;
            };

            // Restrict S2 to function-private RAM (never reorder stores to external globals/MMIO).
            if !in_private_ranges(s2, uchiguri_base, priv_ranges) {
                continue;
            }
            let s2_touched = ((idx + 1)..load_idx)
                .any(|k| inst_touches_mem_range_sz(&kinds[k], s2, sz));
            if s2_touched {
                continue;
            }

            // Verify S1 is dead after `load_idx` in this BB AND not read in any other BB
            // (guards against cross-BB aliasing if another pass redirected a read to S1).
            if !sb_slot_dead_after_load(&kinds, &label_pos, load_idx, end, s1, sz) {
                continue;
            }
            let read_elsewhere = (start..end).any(|k| {
                if k == load_idx {
                    return false;
                }
                if let RuleKind::Inst { mnemonic: km, ops: kops, .. } = &kinds[k]
                    && km == "ld"
                    && kops.len() == 2
                    && let Some(ra) = memory_address(&kops[1])
                    && mem_ranges_overlap(ra, reg_byte_width(&kops[0]), s1, sz)
                {
                    return true;
                }
                false
            });
            if read_elsewhere {
                continue;
            }

            let reg_dead = if sz == 1 {
                reg_a_dead_after(&kinds, &label_pos, copy_idx + 1)
            } else {
                reg_hl_dead_after(&kinds, &label_pos, copy_idx + 1)
            };

            for k in idx..=copy_idx {
                touched.insert(k);
            }
            replace.insert(idx, Some(LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(s2_text)), b::arg(&(reg_lower))]))));
            if reg_dead {
                replace.insert(load_idx, None);
                replace.insert(copy_idx, None);
            } else {
                replace.insert(load_idx, Some(LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(reg_lower)), b::arg(&(s2_text))]))));
                replace.insert(copy_idx, None);
            }
            changed = true;
        }

        for (idx, line) in lines[..end].iter().enumerate().skip(start) {
            if let Some(repl) = replace.remove(&idx) {
                if let Some(line) = repl {
                    out.push(line);
                }
            } else {
                out.push(line.clone());
            }
        }
    }

    (out, changed)
}

/// Re-reads an index-relative word instead of spilling it:
///
/// ```asm
///     ld l, (ix + d)
///     ld h, (ix + d + 1)
///     ld (S), hl          ; S is a single-block scratch slot
///     ...                 ; same block; S, IX and (ix + d) untouched, HL not read
///     ld de, (S)          ; last read of S
/// ```
///
/// becomes `ld e, (ix + d); ld d, (ix + d + 1)` at the reload (`-7 B`, `-36 T`). Also for
/// `IY`, and for a `bc` or `hl` reload.
pub(super) fn rematerialize_indexed_spills(
    lines: &[LirLine],
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let mut sb: Option<(u16, u16)> = None;
    let mut cur_fn: Option<&str> = None;
    let mut drop: HashSet<usize> = HashSet::new();
    let mut replace: HashMap<usize, [LirLine; 2]> = HashMap::new();
    let mut guard = false;
    let inst = |i: usize| match &kinds[i] {
        RuleKind::Inst { mnemonic, ops, .. } => Some((mnemonic.as_str(), ops.as_slice())),
        _ => None,
    };
    for idx in 0..lines.len() {
        let t = lines[idx].annotations.region;
        if t == Some(LirRegion::VolatileBegin) || t == Some(LirRegion::AsmBegin) {
            guard = true;
        } else if t == Some(LirRegion::VolatileEnd) || t == Some(LirRegion::AsmEnd) {
            guard = false;
        }
        match &kinds[idx] {
            RuleKind::Label(lbl) if cur_fn.is_none() || !is_intra_fn_label(lbl, cur_fn) => {
                cur_fn = Some(lbl.as_str());
                sb = fn_sb_ranges.get(lbl).copied();
                continue;
            }
            RuleKind::Directive => {
                cur_fn = None;
                sb = None;
                continue;
            }
            _ => {}
        }
        let Some((sb_lo, sb_hi)) = sb else { continue };
        if guard || drop.contains(&idx) {
            continue;
        }
        // `ld l, (xy + d)` `ld h, (xy + d + 1)` `ld (S), hl`
        let Some(("ld", [lo_reg, lo_src])) = inst(idx) else { continue };
        let Some(i1) = next_non_comment(&kinds, idx + 1) else { continue };
        let Some(i2) = i1.checked_add(0).and_then(|i| next_non_comment(&kinds, i + 1)) else {
            continue;
        };
        let (Some(("ld", [hi_reg, hi_src])), Some(("ld", [st_dst, st_src]))) = (inst(i1), inst(i2))
        else {
            continue;
        };
        let idx_reg = if ix_displacement(lo_src).is_some() { "ix" } else { "iy" };
        let disp = |op: &Operand| if idx_reg == "ix" { ix_displacement(op) } else { iy_displacement(op) };
        let (Some(d), Some(d1)) = (disp(lo_src), disp(hi_src)) else { continue };
        let Some(slot) = memory_address(st_dst) else { continue };
        if !lo_reg.eq_ignore_ascii_case("l")
            || !hi_reg.eq_ignore_ascii_case("h")
            || i16::from(d1) != i16::from(d) + 1
            || !st_src.eq_ignore_ascii_case("hl")
            || !addr_in_sb(slot, uchiguri_base, 2, sb_lo, sb_hi)
            || !reg_hl_dead_after(&kinds, &label_pos, i2 + 1)
        {
            continue;
        }
        // Scan the rest of the block for the reload.
        let mut reload: Option<(usize, &str)> = None;
        let mut k = i2 + 1;
        while k < lines.len() {
            let kt = lines[k].annotations.region;
            if kt.is_some() {
                break;
            }
            match &kinds[k] {
                RuleKind::EmptyOrComment => {
                    k += 1;
                    continue;
                }
                RuleKind::Label(_) | RuleKind::Directive => break,
                RuleKind::Inst { mnemonic: m, ops, .. } => {
                    if m == "ld"
                        && ops.len() == 2
                        && memory_address(&ops[1]) == Some(slot)
                        && let Some(pair) = ["de", "bc", "hl"]
                            .into_iter()
                            .find(|r| ops[0].eq_ignore_ascii_case(r))
                    {
                        reload = Some((k, pair));
                        break;
                    }
                    let RuleKind::Inst{inst,..}=&kinds[k] else {unreachable!()};
                    let writes_mem = writes_nonstack_memory(inst);
                    // A write may only target other fixed addresses that miss `S`.
                    let safe_write = m == "ld"
                        && ops.len() == 2
                        && memory_address(&ops[0]).is_some_and(|a| !mem_ranges_overlap(a, 2, slot, 2));
                    let touches_idx_reg = ops.iter().any(|o| o.trim().eq_ignore_ascii_case(idx_reg));
                    if matches!(m.as_str(), "jp" | "jr" | "djnz" | "call" | "rst" | "ret" | "reti" | "retn" | "halt")
                        || (writes_mem && !safe_write)
                        || touches_idx_reg
                        || inst_touches_mem_range_sz(&kinds[k], slot, 2)
                    {
                        break;
                    }
                }
            }
            k += 1;
        }
        let Some((rk, pair)) = reload else { continue };
        if !sb_slot_dead_after_load(&kinds, &label_pos, rk, lines.len(), slot, 2) {
            continue;
        }
        let (lo, hi) = match pair {
            "de" => ("e", "d"),
            "bc" => ("c", "b"),
            _ => ("l", "h"),
        };
        drop.extend([idx, i1, i2]);
        replace.insert(
            rk,
            [
                LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(lo)), b::arg(&(lo_src))])),
                LirLine::from(b::build(b::Opcode::Ld, vec![b::arg(&(hi)), b::arg(&(hi_src))])),
            ],
        );
    }
    if replace.is_empty() {
        return (lines.to_vec().into(), false);
    }
    let mut out = LineBuffer::with_capacity(lines.len());
    for (i, l) in lines.iter().enumerate() {
        if drop.contains(&i) {
            continue;
        }
        if let Some(r) = replace.get(&i) {
            out.extend(r.iter().cloned());
        } else {
            out.push(l.clone());
        }
    }
    (out, true)
}


/// Hoists `ld b, 0x00` and replaces `ld h, 0` / `ld d, 0` with `ld h, b` / `ld d, b` (1 B, 4 T
/// vs 2 B, 7 T) when `B` is completely untouched and at least 3 zero-high-byte loads appear in a
/// function (or straight-line span) whose `BC` is already clobbered (`!no_bc_fns`) (#194).
pub(super) fn hoist_zero_reg_b(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(&kinds, fn_private_ranges);
    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len() + 16);

    let inst_touches_b = |kind: &RuleKind| -> bool {
        match kind {
            RuleKind::Inst { mnemonic, ops, inst } => {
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
                } else if mnemonic == "jp"
                    && ops.first().is_some_and(|o| o.trim().starts_with('('))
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
            if !span_touches_b && span_zeros >= 3 && let Some(fz) = first_zero {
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

#[cfg(test)]
mod memory_effect_tests {
    use super::*;
    use crate::lir::{Reg16,SymExpr};

    #[test]
    fn fixed_memory_queries_take_word_widths_from_shared_effects() {
        for pair in [Reg16::BC,Reg16::DE,Reg16::HL,Reg16::IX,Reg16::IY,Reg16::SP] {
            for inst in [
                LirInst::St16Mem{addr:SymExpr::Addr(0xffff),src:pair},
                LirInst::Ld16Mem{dst:pair,addr:SymExpr::Addr(0xffff)},
            ] {
                let kind=rule_view(&LirLine::from(inst));
                assert!(inst_touches_mem_range_sz(&kind,MemAddr::Fixed(0),1));
                assert!(!inst_touches_mem_range_sz(&kind,MemAddr::Fixed(1),1));
            }
        }
    }
}
