use super::super::*;
use super::{
    addr_in_sb, immediate_value, inst_touches_mem_range_sz, mem_ranges_overlap, reg_byte_width,
    sb_slot_dead_after_load,
};
use crate::lir::builder as b;
use std::collections::{BTreeSet, HashMap, HashSet};

struct PrivateFnCfg {
    blk_ranges: Vec<(usize, usize)>,
    eff_ends: Vec<usize>,
    succs: Vec<Vec<usize>>,
    hl_rmw_insts: HashMap<usize, MemAddr>,
    safe_ranges: Vec<(u16, u16)>,
}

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
                                ) && reg_hl_dead_after(
                                    &lines[..end],
                                    &kinds[..end],
                                    &label_pos,
                                    ni + 1,
                                )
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
    match op.value {
        OperandValue::Reg8(reg) => Some(match reg {
            Reg8::A => 0,
            Reg8::B => 1,
            Reg8::C => 2,
            Reg8::D => 3,
            Reg8::E => 4,
            Reg8::H => 5,
            Reg8::L => 6,
        }),
        _ => None,
    }
}
fn reg_byte_indices(op: &Operand) -> Option<Vec<(u16, usize)>> {
    use crate::lir::Reg16;
    if let Some(index) = reg8_slot_index(op) {
        return Some(vec![(0, index)]);
    }
    match op.value {
        OperandValue::Reg16(Reg16::HL) => Some(vec![(0, 6), (1, 5)]),
        OperandValue::Reg16(Reg16::DE) => Some(vec![(0, 4), (1, 3)]),
        OperandValue::Reg16(Reg16::BC) => Some(vec![(0, 2), (1, 1)]),
        _ => None,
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
        if !self.equiv.is_empty()
            && let Some(partners) = self.equiv.remove(&byte_a)
        {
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
            if !r.is_empty() {
                r.remove(&byte_a);
            }
        }
    }

    fn link_equiv(&mut self, a: MemAddr, b: MemAddr) {
        // Cap equivalence class size so large zero-init chains never form O(K^2) BTreeSet cliques (#443).
        const MAX_EQUIV_CLASS: usize = 8;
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
        if class.len() > MAX_EQUIV_CLASS {
            return;
        }
        for &x in &class {
            let mut others = class.clone();
            others.remove(&x);
            self.equiv.insert(x, others);
        }
    }

    fn step(
        &mut self,
        kind: &RuleKind,
        uchiguri_base: Option<u16>,
        ranges: &[(u16, u16)],
        fn_name: Option<&str>,
    ) {
        let RuleKind::Inst {
            mnemonic,
            ops,
            inst,
        } = kind
        else {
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
                    && let Some(r_bytes) = reg_byte_indices(&ops[1])
                {
                    for (off, r_idx) in r_bytes {
                        let ba = addr.add(off);
                        // All addresses already in `reg_bytes[r_idx]` are mutually equivalent, so
                        // linking `ba` to the first element suffices instead of O(K) redundant calls (#443).
                        if let Some(&first) = self.reg_bytes[r_idx].iter().next() {
                            self.link_equiv(ba, first);
                        }
                        if self.reg_bytes[r_idx].len() < 8 {
                            self.reg_bytes[r_idx].insert(ba);
                        }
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
                    self.clear_regs_written_by_inst(inst);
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
            self.clear_regs_written_by_inst(inst);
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
        if matches!(
            mnemonic.as_str(),
            "push" | "bit" | "cp" | "nop" | "jp" | "jr" | "ret"
        ) {
            return;
        }
        if mnemonic == "call" {
            self.clear_regs();
            if ops.len() != 1 || ops.last().map(Operand::as_str) == fn_name {
                self.equiv.clear();
            }
            return;
        }
        if matches!(
            inst,
            crate::lir::LirInst::Exx | crate::lir::LirInst::ExAf | crate::lir::LirInst::Raw(_)
        ) || matches!(mnemonic.as_str(), "rst" | "exx" | "reti" | "retn" | "halt")
        {
            self.clear_all();
            return;
        }
        self.clear_regs_written_by_inst(inst);
    }

    fn clear_regs_written_by_inst(&mut self, inst: &crate::lir::LirInst) {
        use crate::lir::{Reg8, RegSet};
        let written = inst.effects().writes;
        if written == RegSet::NONE {
            return;
        }
        const REGS: [Reg8; 7] = [
            Reg8::A,
            Reg8::B,
            Reg8::C,
            Reg8::D,
            Reg8::E,
            Reg8::H,
            Reg8::L,
        ];
        for (idx, r) in REGS.into_iter().enumerate() {
            if !self.reg_bytes[idx].is_empty() && written.intersects(RegSet::r8(r)) {
                self.reg_bytes[idx].clear();
            }
        }
    }
}

/// Coalesces duplicate private RAM spills (`ld (S1), hl; ld (S2), hl` or `ld (S1), de; ld (S2), de`)
/// within `fn_private_ranges` by forwarding reads of redundant copies to a canonical private slot,
/// allowing `eliminate_dead_scratch_stores` to delete the redundant spill store.
pub(in crate::peephole) fn coalesce_duplicate_private_spills(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);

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
                if out_states[b].is_some() && in_states[b].as_ref() == Some(&st_in) {
                    continue;
                }
                in_states[b] = Some(st_in.clone());
                let mut cur = st_in;
                let (bs, _) = cfg.blk_ranges[b];
                for idx in bs..cfg.eff_ends[b] {
                    if guarded[idx - start] {
                        cur.clear_all();
                    } else {
                        if let Some(&rmw_addr) = cfg.hl_rmw_insts.get(&idx) {
                            cur.kill_addr_byte(rmw_addr);
                        }
                        cur.step(&kinds[idx], uchiguri_base, safe_ranges, fn_name);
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

        // #424.1: Byte-exact equivalence in `DupSpillState` is sound even for reused scratch
        // slots accessed as 1-byte in one BB and 2-byte in another; only require every accessed
        // byte to stay inside the function's verified `safe_ranges`.
        let in_safe = |addr: MemAddr, w: u16| -> bool {
            in_private_ranges(addr, uchiguri_base, safe_ranges)
                && (w == 1 || in_private_ranges(addr.add(1), uchiguri_base, safe_ranges))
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
                if let Some(&rmw_addr) = cfg.hl_rmw_insts.get(&idx) {
                    must_keep.insert((rmw_addr, 1));
                    cur.kill_addr_byte(rmw_addr);
                }
                if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                    && mnemonic == "ld"
                    && ops.len() == 2
                    && let Some(addr) = memory_address(&ops[1])
                    && in_private_ranges(addr, uchiguri_base, safe_ranges)
                    && reg_byte_indices(&ops[0]).is_some()
                {
                    let w = reg_byte_width(&ops[0]);
                    if in_safe(addr, w) {
                        let partners: Vec<MemAddr> = if w == 1 {
                            cur.equiv
                                .get(&addr)
                                .into_iter()
                                .flatten()
                                .copied()
                                .filter(|&y| y != addr && in_safe(y, 1))
                                .collect()
                        } else if let (Some(s0), Some(s1)) =
                            (cur.equiv.get(&addr), cur.equiv.get(&addr.add(1)))
                        {
                            s0.iter()
                                .copied()
                                .filter(|&y| y != addr && s1.contains(&y.add(1)) && in_safe(y, 2))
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
                cur.step(&kinds[idx], uchiguri_base, safe_ranges, fn_name);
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
            fn_name
                .and_then(|name| fn_sb_ranges.get(name))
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
                replace_line.insert(
                    idx,
                    LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![b::arg(&(ops[0])), b::mem(b::arg(&(best_y.format_imm())))],
                    )),
                );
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
pub(in crate::peephole) fn eliminate_dead_scratch_stores(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let mut combined_ranges: HashMap<String, Vec<(u16, u16)>> = fn_private_ranges.clone();
    for (k, &r) in fn_sb_ranges {
        combined_ranges.entry(k.clone()).or_default().push(r);
    }
    let fn_spans = partition_fn_spans(lines, &kinds, &combined_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let label_pos = build_label_positions(&kinds);

    for (start, end, range_opt) in fn_spans {
        let Some(ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let fn_sb = match &kinds[start] {
            RuleKind::Label(lbl) => fn_sb_ranges.get(lbl).copied(),
            _ => None,
        };
        let Some(cfg) = build_private_fn_cfg(lines, &kinds, start, end, uchiguri_base, ranges)
        else {
            if let Some((lo, hi)) = fn_sb
                && eliminate_dead_sb_stores_in_span(
                    lines,
                    &kinds,
                    start,
                    end,
                    uchiguri_base,
                    (lo, hi),
                    &mut out,
                )
            {
                changed = true;
            } else if fn_sb.is_none() {
                out.extend_from_slice(&lines[start..end]);
            }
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

        // Determine which CFG blocks start a new IR basic block (`is_bb_label`, i.e. `*_bb<N>`)
        // so single-block scratch (`fn_sb`) liveness is never propagated across IR BB boundaries
        // (e.g. a spurious high-byte 16-bit read in another BB cannot keep a dead SB store alive,
        // #912), while still preserving SB liveness across non-BB sub-labels inside one IR BB
        // (such as `*_tail*` from tail-merging or `*_cmp_ovf_*`).
        let is_ir_bb_entry: Vec<bool> = blk_ranges
            .iter()
            .map(|&(bs, _)| matches!(&kinds[bs], RuleKind::Label(lbl) if is_bb_label(lbl)))
            .collect();

        let mut live_in: Vec<HashSet<MemAddr>> = vec![HashSet::new(); nb];
        let mut live_out: Vec<HashSet<MemAddr>> = vec![HashSet::new(); nb];
        loop {
            let mut df_changed = false;
            for b in (0..nb).rev() {
                let mut lo = HashSet::new();
                for &s in &succs[b] {
                    if is_ir_bb_entry[s]
                        && let Some(sb) = fn_sb
                    {
                        for &byte_a in &live_in[s] {
                            if !in_private_ranges(byte_a, uchiguri_base, &[sb]) {
                                lo.insert(byte_a);
                            }
                        }
                    } else {
                        lo.extend(live_in[s].iter().copied());
                    }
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

        let mut drop = vec![false; end - start];
        for (b, &(bs, _)) in blk_ranges.iter().enumerate() {
            let mut live = live_out[b].clone();
            for idx in (bs..eff_ends[b]).rev() {
                // Guarded instructions still consume spill values. Only inhibit
                // deletion, not the backward transfer of byte liveness (#665).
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
                        if !any_live && !guarded[idx - start] {
                            drop[idx - start] = true;
                            changed = true;
                            let reg = ops[1].to_ascii_lowercase();
                            let next_surviving = ((idx + 1)..end).find(|&ni| {
                                !matches!(kinds[ni], RuleKind::EmptyOrComment) && !drop[ni - start]
                            });
                            let next_overwrites =
                                next_surviving.is_some_and(|ni| match &kinds[ni] {
                                    RuleKind::Inst {
                                        mnemonic: nm,
                                        ops: nops,
                                        ..
                                    } => {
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
                                });
                            let reg_dead = next_overwrites
                                || match reg.as_str() {
                                    "a" => reg_a_dead_after(
                                        &lines[..end],
                                        &kinds[..end],
                                        &label_pos,
                                        idx + 1,
                                    ),
                                    "hl" => reg_hl_dead_after(
                                        &lines[..end],
                                        &kinds[..end],
                                        &label_pos,
                                        idx + 1,
                                    ),
                                    _ => false,
                                };
                            if reg_dead
                                && let Some(prev_inst) = (bs..idx)
                                    .rev()
                                    .find(|&pi| !matches!(kinds[pi], RuleKind::EmptyOrComment))
                                && !guarded[prev_inst - start]
                                && !drop[prev_inst - start]
                                && let RuleKind::Inst {
                                    mnemonic: pm,
                                    ops: pops,
                                    ..
                                } = &kinds[prev_inst]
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

        let sb_excluded = fn_sb
            .is_some_and(|(lo, hi)| !safe_ranges.iter().any(|&(slo, shi)| slo <= lo && hi <= shi));
        if sb_excluded {
            let (lo, hi) = fn_sb.unwrap();
            let mut span_lines: Vec<LirLine> = Vec::with_capacity(end - start);
            for idx in start..end {
                if !drop[idx - start] {
                    span_lines.push(lines[idx].clone());
                }
            }
            let span_kinds: Vec<RuleKind> = span_lines.iter().map(rule_view).collect();
            if eliminate_dead_sb_stores_in_span(
                &span_lines,
                &span_kinds,
                0,
                span_lines.len(),
                uchiguri_base,
                (lo, hi),
                &mut out,
            ) {
                changed = true;
            }
        } else {
            for idx in start..end {
                if !drop[idx - start] {
                    out.push(lines[idx].clone());
                }
            }
        }
    }
    (out, changed)
}

/// Straight-line per-BB fallback for single-block scratch slots (`fn_sb_ranges`) in functions
/// where full CFG construction bails out (e.g. inline asm `jp (iy)` / `ldi`) or where an
/// unrelated basic block's `ld hl, __aun_ram + k` excluded the single-block range from
/// `cfg.safe_ranges` (#912).
fn eliminate_dead_sb_stores_in_span(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    uchiguri_base: Option<u16>,
    sb_range: (u16, u16),
    out: &mut LineBuffer,
) -> bool {
    let (lo, hi) = sb_range;
    let is_ram_addr_load = |mnemonic: &str, ops: &crate::peephole::view::Ops| -> bool {
        mnemonic == "ld"
            && ops.len() == 2
            && matches!(
                ops[0].to_ascii_lowercase().as_str(),
                "hl" | "de" | "bc" | "ix" | "iy"
            )
            && !ops[1].starts_with('(')
            && (if uchiguri_base.is_some() {
                ops[1].contains("__aun_ram")
            } else {
                immediate_value(&ops[1]).is_some_and(|a| a >= lo && a < hi)
            })
    };

    // Pre-mark straight-line BB segments that materialize a `__aun_ram`/scratch address into a
    // register pair. Single-block scratch slots are never live across BB boundaries and never
    // have their address taken in IR, so an indirect `(hl)`/`(de)`/`(bc)` in a BB with no
    // RAM-address load cannot alias a single-block scratch slot.
    let mut bb_has_ram_addr = vec![false; end - start];
    let mut seg_start = start;
    let mut seg_flag = false;
    for idx in start..end {
        match &kinds[idx] {
            RuleKind::Label(_) | RuleKind::Directive => {
                if seg_flag {
                    bb_has_ram_addr[(seg_start - start)..(idx - start)].fill(true);
                }
                seg_start = idx + 1;
                seg_flag = false;
            }
            RuleKind::Inst { mnemonic, ops, .. } => {
                if is_ram_addr_load(mnemonic, ops) {
                    seg_flag = true;
                }
                if matches!(
                    mnemonic.as_str(),
                    "jp" | "jr" | "djnz" | "ret" | "reti" | "retn" | "halt"
                ) {
                    if seg_flag {
                        bb_has_ram_addr[(seg_start - start)..=(idx - start)].fill(true);
                    }
                    seg_start = idx + 1;
                    seg_flag = false;
                }
            }
            RuleKind::EmptyOrComment => {}
        }
    }
    if seg_flag && seg_start < end {
        bb_has_ram_addr[(seg_start - start)..(end - start)].fill(true);
    }

    let mut drop = vec![false; end - start];
    let mut changed = false;
    let mut live_bytes: HashSet<MemAddr> = HashSet::new();
    let mut all_sb_live = false;
    let mut in_guard = false;
    for idx in (start..end).rev() {
        let region = lines[idx].annotations.region;
        if region == Some(LirRegion::VolatileEnd) || region == Some(LirRegion::AsmEnd) {
            in_guard = true;
            continue;
        }
        if region == Some(LirRegion::VolatileBegin) || region == Some(LirRegion::AsmBegin) {
            in_guard = false;
            continue;
        }
        if in_guard {
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                && mnemonic == "ld"
                && ops.len() == 2
                && let Some(addr) = memory_address(&ops[1])
            {
                for off in 0..reg_byte_width(&ops[0]) {
                    live_bytes.insert(addr.add(off));
                }
            }
            continue;
        }
        match &kinds[idx] {
            RuleKind::EmptyOrComment => {}
            RuleKind::Label(_) | RuleKind::Directive => {
                live_bytes.clear();
                all_sb_live = false;
            }
            RuleKind::Inst { mnemonic, ops, .. } => {
                if matches!(
                    mnemonic.as_str(),
                    "jp" | "jr" | "djnz" | "ret" | "reti" | "retn" | "halt"
                ) {
                    live_bytes.clear();
                    all_sb_live = false;
                    continue;
                }
                if mnemonic == "ld" && ops.len() == 2 {
                    if let Some(addr) = memory_address(&ops[0]) {
                        let w = reg_byte_width(&ops[1]);
                        let all_sb = (0..w).all(|off| {
                            in_private_ranges(addr.add(off), uchiguri_base, &[(lo, hi)])
                        });
                        if all_sb
                            && !all_sb_live
                            && (0..w).all(|off| !live_bytes.contains(&addr.add(off)))
                        {
                            drop[idx - start] = true;
                            changed = true;
                            continue;
                        }
                        for off in 0..w {
                            live_bytes.remove(&addr.add(off));
                        }
                        continue;
                    }
                    if is_ram_addr_load(mnemonic, ops) {
                        all_sb_live = true;
                        continue;
                    }
                    if let Some(addr) = memory_address(&ops[1]) {
                        for off in 0..reg_byte_width(&ops[0]) {
                            live_bytes.insert(addr.add(off));
                        }
                        continue;
                    }
                }
                if bb_has_ram_addr[idx - start]
                    && ops.iter().any(|o| {
                        let t = o.trim();
                        t.starts_with('(') && t.ends_with(')') && memory_address(o).is_none()
                    })
                {
                    all_sb_live = true;
                }
            }
        }
    }
    for idx in start..end {
        if !drop[idx - start] {
            out.push(lines[idx].clone());
        }
    }
    changed
}

fn safe_to_reorder_before_global_store(
    kind: &RuleKind,
    s2: MemAddr,
    sz: u16,
    uchiguri_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
) -> bool {
    match kind {
        RuleKind::EmptyOrComment => true,
        RuleKind::Label(_) | RuleKind::Directive => false,
        RuleKind::Inst { mnemonic, ops, .. } => {
            if matches!(
                mnemonic.as_str(),
                "call"
                    | "rst"
                    | "in"
                    | "out"
                    | "jp"
                    | "jr"
                    | "djnz"
                    | "ret"
                    | "reti"
                    | "retn"
                    | "halt"
                    | "di"
                    | "ei"
                    | "ldir"
                    | "lddr"
                    | "ldi"
                    | "ldd"
                    | "cpir"
                    | "cpdr"
                    | "cpi"
                    | "cpd"
                    | "push"
            ) {
                return false;
            }
            if mnemonic == "pop" {
                return true;
            }
            if !ops.iter().any(|op| op.as_str().contains('(')) {
                return true;
            }
            if mnemonic == "ld" && ops.len() == 2 {
                if let Some(dst_a) = memory_address(&ops[0]) {
                    let w = reg_byte_width(&ops[1]);
                    return in_private_ranges(dst_a, uchiguri_base, priv_ranges)
                        && (w == 1 || in_private_ranges(dst_a.add(1), uchiguri_base, priv_ranges))
                        && !mem_ranges_overlap(dst_a, w, s2, sz);
                }
                if let Some(src_a) = memory_address(&ops[1]) {
                    let w = reg_byte_width(&ops[0]);
                    return !mem_ranges_overlap(src_a, w, s2, sz);
                }
            }
            false
        }
    }
}

pub(in crate::peephole) fn coalesce_forward_store_copies(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let (mut cur, mut any_changed) =
        coalesce_forward_store_copies_once(lines, fn_private_ranges, fn_sb_ranges);
    for _ in 0..7 {
        if !any_changed {
            break;
        }
        let (next, changed) =
            coalesce_forward_store_copies_once(&cur, fn_private_ranges, fn_sb_ranges);
        cur = next;
        if !changed {
            break;
        }
    }
    if !fn_private_ranges.is_empty() {
        let (next, changed) =
            coalesce_cross_bb_private_slot_copies(&cur, fn_private_ranges, fn_sb_ranges);
        if changed {
            cur = next;
            any_changed = true;
        }
    }
    (cur, any_changed)
}

fn coalesce_forward_store_copies_once(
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
        let priv_ranges = priv_opt.unwrap_or(&[]);
        if sb_opt.is_none() && priv_ranges.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        let (sb_lo, sb_hi) = sb_opt.unwrap_or((0, 0));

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
            let s1_is_private = addr_in_sb(s1, uchiguri_base, sz, sb_lo, sb_hi)
                || (in_private_ranges(s1, uchiguri_base, priv_ranges)
                    && (sz == 1 || in_private_ranges(s1.add(1), uchiguri_base, priv_ranges)));
            if !s1_is_private {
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
                        ops: kops,
                        ..
                    } => {
                        if matches!(
                            km.as_str(),
                            "jp" | "jr"
                                | "djnz"
                                | "call"
                                | "ret"
                                | "reti"
                                | "retn"
                                | "rst"
                                | "halt"
                                | "in"
                                | "out"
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
                                    ops: cops,
                                    ..
                                } = &kinds[copy_idx]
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

            // Allow S2 in function-private RAM, OR a non-volatile global store when every
            // intervening instruction is provably disjoint from S2 (e.g. #424 u32 global add).
            let s2_is_private = in_private_ranges(s2, uchiguri_base, priv_ranges);
            if !s2_is_private {
                if !((idx + 1)..load_idx).all(|k| {
                    safe_to_reorder_before_global_store(
                        &kinds[k],
                        s2,
                        sz,
                        uchiguri_base,
                        priv_ranges,
                    )
                }) {
                    continue;
                }
            } else {
                let s2_touched =
                    ((idx + 1)..load_idx).any(|k| inst_touches_mem_range_sz(&kinds[k], s2, sz));
                if s2_touched {
                    continue;
                }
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
                if let RuleKind::Inst {
                    mnemonic: km,
                    ops: kops,
                    ..
                } = &kinds[k]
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

            let adjacent = next_non_comment(&kinds, idx + 1) == Some(load_idx);
            let reg_dead = adjacent
                || if sz == 1 {
                    reg_a_dead_after(lines, &kinds, &label_pos, copy_idx + 1)
                } else {
                    reg_hl_dead_after(lines, &kinds, &label_pos, copy_idx + 1)
                };

            for k in idx..=copy_idx {
                touched.insert(k);
            }
            replace.insert(
                idx,
                Some(LirLine::from(b::build(
                    b::Opcode::Ld,
                    vec![b::arg(&(s2_text)), b::arg(&(reg_lower))],
                ))),
            );
            if reg_dead {
                replace.insert(load_idx, None);
                replace.insert(copy_idx, None);
            } else {
                replace.insert(
                    load_idx,
                    Some(LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![b::arg(&(reg_lower)), b::arg(&(s2_text))],
                    ))),
                );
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

/// Coalesces single-def, single-use private scratch slots into destination local slots
/// (such as struct-literal fields) across basic blocks (#818):
/// ```asm
///     ld (S1), r1       ; sole write to non-address-taken private slot S1
///     ...               ; branches/straight-line ops not touching or aliasing S2
///     ld r2, (S1)       ; sole read of S1
///     ld (S2), r2       ; copy into private local slot S2 (e.g. local struct field)
/// ```
/// Rewrites `ld (S1), r1` directly to `ld (S2), r1` and removes the redundant copy.
fn coalesce_cross_bb_private_slot_copies(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    fn_sb_ranges: &HashMap<String, (u16, u16)>,
) -> (LineBuffer, bool) {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let label_pos_ref: HashMap<&str, usize> =
        label_pos.iter().map(|(k, &v)| (k.as_str(), v)).collect();
    let fn_spans = partition_fn_spans(lines, &kinds, fn_private_ranges);

    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut any_changed = false;

    for (start, end, range_opt) in fn_spans {
        let Some(priv_ranges) = range_opt.filter(|r| !r.is_empty()) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let (sb_lo, sb_hi) = match &kinds[start] {
            RuleKind::Label(lbl) => fn_sb_ranges.get(lbl).copied().unwrap_or((0, 0)),
            _ => (0, 0),
        };
        let Some(cfg) = build_private_fn_cfg(lines, &kinds, start, end, uchiguri_base, priv_ranges)
        else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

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

        // Map each line index in `start..end` to its basic block id.
        let mut line_to_blk = vec![usize::MAX; end - start];
        for (bid, &(bs, be)) in cfg.blk_ranges.iter().enumerate() {
            for idx in bs..be {
                line_to_blk[idx - start] = bid;
            }
        }

        // Track per-BB HL-indirect private byte store chains (`ld hl, <priv>; ld (hl), x; inc hl; ...`)
        // whose HL value never escapes beyond the local store chain.
        let mut known_hl_store: HashMap<usize, MemAddr> = HashMap::new();
        let mut known_hl_setup: HashSet<usize> = HashSet::new();
        let hl_mask = crate::lir::RegSet::r16(crate::lir::Reg16::HL);
        for &(bs, be) in &cfg.blk_ranges {
            let mut cur_hl: Option<(usize, MemAddr)> = None;
            let mut chain_escaped = false;
            for (idx, kind) in kinds.iter().enumerate().take(be).skip(bs) {
                let RuleKind::Inst {
                    mnemonic,
                    ops,
                    inst,
                } = kind
                else {
                    continue;
                };
                if mnemonic == "ld" && ops.len() == 2 && ops[0].trim().eq_ignore_ascii_case("hl") {
                    // Previous HL chain is overwritten cleanly without escaping!
                    if let Some((setup_idx, _)) = cur_hl.take()
                        && !chain_escaped
                    {
                        known_hl_setup.insert(setup_idx);
                    }
                    chain_escaped = false;
                    let priv_addr = if uchiguri_base.is_none() {
                        immediate_value(&ops[1])
                            .filter(|&imm| in_ranges(imm, priv_ranges))
                            .map(MemAddr::Fixed)
                    } else {
                        uchiguri_base.and_then(|base| {
                            uchiguri_immediate(&ops[1])
                                .filter(|&off| in_ranges(base.wrapping_add(off), priv_ranges))
                                .map(MemAddr::Uchiguri)
                        })
                    };
                    if let Some(addr) = priv_addr {
                        cur_hl = Some((idx, addr));
                    }
                    continue;
                }
                if let Some((setup_idx, addr)) = cur_hl {
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && ops[0].trim().eq_ignore_ascii_case("(hl)")
                    {
                        known_hl_store.insert(idx, addr);
                        continue;
                    }
                    if mnemonic == "inc"
                        && ops.len() == 1
                        && ops[0].trim().eq_ignore_ascii_case("hl")
                    {
                        cur_hl = Some((setup_idx, addr.add(1)));
                        continue;
                    }
                    let eff = inst.effects();
                    let overwrites_hl =
                        eff.writes.contains(hl_mask) && !eff.reads.intersects(hl_mask);
                    if overwrites_hl {
                        if !chain_escaped {
                            known_hl_setup.insert(setup_idx);
                        }
                        cur_hl = None;
                        chain_escaped = false;
                    } else if eff.reads.intersects(hl_mask) || eff.writes.intersects(hl_mask) {
                        chain_escaped = true;
                        cur_hl = None;
                    }
                }
            }
            if let Some((setup_idx, _)) = cur_hl
                && !chain_escaped
                && reg_hl_dead_after(lines, &kinds, &label_pos, be)
            {
                known_hl_setup.insert(setup_idx);
            }
        }

        // Check whether every `ld rr, &priv` in the function is either a local HL store chain
        // or immediately passed to a direct `call`/`jp` (the standard `ext_draw(&op)` pattern).
        let mut priv_addr_imm_sites: HashSet<usize> = HashSet::new();
        let mut priv_addr_escapes_to_reg = false;
        for idx in start..end {
            if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[idx]
                && mnemonic == "ld"
                && ops.len() == 2
            {
                let takes_priv = if uchiguri_base.is_none() {
                    immediate_value(&ops[1]).is_some_and(|imm| in_ranges(imm, priv_ranges))
                } else {
                    uchiguri_immediate(&ops[1]).is_some()
                };
                if takes_priv && !known_hl_setup.contains(&idx) {
                    priv_addr_imm_sites.insert(idx);
                    let dst_r = ops[0].trim().to_ascii_lowercase();
                    let next_is_direct_call_or_jp =
                        next_non_comment(&kinds, idx + 1).is_some_and(|ni| {
                            ni < end
                                && matches!(
                                    &kinds[ni],
                                    RuleKind::Inst { mnemonic: nm, ops: nops, .. }
                                        if matches!(nm.as_str(), "call" | "jp")
                                            && nops.len() == 1
                                            && !nops[0].trim().starts_with('(')
                                )
                        });
                    if !(matches!(dst_r.as_str(), "hl" | "de" | "bc") && next_is_direct_call_or_jp)
                    {
                        priv_addr_escapes_to_reg = true;
                    }
                }
            }
        }

        // Record all direct writes and reads per private byte address.
        let mut byte_writes: HashMap<MemAddr, Vec<(usize, MemAddr, u16, String)>> = HashMap::new();
        let mut byte_reads: HashMap<MemAddr, Vec<(usize, MemAddr, u16, String)>> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let RuleKind::Inst { mnemonic, ops, .. } = kind else {
                continue;
            };
            if mnemonic != "ld" || ops.len() != 2 {
                continue;
            }
            if let Some(addr) = memory_address(&ops[0]) {
                let r = ops[1].trim().to_ascii_lowercase();
                let sz = match r.as_str() {
                    "a" => 1u16,
                    "hl" | "de" | "bc" | "ix" | "iy" | "sp" => 2u16,
                    _ => 0u16,
                };
                if sz > 0 && in_private_ranges(addr, uchiguri_base, priv_ranges) {
                    for off in 0..sz {
                        byte_writes.entry(addr.add(off)).or_default().push((
                            idx,
                            addr,
                            sz,
                            r.clone(),
                        ));
                    }
                }
            } else if let Some(addr) = memory_address(&ops[1]) {
                let r = ops[0].trim().to_ascii_lowercase();
                let sz = match r.as_str() {
                    "a" => 1u16,
                    "hl" | "de" | "bc" | "ix" | "iy" | "sp" => 2u16,
                    _ => 0u16,
                };
                if sz > 0 && in_private_ranges(addr, uchiguri_base, priv_ranges) {
                    for off in 0..sz {
                        byte_reads.entry(addr.add(off)).or_default().push((
                            idx,
                            addr,
                            sz,
                            r.clone(),
                        ));
                    }
                }
            }
        }

        let mut replace: HashMap<usize, Option<LirLine>> = HashMap::new();
        let mut touched: HashSet<usize> = HashSet::new();
        let mut claimed_s2_bytes: HashSet<MemAddr> = HashSet::new();

        for load_idx in start..end {
            if guarded[load_idx - start] || touched.contains(&load_idx) {
                continue;
            }
            let RuleKind::Inst { mnemonic, ops, .. } = &kinds[load_idx] else {
                continue;
            };
            if mnemonic != "ld" || ops.len() != 2 {
                continue;
            }
            let r2 = ops[0].trim().to_ascii_lowercase();
            let sz: u16 = match r2.as_str() {
                "a" => 1,
                "hl" | "de" | "bc" => 2,
                _ => continue,
            };
            let Some(s1) = memory_address(&ops[1]) else {
                continue;
            };
            // S1 must be strictly in `safe_ranges` (private, never address-taken).
            let s1_safe =
                (0..sz).all(|off| in_private_ranges(s1.add(off), uchiguri_base, &cfg.safe_ranges));
            if !s1_safe {
                continue;
            }
            // Immediately followed in the same basic block by either:
            // (a) `ld (S2), r2`, or
            // (b) for `r2 == "a"`: `ld hl, S2; ld (hl), a` (HL-indirect store setup).
            let Some(next1) = next_non_comment(&kinds, load_idx + 1) else {
                continue;
            };
            if next1 >= end
                || guarded[next1 - start]
                || touched.contains(&next1)
                || line_to_blk[next1 - start] != line_to_blk[load_idx - start]
            {
                continue;
            }
            let (copy_idx, s2, s2_sym) = match &kinds[next1] {
                RuleKind::Inst {
                    mnemonic: cm,
                    ops: cops,
                    inst: LirInst::StMem8 { addr: sym, .. } | LirInst::St16Mem { addr: sym, .. },
                } if cm == "ld"
                    && cops.len() == 2
                    && cops[1].trim().eq_ignore_ascii_case(&r2)
                    && memory_address(&cops[0]).is_some() =>
                {
                    (next1, memory_address(&cops[0]).unwrap(), sym.clone())
                }
                RuleKind::Inst {
                    mnemonic: cm,
                    ops: cops,
                    inst: LirInst::Ld16Imm { val: sym, .. },
                } if r2 == "a"
                    && cm == "ld"
                    && cops.len() == 2
                    && cops[0].trim().eq_ignore_ascii_case("hl") =>
                {
                    let Some(next2) = next_non_comment(&kinds, next1 + 1) else {
                        continue;
                    };
                    if next2 >= end
                        || guarded[next2 - start]
                        || touched.contains(&next2)
                        || line_to_blk[next2 - start] != line_to_blk[load_idx - start]
                    {
                        continue;
                    }
                    let is_hl_store_a = matches!(
                        &kinds[next2],
                        RuleKind::Inst { mnemonic: m2, ops: o2, .. }
                            if m2 == "ld"
                                && o2.len() == 2
                                && o2[0].trim().eq_ignore_ascii_case("(hl)")
                                && o2[1].trim().eq_ignore_ascii_case("a")
                    );
                    let Some(&addr) = known_hl_store.get(&next2) else {
                        continue;
                    };
                    if !is_hl_store_a {
                        continue;
                    }
                    (next2, addr, sym.clone())
                }
                _ => continue,
            };
            if s2 == s1 || mem_ranges_overlap(s1, sz, s2, sz) {
                continue;
            }
            let s2_in_priv =
                (0..sz).all(|off| in_private_ranges(s2.add(off), uchiguri_base, priv_ranges));
            // Allow S2 in private RAM OR in `__aun_ram` (e.g. an escaped local struct literal
            // whose `&op` is passed to a call after initialization). When `!s2_in_priv`, we
            // additionally require that every path from `store_idx` reaches `load_idx`.
            let s2_is_uchiguri = matches!(s2, MemAddr::Uchiguri(_));
            if (!s2_in_priv && !s2_is_uchiguri)
                || (0..sz).any(|off| claimed_s2_bytes.contains(&s2.add(off)))
            {
                continue;
            }

            // Verify S1..S1+sz has `load_idx` as its sole read and exactly one matching-width
            // direct write `store_idx` across the entire function, and no RMW touches.
            let sole_read = (0..sz).all(|off| {
                byte_reads.get(&s1.add(off)).is_some_and(|v| {
                    v.len() == 1 && v[0].0 == load_idx && v[0].1 == s1 && v[0].2 == sz
                })
            });
            if !sole_read {
                continue;
            }
            let Some(w0) = byte_writes.get(&s1).filter(|v| v.len() == 1).map(|v| &v[0]) else {
                continue;
            };
            let (store_idx, w_addr, w_sz, ref r1) = *w0;
            if w_addr != s1
                || w_sz != sz
                || guarded[store_idx - start]
                || touched.contains(&store_idx)
            {
                continue;
            }
            let sole_write = (0..sz).all(|off| {
                byte_writes
                    .get(&s1.add(off))
                    .is_some_and(|v| v.len() == 1 && v[0].0 == store_idx)
            });
            if !sole_write {
                continue;
            }
            if cfg
                .hl_rmw_insts
                .values()
                .any(|&a| mem_ranges_overlap(a, 1, s1, sz))
            {
                continue;
            }

            // Walk all CFG paths starting right after `store_idx` (stopping at `load_idx`)
            // and verify S2 is never touched, aliased, or clobbered before `load_idx`, and
            // `store_idx` is not re-entered before reaching `load_idx`.
            let store_bb = line_to_blk[store_idx - start];
            let copy_bb = line_to_blk[load_idx - start];
            if store_bb == usize::MAX || copy_bb == usize::MAX {
                continue;
            }
            // Never move a store to a single-block (`fn_sb_ranges`) scratch slot into an
            // earlier basic block — `eliminate_dead_bb_scratch_stores` treats SB slots as
            // dead across every basic block boundary.
            if store_bb != copy_bb && addr_in_sb(s2, uchiguri_base, sz, sb_lo, sb_hi) {
                continue;
            }
            let s2_safe =
                (0..sz).all(|off| in_private_ranges(s2.add(off), uchiguri_base, &cfg.safe_ranges));

            let inst_ok = |k: usize| -> bool {
                if guarded[k - start] {
                    return false;
                }
                if inst_touches_mem_range_sz(&kinds[k], s2, sz) {
                    return false;
                }
                if cfg
                    .hl_rmw_insts
                    .get(&k)
                    .is_some_and(|&a| mem_ranges_overlap(a, 1, s2, sz))
                {
                    return false;
                }
                if let RuleKind::Inst {
                    mnemonic: km,
                    ops: kops,
                    inst,
                } = &kinds[k]
                {
                    if matches!(
                        km.as_str(),
                        "call" | "rst" | "halt" | "in" | "out" | "reti" | "retn"
                    ) {
                        return false;
                    }
                    if km == "jp" && kops.len() == 1 && kops[0].trim().starts_with('(') {
                        return false;
                    }
                    if !s2_safe {
                        if priv_addr_imm_sites.contains(&k) {
                            return false;
                        }
                        if let Some(&hl_addr) = known_hl_store.get(&k) {
                            if mem_ranges_overlap(hl_addr, 1, s2, sz) {
                                return false;
                            }
                            return true;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque() {
                            return false;
                        }
                        let has_indirect_write = eff.memory.iter().flatten().any(|m| {
                            matches!(
                                m.kind,
                                crate::lir::MemoryKind::Write | crate::lir::MemoryKind::ReadWrite
                            ) && !matches!(m.address, crate::lir::MemoryAddress::Fixed(_))
                        });
                        if has_indirect_write {
                            return false;
                        }
                        if !s2_in_priv || priv_addr_escapes_to_reg {
                            let has_indirect_read = eff.memory.iter().flatten().any(|m| {
                                matches!(
                                    m.kind,
                                    crate::lir::MemoryKind::Read
                                        | crate::lir::MemoryKind::ReadWrite
                                ) && !matches!(m.address, crate::lir::MemoryAddress::Fixed(_))
                            });
                            if has_indirect_read {
                                return false;
                            }
                        }
                    }
                }
                true
            };

            let mut path_ok = true;
            let mut reached_copy = false;
            if store_bb == copy_bb {
                if store_idx >= load_idx {
                    continue;
                }
                for k in (store_idx + 1)..load_idx {
                    if !inst_ok(k) {
                        path_ok = false;
                        break;
                    }
                }
                reached_copy = true;
            } else {
                // Check remainder of `store_bb` after `store_idx`.
                for k in (store_idx + 1)..cfg.eff_ends[store_bb] {
                    if !inst_ok(k) {
                        path_ok = false;
                        break;
                    }
                }
                if path_ok {
                    if !s2_in_priv && cfg.succs[store_bb].is_empty() {
                        path_ok = false;
                    }
                    let mut worklist: Vec<usize> = cfg.succs[store_bb].clone();
                    let mut visited: HashSet<usize> = HashSet::new();
                    while path_ok && let Some(bid) = worklist.pop() {
                        if bid == store_bb {
                            // Can loop back to `store_idx` before hitting `load_idx`.
                            path_ok = false;
                            break;
                        }
                        if !visited.insert(bid) {
                            continue;
                        }
                        let (bs, _) = cfg.blk_ranges[bid];
                        if bid == copy_bb {
                            reached_copy = true;
                            for k in bs..load_idx {
                                if !inst_ok(k) {
                                    path_ok = false;
                                    break;
                                }
                            }
                            if !path_ok {
                                break;
                            }
                            // Stop walking past `load_idx`.
                            continue;
                        }
                        for k in bs..cfg.eff_ends[bid] {
                            if !inst_ok(k) {
                                path_ok = false;
                                break;
                            }
                        }
                        if !path_ok {
                            break;
                        }
                        if !s2_in_priv && cfg.succs[bid].is_empty() {
                            // Non-private (escaped local) S2 must not be written speculatively
                            // on a path that exits without reaching `copy_idx`.
                            path_ok = false;
                            break;
                        }
                        for &s in &cfg.succs[bid] {
                            worklist.push(s);
                        }
                    }
                    if path_ok && reached_copy {
                        // Reject if `copy_bb` can be re-entered after `copy_idx` without
                        // re-executing `store_bb`: `S1` is loop-invariant over that cycle
                        // while `S2` may be mutated before the next visit to `load_idx`.
                        let mut reenter_wl: Vec<usize> = cfg.succs[copy_bb].clone();
                        let mut reenter_vis: HashSet<usize> = HashSet::new();
                        while let Some(bid) = reenter_wl.pop() {
                            if bid == store_bb {
                                continue;
                            }
                            if bid == copy_bb {
                                path_ok = false;
                                break;
                            }
                            if !reenter_vis.insert(bid) {
                                continue;
                            }
                            for &s in &cfg.succs[bid] {
                                reenter_wl.push(s);
                            }
                        }
                    }
                }
            }
            if !path_ok || !reached_copy {
                continue;
            }

            let reg_dead = match r2.as_str() {
                "a" => reg_a_dead_after(lines, &kinds, &label_pos, copy_idx + 1),
                "hl" => reg_hl_dead_after(lines, &kinds, &label_pos, copy_idx + 1),
                "de" => super::super::loop_hl::is_regpair_dead_from(
                    lines,
                    &kinds,
                    &label_pos_ref,
                    end,
                    &[copy_idx + 1],
                    crate::lir::Reg16::DE,
                ),
                "bc" => super::super::loop_hl::is_regpair_dead_from(
                    lines,
                    &kinds,
                    &label_pos_ref,
                    end,
                    &[copy_idx + 1],
                    crate::lir::Reg16::BC,
                ),
                _ => false,
            };

            touched.insert(store_idx);
            touched.insert(load_idx);
            touched.insert(copy_idx);
            for off in 0..sz {
                claimed_s2_bytes.insert(s2.add(off));
            }
            let new_store = match r1.as_str() {
                "a" => LirInst::StMem8 {
                    addr: s2_sym.clone(),
                    src: crate::lir::Reg8::A,
                },
                "hl" => LirInst::St16Mem {
                    addr: s2_sym.clone(),
                    src: crate::lir::Reg16::HL,
                },
                "de" => LirInst::St16Mem {
                    addr: s2_sym.clone(),
                    src: crate::lir::Reg16::DE,
                },
                "bc" => LirInst::St16Mem {
                    addr: s2_sym.clone(),
                    src: crate::lir::Reg16::BC,
                },
                _ => continue,
            };
            replace.insert(store_idx, Some(LirLine::from(new_store)));
            if reg_dead {
                replace.insert(load_idx, None);
                replace.insert(copy_idx, None);
            } else {
                let new_load = match r2.as_str() {
                    "a" => LirInst::LdMem8 {
                        dst: crate::lir::Reg8::A,
                        addr: s2_sym,
                    },
                    "hl" => LirInst::Ld16Mem {
                        dst: crate::lir::Reg16::HL,
                        addr: s2_sym,
                    },
                    "de" => LirInst::Ld16Mem {
                        dst: crate::lir::Reg16::DE,
                        addr: s2_sym,
                    },
                    "bc" => LirInst::Ld16Mem {
                        dst: crate::lir::Reg16::BC,
                        addr: s2_sym,
                    },
                    _ => continue,
                };
                replace.insert(load_idx, Some(LirLine::from(new_load)));
                replace.insert(copy_idx, None);
            }
            any_changed = true;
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

    (out, any_changed)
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
pub(in crate::peephole) fn rematerialize_indexed_spills(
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
            RuleKind::Label(lbl)
                if !guard && (cur_fn.is_none() || !is_intra_fn_label(lbl, cur_fn)) =>
            {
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
        let Some(("ld", [lo_reg, lo_src])) = inst(idx) else {
            continue;
        };
        let Some(i1) = next_non_comment(&kinds, idx + 1) else {
            continue;
        };
        let Some(i2) = i1
            .checked_add(0)
            .and_then(|i| next_non_comment(&kinds, i + 1))
        else {
            continue;
        };
        let (Some(("ld", [hi_reg, hi_src])), Some(("ld", [st_dst, st_src]))) = (inst(i1), inst(i2))
        else {
            continue;
        };
        let idx_reg = if ix_displacement(lo_src).is_some() {
            "ix"
        } else {
            "iy"
        };
        let disp = |op: &Operand| {
            if idx_reg == "ix" {
                ix_displacement(op)
            } else {
                iy_displacement(op)
            }
        };
        let (Some(d), Some(d1)) = (disp(lo_src), disp(hi_src)) else {
            continue;
        };
        let Some(slot) = memory_address(st_dst) else {
            continue;
        };
        if !lo_reg.eq_ignore_ascii_case("l")
            || !hi_reg.eq_ignore_ascii_case("h")
            || i16::from(d1) != i16::from(d) + 1
            || !st_src.eq_ignore_ascii_case("hl")
            || !addr_in_sb(slot, uchiguri_base, 2, sb_lo, sb_hi)
            || !reg_hl_dead_after(lines, &kinds, &label_pos, i2 + 1)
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
                RuleKind::Inst {
                    mnemonic: m, ops, ..
                } => {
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
                    let RuleKind::Inst { inst, .. } = &kinds[k] else {
                        unreachable!()
                    };
                    let writes_mem = writes_nonstack_memory(inst);
                    // A write may only target other fixed addresses that miss `S`.
                    let safe_write = m == "ld"
                        && ops.len() == 2
                        && memory_address(&ops[0])
                            .is_some_and(|a| !mem_ranges_overlap(a, 2, slot, 2));
                    let touches_idx_reg =
                        ops.iter().any(|o| o.trim().eq_ignore_ascii_case(idx_reg));
                    if matches!(
                        m.as_str(),
                        "jp" | "jr" | "djnz" | "call" | "rst" | "ret" | "reti" | "retn" | "halt"
                    ) || (writes_mem && !safe_write)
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
                LirLine::from(b::build(
                    b::Opcode::Ld,
                    vec![b::arg(&(lo)), b::arg(&(lo_src))],
                )),
                LirLine::from(b::build(
                    b::Opcode::Ld,
                    vec![b::arg(&(hi)), b::arg(&(hi_src))],
                )),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coalesce_duplicate_private_spills_kills_on_hl_rmw_inc() {
        // Issue #780: `ld hl, __aun_ram + 15; inc (hl)` and `ld hl, __aun_ram + 16; inc (hl)`
        // are recognized as `hl_rmw_insts` by `build_private_fn_cfg` so their range stays in
        // `safe_ranges`. `coalesce_duplicate_private_spills` must kill their equivalence on
        // `inc (hl)` / `dec (hl)` instead of aliasing reads of `+16` to `+15`.
        let src = "\
__aun_ram equ 0xC000
_f:
    xor a
    ld (__aun_ram + 15), a
    ld (__aun_ram + 16), a
_f_loop:
    ld hl, __aun_ram + 15
    inc (hl)
    ld hl, __aun_ram + 15
    inc (hl)
    ld a, (__aun_ram + 16)
    ld (0xD000), a
    ld hl, __aun_ram + 16
    inc (hl)
    ld a, (__aun_ram + 16)
    cp 0x03
    jr c, _f_loop
    ret
";
        let lines = LirLine::parse_legacy_lines(&src.lines().map(String::from).collect::<Vec<_>>());
        let mut priv_ranges = HashMap::new();
        priv_ranges.insert("_f".to_string(), vec![(0xC000, 0xC020)]);
        let (out, _changed) =
            coalesce_duplicate_private_spills(&lines, &priv_ranges, &HashMap::new());
        let rendered = LirLine::into_legacy_lines(out.into_vec()).join("\n");
        assert_eq!(
            rendered.matches("ld a, (__aun_ram + 16)").count(),
            2,
            "reads of __aun_ram + 16 must not be aliased to __aun_ram + 15 after inc (hl):\n{rendered}"
        );
    }

    #[test]
    fn issue912_dead_stores_in_disjoint_private_and_single_block_ranges() {
        let asm = "__aun_ram = 0xC000
foo:
    ld (__aun_ram + 2), hl
    ld (__aun_ram + 10), de
    ld (__aun_ram + 6), hl
    ret";
        let ranges = HashMap::from([("foo".to_string(), vec![(0xc000, 0xc004)])]);
        let sb = HashMap::from([("foo".to_string(), (0xc008, 0xc00c))]);
        let lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
        let (out, _) = eliminate_dead_scratch_stores(&lines, &ranges, &sb);
        let got = out.join("\n");
        assert!(!got.contains("__aun_ram + 2"), "{got}");
        assert!(!got.contains("__aun_ram + 10"), "{got}");
        assert!(got.contains("__aun_ram + 6"), "{got}");
    }

    #[test]
    fn issue912_sb_dead_stores_eliminated_when_other_bb_uses_hl_static_base() {
        // Repro for #912 comment: another BB has `ld hl, __aun_ram + 47` inside the same
        // single-block scratch range, which excludes that range from `cfg.safe_ranges`.
        // Dead SB stores in clean BBs (including one followed by `ld a, (hl)` dereferencing a
        // non-RAM pointer) must still be eliminated, while a store in a BB that loads
        // `ld hl, __aun_ram + ...` before `(hl)` must be preserved.
        let asm = "__aun_ram = 0xC000
foo:
    ld hl, __aun_ram + 47
    ld a, (hl)
    jr z, foo_bb2
foo_bb1:
    ld h, 0x00
    add hl, de
    ld (__aun_ram + 52), hl
    ld a, (hl)
    ld (__aun_ram + 112), a
    ret
foo_bb2:
    ld hl, __aun_ram + 50
    ld (__aun_ram + 50), a
    ld a, (hl)
    ret";
        let ranges = HashMap::from([("foo".to_string(), vec![(0xc000, 0xc040)])]);
        let sb = HashMap::from([("foo".to_string(), (0xc02e, 0xc038))]);
        let lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
        let (out, changed) = eliminate_dead_scratch_stores(&lines, &ranges, &sb);
        let got = out.join("\n");
        assert!(changed, "expected dead SB store to be eliminated:\n{got}");
        assert!(
            !got.contains("ld (__aun_ram + 52), hl"),
            "dead SB store in clean BB followed by ld a, (hl) must be dropped:\n{got}"
        );
        assert!(
            got.contains("ld (__aun_ram + 50), a"),
            "store in BB with ld hl, __aun_ram + 50 followed by ld a, (hl) must be kept:\n{got}"
        );
    }

    #[test]
    fn issue912_spurious_high_byte_read_in_other_bb_does_not_keep_sb_store_alive() {
        let asm = "__aun_ram = 0xC000
foo:
    ld (__aun_ram + 52), de
    jr z, foo_bb1
    ret
foo_bb1:
    ld (__aun_ram + 51), a
    jp foo_tail9002
foo_tail9002:
    ld bc, (__aun_ram + 51)
    ret";
        let ranges = HashMap::from([("foo".to_string(), vec![(0xc000, 0xc040)])]);
        let sb = HashMap::from([("foo".to_string(), (0xc034, 0xc036))]);
        let lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
        let (out, changed) = eliminate_dead_scratch_stores(&lines, &ranges, &sb);
        let got = out.join("\n");
        assert!(changed, "expected dead SB store to be eliminated:\n{got}");
        assert!(
            !got.contains("ld (__aun_ram + 52), de"),
            "spurious high-byte read in foo_bb1/foo_tail9002 must not keep SB store alive:\n{got}"
        );
    }

    #[test]
    fn cross_bb_slot_copy_coalescing_rejects_outer_loop_reentry_into_copy_bb() {
        let asm = "__aun_ram = 0xC000
blend_grid:
    ld (__aun_ram + 192), a
    ld a, 0x03
    ld (__aun_ram + 194), a
blend_grid_bb2:
    ld a, (__aun_ram + 192)
    ld (__aun_ram + 203), a
    or a
    jr z, blend_grid_bb6
blend_grid_bb5:
    ld hl, __aun_ram + 203
    dec (hl)
    jr nz, blend_grid_bb5
blend_grid_bb6:
    ld hl, __aun_ram + 194
    dec (hl)
    jr nz, blend_grid_bb2
    ret";
        let ranges = HashMap::from([("blend_grid".to_string(), vec![(0xc0c0, 0xc0cc)])]);
        let lines = LirLine::parse_legacy_lines(&asm.lines().map(String::from).collect::<Vec<_>>());
        let (out, changed) =
            coalesce_cross_bb_private_slot_copies(&lines, &ranges, &HashMap::new());
        let got = out.join("\n");
        assert!(
            !changed && got.contains("ld (__aun_ram + 192), a"),
            "must NOT coalesce outer-loop-invariant slot +192 into inner-loop-mutated slot +203:\n{got}"
        );
    }
}
