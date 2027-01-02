use super::{LineBuffer, LirLine, LirRegion, RuleKind, rule_view};
use crate::lir::{ControlFlow, FlagSet, IndexReg, LirInst, LirItem, Op8, Reg8, Reg16, RegSet};
use std::collections::{HashMap, HashSet};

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

pub(super) use super::liveness::{
    collect_fn_spans, is_dead_at, is_dead_at_for_bc_removal, known_runtime_call_abi,
};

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
                    let idx_ir = if idx_reg == "ix" {
                        IndexReg::IX
                    } else {
                        IndexReg::IY
                    };
                    let mut replacement: Option<(usize, Vec<LirLine>)> = None;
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
                                    LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::L,
                                        src: Op8::Indexed(idx_ir, off as i8),
                                    }),
                                    LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::H,
                                        src: Op8::Indexed(idx_ir, (off + 1) as i8),
                                    }),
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
                                    LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::E,
                                        src: Op8::Indexed(idx_ir, off as i8),
                                    }),
                                    LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::D,
                                        src: Op8::Indexed(idx_ir, (off + 1) as i8),
                                    }),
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
                            replacement = Some((
                                after,
                                vec![LirLine::from(LirInst::Ld8 {
                                    dst: Reg8::A,
                                    src: Op8::Indexed(idx_ir, off as i8),
                                })],
                            ));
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
                            replacement = Some((
                                after,
                                vec![LirLine::from(LirInst::LdInd8 {
                                    reg: idx_ir,
                                    disp: off as i8,
                                    src: Op8::Reg(Reg8::A),
                                })],
                            ));
                        }
                    }

                    if let Some((after_idx, parsed)) = replacement {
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
                if eff.is_reg_opaque()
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
        out.iter()
            .map(LirLine::render_zilog)
            .collect::<Vec<_>>()
            .join("\n")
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
        let text = out
            .iter()
            .map(LirLine::render_zilog)
            .collect::<Vec<_>>()
            .join("\n");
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
