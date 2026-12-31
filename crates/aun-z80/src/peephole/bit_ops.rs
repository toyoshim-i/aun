//! Z80 single-bit `bit`/`set`/`res` peephole optimizations (#204, #608, #962).
//!
//! Extracted from `local.rs` to keep local rules modular and well under the 2,500-line limit.
//! Handles:
//! - Indirect `(hl)`/`(ix+d)`/`(iy+d)` single-bit RMW (`set`/`res`) and branch test (`bit`).
//! - Fixed-address global RMW (`ld a, (addr); or/and imm; ld (addr), a` -> `[ld hl, addr]; set/res k, (hl)`).
//! - Fixed-address cached-register bit-test-then-RMW (#608/#962):
//!   `ld a, (addr); ld r, a; and (1<<b1); jr/jp z|nz, L; ld a, r; (and|or) imm; ld (addr), a`
//!   -> `[ld hl, addr]; bit b1, (hl); jr/jp z|nz, L; (res|set) b2, (hl)`.
//! - Sound forward-only `hl_const` tracking so adjacent bit tests/updates on the same fixed-address
//!   global reuse `HL` (`bit k, (hl)` / `set`/`res k, (hl)` without reloading `ld hl, addr`).

use super::*;
use crate::lir::builder as b;
use crate::lir::{FlagSet, Op8, Reg8, Reg16, RegSet, SymExpr};

fn parse_r8_cache(s: &str) -> Option<Reg8> {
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

/// Matches a single-bit set/clear operation on `A`, returning
/// `(Set|Res opcode, bit_index, modifies_flags)`.
fn match_a_bit_rmw(line: &LirLine, kind: &RuleKind) -> Option<(b::Opcode, u8, bool)> {
    match &line.item {
        LirItem::Inst(LirInst::Set {
            bit,
            target: Op8::Reg(Reg8::A),
        }) => Some((b::Opcode::Set, *bit, false)),
        LirItem::Inst(LirInst::Res {
            bit,
            target: Op8::Reg(Reg8::A),
        }) => Some((b::Opcode::Res, *bit, false)),
        _ => {
            let RuleKind::Inst { mnemonic, ops, .. } = kind else {
                return None;
            };
            if ops.len() != 1 {
                return None;
            }
            let imm = ops[0].immediate().and_then(|v| u8::try_from(v).ok())?;
            if mnemonic == "or" && imm.count_ones() == 1 {
                Some((b::Opcode::Set, imm.trailing_zeros() as u8, true))
            } else if mnemonic == "and" && (!imm).count_ones() == 1 {
                Some((b::Opcode::Res, (!imm).trailing_zeros() as u8, true))
            } else {
                None
            }
        }
    }
}

fn hl_written_by_inst(inst: &LirInst) -> bool {
    let eff = inst.effects();
    !eff.preserves_gpr_axis()
        || eff.writes.intersects(RegSet::r16(Reg16::HL))
        || matches!(
            eff.flow,
            crate::lir::ControlFlow::Call { .. }
                | crate::lir::ControlFlow::Indirect { .. }
                | crate::lir::ControlFlow::Return { conditional: false }
                | crate::lir::ControlFlow::Halt
        )
}

fn meet_hl_const(slot: &mut Option<Option<SymExpr>>, incoming: &Option<SymExpr>) {
    match slot {
        None => *slot = Some(incoming.clone()),
        Some(cur) => {
            if cur != incoming {
                *cur = None;
            }
        }
    }
}

/// Checks if a subsequent instruction within a short forward window (straight-line or across a
/// forward branch target) writes `addr` via a fixed-address single-bit RMW or loads `ld hl, addr`
/// without clobbering `HL` first, making `ld hl, addr; bit k, (hl)` strictly smaller and faster
/// (while leaving read-only repeated bit tests to `#325.2` `bit k, a` / `#410.1` `bit k, e`).
#[allow(clippy::too_many_arguments)]
fn has_nearby_addr_reuse(
    lines: &[LirLine],
    kinds: &[RuleKind],
    label_pos: &HashMap<String, usize>,
    fn_starts: &HashSet<usize>,
    non_fwd_jump_labels: &HashSet<String>,
    fwd_jump_count: &HashMap<String, usize>,
    start_after_branch: usize,
    branch_target: Option<&str>,
    fn_end: usize,
    addr: &SymExpr,
) -> bool {
    let probe = |mut pos: usize| -> bool {
        let mut steps = 0usize;
        while pos < fn_end && steps < 6 {
            match &lines[pos].item {
                LirItem::Blank | LirItem::Comment(_) => {
                    pos += 1;
                    continue;
                }
                LirItem::Region(LirRegion::VolatileBegin | LirRegion::AsmBegin) => return false,
                LirItem::Region(_) => {
                    pos += 1;
                    continue;
                }
                LirItem::Label(_) => return false,
                LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val,
                }) => return val == addr,
                LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: m_addr,
                }) if m_addr == addr => {
                    // Only reuse `HL` proactively when followed by a single-bit RMW store to `addr`
                    // (`ld a, (addr); or/and imm | set/res k, a; ld (addr), a`), saving 6 B + 18 T.
                    if let Some(ni) = next_in_region(lines, kinds, pos + 1)
                        && match_a_bit_rmw(&lines[ni], &kinds[ni]).is_some()
                        && let Some(n2) = next_in_region(lines, kinds, ni + 1)
                        && let LirItem::Inst(LirInst::StMem8 {
                            addr: st_addr,
                            src: Reg8::A,
                        }) = &lines[n2].item
                        && st_addr == addr
                    {
                        return true;
                    }
                    return false;
                }
                LirItem::Inst(inst) => {
                    let eff = inst.effects();
                    if hl_written_by_inst(inst)
                        || !matches!(eff.flow, crate::lir::ControlFlow::Next)
                    {
                        return false;
                    }
                    steps += 1;
                    pos += 1;
                }
                _ => return false,
            }
        }
        false
    };
    if probe(start_after_branch) {
        return true;
    }
    if let Some(lbl) = branch_target
        && let Some(&tidx) = label_pos.get(lbl)
        && tidx > start_after_branch
        && !fn_starts.contains(&tidx)
        && !non_fwd_jump_labels.contains(lbl)
        && fwd_jump_count.get(lbl).copied() == Some(1)
        && (0..tidx)
            .rev()
            .find(|&k| !matches!(lines[k].item, LirItem::Blank | LirItem::Comment(_)))
            .is_some_and(|k| is_uncond_term_line(&lines[k]))
        && probe(tidx + 1)
    {
        return true;
    }
    false
}

pub(super) fn run_pass(lines: &[LirLine]) -> (LineBuffer, bool) {
    let next_non_comment = |kinds: &[RuleKind], start| next_in_region(lines, kinds, start);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let label_pos_ref: HashMap<&str, usize> =
        label_pos.iter().map(|(k, &v)| (k.as_str(), v)).collect();
    let fn_spans = super::index_copy::collect_fn_spans(lines, &kinds);
    let fn_starts: HashSet<usize> = fn_spans.iter().map(|&(s, _)| s).collect();
    let fn_end_for = |idx: usize| -> usize {
        fn_spans
            .iter()
            .find(|&&(s, e)| idx >= s && idx < e)
            .map_or(lines.len(), |&(_, e)| e)
    };

    // Identify internal labels whose EVERY reference across the stream is a strictly forward
    // `jr`/`jp` instruction, so forward-only `hl_const` meet is 100% sound (no loop backedges,
    // no calls/data refs, no function entries).
    let mut non_fwd_jump_labels: HashSet<String> = HashSet::new();
    let mut fwd_jump_count: HashMap<String, usize> = HashMap::new();
    for (idx, line) in lines.iter().enumerate() {
        match &line.item {
            LirItem::Inst(LirInst::Jr { target, .. } | LirInst::Jp { target, .. }) => {
                if let Some(&tidx) = label_pos.get(target.as_str())
                    && tidx > idx
                {
                    *fwd_jump_count.entry(target.clone()).or_default() += 1;
                } else {
                    non_fwd_jump_labels.insert(target.clone());
                }
            }
            LirItem::Inst(LirInst::Djnz(target) | LirInst::Call { target, .. }) => {
                non_fwd_jump_labels.insert(target.clone());
            }
            LirItem::Inst(LirInst::Ld16Imm { val, .. }) => {
                if let Some(sym) = val.symbol() {
                    non_fwd_jump_labels.insert(sym.to_string());
                }
            }
            LirItem::Inst(LirInst::Raw(raw)) => {
                for tok in raw.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
                    if !tok.is_empty() && label_pos.contains_key(tok) {
                        non_fwd_jump_labels.insert(tok.to_string());
                    }
                }
            }
            LirItem::DataWords(words) => {
                for w in words {
                    if let Some(sym) = w.symbol() {
                        non_fwd_jump_labels.insert(sym.to_string());
                    }
                }
            }
            _ => {}
        }
    }

    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let mut i = 0usize;
    let mut in_inline_asm = false;
    let mut in_volatile = false;
    let mut hl_const: Option<SymExpr> = None;
    let mut prev_was_uncond_term = true;
    let mut label_hl_in: HashMap<usize, Option<Option<SymExpr>>> = HashMap::new();

    let record_fwd_edge =
        |target: &str,
         cur_hl: &Option<SymExpr>,
         label_hl_in: &mut HashMap<usize, Option<Option<SymExpr>>>| {
            if let Some(&tidx) = label_pos.get(target) {
                meet_hl_const(label_hl_in.entry(tidx).or_insert(None), cur_hl);
            }
        };

    while i < lines.len() {
        match &lines[i].item {
            LirItem::Region(LirRegion::AsmBegin) => {
                in_inline_asm = true;
                hl_const = None;
                prev_was_uncond_term = false;
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            LirItem::Region(LirRegion::AsmEnd) => {
                in_inline_asm = false;
                hl_const = None;
                prev_was_uncond_term = false;
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            LirItem::Region(LirRegion::VolatileBegin) => {
                in_volatile = true;
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            LirItem::Region(LirRegion::VolatileEnd) => {
                in_volatile = false;
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            LirItem::Blank | LirItem::Comment(_) => {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            LirItem::Label(lbl) => {
                let fwd_only = !fn_starts.contains(&i)
                    && !non_fwd_jump_labels.contains(lbl)
                    && fwd_jump_count.get(lbl).copied().unwrap_or(0) > 0;
                if fwd_only {
                    let mut incoming = label_hl_in.remove(&i).unwrap_or(None);
                    if !prev_was_uncond_term {
                        meet_hl_const(&mut incoming, &hl_const);
                    }
                    hl_const = incoming.flatten();
                } else {
                    hl_const = None;
                }
                prev_was_uncond_term = false;
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            LirItem::Org(_)
            | LirItem::Bndry(_)
            | LirItem::DataBytes(_)
            | LirItem::DataWords(_)
            | LirItem::Equ(_, _) => {
                hl_const = None;
                prev_was_uncond_term = true;
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            LirItem::Inst(_) => {}
        }

        // Redundant `ld hl, addr` when `hl_const == Some(addr)` (preserves flags and all regs).
        if !in_inline_asm
            && !in_volatile
            && let LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val,
            }) = &lines[i].item
            && hl_const.as_ref() == Some(val)
        {
            changed = true;
            prev_was_uncond_term = false;
            i += 1;
            continue;
        }

        if let RuleKind::Inst { mnemonic, ops, .. } = &kinds[i] {
            // Rule 3f (#204, #962): single-bit RMW & branch test on `(hl)`/`(ix+d)`/`(iy+d)`
            // and fixed-address globals.
            if !in_inline_asm
                && !in_volatile
                && mnemonic == "ld"
                && ops.len() == 2
                && ops[0].eq_ignore_ascii_case("a")
                && let Some(ni) = next_non_comment(&kinds, i + 1)
                && let RuleKind::Inst {
                    mnemonic: m2,
                    ops: ops2,
                    ..
                } = &kinds[ni]
                && let Some(n2) = next_non_comment(&kinds, ni + 1)
                && let RuleKind::Inst {
                    mnemonic: m3,
                    ops: ops3,
                    ..
                } = &kinds[n2]
                && !lines[i + 1..n2].iter().any(|l| l.is_barrier())
            {
                let bit_rmw = match_a_bit_rmw(&lines[ni], &kinds[ni]);
                let and_test_bit = if m2 == "and"
                    && ops2.len() == 1
                    && let Some(imm) = ops2[0].immediate().and_then(|v| u8::try_from(v).ok())
                    && imm.count_ones() == 1
                {
                    Some(imm.trailing_zeros() as u8)
                } else {
                    None
                };
                if bit_rmw.is_some() || and_test_bit.is_some() {
                    let is_indirect_mem = ops[1].trim().eq_ignore_ascii_case("(hl)")
                        || ix_displacement(&ops[1]).is_some()
                        || iy_displacement(&ops[1]).is_some();
                    let is_z_branch = (m3 == "jp" || m3 == "jr")
                        && ops3.len() == 2
                        && (ops3[0].eq_ignore_ascii_case("z")
                            || ops3[0].eq_ignore_ascii_case("nz"));
                    let is_z_ret = m3 == "ret"
                        && ops3.len() == 1
                        && (ops3[0].eq_ignore_ascii_case("z")
                            || ops3[0].eq_ignore_ascii_case("nz"));
                    let fn_end = fn_end_for(i);
                    let flags_dead_after_z = |pos: usize| {
                        flags_dead_after_cfg(lines, &kinds, &label_pos, pos)
                            || super::index_copy::is_dead_at(
                                lines,
                                &kinds,
                                fn_end,
                                &label_pos_ref,
                                pos,
                                RegSet::NONE,
                                FlagSet::ALL,
                            )
                    };
                    let a_dead_at = |pos: usize| {
                        reg_a_dead_after(lines, &kinds, &label_pos, pos)
                            || reg8_dead_after(lines, 0, lines.len(), pos, 'a')
                            || super::index_copy::is_dead_at(
                                lines,
                                &kinds,
                                fn_end,
                                &label_pos_ref,
                                pos,
                                RegSet::r8(Reg8::A),
                                FlagSet::NONE,
                            )
                    };

                    if is_indirect_mem {
                        let mem_op = &ops[1];
                        // 3f-a: `ld a, mem; (or/and imm | set/res k, a); ld mem, a` -> `set/res k, mem`
                        if m3 == "ld"
                            && ops3.len() == 2
                            && ops3[1].eq_ignore_ascii_case("a")
                            && ops3[0].trim().eq_ignore_ascii_case(mem_op.trim())
                            && let Some((opcode, bit, clobbers_flags)) = bit_rmw
                            && (((reg_a_dead_after(lines, &kinds, &label_pos, n2 + 1)
                                || reg8_dead_after(lines, 0, lines.len(), n2 + 1, 'a'))
                                && (!clobbers_flags
                                    || flags_dead_after_cfg(lines, &kinds, &label_pos, n2 + 1)))
                                || super::index_copy::is_dead_at(
                                    lines,
                                    &kinds,
                                    fn_end,
                                    &label_pos_ref,
                                    n2 + 1,
                                    RegSet::r8(Reg8::A),
                                    if clobbers_flags {
                                        FlagSet::ALL
                                    } else {
                                        FlagSet::NONE
                                    },
                                ))
                        {
                            out.push(LirLine::from(b::build(
                                opcode,
                                vec![b::imm(u16::from(bit)), b::arg(mem_op)],
                            )));
                            changed = true;
                            prev_was_uncond_term = false;
                            i = n2 + 1;
                            continue;
                        }
                        // 3f-b: `ld a, mem; and (1<<k); jp/jr/ret z|nz` -> `bit k, mem; jp/jr/ret z|nz`
                        if let Some(bit) = and_test_bit
                            && (is_z_branch || is_z_ret)
                            && a_dead_at(n2)
                            && flags_dead_after_z(n2 + 1)
                            && (is_z_ret
                                || label_pos
                                    .get(ops3[1].trim())
                                    .is_some_and(|&tidx| flags_dead_after_z(tidx + 1)))
                        {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Bit,
                                vec![b::imm(u16::from(bit)), b::arg(mem_op)],
                            )));
                            out.push(lines[n2].clone());
                            if is_z_branch {
                                record_fwd_edge(ops3[1].trim(), &hl_const, &mut label_hl_in);
                            }
                            changed = true;
                            prev_was_uncond_term = false;
                            i = n2 + 1;
                            continue;
                        }
                    } else if let LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) =
                        &lines[i].item
                    {
                        let hl_matches = hl_const.as_ref() == Some(addr);
                        // 3f-fixed-rmw (#204, #962):
                        // `ld a, (addr); (or/and imm | set/res k, a); ld (addr), a`
                        // -> `[ld hl, addr]; set/res k, (hl)`
                        if let Some((opcode, bit, clobbers_flags)) = bit_rmw
                            && let LirItem::Inst(LirInst::StMem8 {
                                addr: st_addr,
                                src: Reg8::A,
                            }) = &lines[n2].item
                            && addr == st_addr
                        {
                            let need_regs = if hl_matches {
                                RegSet::r8(Reg8::A)
                            } else {
                                RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL)
                            };
                            let need_flags = if clobbers_flags {
                                FlagSet::ALL
                            } else {
                                FlagSet::NONE
                            };
                            let ok = ((reg_a_dead_after(lines, &kinds, &label_pos, n2 + 1)
                                || reg8_dead_after(lines, 0, lines.len(), n2 + 1, 'a'))
                                && (hl_matches
                                    || reg_pair_dead_after(
                                        lines,
                                        0,
                                        lines.len(),
                                        n2 + 1,
                                        'h',
                                        'l',
                                    ))
                                && (!clobbers_flags
                                    || flags_dead_after_cfg(lines, &kinds, &label_pos, n2 + 1)))
                                || super::index_copy::is_dead_at(
                                    lines,
                                    &kinds,
                                    fn_end,
                                    &label_pos_ref,
                                    n2 + 1,
                                    need_regs,
                                    need_flags,
                                );
                            if ok {
                                if !hl_matches {
                                    out.push(LirLine::from(LirInst::Ld16Imm {
                                        dst: Reg16::HL,
                                        val: addr.clone(),
                                    }));
                                    hl_const = Some(addr.clone());
                                }
                                let bit_inst = if matches!(opcode, b::Opcode::Set) {
                                    LirInst::Set {
                                        bit,
                                        target: Op8::HlInd,
                                    }
                                } else {
                                    LirInst::Res {
                                        bit,
                                        target: Op8::HlInd,
                                    }
                                };
                                out.push(LirLine::from(bit_inst));
                                changed = true;
                                prev_was_uncond_term = false;
                                i = n2 + 1;
                                continue;
                            }
                        }

                        // 3f-fixed-test (#962): `ld a, (addr); and (1<<k); jp/jr/ret z|nz`
                        // -> `bit k, (hl); jp/jr/ret z|nz` when `hl_const == Some(addr)`, or
                        // `ld hl, addr; bit k, (hl); ...` when HL is dead and a nearby op reuses `addr`.
                        if let Some(bit) = and_test_bit
                            && (is_z_branch || is_z_ret)
                            && a_dead_at(n2)
                            && flags_dead_after_z(n2 + 1)
                            && (is_z_ret
                                || label_pos
                                    .get(ops3[1].trim())
                                    .is_some_and(|&tidx| flags_dead_after_z(tidx + 1)))
                        {
                            let branch_tgt = is_z_branch.then(|| ops3[1].trim());
                            let hl_dead_both = !hl_matches
                                && super::index_copy::is_dead_at(
                                    lines,
                                    &kinds,
                                    fn_end,
                                    &label_pos_ref,
                                    n2 + 1,
                                    RegSet::r16(Reg16::HL),
                                    FlagSet::NONE,
                                )
                                && (is_z_ret
                                    || label_pos.get(ops3[1].trim()).is_some_and(|&tidx| {
                                        super::index_copy::is_dead_at(
                                            lines,
                                            &kinds,
                                            fn_end,
                                            &label_pos_ref,
                                            tidx + 1,
                                            RegSet::r16(Reg16::HL),
                                            FlagSet::NONE,
                                        )
                                    }));
                            let should_emit = hl_matches
                                || (hl_dead_both
                                    && has_nearby_addr_reuse(
                                        lines,
                                        &kinds,
                                        &label_pos,
                                        &fn_starts,
                                        &non_fwd_jump_labels,
                                        &fwd_jump_count,
                                        n2 + 1,
                                        branch_tgt,
                                        fn_end,
                                        addr,
                                    ));
                            if should_emit {
                                if !hl_matches {
                                    out.push(LirLine::from(LirInst::Ld16Imm {
                                        dst: Reg16::HL,
                                        val: addr.clone(),
                                    }));
                                    hl_const = Some(addr.clone());
                                }
                                out.push(LirLine::from(LirInst::Bit {
                                    bit,
                                    target: Op8::HlInd,
                                }));
                                out.push(lines[n2].clone());
                                if let Some(tgt) = branch_tgt {
                                    record_fwd_edge(tgt, &hl_const, &mut label_hl_in);
                                }
                                changed = true;
                                prev_was_uncond_term = false;
                                i = n2 + 1;
                                continue;
                            }
                        }
                    }
                }
            }

            // Rule 3f-c (#608): indirect cached-register bit-test-then-RMW:
            // `ld r, mem; ld a, r; and (1<<b1); jr/jp z|nz, L; ld a, r; (and|or) imm; ld mem, a`
            // -> `bit b1, mem; jr/jp z|nz, L; (res|set) b2, mem`
            if !in_inline_asm
                && !in_volatile
                && mnemonic == "ld"
                && ops.len() == 2
                && let Some(cache_r8) = parse_r8_cache(&ops[0])
                && (ops[1].trim().eq_ignore_ascii_case("(hl)")
                    || ix_displacement(&ops[1]).is_some()
                    || iy_displacement(&ops[1]).is_some())
                && !(ops[1].trim().eq_ignore_ascii_case("(hl)")
                    && matches!(cache_r8, Reg8::H | Reg8::L))
                && let Some(n1) = next_non_comment(&kinds, i + 1)
                && let RuleKind::Inst {
                    mnemonic: m1,
                    ops: ops1,
                    ..
                } = &kinds[n1]
                && m1 == "ld"
                && ops1.len() == 2
                && ops1[0].eq_ignore_ascii_case("a")
                && ops1[1].eq_ignore_ascii_case(&ops[0])
                && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                && let RuleKind::Inst {
                    mnemonic: m2,
                    ops: ops2,
                    ..
                } = &kinds[n2]
                && m2 == "and"
                && ops2.len() == 1
                && let Some(test_imm) = ops2[0].immediate().and_then(|v| u8::try_from(v).ok())
                && test_imm.count_ones() == 1
                && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                && let RuleKind::Inst {
                    mnemonic: m3,
                    ops: ops3,
                    ..
                } = &kinds[n3]
                && let Some(branch_tidx_opt) = if (m3 == "jr" || m3 == "jp")
                    && ops3.len() == 2
                    && (ops3[0].eq_ignore_ascii_case("z") || ops3[0].eq_ignore_ascii_case("nz"))
                {
                    label_pos.get(ops3[1].trim()).copied().map(Some)
                } else if m3 == "ret"
                    && ops3.len() == 1
                    && (ops3[0].eq_ignore_ascii_case("z") || ops3[0].eq_ignore_ascii_case("nz"))
                {
                    Some(None)
                } else {
                    None
                }
                && let Some(n4) = next_non_comment(&kinds, n3 + 1)
                && let RuleKind::Inst {
                    mnemonic: m4,
                    ops: ops4,
                    ..
                } = &kinds[n4]
                && m4 == "ld"
                && ops4.len() == 2
                && ops4[0].eq_ignore_ascii_case("a")
                && ops4[1].eq_ignore_ascii_case(&ops[0])
                && let Some(n5) = next_non_comment(&kinds, n4 + 1)
                && let RuleKind::Inst {
                    mnemonic: m5,
                    ops: ops5,
                    ..
                } = &kinds[n5]
                && (m5 == "or" || m5 == "and")
                && ops5.len() == 1
                && let Some(rmw_imm) = ops5[0].immediate().and_then(|v| u8::try_from(v).ok())
                && let Some((rmw_op, rmw_bit)) = if m5 == "or" && rmw_imm.count_ones() == 1 {
                    Some((b::Opcode::Set, rmw_imm.trailing_zeros() as u16))
                } else if m5 == "and" && (!rmw_imm).count_ones() == 1 {
                    Some((b::Opcode::Res, (!rmw_imm).trailing_zeros() as u16))
                } else {
                    None
                }
                && let Some(n6) = next_non_comment(&kinds, n5 + 1)
                && let RuleKind::Inst {
                    mnemonic: m6,
                    ops: ops6,
                    ..
                } = &kinds[n6]
                && m6 == "ld"
                && ops6.len() == 2
                && ops6[0].trim().eq_ignore_ascii_case(ops[1].trim())
                && ops6[1].eq_ignore_ascii_case("a")
                && !lines[i + 1..=n6].iter().any(|l| l.is_barrier())
            {
                let fn_end = fn_end_for(i);
                let dead_regs = RegSet::r8(cache_r8) | RegSet::r8(Reg8::A);
                let branch_dead_ok = match branch_tidx_opt {
                    Some(tidx) => super::index_copy::is_dead_at(
                        lines,
                        &kinds,
                        fn_end,
                        &label_pos_ref,
                        tidx + 1,
                        dead_regs,
                        FlagSet::ALL,
                    ),
                    None => lines[n3].annotations.live.as_ref().is_some_and(|regs| {
                        let ls = regs
                            .iter()
                            .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                        !ls.intersects(dead_regs)
                    }),
                };
                if branch_dead_ok
                    && super::index_copy::is_dead_at(
                        lines,
                        &kinds,
                        fn_end,
                        &label_pos_ref,
                        n6 + 1,
                        dead_regs,
                        FlagSet::ALL,
                    )
                {
                    let test_bit = test_imm.trailing_zeros() as u16;
                    out.push(LirLine::from(b::build(
                        b::Opcode::Bit,
                        vec![b::imm(test_bit), b::arg(&ops[1])],
                    )));
                    out.push(lines[n3].clone());
                    if branch_tidx_opt.is_some() {
                        record_fwd_edge(ops3[1].trim(), &hl_const, &mut label_hl_in);
                    }
                    out.push(LirLine::from(b::build(
                        rmw_op,
                        vec![b::imm(rmw_bit), b::arg(&ops[1])],
                    )));
                    changed = true;
                    prev_was_uncond_term = false;
                    i = n6 + 1;
                    continue;
                }
            }

            // Rule 3f-c-fixed (#608, #962): fixed-address cached-register bit-test-then-RMW:
            // `ld a, (addr); ld r, a; and (1<<b1); jr/jp z|nz, L; ld a, r; (and|or) imm; ld (addr), a`
            // -> `[ld hl, addr]; bit b1, (hl); jr/jp z|nz, L; (res|set) b2, (hl)`
            // Saves 5 B (-8 B when HL already holds `addr`) and is faster on both paths.
            if !in_inline_asm
                && !in_volatile
                && let LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) = &lines[i].item
                && let Some(n1) = next_non_comment(&kinds, i + 1)
                && let RuleKind::Inst {
                    mnemonic: m1,
                    ops: ops1,
                    ..
                } = &kinds[n1]
                && m1 == "ld"
                && ops1.len() == 2
                && ops1[1].eq_ignore_ascii_case("a")
                && let Some(cache_r8) = parse_r8_cache(&ops1[0])
                && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                && let RuleKind::Inst {
                    mnemonic: m2,
                    ops: ops2,
                    ..
                } = &kinds[n2]
                && m2 == "and"
                && ops2.len() == 1
                && let Some(test_imm) = ops2[0].immediate().and_then(|v| u8::try_from(v).ok())
                && test_imm.count_ones() == 1
                && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                && let RuleKind::Inst {
                    mnemonic: m3,
                    ops: ops3,
                    ..
                } = &kinds[n3]
                && let Some(branch_tidx_opt) = if (m3 == "jr" || m3 == "jp")
                    && ops3.len() == 2
                    && (ops3[0].eq_ignore_ascii_case("z") || ops3[0].eq_ignore_ascii_case("nz"))
                {
                    label_pos.get(ops3[1].trim()).copied().map(Some)
                } else if m3 == "ret"
                    && ops3.len() == 1
                    && (ops3[0].eq_ignore_ascii_case("z") || ops3[0].eq_ignore_ascii_case("nz"))
                {
                    Some(None)
                } else {
                    None
                }
                && let Some(n4) = next_non_comment(&kinds, n3 + 1)
                && let RuleKind::Inst {
                    mnemonic: m4,
                    ops: ops4,
                    ..
                } = &kinds[n4]
                && m4 == "ld"
                && ops4.len() == 2
                && ops4[0].eq_ignore_ascii_case("a")
                && ops4[1].eq_ignore_ascii_case(&ops1[0])
                && let Some(n5) = next_non_comment(&kinds, n4 + 1)
                && let RuleKind::Inst {
                    mnemonic: m5,
                    ops: ops5,
                    ..
                } = &kinds[n5]
                && (m5 == "or" || m5 == "and")
                && ops5.len() == 1
                && let Some(rmw_imm) = ops5[0].immediate().and_then(|v| u8::try_from(v).ok())
                && let Some((is_set, rmw_bit)) = if m5 == "or" && rmw_imm.count_ones() == 1 {
                    Some((true, rmw_imm.trailing_zeros() as u8))
                } else if m5 == "and" && (!rmw_imm).count_ones() == 1 {
                    Some((false, (!rmw_imm).trailing_zeros() as u8))
                } else {
                    None
                }
                && let Some(n6) = next_non_comment(&kinds, n5 + 1)
                && let LirItem::Inst(LirInst::StMem8 {
                    addr: st_addr,
                    src: Reg8::A,
                }) = &lines[n6].item
                && addr == st_addr
                && !lines[i + 1..=n6].iter().any(|l| l.is_barrier())
            {
                let fn_end = fn_end_for(i);
                let hl_matches =
                    hl_const.as_ref() == Some(addr) && !matches!(cache_r8, Reg8::H | Reg8::L);
                let dead_regs = if hl_matches {
                    RegSet::r8(cache_r8) | RegSet::r8(Reg8::A)
                } else {
                    RegSet::r8(cache_r8) | RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL)
                };
                let branch_dead_ok = match branch_tidx_opt {
                    Some(tidx) => super::index_copy::is_dead_at(
                        lines,
                        &kinds,
                        fn_end,
                        &label_pos_ref,
                        tidx + 1,
                        dead_regs,
                        FlagSet::ALL,
                    ),
                    None => lines[n3].annotations.live.as_ref().is_some_and(|regs| {
                        let ls = regs
                            .iter()
                            .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                        !ls.intersects(dead_regs)
                    }),
                };
                if branch_dead_ok
                    && super::index_copy::is_dead_at(
                        lines,
                        &kinds,
                        fn_end,
                        &label_pos_ref,
                        n6 + 1,
                        dead_regs,
                        FlagSet::ALL,
                    )
                {
                    if !hl_matches {
                        out.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: addr.clone(),
                        }));
                        hl_const = Some(addr.clone());
                    }
                    out.push(LirLine::from(LirInst::Bit {
                        bit: test_imm.trailing_zeros() as u8,
                        target: Op8::HlInd,
                    }));
                    out.push(lines[n3].clone());
                    if branch_tidx_opt.is_some() {
                        record_fwd_edge(ops3[1].trim(), &hl_const, &mut label_hl_in);
                    }
                    let rmw_inst = if is_set {
                        LirInst::Set {
                            bit: rmw_bit,
                            target: Op8::HlInd,
                        }
                    } else {
                        LirInst::Res {
                            bit: rmw_bit,
                            target: Op8::HlInd,
                        }
                    };
                    out.push(LirLine::from(rmw_inst));
                    changed = true;
                    prev_was_uncond_term = false;
                    i = n6 + 1;
                    continue;
                }
            }

            // Rule 3f-d-fixed (#962): fixed-address cached-register RMW-then-bit-test on distinct bits:
            // `ld a, (addr); ld r, a; (or (1<<b1)|and !(1<<b1)); ld (addr), a; ld a, r; and (1<<b2); (jr|jp|ret) z|nz`
            // (with `b1 != b2`) -> `[ld hl, addr]; (set|res) b1, (hl); bit b2, (hl); (jr|jp|ret) z|nz`
            // Saves 5 B (-8 B when followed by another op on `addr`) and 11 T.
            if !in_inline_asm
                && !in_volatile
                && let LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) = &lines[i].item
                && let Some(n1) = next_non_comment(&kinds, i + 1)
                && let RuleKind::Inst {
                    mnemonic: m1,
                    ops: ops1,
                    ..
                } = &kinds[n1]
                && m1 == "ld"
                && ops1.len() == 2
                && ops1[1].eq_ignore_ascii_case("a")
                && let Some(cache_r8) = parse_r8_cache(&ops1[0])
                && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                && let RuleKind::Inst {
                    mnemonic: m2,
                    ops: ops2,
                    ..
                } = &kinds[n2]
                && (m2 == "or" || m2 == "and")
                && ops2.len() == 1
                && let Some(rmw_imm) = ops2[0].immediate().and_then(|v| u8::try_from(v).ok())
                && let Some((is_set, rmw_bit)) = if m2 == "or" && rmw_imm.count_ones() == 1 {
                    Some((true, rmw_imm.trailing_zeros() as u8))
                } else if m2 == "and" && (!rmw_imm).count_ones() == 1 {
                    Some((false, (!rmw_imm).trailing_zeros() as u8))
                } else {
                    None
                }
                && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                && let LirItem::Inst(LirInst::StMem8 {
                    addr: st_addr,
                    src: Reg8::A,
                }) = &lines[n3].item
                && addr == st_addr
                && let Some(n4) = next_non_comment(&kinds, n3 + 1)
                && let RuleKind::Inst {
                    mnemonic: m4,
                    ops: ops4,
                    ..
                } = &kinds[n4]
                && m4 == "ld"
                && ops4.len() == 2
                && ops4[0].eq_ignore_ascii_case("a")
                && ops4[1].eq_ignore_ascii_case(&ops1[0])
                && let Some(n5) = next_non_comment(&kinds, n4 + 1)
                && let RuleKind::Inst {
                    mnemonic: m5,
                    ops: ops5,
                    ..
                } = &kinds[n5]
                && m5 == "and"
                && ops5.len() == 1
                && let Some(test_imm) = ops5[0].immediate().and_then(|v| u8::try_from(v).ok())
                && test_imm.count_ones() == 1
                && (test_imm.trailing_zeros() as u8) != rmw_bit
                && let Some(n6) = next_non_comment(&kinds, n5 + 1)
                && let RuleKind::Inst {
                    mnemonic: m6,
                    ops: ops6,
                    ..
                } = &kinds[n6]
                && let Some(branch_tidx_opt) = if (m6 == "jr" || m6 == "jp")
                    && ops6.len() == 2
                    && (ops6[0].eq_ignore_ascii_case("z") || ops6[0].eq_ignore_ascii_case("nz"))
                {
                    label_pos.get(ops6[1].trim()).copied().map(Some)
                } else if m6 == "ret"
                    && ops6.len() == 1
                    && (ops6[0].eq_ignore_ascii_case("z") || ops6[0].eq_ignore_ascii_case("nz"))
                {
                    Some(None)
                } else {
                    None
                }
                && !lines[i + 1..=n6].iter().any(|l| l.is_barrier())
            {
                let fn_end = fn_end_for(i);
                let hl_matches =
                    hl_const.as_ref() == Some(addr) && !matches!(cache_r8, Reg8::H | Reg8::L);
                let dead_regs = if hl_matches {
                    RegSet::r8(cache_r8) | RegSet::r8(Reg8::A)
                } else {
                    RegSet::r8(cache_r8) | RegSet::r8(Reg8::A) | RegSet::r16(Reg16::HL)
                };
                let branch_dead_ok = match branch_tidx_opt {
                    Some(tidx) => super::index_copy::is_dead_at(
                        lines,
                        &kinds,
                        fn_end,
                        &label_pos_ref,
                        tidx + 1,
                        dead_regs,
                        FlagSet::ALL,
                    ),
                    None => lines[n6].annotations.live.as_ref().is_some_and(|regs| {
                        let ls = regs
                            .iter()
                            .fold(RegSet::NONE, |acc, &r| acc | RegSet::r8(r));
                        !ls.intersects(dead_regs)
                    }),
                };
                if branch_dead_ok
                    && super::index_copy::is_dead_at(
                        lines,
                        &kinds,
                        fn_end,
                        &label_pos_ref,
                        n6 + 1,
                        dead_regs,
                        FlagSet::ALL,
                    )
                {
                    if !hl_matches {
                        out.push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: addr.clone(),
                        }));
                        hl_const = Some(addr.clone());
                    }
                    let rmw_inst = if is_set {
                        LirInst::Set {
                            bit: rmw_bit,
                            target: Op8::HlInd,
                        }
                    } else {
                        LirInst::Res {
                            bit: rmw_bit,
                            target: Op8::HlInd,
                        }
                    };
                    out.push(LirLine::from(rmw_inst));
                    out.push(LirLine::from(LirInst::Bit {
                        bit: test_imm.trailing_zeros() as u8,
                        target: Op8::HlInd,
                    }));
                    out.push(lines[n6].clone());
                    if branch_tidx_opt.is_some() {
                        record_fwd_edge(ops6[1].trim(), &hl_const, &mut label_hl_in);
                    }
                    changed = true;
                    prev_was_uncond_term = false;
                    i = n6 + 1;
                    continue;
                }
            }
        }

        // Advance `hl_const` state for the unchanged instruction at `i`.
        if let LirItem::Inst(inst) = &lines[i].item {
            match inst {
                LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val,
                } if !in_inline_asm => {
                    hl_const = Some(val.clone());
                }
                LirInst::Jr { cond, target } | LirInst::Jp { cond, target } => {
                    record_fwd_edge(target.as_str(), &hl_const, &mut label_hl_in);
                    if cond.is_none() {
                        hl_const = None;
                    }
                }
                _ if hl_written_by_inst(inst) => {
                    hl_const = None;
                }
                _ => {}
            }
            prev_was_uncond_term = is_uncond_term_line(&lines[i]);
        }
        out.push(lines[i].clone());
        i += 1;
    }

    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(src: &str) -> (String, bool) {
        let ls = LirLine::parse_legacy_lines(&src.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, ch) = run_pass(&ls);
        (
            out.iter()
                .map(LirLine::render_zilog)
                .collect::<Vec<_>>()
                .join("\n"),
            ch,
        )
    }

    #[test]
    fn folds_set_res_rmw_on_hl_ix_and_fixed_addr_even_when_flags_live() {
        // `set 0, a` preserves flags -> folds even with `jr z` immediately after!
        let (hl_out, hl_ch) = run(
            "f:\n    ld hl, 0xEC09\n    ld a, (hl)\n    set 0, a\n    ld (hl), a\n    jr z, f_bb1\nf_bb1:\n    ret ; @live=",
        );
        assert!(
            hl_ch && hl_out.contains("set 0, (hl)") && !hl_out.contains("ld a, (hl)"),
            "{hl_out}"
        );

        let (ix_out, ix_ch) = run(
            "f:\n    ld a, (ix + 4)\n    res 3, a\n    ld (ix + 4), a\n    jr nz, f_bb1\nf_bb1:\n    ret ; @live=",
        );
        assert!(
            ix_ch && ix_out.contains("res 3, (ix + 4)") && !ix_out.contains("res 3, a"),
            "{ix_out}"
        );

        let (addr_out, addr_ch) = run(
            "f:\n    ld a, (0xEC09)\n    set 2, a\n    ld (0xEC09), a\n    jr z, f_bb1\nf_bb1:\n    ret ; @live=",
        );
        assert!(
            addr_ch
                && addr_out.contains("ld hl, 0xEC09")
                && addr_out.contains("set 2, (hl)")
                && !addr_out.contains("ld a, (0xEC09)"),
            "{addr_out}"
        );

        // Must NOT fold when A is live afterward.
        let (live_out, live_ch) =
            run("f:\n    ld a, (hl)\n    set 0, a\n    ld (hl), a\n    ret ; @live=a");
        assert!(!live_ch && live_out.contains("set 0, a"), "{live_out}");
    }
}
