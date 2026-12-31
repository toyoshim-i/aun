use super::*;
use crate::lir::builder as b;
use crate::lir::{Reg8, Reg16};

fn update_sp_state(kind: &RuleKind, sp_depth: &mut isize, sp_unknown: &mut bool) {
    use crate::lir::{ControlFlow, MemoryAddress, Reg16, StackEffect};
    let RuleKind::Inst { inst, .. } = kind else {
        return;
    };
    let effects = inst.effects();
    if effects.unknown {
        *sp_unknown = true;
        return;
    }
    // EX (SP),rr changes the saved return-address region even though SP is unchanged.
    if effects.stack == StackEffect::Adjust(0)
        && effects.memory.iter().flatten().any(|access| {
            matches!(
                access.address,
                MemoryAddress::Indirect {
                    base: Reg16::SP,
                    ..
                }
            )
        })
    {
        *sp_unknown = true;
    }
    if effects.flow == ControlFlow::Next {
        match effects.stack {
            StackEffect::Adjust(delta) if delta % 2 == 0 => *sp_depth -= isize::from(delta) / 2,
            _ => *sp_unknown = true,
        }
    }
}

/// Matches `ex de, hl; <0..=8 DE/HL-clean straight-line insts>; ex de, hl` starting at `i`
/// within `lines[..limit]`, returning the index of the closing `ex de, hl`.
pub(super) fn match_redundant_ex_de_hl(lines: &[LirLine], i: usize, limit: usize) -> Option<usize> {
    if i >= limit || !matches!(lines[i].item, LirItem::Inst(LirInst::ExDeHl)) {
        return None;
    }
    let dehl = crate::lir::RegSet::r16(Reg16::DE) | crate::lir::RegSet::r16(Reg16::HL);
    let mut k = i + 1;
    let mut steps = 0usize;
    while k < limit && steps <= 8 {
        match &lines[k].item {
            LirItem::Blank | LirItem::Comment(_) => {
                k += 1;
            }
            LirItem::Inst(LirInst::ExDeHl) => return Some(k),
            LirItem::Inst(mid_inst) => {
                let eff = mid_inst.effects();
                let ret_cc_clean = matches!(mid_inst, LirInst::Ret(Some(_)))
                    && lines[k].annotations.live.as_ref().is_some_and(|regs| {
                        !regs
                            .iter()
                            .any(|r| matches!(r, Reg8::D | Reg8::E | Reg8::H | Reg8::L))
                    });
                let flow_ok = matches!(eff.flow, crate::lir::ControlFlow::Next) || ret_cc_clean;
                if !eff.preserves_gpr_axis()
                    || !flow_ok
                    || eff.reads.intersects(dehl)
                    || eff.writes.intersects(dehl)
                {
                    return None;
                }
                steps += 1;
                k += 1;
            }
            _ => return None,
        }
    }
    None
}

pub(super) fn run_pass(lines: &[LirLine]) -> (LineBuffer, bool) {
    let next_non_comment = |kinds: &[RuleKind], start| next_in_region(lines, kinds, start);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let label_pos = build_label_positions(&kinds);
    let local_label_pos: HashMap<&str, usize> = label_pos
        .iter()
        .filter(|(k, _)| is_bb_label(k) || k.contains("_tail") || k.contains("_cmp_"))
        .map(|(k, &v)| (k.as_str(), v))
        .collect();
    let mut label_refs: HashMap<String, usize> = HashMap::new();
    for kind in &kinds {
        if let RuleKind::Inst { mnemonic, ops, .. } = kind
            && matches!(mnemonic.as_str(), "jp" | "jr" | "djnz" | "call")
            && let Some(target) = ops.last()
        {
            *label_refs.entry(target.trim().to_string()).or_insert(0) += 1;
        }
    }
    let mut out: LineBuffer = LineBuffer::with_capacity(lines.len());
    let mut changed = false;
    let mut i = 0usize;
    let mut a_is_zero = false;
    let mut in_inline_asm = false;
    let mut in_volatile = false;
    let mut sp_depth: isize = 0;
    let mut sp_unknown = false;

    while i < lines.len() {
        match &kinds[i] {
            RuleKind::Inst { mnemonic, ops, .. } => {
                if in_inline_asm || in_volatile {
                    out.push(lines[i].clone());
                    update_sp_state(&kinds[i], &mut sp_depth, &mut sp_unknown);
                    a_is_zero = false;
                    i += 1;
                    continue;
                }
                // Rule 0: track whether `A == 0` in the current linear basic block and fold
                // `ld (ix + d), 0` -> `ld (ix + d), a` or drop redundant `ld a, 0` / `xor a`.
                if a_is_zero {
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && ix_displacement(&ops[0]).is_some()
                        && is_zero_imm(&ops[1])
                    {
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![b::arg(&(ops[0])), b::Arg::R8(crate::lir::Reg8::A)],
                        )));
                        changed = true;
                        i += 1;
                        continue;
                    }
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && ops[0].eq_ignore_ascii_case("a")
                        && is_zero_imm(&ops[1])
                    {
                        changed = true;
                        i += 1;
                        continue;
                    }
                    if mnemonic == "xor"
                        && ops.len() == 1
                        && ops[0].eq_ignore_ascii_case("a")
                        && flags_dead_after(&kinds, i + 1)
                    {
                        changed = true;
                        i += 1;
                        continue;
                    }
                }

                // Compute updated `a_is_zero` state for fallthrough past the instruction at `i`
                // (used whenever we keep the original instruction or transform cleanly).
                let next_a_is_zero =
                    if (mnemonic == "xor" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("a"))
                        || (mnemonic == "ld"
                            && ops.len() == 2
                            && ops[0].eq_ignore_ascii_case("a")
                            && is_zero_imm(&ops[1]))
                    {
                        true
                    } else {
                        !(!a_is_zero
                            || matches!(
                                mnemonic.as_str(),
                                "call"
                                    | "jp"
                                    | "jr"
                                    | "djnz"
                                    | "ret"
                                    | "reti"
                                    | "retn"
                                    | "rst"
                                    | "halt"
                                    | "ex"
                            )
                            || inst_writes_a_without_reading(&kinds[i])
                            || matches!(
                                mnemonic.as_str(),
                                "and"
                                    | "or"
                                    | "xor"
                                    | "sub"
                                    | "sbc"
                                    | "adc"
                                    | "add"
                                    | "neg"
                                    | "cpl"
                                    | "rla"
                                    | "rra"
                                    | "rlca"
                                    | "rrca"
                            )
                            || (matches!(
                                mnemonic.as_str(),
                                "inc" | "dec" | "sla" | "sra" | "srl" | "rl" | "rr"
                            ) && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("a"))))
                    };

                // Rule 1: eliminate redundant `ld r, r`
                if mnemonic == "ld" && ops.len() == 2 {
                    let d = ops[0].to_ascii_lowercase();
                    let s = ops[1].to_ascii_lowercase();
                    if d == s && matches!(d.as_str(), "a" | "b" | "c" | "d" | "e" | "h" | "l") {
                        changed = true;
                        i += 1;
                        continue;
                    }
                }

                // Rule 2: `cp 0` -> `or a`
                if mnemonic == "cp"
                    && ((ops.len() == 1 && is_zero_imm(&ops[0]))
                        || (ops.len() == 2
                            && ops[0].eq_ignore_ascii_case("a")
                            && is_zero_imm(&ops[1])))
                {
                    out.push(LirLine::from(b::build(
                        b::Opcode::Or,
                        vec![b::Arg::R8(crate::lir::Reg8::A)],
                    )));
                    changed = true;
                    i += 1;
                    continue;
                }

                // Rule 2b: Redundant `or a` elimination:
                // - After `and`/`or`/`xor` (unless `daa` reads H): `Z/S/P/V/N/C` are already identical to `or a`.
                // - After `sub`/`add a`/`inc a`/`dec a`/`srl a`/`sla a`/`sra a`: drop `or a` when
                //   the immediately next instruction only reads Z/NZ (or flags are dead).
                // Allow intervening A- and flag-preserving instructions (e.g., `ld (nn), a`).
                if let Some(ni) = {
                    let mut scan = i + 1;
                    loop {
                        let Some(cand) = next_non_comment(&kinds, scan) else {
                            break None;
                        };
                        if is_a_and_flags_preserving_inst(&kinds[cand]) {
                            scan = cand + 1;
                            continue;
                        }
                        break Some(cand);
                    }
                } && let RuleKind::Inst {
                    mnemonic: nm,
                    ops: nops,
                    ..
                } = &kinds[ni]
                    && nm == "or"
                    && nops.len() == 1
                    && nops[0].eq_ignore_ascii_case("a")
                {
                    let is_bitwise_a = matches!(mnemonic.as_str(), "and" | "or" | "xor");
                    let next_is_daa = next_non_comment(&kinds, ni + 1).is_some_and(|nn| {
                        matches!(&kinds[nn], RuleKind::Inst { mnemonic: dm, .. } if dm == "daa")
                    });
                    let sets_z_from_a = (mnemonic == "sub")
                        || (mnemonic == "add"
                            && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("a")))
                        || (matches!(mnemonic.as_str(), "inc" | "dec" | "srl" | "sla" | "sra")
                            && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("a")));
                    let only_z_after = next_non_comment(&kinds, ni + 1).is_some_and(|nn| {
                        matches!(
                            &kinds[nn],
                            RuleKind::Inst { mnemonic: jm, ops: jops, .. }
                            if matches!(jm.as_str(), "jp" | "jr" | "call" | "ret")
                                && jops.first().is_some_and(|c| matches!(c.to_ascii_lowercase().as_str(), "z" | "nz"))
                        )
                    }) || flags_dead_after(&kinds, ni + 1);
                    if (is_bitwise_a && !next_is_daa) || (sets_z_from_a && only_z_after) {
                        out.push(lines[i].clone());
                        out.extend(lines[i + 1..ni].iter().cloned());
                        a_is_zero = next_a_is_zero;
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                }

                // Rule 2c: delete dead `ld a, imm` before `sbc a, a` (which computes `-C`
                // independent of `A`'s input value), allowing intervening non-A-reading straight-
                // line ops and `and a`/`or a` whose non-C flags are not read before `sbc a, a`.
                if let LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: crate::lir::Op8::Imm(_),
                }) = &lines[i].item
                {
                    let a_reg = crate::lir::RegSet::r8(Reg8::A);
                    let non_c_flags = crate::lir::FlagSet::ALL.without(crate::lir::FlagSet::C);
                    let mut k = i + 1;
                    let mut steps = 0usize;
                    let mut saw_a_flag_op = false;
                    let mut dead_before_sbc = false;
                    while k < lines.len() && steps < 8 {
                        if lines[k].is_barrier() {
                            break;
                        }
                        match &kinds[k] {
                            RuleKind::EmptyOrComment => {
                                k += 1;
                                continue;
                            }
                            RuleKind::Label(_) | RuleKind::Directive => break,
                            RuleKind::Inst { inst, .. } => {
                                steps += 1;
                                if matches!(
                                    inst,
                                    LirInst::Alu8 {
                                        op: crate::lir::AluOp8::Sbc,
                                        src: crate::lir::Op8::Reg(Reg8::A),
                                    }
                                ) {
                                    dead_before_sbc = true;
                                    break;
                                }
                                let eff = inst.effects();
                                if eff.is_reg_opaque()
                                    || eff.flow != crate::lir::ControlFlow::Next
                                    || eff.bank_switch == crate::lir::BankSwitch::Af
                                {
                                    break;
                                }
                                if saw_a_flag_op && eff.flags_read.intersects(non_c_flags) {
                                    break;
                                }
                                if matches!(
                                    inst,
                                    LirInst::Alu8 {
                                        op: crate::lir::AluOp8::And | crate::lir::AluOp8::Or,
                                        src: crate::lir::Op8::Reg(Reg8::A),
                                    }
                                ) {
                                    saw_a_flag_op = true;
                                    k += 1;
                                    continue;
                                }
                                if eff.reads.intersects(a_reg) || eff.writes.contains(a_reg) {
                                    break;
                                }
                                if eff.flags_written.contains(non_c_flags) {
                                    saw_a_flag_op = false;
                                }
                                k += 1;
                            }
                        }
                    }
                    if dead_before_sbc {
                        changed = true;
                        i += 1;
                        continue;
                    }
                }

                // Rule 3: `ld a, 0` -> `xor a` when flags are provably dead afterward
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && is_zero_imm(&ops[1])
                    && flags_dead_after(&kinds, i + 1)
                {
                    out.push(LirLine::from(b::build(
                        b::Opcode::Xor,
                        vec![b::Arg::R8(crate::lir::Reg8::A)],
                    )));
                    a_is_zero = true;
                    changed = true;
                    i += 1;
                    continue;
                }

                // Rule 3c: `xor a; xor a` -> `xor a` unconditionally (same A=0 and same flags!)
                if mnemonic == "xor"
                    && ops.len() == 1
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(ni) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: nm,
                        ops: nops,
                        ..
                    } = &kinds[ni]
                    && nm == "xor"
                    && nops.len() == 1
                    && nops[0].eq_ignore_ascii_case("a")
                {
                    out.push(lines[i].clone());
                    for line in &lines[i + 1..ni] {
                        out.push(line.clone());
                    }
                    a_is_zero = true;
                    changed = true;
                    i = ni + 1;
                    continue;
                }

                // Rule 3d: `push af; ld a, (ix + d); ld r, a; pop af` -> `ld r, (ix + d)` (preserves A & F!)
                if mnemonic == "push"
                    && ops.len() == 1
                    && ops[0].eq_ignore_ascii_case("af")
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && ops1[0].eq_ignore_ascii_case("a")
                    && ix_displacement(&ops1[1]).is_some()
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[1].eq_ignore_ascii_case("a")
                    && matches!(
                        ops2[0].to_ascii_lowercase().as_str(),
                        "b" | "c" | "d" | "e" | "h" | "l"
                    )
                    && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m3,
                        ops: ops3,
                        ..
                    } = &kinds[n3]
                    && m3 == "pop"
                    && ops3.len() == 1
                    && ops3[0].eq_ignore_ascii_case("af")
                {
                    let dst_r = ops2[0].to_ascii_lowercase();
                    out.push(LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![b::arg(&(dst_r)), b::arg(&(ops1[1]))],
                    )));
                    a_is_zero = next_a_is_zero;
                    changed = true;
                    i = n3 + 1;
                    continue;
                }

                // Rule 3e: `push af; ld a, (ram); ld r, a; pop af` -> `ld rr, (ram)` (or `(ram - 1)` for a
                // high register) when the partner register of `rr` is dead afterward. Preserves A & F
                // without touching the stack: 7 B / 42 T -> 3-4 B / 16-20 T. Restricted to Uchiguri RAM
                // so the extra adjacent-byte read can never hit memory-mapped I/O.
                if mnemonic == "push"
                    && ops.len() == 1
                    && ops[0].eq_ignore_ascii_case("af")
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(MemAddr::Uchiguri(off)) = memory_address(&ops1[1])
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[1].eq_ignore_ascii_case("a")
                    && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m3,
                        ops: ops3,
                        ..
                    } = &kinds[n3]
                    && m3 == "pop"
                    && ops3.len() == 1
                    && ops3[0].eq_ignore_ascii_case("af")
                {
                    let dst_r = ops2[0].trim().to_ascii_lowercase();
                    let plan = match dst_r.as_str() {
                        "l" => Some(("hl", 'h', off)),
                        "e" => Some(("de", 'd', off)),
                        "c" => Some(("bc", 'b', off)),
                        "h" if off > 0 => Some(("hl", 'l', off - 1)),
                        "d" if off > 0 => Some(("de", 'e', off - 1)),
                        "b" if off > 0 => Some(("bc", 'c', off - 1)),
                        _ => None,
                    };
                    if let Some((rr, partner, load_off)) = plan
                        && reg8_dead_after(lines, 0, lines.len(), n3 + 1, partner)
                    {
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![
                                b::arg(&(rr)),
                                b::mem(b::arg(&(MemAddr::Uchiguri(load_off).format_imm()))),
                            ],
                        )));
                        a_is_zero = next_a_is_zero;
                        changed = true;
                        i = n3 + 1;
                        continue;
                    }
                }

                // Rule 3f: drop `push af; <ld r, x ...>; pop af` when every enclosed instruction is a
                // flag-neutral `ld` (or `ex de, hl`) that neither writes `A` nor touches `SP`.
                if mnemonic == "push" && ops.len() == 1 && ops[0].eq_ignore_ascii_case("af") {
                    let mut j = i + 1;
                    let mut ok = false;
                    while j < kinds.len() {
                        match &kinds[j] {
                            RuleKind::EmptyOrComment => {
                                let t = lines[j].annotations.region;
                                if t.is_some() {
                                    break;
                                }
                                j += 1;
                            }
                            RuleKind::Inst {
                                mnemonic: mj,
                                ops: oj,
                                ..
                            } => {
                                if mj == "pop" && oj.len() == 1 && oj[0].eq_ignore_ascii_case("af")
                                {
                                    ok = j > i + 1;
                                    break;
                                }
                                let is_ex_de_hl = mj == "ex"
                                    && oj.len() == 2
                                    && oj[0].eq_ignore_ascii_case("de")
                                    && oj[1].eq_ignore_ascii_case("hl");
                                let flag_neutral_ld = mj == "ld"
                                    && oj.len() == 2
                                    && !oj[0].trim().eq_ignore_ascii_case("a")
                                    && !oj.iter().any(|o| o.to_ascii_lowercase().contains("sp"))
                                    && !oj[1].trim().eq_ignore_ascii_case("i")
                                    && !oj[1].trim().eq_ignore_ascii_case("r");
                                if !(is_ex_de_hl || flag_neutral_ld) {
                                    break;
                                }
                                j += 1;
                            }
                            _ => break,
                        }
                    }
                    if ok {
                        for line in &lines[i + 1..j] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = j + 1;
                        continue;
                    }
                }

                // Rule 3f2 (#208): collapse `push src; pop mid; push mid; pop dst` -> `push src; pop dst`
                // (or remove completely when `src == dst`) when `mid` is dead afterward (or `dst == mid`).
                // Saves 2 B / 21 T with identical flags and final SP.
                if !in_inline_asm
                    && !in_volatile
                    && mnemonic == "push"
                    && ops.len() == 1
                    && matches!(
                        ops[0].to_ascii_lowercase().as_str(),
                        "ix" | "iy" | "hl" | "de" | "bc"
                    )
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && m1 == "pop"
                    && ops1.len() == 1
                    && let Some((mid_hi, mid_lo)) = match ops1[0].to_ascii_lowercase().as_str() {
                        "hl" => Some(('h', 'l')),
                        "de" => Some(('d', 'e')),
                        "bc" => Some(('b', 'c')),
                        _ => None,
                    }
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "push"
                    && ops2.len() == 1
                    && ops2[0].eq_ignore_ascii_case(&ops1[0])
                    && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m3,
                        ops: ops3,
                        ..
                    } = &kinds[n3]
                    && m3 == "pop"
                    && ops3.len() == 1
                    && matches!(
                        ops3[0].to_ascii_lowercase().as_str(),
                        "ix" | "iy" | "hl" | "de" | "bc"
                    )
                    && !lines[i + 1..n3].iter().any(|l| l.is_barrier())
                    && (ops3[0].eq_ignore_ascii_case(&ops1[0])
                        || reg_pair_dead_after(lines, 0, lines.len(), n3 + 1, mid_hi, mid_lo))
                {
                    if !ops[0].eq_ignore_ascii_case(&ops3[0]) {
                        out.push(lines[i].clone());
                        out.push(lines[n3].clone());
                    }
                    a_is_zero = next_a_is_zero;
                    changed = true;
                    i = n3 + 1;
                    continue;
                }

                // Rule 3f3 (#203): bypass dead 16-bit pair copy into indexed stores:
                //   ld h, d; ld l, e; ld (ix + d1), l; ld (ix + d2), h  (in either byte order)
                // -> ld (ix + d1), e; ld (ix + d2), d  (saves 2 B / 8 T when dst pair is dead).
                if !in_inline_asm
                    && !in_volatile
                    && mnemonic == "ld"
                    && ops.len() == 2
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m3,
                        ops: ops3,
                        ..
                    } = &kinds[n3]
                    && m3 == "ld"
                    && ops3.len() == 2
                    && !lines[i + 1..n3].iter().any(|l| l.is_barrier())
                {
                    let pair_of = |r: &str| -> Option<(char, char)> {
                        match r.to_ascii_lowercase().as_str() {
                            "h" | "l" => Some(('h', 'l')),
                            "d" | "e" => Some(('d', 'e')),
                            "b" | "c" => Some(('b', 'c')),
                            _ => None,
                        }
                    };
                    let d0 = ops[0].trim().to_ascii_lowercase();
                    let s0 = ops[1].trim().to_ascii_lowercase();
                    let d1 = ops1[0].trim().to_ascii_lowercase();
                    let s1 = ops1[1].trim().to_ascii_lowercase();
                    if let (Some((dh, dl)), Some((sh, sl))) = (pair_of(&d0), pair_of(&s0))
                        && (dh, dl) != (sh, sl)
                        && ((d0.starts_with(dh)
                            && s0.starts_with(sh)
                            && d1.starts_with(dl)
                            && s1.starts_with(sl))
                            || (d0.starts_with(dl)
                                && s0.starts_with(sl)
                                && d1.starts_with(dh)
                                && s1.starts_with(sh)))
                        && (ix_displacement(&ops2[0]).is_some()
                            || iy_displacement(&ops2[0]).is_some())
                        && (ix_displacement(&ops3[0]).is_some()
                            || iy_displacement(&ops3[0]).is_some())
                    {
                        let st0 = ops2[1].trim().to_ascii_lowercase();
                        let st1 = ops3[1].trim().to_ascii_lowercase();
                        let map_reg = |r: &str| -> Option<&'static str> {
                            if r.len() == 1 {
                                let c = r.as_bytes()[0] as char;
                                if c == dh {
                                    return Some(match sh {
                                        'h' => "h",
                                        'd' => "d",
                                        _ => "b",
                                    });
                                }
                                if c == dl {
                                    return Some(match sl {
                                        'l' => "l",
                                        'e' => "e",
                                        _ => "c",
                                    });
                                }
                            }
                            None
                        };
                        if st0 != st1
                            && let (Some(src0), Some(src1)) = (map_reg(&st0), map_reg(&st1))
                            && reg_pair_dead_after(lines, 0, lines.len(), n3 + 1, dh, dl)
                        {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::arg(&ops2[0]), b::arg(&src0)],
                            )));
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::arg(&ops3[0]), b::arg(&src1)],
                            )));
                            a_is_zero = next_a_is_zero;
                            changed = true;
                            i = n3 + 1;
                            continue;
                        }
                    }
                }

                // Rule 3g: `ld a, <src>; ld <r>, a` -> `ld <r>, <src>` when `A` is dead afterward and
                // `<src>` is directly encodable for `ld <r>, <src>` (`b/c/d/e/h/l`, `(hl)`, `(ix/iy+d)`, imm).
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(ni) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[ni]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[1].eq_ignore_ascii_case("a")
                    && matches!(
                        ops2[0].trim().to_ascii_lowercase().as_str(),
                        "b" | "c" | "d" | "e" | "h" | "l"
                    )
                    && !lines[i + 1..ni].iter().any(|l| l.is_barrier())
                {
                    let src_l = ops[1].trim().to_ascii_lowercase();
                    let valid_src =
                        matches!(src_l.as_str(), "b" | "c" | "d" | "e" | "h" | "l" | "(hl)")
                            || ix_displacement(&ops[1]).is_some()
                            || iy_displacement(&ops[1]).is_some()
                            || (!is_fixed_or_indexed_operand(&ops[1])
                                && !matches!(src_l.as_str(), "a" | "i" | "r" | "(bc)" | "(de)"));
                    if valid_src && reg8_dead_after(lines, 0, lines.len(), ni + 1, 'a') {
                        let dst_r = ops2[0].trim().to_ascii_lowercase();
                        out.push(LirLine::from(b::build(
                            b::Opcode::Ld,
                            vec![b::arg(&(dst_r)), b::arg(&(ops[1]))],
                        )));
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        a_is_zero = false;
                        changed = true;
                        i = ni + 1;
                        continue;
                    }
                }

                // Rule 3b: `ld a, (ix + d); inc/dec a; ld (ix + d), a` -> `inc/dec (ix + d)` (7B -> 3B!)
                // when `a` is dead afterward.
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(disp) = ix_displacement(&ops[1])
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ix_displacement(&ops2[0]) == Some(disp)
                    && ops2[1].eq_ignore_ascii_case("a")
                {
                    let ix_op = ops[1].clone();
                    // Check if immediately followed by `ld a, (ix + d); or a; jp/jr z/nz _bb`
                    let mut folded_test = false;
                    if let Some(n3) = next_non_comment(&kinds, n2 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[n3]
                        && m3 == "ld"
                        && ops3.len() == 2
                        && ops3[0].eq_ignore_ascii_case("a")
                        && ix_displacement(&ops3[1]) == Some(disp)
                        && let Some(n4) = next_non_comment(&kinds, n3 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m4,
                            ops: ops4,
                            ..
                        } = &kinds[n4]
                        && m4 == "or"
                        && ops4.len() == 1
                        && ops4[0].eq_ignore_ascii_case("a")
                        && let Some(n5) = next_non_comment(&kinds, n4 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m5,
                            ops: ops5,
                            ..
                        } = &kinds[n5]
                        && matches!(m5.as_str(), "jp" | "jr")
                        && ops5.len() == 2
                        && matches!(ops5[0].to_ascii_lowercase().as_str(), "z" | "nz")
                        && is_bb_label(&ops5[1])
                        && reg_a_dead_after(lines, &kinds, &label_pos, n4 + 1)
                    {
                        out.push(LirLine::from(b::build(
                            rule_opcode(&kinds[n1]),
                            vec![b::arg(&(ix_op))],
                        )));
                        changed = true;
                        i = n4 + 1;
                        folded_test = true;
                    }
                    if folded_test {
                        continue;
                    }
                    if reg_a_dead_after(lines, &kinds, &label_pos, n2 + 1) {
                        out.push(LirLine::from(b::build(
                            rule_opcode(&kinds[n1]),
                            vec![b::arg(&(ix_op))],
                        )));
                        changed = true;
                        i = n2 + 1;
                        continue;
                    }
                }

                // Rule 3c: `ld a, (hl); inc/dec a; ld (hl), a` -> `inc/dec (hl)` (3B -> 1B!) when `a` is dead
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && ops[1].eq_ignore_ascii_case("(hl)")
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[0].eq_ignore_ascii_case("(hl)")
                    && ops2[1].eq_ignore_ascii_case("a")
                    && reg_a_dead_after(lines, &kinds, &label_pos, n2 + 1)
                {
                    out.push(LirLine::from(b::build(
                        rule_opcode(&kinds[n1]),
                        vec![b::mem(b::Arg::R16(crate::lir::Reg16::HL))],
                    )));
                    changed = true;
                    i = n2 + 1;
                    continue;
                }

                // Rule 3d: `ld a, c/b; inc/dec a; ld c/b, a` -> `inc/dec c/b` (3B -> 1B!) when `a` is dead
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && (ops[1].eq_ignore_ascii_case("c") || ops[1].eq_ignore_ascii_case("b"))
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[0].eq_ignore_ascii_case(&ops[1])
                    && ops2[1].eq_ignore_ascii_case("a")
                    && reg_a_dead_after(lines, &kinds, &label_pos, n2 + 1)
                {
                    let reg = ops[1].to_ascii_lowercase();
                    out.push(LirLine::from(b::build(
                        rule_opcode(&kinds[n1]),
                        vec![b::arg(&(reg))],
                    )));
                    changed = true;
                    i = n2 + 1;
                    continue;
                }

                // Rule 3d2: `ld a, (addr); inc/dec a; ld (addr), a` -> `ld hl, addr; inc/dec (hl)` (7B -> 4B!)
                // when `A` and `HL` are provably overwritten before read (`inc/dec (hl)` sets identical flags).
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(addr) = memory_address(&ops[1])
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && memory_address(&ops2[0]) == Some(addr)
                    && ops2[1].eq_ignore_ascii_case("a")
                    && reg_a_dead_after(lines, &kinds, &label_pos, n2 + 1)
                    && reg_hl_dead_after(lines, &kinds, &label_pos, n2 + 1)
                {
                    out.push(LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![
                            b::Arg::R16(crate::lir::Reg16::HL),
                            b::arg(&(addr.format_imm())),
                        ],
                    )));
                    out.push(LirLine::from(b::build(
                        rule_opcode(&kinds[n1]),
                        vec![b::mem(b::Arg::R16(crate::lir::Reg16::HL))],
                    )));
                    a_is_zero = false;
                    changed = true;
                    i = n2 + 1;
                    continue;
                }

                // Rule 3d3: `ld h, d; ld l, e; ld (addr), hl` -> `ld (addr), de` (5B -> 4B) when
                // `HL` is dead afterward, and `ld d, h; ld e, l; ld (addr), de` -> `ld (addr), hl`
                // (6B -> 3B) when `DE` is.
                if mnemonic == "ld"
                    && ops.len() == 2
                    && let Some((src, dst)) = match (
                        ops[0].to_ascii_lowercase().as_str(),
                        ops[1].to_ascii_lowercase().as_str(),
                    ) {
                        ("h", "d") => Some(("de", "hl")),
                        ("d", "h") => Some(("hl", "de")),
                        _ => None,
                    }
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && ops1[0].eq_ignore_ascii_case(&dst[1..])
                    && ops1[1].eq_ignore_ascii_case(&src[1..])
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && let Some(addr) = memory_address(&ops2[0])
                    && ops2[1].eq_ignore_ascii_case(dst)
                    && (if dst == "hl" {
                        reg_hl_dead_after(lines, &kinds, &label_pos, n2 + 1)
                    } else {
                        reg8_dead_after(lines, 0, lines.len(), n2 + 1, 'd')
                            && reg8_dead_after(lines, 0, lines.len(), n2 + 1, 'e')
                    })
                {
                    out.push(LirLine::from(b::build(
                        b::Opcode::Ld,
                        vec![b::mem(b::arg(&(addr.format_imm()))), b::arg(&(src))],
                    )));
                    changed = true;
                    i = n2 + 1;
                    continue;
                }

                // Rule 3e: zero-init runs of `ld (ix + d), 0` (spanning A/flag-preserving `ld (ix+d), imm`) -> `xor a; ld (ix + d), a ...`
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ix_displacement(&ops[0]).is_some()
                    && is_zero_imm(&ops[1])
                {
                    let mut span_idxs = vec![i];
                    let mut zero_count = 1usize;
                    let mut last_zero_end = span_idxs.len();
                    let mut cur = i;
                    while let Some(ni) = next_non_comment(&kinds, cur + 1) {
                        if let RuleKind::Inst {
                            mnemonic: nm,
                            ops: nops,
                            ..
                        } = &kinds[ni]
                            && nm == "ld"
                            && nops.len() == 2
                            && ix_displacement(&nops[0]).is_some()
                            && !nops[1].eq_ignore_ascii_case("a")
                        {
                            span_idxs.push(ni);
                            if is_zero_imm(&nops[1]) {
                                zero_count += 1;
                                last_zero_end = span_idxs.len();
                            }
                            cur = ni;
                        } else {
                            break;
                        }
                    }
                    span_idxs.truncate(last_zero_end);
                    if zero_count >= 2 {
                        let last_idx = *span_idxs.last().unwrap();
                        if reg_a_dead_after(lines, &kinds, &label_pos, last_idx + 1)
                            && flags_dead_after(&kinds, last_idx + 1)
                        {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Xor,
                                vec![b::Arg::R8(crate::lir::Reg8::A)],
                            )));
                            for &ri in &span_idxs {
                                if let RuleKind::Inst { ops: rops, .. } = &kinds[ri] {
                                    if is_zero_imm(&rops[1]) {
                                        out.push(LirLine::from(b::build(
                                            b::Opcode::Ld,
                                            vec![
                                                b::arg(&(rops[0])),
                                                b::Arg::R8(crate::lir::Reg8::A),
                                            ],
                                        )));
                                    } else {
                                        out.push(lines[ri].clone());
                                    }
                                }
                            }
                            a_is_zero = true;
                            changed = true;
                            i = last_idx + 1;
                            continue;
                        }
                    }
                }

                // Rule 3g (#149): `or a; ret z; [ld r, a]; or a; [jr/jp z, L]` ->
                // `or a; ret z; [ld r, a]` (after `ret z`, Z=0 is already guaranteed and
                // `ld r, a` preserves flags).
                if (mnemonic == "or" || mnemonic == "and")
                    && ops.len() == 1
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && m1 == "ret"
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("z")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                {
                    let (mid_ld, or_idx) = if let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[1].eq_ignore_ascii_case("a")
                        && matches!(
                            ops2[0].to_ascii_lowercase().as_str(),
                            "b" | "c" | "d" | "e" | "h" | "l"
                        ) {
                        (Some(n2), next_non_comment(&kinds, n2 + 1))
                    } else {
                        (None, Some(n2))
                    };
                    if let Some(oi) = or_idx
                        && let RuleKind::Inst {
                            mnemonic: mo,
                            ops: opso,
                            ..
                        } = &kinds[oi]
                        && (mo == "or" || mo == "and")
                        && opso.len() == 1
                        && opso[0].eq_ignore_ascii_case("a")
                    {
                        let mut skip_to = oi + 1;
                        if let Some(bi) = next_non_comment(&kinds, oi + 1)
                            && let RuleKind::Inst {
                                mnemonic: mb,
                                ops: opsb,
                                ..
                            } = &kinds[bi]
                            && (mb == "jr" || mb == "jp")
                            && opsb.len() == 2
                            && opsb[0].eq_ignore_ascii_case("z")
                        {
                            skip_to = bi + 1;
                        }
                        out.push(lines[i].clone());
                        out.push(lines[n1].clone());
                        if let Some(mi) = mid_ld {
                            out.push(lines[mi].clone());
                        }
                        changed = true;
                        i = skip_to;
                        continue;
                    }
                }

                // Rule 3h (#149, #160): select/clamp diamond into single conditional branch
                // `jr/jp <cc>, L1; ld r, s1; jr/jp L2; L1: ld r, s2; L2:` ->
                // `ld r, s2; jr/jp <cc>, L2; ld r, s1; L2:` (-2 B; `ld` preserves flags).
                // Applies when `r` is an 8-bit reg and `s1`/`s2` are immediates or 8-bit regs
                // distinct from `r`, or when `r` is a 16-bit pair (`bc`/`de`/`hl`) and `s1`/`s2`
                // are immediates.
                if (mnemonic == "jr" || mnemonic == "jp")
                    && ops.len() == 2
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let RuleKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                        ..
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                        ..
                    } = &kinds[n2]
                    && (m2 == "jr" || m2 == "jp")
                    && ops2.len() == 1
                    && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                    && let RuleKind::Label(lbl1) = &kinds[n3]
                    && lbl1 == ops[1].trim()
                    && label_refs.get(lbl1).copied().unwrap_or(0) == 1
                    && let Some(n4) = next_non_comment(&kinds, n3 + 1)
                    && let RuleKind::Inst {
                        mnemonic: m4,
                        ops: ops4,
                        ..
                    } = &kinds[n4]
                    && m4 == "ld"
                    && ops4.len() == 2
                    && ops4[0].eq_ignore_ascii_case(&ops1[0])
                    && let Some(n5) = next_non_comment(&kinds, n4 + 1)
                    && let RuleKind::Label(lbl2) = &kinds[n5]
                    && lbl2 == ops2[0].trim()
                {
                    let dst_lo = ops1[0].to_ascii_lowercase();
                    let is_r8 = |s: &str| matches!(s, "a" | "b" | "c" | "d" | "e" | "h" | "l");
                    let ok_r8 = is_r8(dst_lo.as_str())
                        && (ops1[1].immediate().is_some()
                            || (is_r8(&ops1[1].to_ascii_lowercase())
                                && !ops1[1].eq_ignore_ascii_case(&dst_lo)))
                        && (ops4[1].immediate().is_some()
                            || (is_r8(&ops4[1].to_ascii_lowercase())
                                && !ops4[1].eq_ignore_ascii_case(&dst_lo)));
                    let ok_r16 = matches!(dst_lo.as_str(), "bc" | "de" | "hl")
                        && ops1[1].immediate().is_some()
                        && ops4[1].immediate().is_some();
                    if ok_r8 || ok_r16 {
                        let br_op = if mnemonic == "jr" {
                            b::Opcode::Jr
                        } else {
                            b::Opcode::Jp
                        };
                        out.push(lines[n4].clone());
                        out.push(LirLine::from(b::build(
                            br_op,
                            vec![b::arg(&ops[0]), b::symbol(lbl2.clone())],
                        )));
                        out.push(lines[n1].clone());
                        changed = true;
                        i = n5;
                        continue;
                    }
                }

                // Rule 1e (#160): dead scratch `ld b/c, r/imm` before an unconditional `ret`
                // or full overwrite in the same straight-line run (`B`/`C` are never return
                // registers in Z80/sdcccall(1) ABI, and `ld r, r/imm` has no side effects).
                if let RuleKind::Inst {
                    inst:
                        crate::lir::LirInst::Ld8 {
                            dst: r @ (crate::lir::Reg8::B | crate::lir::Reg8::C),
                            src: crate::lir::Op8::Reg(_) | crate::lir::Op8::Imm(_),
                        },
                    ..
                } = &kinds[i]
                {
                    let r_bit = crate::lir::RegSet::r8(*r);
                    let mut dead = false;
                    let mut j = i + 1;
                    let mut scanned = 0usize;
                    while let Some(nj) = next_non_comment(&kinds, j) {
                        if scanned >= 8 {
                            break;
                        }
                        match &kinds[nj] {
                            RuleKind::Inst {
                                inst: next_inst, ..
                            } => {
                                scanned += 1;
                                let eff = next_inst.effects();
                                if !eff.preserves_gpr_axis()
                                    || (eff.reads.bits() & r_bit.bits()) != 0
                                {
                                    break;
                                }
                                match eff.flow {
                                    crate::lir::ControlFlow::Return { conditional: false } => {
                                        dead = true;
                                        break;
                                    }
                                    crate::lir::ControlFlow::Return { conditional: true } => {
                                        j = nj + 1;
                                        continue;
                                    }
                                    crate::lir::ControlFlow::Next => {
                                        if (eff.writes.bits() & r_bit.bits()) != 0 {
                                            dead = true;
                                            break;
                                        }
                                        j = nj + 1;
                                        continue;
                                    }
                                    _ => break,
                                }
                            }
                            _ => break,
                        }
                    }
                    if dead {
                        changed = true;
                        i += 1;
                        continue;
                    }
                }

                // Look ahead to the next non-comment line for 2-instruction patterns
                if let Some(ni) = next_non_comment(&kinds, i + 1) {
                    // Rule 1f: delete dead 16-bit `inc/dec rr` and non-volatile `ld rr, (addr)`
                    // (`rr` in `BC|DE|HL|IX|IY`, never `SP`) immediately before an unconditional
                    // full overwrite (`pop rr`, `ld rr, imm`, `ld rr, (addr)`). Never match before
                    // `call` since `is_dead_at` does not model callee argument registers.
                    if !lines[i + 1..ni].iter().any(|l| l.is_barrier())
                        && let Some(r) = match &lines[i].item {
                            LirItem::Inst(
                                LirInst::Inc16(r)
                                | LirInst::Dec16(r)
                                | LirInst::Ld16Mem { dst: r, .. },
                            ) => Some(*r),
                            _ => None,
                        }
                        && matches!(r, Reg16::BC | Reg16::DE | Reg16::HL | Reg16::IX | Reg16::IY)
                        && matches!(
                            &lines[ni].item,
                            LirItem::Inst(
                                LirInst::Pop(dst)
                                    | LirInst::Ld16Imm { dst, .. }
                                    | LirInst::Ld16Mem { dst, .. }
                            ) if *dst == r
                        )
                    {
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = ni;
                        continue;
                    }
                    // Rule 1d: dead consecutive `ld dst1, src1; ld dst2, src2` where `dst2`
                    // completely overwrites `dst1` without `src2` reading any byte of `dst1`.
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                    {
                        let d1 = ops[0].to_ascii_lowercase();
                        let d2 = ops2[0].to_ascii_lowercase();
                        let s2 = ops2[1].trim().to_ascii_lowercase();
                        let d1_is_reg = matches!(
                            d1.as_str(),
                            "a" | "b" | "c" | "d" | "e" | "h" | "l" | "hl" | "de" | "bc"
                        );
                        let d2_overwrites_d1 = d1 == d2
                            || (d2 == "hl" && matches!(d1.as_str(), "h" | "l"))
                            || (d2 == "de" && matches!(d1.as_str(), "d" | "e"))
                            || (d2 == "bc" && matches!(d1.as_str(), "b" | "c"));
                        let s2_reads_d1 = match d1.as_str() {
                            "a" => s2 == "a",
                            "b" => matches!(s2.as_str(), "b" | "bc" | "(bc)"),
                            "c" => matches!(s2.as_str(), "c" | "bc" | "(bc)"),
                            "d" => matches!(s2.as_str(), "d" | "de" | "(de)"),
                            "e" => matches!(s2.as_str(), "e" | "de" | "(de)"),
                            "h" => matches!(s2.as_str(), "h" | "hl" | "(hl)"),
                            "l" => matches!(s2.as_str(), "l" | "hl" | "(hl)"),
                            "hl" => matches!(s2.as_str(), "h" | "l" | "hl" | "(hl)"),
                            "de" => matches!(s2.as_str(), "d" | "e" | "de" | "(de)"),
                            "bc" => matches!(s2.as_str(), "b" | "c" | "bc" | "(bc)"),
                            _ => true,
                        };
                        if d1_is_reg && d2_overwrites_d1 && !s2_reads_d1 {
                            for line in &lines[i + 1..ni] {
                                out.push(line.clone());
                            }
                            changed = true;
                            i = ni;
                            continue;
                        }
                    }

                    // Rule 1b: `ld r1, r2; ld r2, r1` (8-bit regs) -> `ld r1, r2`
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && matches!(
                            ops[0].to_ascii_lowercase().as_str(),
                            "a" | "b" | "c" | "d" | "e" | "h" | "l"
                        )
                        && matches!(
                            ops[1].to_ascii_lowercase().as_str(),
                            "a" | "b" | "c" | "d" | "e" | "h" | "l"
                        )
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case(&ops[1])
                        && ops2[1].eq_ignore_ascii_case(&ops[0])
                    {
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Rule 1b2: `ld a, r1; ld r2, a` -> `ld r2, r1` (or elide when r1 == r2) if `a` is dead
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && ops[0].eq_ignore_ascii_case("a")
                        && matches!(
                            ops[1].to_ascii_lowercase().as_str(),
                            "b" | "c" | "d" | "e" | "h" | "l"
                        )
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[1].eq_ignore_ascii_case("a")
                        && matches!(
                            ops2[0].to_ascii_lowercase().as_str(),
                            "b" | "c" | "d" | "e" | "h" | "l"
                        )
                        && reg_a_dead_after(lines, &kinds, &label_pos, ni + 1)
                    {
                        let r1 = ops[1].to_ascii_lowercase();
                        let r2 = ops2[0].to_ascii_lowercase();
                        if r1 != r2 {
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::arg(&(r2)), b::arg(&(r1))],
                            )));
                        }
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Rule 1c: `ld r1, a; ld a, r2; <xor|and|or> r1` -> `ld r1, a; <xor|and|or> r2`
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && matches!(
                            ops[0].to_ascii_lowercase().as_str(),
                            "b" | "c" | "d" | "e" | "h" | "l"
                        )
                        && ops[1].eq_ignore_ascii_case("a")
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case("a")
                        && matches!(
                            ops2[1].to_ascii_lowercase().as_str(),
                            "b" | "c" | "d" | "e" | "h" | "l"
                        )
                        && !ops2[1].eq_ignore_ascii_case(&ops[0])
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[ni2]
                        && matches!(m3.as_str(), "xor" | "and" | "or")
                        && ops3.len() == 1
                        && ops3[0].eq_ignore_ascii_case(&ops[0])
                    {
                        out.push(lines[i].clone());
                        out.push(LirLine::from(b::build(
                            rule_opcode(&kinds[ni2]),
                            vec![b::arg(&(ops2[1]))],
                        )));
                        changed = true;
                        i = ni2 + 1;
                        continue;
                    }

                    // Rule 4: `ld (addr), reg` followed by `ld reg, (addr)` (reg in {a, hl, de})
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && is_fixed_or_indexed_operand(&ops[0])
                        && matches!(ops[1].to_ascii_lowercase().as_str(), "a" | "hl" | "de")
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case(&ops[1])
                        && ops2[1].eq_ignore_ascii_case(&ops[0])
                    {
                        // Keep the store and any comments between i and ni, drop the redundant reload
                        out.push(lines[i].clone());
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Rule 4b: `ld (S), hl; ld hl, <X>; ld de, (S)` -> `ld (S), hl; ex de, hl; ld hl, <X>`
                    // (and `ld (S), hl; ld l, <X>; ld h, <Y>; ld de, (S)` -> `ld (S), hl; ex de, hl; ld l, <X>; ld h, <Y>`)
                    // (when <X>/<Y> is not `(S)`, letting dead-scratch DCE subsequently drop `ld (S), hl`!)
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && is_fixed_or_indexed_operand(&ops[0])
                        && ops[1].eq_ignore_ascii_case("hl")
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                    {
                        if ops2[0].eq_ignore_ascii_case("hl")
                            && !ops2[1].eq_ignore_ascii_case(&ops[0])
                            && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                            && let RuleKind::Inst {
                                mnemonic: m3,
                                ops: ops3,
                                ..
                            } = &kinds[ni2]
                            && m3 == "ld"
                            && ops3.len() == 2
                            && ops3[0].eq_ignore_ascii_case("de")
                            && ops3[1].eq_ignore_ascii_case(&ops[0])
                        {
                            out.push(lines[i].clone());
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ex,
                                vec![
                                    b::Arg::R16(crate::lir::Reg16::DE),
                                    b::Arg::R16(crate::lir::Reg16::HL),
                                ],
                            )));
                            out.push(lines[ni].clone());
                            changed = true;
                            i = ni2 + 1;
                            continue;
                        }
                        if ops2[0].eq_ignore_ascii_case("l")
                            && !ops2[1].eq_ignore_ascii_case(&ops[0])
                            && !matches!(
                                ops2[1].trim().to_ascii_lowercase().as_str(),
                                "d" | "e" | "de" | "(de)" | "h" | "l" | "hl" | "(hl)"
                            )
                            && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                            && let RuleKind::Inst {
                                mnemonic: m3,
                                ops: ops3,
                                ..
                            } = &kinds[ni2]
                            && m3 == "ld"
                            && ops3.len() == 2
                            && ops3[0].eq_ignore_ascii_case("h")
                            && !ops3[1].eq_ignore_ascii_case(&ops[0])
                            && !matches!(
                                ops3[1].trim().to_ascii_lowercase().as_str(),
                                "d" | "e" | "de" | "(de)" | "h" | "l" | "hl" | "(hl)"
                            )
                            && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                            && let RuleKind::Inst {
                                mnemonic: m4,
                                ops: ops4,
                                ..
                            } = &kinds[ni3]
                            && m4 == "ld"
                            && ops4.len() == 2
                            && ops4[0].eq_ignore_ascii_case("de")
                            && ops4[1].eq_ignore_ascii_case(&ops[0])
                        {
                            out.push(lines[i].clone());
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ex,
                                vec![
                                    b::Arg::R16(crate::lir::Reg16::DE),
                                    b::Arg::R16(crate::lir::Reg16::HL),
                                ],
                            )));
                            out.push(lines[ni].clone());
                            out.push(lines[ni2].clone());
                            changed = true;
                            i = ni3 + 1;
                            continue;
                        }
                    }

                    // Rule 4c2: eliminate redundant `ex de, hl` round-trips when loading `(HL, DE)` from `(ix+d)` / `(iy+d)` (#67-3)
                    // Pattern A: `ld l, (ix+d1); ld h, (ix+d2); ex de, hl; ld l, (ix+d3); ld h, (ix+d4); ex de, hl`
                    //         -> `ld e, (ix+d3); ld d, (ix+d4); ld l, (ix+d1); ld h, (ix+d2)` (-2 B, -8 T)
                    // Pattern B: `ld l, (ix+d1); ld h, (ix+d2); ex de, hl; (ld hl, X | ld l, (ix+d3); ld h, (ix+d4))`
                    //         -> `ld e, (ix+d1); ld d, (ix+d2); ...` (-1 B, -4 T)
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && ops[0].eq_ignore_ascii_case("l")
                        && (ops[1].starts_with("(ix") || ops[1].starts_with("(iy"))
                        && let RuleKind::Inst {
                            mnemonic: m1,
                            ops: ops1,
                            ..
                        } = &kinds[ni]
                        && m1 == "ld"
                        && ops1.len() == 2
                        && ops1[0].eq_ignore_ascii_case("h")
                        && (ops1[1].starts_with("(ix") || ops1[1].starts_with("(iy"))
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni2]
                        && m2 == "ex"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case("de")
                        && ops2[1].eq_ignore_ascii_case("hl")
                        && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                    {
                        if let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[ni3]
                            && m3 == "ld"
                            && ops3.len() == 2
                            && ops3[0].eq_ignore_ascii_case("l")
                            && (ops3[1].starts_with("(ix") || ops3[1].starts_with("(iy"))
                            && let Some(ni4) = next_non_comment(&kinds, ni3 + 1)
                            && let RuleKind::Inst {
                                mnemonic: m4,
                                ops: ops4,
                                ..
                            } = &kinds[ni4]
                            && m4 == "ld"
                            && ops4.len() == 2
                            && ops4[0].eq_ignore_ascii_case("h")
                            && (ops4[1].starts_with("(ix") || ops4[1].starts_with("(iy"))
                        {
                            if let Some(ni5) = next_non_comment(&kinds, ni4 + 1)
                                && let RuleKind::Inst {
                                    mnemonic: m5,
                                    ops: ops5,
                                    ..
                                } = &kinds[ni5]
                                && m5 == "ex"
                                && ops5.len() == 2
                                && ops5[0].eq_ignore_ascii_case("de")
                                && ops5[1].eq_ignore_ascii_case("hl")
                            {
                                // Pattern A
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![b::Arg::R8(crate::lir::Reg8::E), b::arg(&(ops3[1]))],
                                )));
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![b::Arg::R8(crate::lir::Reg8::D), b::arg(&(ops4[1]))],
                                )));
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![b::Arg::R8(crate::lir::Reg8::L), b::arg(&(ops[1]))],
                                )));
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![b::Arg::R8(crate::lir::Reg8::H), b::arg(&(ops1[1]))],
                                )));
                                changed = true;
                                i = ni5 + 1;
                                continue;
                            } else {
                                // Pattern B (followed by ld l,(ix+..); ld h,(ix+..))
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![b::Arg::R8(crate::lir::Reg8::E), b::arg(&(ops[1]))],
                                )));
                                out.push(LirLine::from(b::build(
                                    b::Opcode::Ld,
                                    vec![b::Arg::R8(crate::lir::Reg8::D), b::arg(&(ops1[1]))],
                                )));
                                changed = true;
                                i = ni2 + 1;
                                continue;
                            }
                        } else if let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[ni3]
                            && m3 == "ld"
                            && ops3.len() == 2
                            && ops3[0].eq_ignore_ascii_case("hl")
                        {
                            // Pattern B (followed by `ld hl, ...`, which fully overwrites HL)
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R8(crate::lir::Reg8::E), b::arg(&(ops[1]))],
                            )));
                            out.push(LirLine::from(b::build(
                                b::Opcode::Ld,
                                vec![b::Arg::R8(crate::lir::Reg8::D), b::arg(&(ops1[1]))],
                            )));
                            changed = true;
                            i = ni2 + 1;
                            continue;
                        }
                    }

                    // Rule 4c: cancel `ex de, hl; <0..=8 DE/HL-clean straight-line insts>; ex de, hl` (-2 B, -8 T)
                    if let Some(end_idx) = match_redundant_ex_de_hl(lines, i, lines.len()) {
                        for line in &lines[i + 1..end_idx] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = end_idx + 1;
                        continue;
                    }

                    // Rule 4c3: `ld de, (addr)|imm; ex de, hl` -> `ld hl, (addr)|imm` when `DE`
                    // is dead after `ex de, hl` (-2B/-8T for mem, -1B/-4T for imm).
                    if matches!(lines[ni].item, LirItem::Inst(LirInst::ExDeHl))
                        && !lines[i + 1..ni].iter().any(|l| l.is_barrier())
                        && let Some(repl_inst) = match &lines[i].item {
                            LirItem::Inst(LirInst::Ld16Mem {
                                dst: Reg16::DE,
                                addr,
                            }) => Some(LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr: addr.clone(),
                            }),
                            LirItem::Inst(LirInst::Ld16Imm {
                                dst: Reg16::DE,
                                val,
                            }) => Some(LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val: val.clone(),
                            }),
                            _ => None,
                        }
                        && liveness::is_dead_at(
                            lines,
                            &kinds,
                            lines.len(),
                            &local_label_pos,
                            ni + 1,
                            crate::lir::RegSet::r16(Reg16::DE),
                            crate::lir::FlagSet::NONE,
                        )
                    {
                        out.push(LirLine::from(repl_inst));
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Rule 4c3b: `ex de, hl; ld (addr), de` -> `ld (addr), hl` (-2B/-8T) when
                    // `DE` and `HL` are both dead after the store.
                    if matches!(lines[i].item, LirItem::Inst(LirInst::ExDeHl))
                        && !lines[i + 1..ni].iter().any(|l| l.is_barrier())
                        && let LirItem::Inst(LirInst::St16Mem {
                            addr,
                            src: Reg16::DE,
                        }) = &lines[ni].item
                        && liveness::is_dead_at(
                            lines,
                            &kinds,
                            lines.len(),
                            &local_label_pos,
                            ni + 1,
                            crate::lir::RegSet::r16(Reg16::DE) | crate::lir::RegSet::r16(Reg16::HL),
                            crate::lir::FlagSet::NONE,
                        )
                    {
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        out.push(LirLine::from(LirInst::St16Mem {
                            addr: addr.clone(),
                            src: Reg16::HL,
                        }));
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Rule 4c4: `ex de, hl; ld h, d; ld l, e` -> `ld d, h; ld e, l` (and symmetric
                    // `ex de, hl; ld d, h; ld e, l` -> `ld h, d; ld l, e`, in either byte order):
                    // unconditionally equivalent (-1 B, -4 T).
                    if matches!(lines[i].item, LirItem::Inst(LirInst::ExDeHl))
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && !lines[i + 1..ni2].iter().any(|l| l.is_barrier())
                        && let (
                            LirItem::Inst(LirInst::Ld8 {
                                dst: d0,
                                src: crate::lir::Op8::Reg(s0),
                            }),
                            LirItem::Inst(LirInst::Ld8 {
                                dst: d1,
                                src: crate::lir::Op8::Reg(s1),
                            }),
                        ) = (&lines[ni].item, &lines[ni2].item)
                        && let Some((nd0, ns0, nd1, ns1)) = match ((*d0, *s0), (*d1, *s1)) {
                            ((Reg8::H, Reg8::D), (Reg8::L, Reg8::E))
                            | ((Reg8::L, Reg8::E), (Reg8::H, Reg8::D)) => {
                                Some((Reg8::D, Reg8::H, Reg8::E, Reg8::L))
                            }
                            ((Reg8::D, Reg8::H), (Reg8::E, Reg8::L))
                            | ((Reg8::E, Reg8::L), (Reg8::D, Reg8::H)) => {
                                Some((Reg8::H, Reg8::D, Reg8::L, Reg8::E))
                            }
                            _ => None,
                        }
                    {
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: nd0,
                            src: crate::lir::Op8::Reg(ns0),
                        }));
                        for line in &lines[ni + 1..ni2] {
                            out.push(line.clone());
                        }
                        out.push(LirLine::from(LirInst::Ld8 {
                            dst: nd1,
                            src: crate::lir::Op8::Reg(ns1),
                        }));
                        changed = true;
                        i = ni2 + 1;
                        continue;
                    }

                    // Rule 4e (#799):
                    // (a) `push hl; ld hl, (addr)|imm; ex de, hl; [and a|or a]; pop hl`
                    //     -> `ld de, (addr)|imm; [and a|or a]` (-2..-3 B, -21..-25 T).
                    // (b) `push hl; ld l/h, src0; ld h/l, src1; ex de, hl; [and a|or a]; pop hl`
                    //     -> `ld e/d, src0; ld d/e, src1; [and a|or a]` (-3 B, -25 T).
                    if let LirItem::Inst(LirInst::Push(Reg16::HL)) = &lines[i].item {
                        let is_clear_carry = |idx: usize| {
                            matches!(
                                lines[idx].item,
                                LirItem::Inst(LirInst::Alu8 {
                                    op: crate::lir::AluOp8::And | crate::lir::AluOp8::Or,
                                    src: crate::lir::Op8::Reg(Reg8::A),
                                })
                            )
                        };
                        let match_opt_cc_pop = |after_ex: usize| -> Option<(Option<usize>, usize)> {
                            let p0 = next_non_comment(&kinds, after_ex)?;
                            if matches!(lines[p0].item, LirItem::Inst(LirInst::Pop(Reg16::HL))) {
                                Some((None, p0))
                            } else if is_clear_carry(p0)
                                && let Some(p1) = next_non_comment(&kinds, p0 + 1)
                                && matches!(lines[p1].item, LirItem::Inst(LirInst::Pop(Reg16::HL)))
                            {
                                Some((Some(p0), p1))
                            } else {
                                None
                            }
                        };
                        if let Some(de_load) = match &lines[ni].item {
                            LirItem::Inst(LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr,
                            }) => Some(LirInst::Ld16Mem {
                                dst: Reg16::DE,
                                addr: addr.clone(),
                            }),
                            LirItem::Inst(LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val,
                            }) => Some(LirInst::Ld16Imm {
                                dst: Reg16::DE,
                                val: val.clone(),
                            }),
                            _ => None,
                        } && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                            && matches!(lines[ni2].item, LirItem::Inst(LirInst::ExDeHl))
                            && let Some((cc_idx, pop_idx)) = match_opt_cc_pop(ni2 + 1)
                            && !lines[i + 1..pop_idx].iter().any(|l| l.is_barrier())
                        {
                            for line in &lines[i + 1..ni] {
                                out.push(line.clone());
                            }
                            out.push(LirLine::from(de_load));
                            if let Some(ci) = cc_idx {
                                out.push(lines[ci].clone());
                            }
                            changed = true;
                            i = pop_idx + 1;
                            continue;
                        }
                        if let Some(ni2) = next_non_comment(&kinds, ni + 1)
                            && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                            && matches!(lines[ni3].item, LirItem::Inst(LirInst::ExDeHl))
                            && let Some((cc_idx, pop_idx)) = match_opt_cc_pop(ni3 + 1)
                            && !lines[i + 1..pop_idx].iter().any(|l| l.is_barrier())
                            && let (
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: d0 @ (Reg8::L | Reg8::H),
                                    src: s0,
                                }),
                                LirItem::Inst(LirInst::Ld8 {
                                    dst: d1 @ (Reg8::L | Reg8::H),
                                    src: s1,
                                }),
                            ) = (&lines[ni].item, &lines[ni2].item)
                            && d0 != d1
                            && matches!(
                                s0,
                                crate::lir::Op8::Indexed { .. } | crate::lir::Op8::Imm(_)
                            )
                            && matches!(
                                s1,
                                crate::lir::Op8::Indexed { .. } | crate::lir::Op8::Imm(_)
                            )
                        {
                            let map_dst = |r: Reg8| if r == Reg8::L { Reg8::E } else { Reg8::D };
                            for line in &lines[i + 1..ni] {
                                out.push(line.clone());
                            }
                            out.push(LirLine::from(LirInst::Ld8 {
                                dst: map_dst(*d0),
                                src: *s0,
                            }));
                            for line in &lines[ni + 1..ni2] {
                                out.push(line.clone());
                            }
                            out.push(LirLine::from(LirInst::Ld8 {
                                dst: map_dst(*d1),
                                src: *s1,
                            }));
                            if let Some(ci) = cc_idx {
                                out.push(lines[ci].clone());
                            }
                            changed = true;
                            i = pop_idx + 1;
                            continue;
                        }
                    }

                    // Rule 4d: `ld h, b; ld l, c; inc/dec hl; ld b, h; ld c, l` -> `inc/dec bc` (5B/22T -> 1B/6T!)
                    // when `HL` is dead afterward (`inc/dec bc` modifies no flags).
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && ops[0].eq_ignore_ascii_case("h")
                        && ops[1].eq_ignore_ascii_case("b")
                        && let RuleKind::Inst {
                            mnemonic: m1,
                            ops: ops1,
                            ..
                        } = &kinds[ni]
                        && m1 == "ld"
                        && ops1.len() == 2
                        && ops1[0].eq_ignore_ascii_case("l")
                        && ops1[1].eq_ignore_ascii_case("c")
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni2]
                        && matches!(m2.as_str(), "inc" | "dec")
                        && ops2.len() == 1
                        && ops2[0].eq_ignore_ascii_case("hl")
                        && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[ni3]
                        && m3 == "ld"
                        && ops3.len() == 2
                        && ops3[0].eq_ignore_ascii_case("b")
                        && ops3[1].eq_ignore_ascii_case("h")
                        && let Some(ni4) = next_non_comment(&kinds, ni3 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m4,
                            ops: ops4,
                            ..
                        } = &kinds[ni4]
                        && m4 == "ld"
                        && ops4.len() == 2
                        && ops4[0].eq_ignore_ascii_case("c")
                        && ops4[1].eq_ignore_ascii_case("l")
                        && reg_hl_dead_after(lines, &kinds, &label_pos, ni4 + 1)
                    {
                        out.push(LirLine::from(b::build(
                            rule_opcode(&kinds[ni2]),
                            vec![b::Arg::R16(crate::lir::Reg16::BC)],
                        )));
                        changed = true;
                        i = ni4 + 1;
                        continue;
                    }

                    // Rule 5b: tail-call across dead BC save (`push bc; call sym; pop bc; ret` -> `jp sym`)
                    if !in_inline_asm
                        && !sp_unknown
                        && sp_depth == 0
                        && mnemonic == "push"
                        && ops.len() == 1
                        && ops[0].eq_ignore_ascii_case("bc")
                        && let RuleKind::Inst {
                            mnemonic: m1,
                            ops: ops1,
                            ..
                        } = &kinds[ni]
                        && m1 == "call"
                        && ops1.len() == 1
                        && !lines[ni].annotations.stack_args
                        && !super::liveness::is_stack_arg_runtime_helper(ops1[0].as_str())
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni2]
                        && m2 == "pop"
                        && ops2.len() == 1
                        && ops2[0].eq_ignore_ascii_case("bc")
                        && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                        && let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[ni3]
                        && m3 == "ret"
                        && ops3.is_empty()
                        && !lines[i + 1..ni3].iter().any(|l| l.is_barrier())
                    {
                        out.push(tail_jump(&ops1[0], &lines[ni], &lines[ni3]));
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        a_is_zero = false;
                        changed = true;
                        i = ni3 + 1;
                        continue;
                    }

                    // Rule 5c: eliminate redundant `push rr; <no write to rr, no control flow/SP ops>; pop rr`
                    // and Rule 5d: `push hl; <writes hl without reading initial hl or touching DE>; ld d,h; ld e,l; pop hl`
                    // -> `ex de, hl; <region>; ex de, hl` (-21 T, -2 B stack).
                    if !in_inline_asm
                        && !in_volatile
                        && !sp_unknown
                        && mnemonic == "push"
                        && ops.len() == 1
                        && matches!(ops[0].to_ascii_lowercase().as_str(), "hl" | "de" | "bc")
                    {
                        let rr = ops[0].to_ascii_lowercase();
                        let (r0, r1) = match rr.as_str() {
                            "hl" => ('h', 'l'),
                            "de" => ('d', 'e'),
                            "bc" => ('b', 'c'),
                            _ => unreachable!(),
                        };
                        let mut depth: isize = 0;
                        let mut pop_idx: Option<usize> = None;
                        let mut writes_rr = false;
                        for (k, kind) in kinds.iter().enumerate().skip(i + 1) {
                            match kind {
                                RuleKind::EmptyOrComment => {
                                    if lines[k].is_barrier() {
                                        break;
                                    }
                                }
                                RuleKind::Label(_) | RuleKind::Directive => break,
                                RuleKind::Inst {
                                    mnemonic: km,
                                    ops: kops,
                                    ..
                                } => {
                                    if matches!(
                                        km.as_str(),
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
                                    if kops.iter().any(|o| o.trim().eq_ignore_ascii_case("(sp)"))
                                        || (matches!(km.as_str(), "ld" | "inc" | "dec" | "add")
                                            && kops.first().is_some_and(|o| {
                                                o.trim().eq_ignore_ascii_case("sp")
                                            }))
                                    {
                                        break;
                                    }
                                    if km == "push" {
                                        depth += 1;
                                        continue;
                                    }
                                    if km == "pop" {
                                        if depth == 0 {
                                            if kops.len() == 1 && kops[0].eq_ignore_ascii_case(&rr)
                                            {
                                                pop_idx = Some(k);
                                            }
                                            break;
                                        }
                                        depth -= 1;
                                        if depth < 0 {
                                            break;
                                        }
                                        if kops.len() == 1
                                            && (inst_reads_writes_reg8(&kinds[k], r0).1
                                                || inst_reads_writes_reg8(&kinds[k], r1).1)
                                        {
                                            writes_rr = true;
                                        }
                                        continue;
                                    }
                                    if inst_reads_writes_reg8(&kinds[k], r0).1
                                        || inst_reads_writes_reg8(&kinds[k], r1).1
                                    {
                                        writes_rr = true;
                                    }
                                }
                            }
                        }
                        if let Some(pj) = pop_idx {
                            if !writes_rr {
                                for line in &lines[i + 1..pj] {
                                    out.push(line.clone());
                                }
                                a_is_zero = false;
                                changed = true;
                                i = pj + 1;
                                continue;
                            }
                            if rr == "hl" {
                                // Check for trailing `ld d, h; ld e, l` (or `ld e, l; ld d, h`) before `pop hl`
                                let prev1 = (i + 1..pj)
                                    .rev()
                                    .find(|&idx| !matches!(kinds[idx], RuleKind::EmptyOrComment));
                                let prev2 = prev1.and_then(|p1| {
                                    (i + 1..p1).rev().find(|&idx| {
                                        !matches!(kinds[idx], RuleKind::EmptyOrComment)
                                    })
                                });
                                if let (Some(p2), Some(p1)) = (prev2, prev1)
                                    && let (
                                        RuleKind::Inst {
                                            mnemonic: m1,
                                            ops: o1,
                                            ..
                                        },
                                        RuleKind::Inst {
                                            mnemonic: m2,
                                            ops: o2,
                                            ..
                                        },
                                    ) = (&kinds[p2], &kinds[p1])
                                    && m1 == "ld"
                                    && m2 == "ld"
                                    && o1.len() == 2
                                    && o2.len() == 2
                                    && ((o1[0].eq_ignore_ascii_case("d")
                                        && o1[1].eq_ignore_ascii_case("h")
                                        && o2[0].eq_ignore_ascii_case("e")
                                        && o2[1].eq_ignore_ascii_case("l"))
                                        || (o1[0].eq_ignore_ascii_case("e")
                                            && o1[1].eq_ignore_ascii_case("l")
                                            && o2[0].eq_ignore_ascii_case("d")
                                            && o2[1].eq_ignore_ascii_case("h")))
                                {
                                    let mut h_written = false;
                                    let mut l_written = false;
                                    let mut de_untouched_and_hl_redef = true;
                                    for kind_k in &kinds[(i + 1)..p2] {
                                        if !matches!(kind_k, RuleKind::Inst { .. }) {
                                            continue;
                                        }
                                        if inst_reads_writes_reg8(kind_k, 'd') != (false, false)
                                            || inst_reads_writes_reg8(kind_k, 'e') != (false, false)
                                        {
                                            de_untouched_and_hl_redef = false;
                                            break;
                                        }
                                        let (rh, wh) = inst_reads_writes_reg8(kind_k, 'h');
                                        let (rl, wl) = inst_reads_writes_reg8(kind_k, 'l');
                                        if (!h_written && rh) || (!l_written && rl) {
                                            de_untouched_and_hl_redef = false;
                                            break;
                                        }
                                        h_written |= wh;
                                        l_written |= wl;
                                    }
                                    if de_untouched_and_hl_redef && h_written && l_written {
                                        out.push(LirLine::from(b::build(
                                            b::Opcode::Ex,
                                            vec![
                                                b::Arg::R16(crate::lir::Reg16::DE),
                                                b::Arg::R16(crate::lir::Reg16::HL),
                                            ],
                                        )));
                                        for line in &lines[i + 1..p2] {
                                            out.push(line.clone());
                                        }
                                        out.push(LirLine::from(b::build(
                                            b::Opcode::Ex,
                                            vec![
                                                b::Arg::R16(crate::lir::Reg16::DE),
                                                b::Arg::R16(crate::lir::Reg16::HL),
                                            ],
                                        )));
                                        a_is_zero = false;
                                        changed = true;
                                        i = pj + 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // Rule 5c (#815): `call __aun_bank_exit_*; pop ix|iy; ret` -> `pop ix|iy; jp __aun_bank_exit_*`
                    // Safe because `__aun_bank_exit_*` only touches AF/IO/EI, never IX/IY/stack.
                    if !in_inline_asm
                        && mnemonic == "call"
                        && ops.len() == 1
                        && ops[0].starts_with("__aun_bank_exit_")
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "pop"
                        && ops2.len() == 1
                        && matches!(ops2[0].as_str(), "ix" | "iy")
                        && !lines[i + 1..ni].iter().any(|l| l.is_barrier())
                        && let Some(n2) = next_non_comment(&kinds, ni + 1)
                        && let RuleKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                            ..
                        } = &kinds[n2]
                        && m3 == "ret"
                        && ops3.is_empty()
                        && !lines[ni + 1..n2].iter().any(|l| l.is_barrier())
                    {
                        out.push(lines[ni].clone());
                        out.push(tail_jump(&ops[0], &lines[i], &lines[n2]));
                        changed = true;
                        i = n2 + 1;
                        continue;
                    }

                    // Rule 5: tail-call `call sym; ret` -> `jp sym`
                    if !in_inline_asm
                        && !sp_unknown
                        && sp_depth == 0
                        && mnemonic == "call"
                        && ops.len() == 1
                        && let RuleKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                            ..
                        } = &kinds[ni]
                        && m2 == "ret"
                        && ops2.is_empty()
                        && !lines[i + 1..ni].iter().any(|l| l.is_barrier())
                    {
                        out.push(tail_jump(&ops[0], &lines[i], &lines[ni]));
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Rule 7: Diamond tail-merging — if `<inst>; jp L_next` is immediately followed by
                    // `L_else: <inst>; L_next:` (identical instruction!), drop `<inst>; jp L_next` so
                    // control falls through into `L_else`!
                    if let RuleKind::Inst {
                        mnemonic: jm,
                        ops: jops,
                        ..
                    } = &kinds[ni]
                        && (jm == "jp" || jm == "jr")
                        && jops.len() == 1
                        && is_bb_label(&jops[0])
                        && let Some(lbl_idx) = next_non_comment(&kinds, ni + 1)
                        && let RuleKind::Label(else_lbl) = &kinds[lbl_idx]
                        && is_bb_label(else_lbl)
                        && let Some(else_inst_idx) = next_non_comment(&kinds, lbl_idx + 1)
                        && kinds[else_inst_idx] == kinds[i]
                        && let Some(after_else) = next_non_comment(&kinds, else_inst_idx + 1)
                        && let RuleKind::Label(next_lbl) = &kinds[after_else]
                        && next_lbl.as_str() == jops[0].as_str()
                    {
                        changed = true;
                        i = lbl_idx;
                        continue;
                    }

                    // Rule 6: `jp lbl` / `jr lbl` falling through to an intra-function `_bb<digits>` label
                    // (never drops jumps targeting `__aun_noop_ret` or functions, preserving #[dispatch(patchable)] stubs!)
                    if (mnemonic == "jp" || mnemonic == "jr")
                        && ops.len() == 1
                        && ops[0].rsplit_once("_bb").is_some_and(|(_, d)| {
                            !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit())
                        })
                    {
                        let target = &ops[0];
                        let mut k = ni;
                        let mut falls_through = false;
                        while k < kinds.len() {
                            match &kinds[k] {
                                RuleKind::EmptyOrComment => k += 1,
                                RuleKind::Label(lbl) => {
                                    if lbl.as_str() == target.as_str() {
                                        falls_through = true;
                                        break;
                                    }
                                    k += 1;
                                }
                                _ => break,
                            }
                        }
                        if falls_through {
                            for line in &lines[i + 1..ni] {
                                out.push(line.clone());
                            }
                            changed = true;
                            i = ni;
                            continue;
                        }
                    }
                }

                out.push(lines[i].clone());
                update_sp_state(&kinds[i], &mut sp_depth, &mut sp_unknown);
                a_is_zero = next_a_is_zero;
                i += 1;
            }
            RuleKind::Label(_) | RuleKind::Directive => {
                out.push(lines[i].clone());
                a_is_zero = false;
                if !in_inline_asm {
                    sp_depth = 0;
                    sp_unknown = false;
                }
                i += 1;
            }
            RuleKind::EmptyOrComment => {
                let t = lines[i].annotations.region;
                if t == Some(LirRegion::AsmBegin) {
                    in_inline_asm = true;
                    a_is_zero = false;
                } else if t == Some(LirRegion::AsmEnd) {
                    in_inline_asm = false;
                    a_is_zero = false;
                } else if t == Some(LirRegion::VolatileBegin) {
                    in_volatile = true;
                    a_is_zero = false;
                } else if t == Some(LirRegion::VolatileEnd) {
                    in_volatile = false;
                    a_is_zero = false;
                }
                out.push(lines[i].clone());
                i += 1;
            }
        }
    }

    (out, changed)
}

fn is_a_and_flags_preserving_inst(kind: &RuleKind) -> bool {
    let RuleKind::Inst { mnemonic, ops, .. } = kind else {
        return false;
    };
    match mnemonic.as_str() {
        "nop" | "push" => true,
        "pop" => ops.first().is_some_and(|op| !op.eq_ignore_ascii_case("af")),
        "ld" if ops.len() == 2 => {
            let dst = ops[0].trim();
            let src = ops[1].trim();
            !dst.eq_ignore_ascii_case("a")
                && !dst.eq_ignore_ascii_case("af")
                && !src.eq_ignore_ascii_case("i")
                && !src.eq_ignore_ascii_case("r")
        }
        _ => false,
    }
}

#[cfg(test)]
mod t2c_local_tests {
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
    fn folds_ld_de_mem_ex_de_hl_when_de_dead() {
        let (got, ch) = run("f:\n    ld de, (__aun_ram + 4)\n    ex de, hl\n    ret ; @live=h,l");
        assert!(
            ch && got.contains("ld hl, (__aun_ram + 4)") && !got.contains("ex de, hl"),
            "{got}"
        );
        let (_, ch_live) =
            run("f:\n    ld de, (__aun_ram + 4)\n    ex de, hl\n    ret ; @live=d,e,h,l");
        assert!(!ch_live, "must preserve ex de, hl when DE is live");
    }

    #[test]
    fn folds_ex_de_hl_pair_copy_back() {
        let (got, ch) = run("f:\n    ex de, hl\n    ld h, d\n    ld l, e\n    ret");
        assert!(
            ch && got.contains("ld d, h\n    ld e, l") && !got.contains("ex de, hl"),
            "{got}"
        );
    }

    #[test]
    fn deletes_dead_ld_a_imm_before_sbc_a_a() {
        let (got, ch) =
            run("f:\n    ld a, 1\n    and a\n    sbc hl, de\n    sbc a, a\n    and 1\n    ret");
        assert!(
            ch && !got.contains("ld a, 1") && got.contains("sbc a, a"),
            "{got}"
        );
        let (kept, ch_z) =
            run("f:\n    ld a, 1\n    or a\n    jr z, f_bb1\n    sbc a, a\nf_bb1:\n    ret");
        assert!(
            !ch_z && kept.contains("ld a, 1"),
            "must keep ld a, 1 when Z is read:\n{kept}"
        );
    }

    #[test]
    fn folds_rule4e_mem_with_clear_carry_and_deletes_dead_inc16_ld16mem() {
        let (r4e, ch4e) = run(
            "f:\n    push hl\n    ld hl, (__aun_ram + 51)\n    ex de, hl\n    and a\n    pop hl\n    sbc hl, de\n    ret ; @live=h,l",
        );
        assert!(
            ch4e && r4e.contains("ld de, (__aun_ram + 51)\n    and a\n    sbc hl, de")
                && !r4e.contains("push hl"),
            "{r4e}"
        );

        let (dead_inc, ch_inc) =
            run("f:\n    inc hl\n    ld hl, 0x1234\n    dec ix\n    pop ix\n    ret ; @live=h,l");
        assert!(
            ch_inc && !dead_inc.contains("inc hl") && !dead_inc.contains("dec ix"),
            "{dead_inc}"
        );

        let (dead_ld, ch_ld) = run(
            "f:\n    ld hl, (__aun_ram + 9)\n    ld hl, 0x1234\n    ld de, (__aun_ram + 13)\n    pop de\n    call bar\n    ret ; @live=h,l",
        );
        assert!(
            ch_ld
                && !dead_ld.contains("ld hl, (__aun_ram + 9)")
                && !dead_ld.contains("ld de, (__aun_ram + 13)")
                && dead_ld.contains("ld hl, 0x1234")
                && dead_ld.contains("pop de"),
            "{dead_ld}"
        );

        let (kept_arg, _) = run("f:\n    ld hl, (__aun_ram + 9)\n    call bar\n    ret ; @live=");
        assert!(
            kept_arg.contains("ld hl, (__aun_ram + 9)"),
            "must preserve ld hl, (addr) before call:\n{kept_arg}"
        );

        let (ex_st, ch_ex) =
            run("f:\n    ex de, hl\n    ld (__aun_ram + 27), de\n    ret ; @live=");
        assert!(
            ch_ex && ex_st.contains("ld (__aun_ram + 27), hl") && !ex_st.contains("ex de, hl"),
            "{ex_st}"
        );
    }
}
