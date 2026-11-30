use super::*;

fn update_sp_state(
    mnemonic: &str,
    ops: &[String],
    sp_depth: &mut isize,
    sp_unknown: &mut bool,
) {
    match mnemonic {
        "push" => *sp_depth += 1,
        "pop" => *sp_depth -= 1,
        "inc" | "dec" | "ld" | "add" => {
            if ops.first().is_some_and(|o| o.trim().eq_ignore_ascii_case("sp")) {
                *sp_unknown = true;
            }
        }
        "ex" => {
            if ops.first().is_some_and(|o| o.trim().eq_ignore_ascii_case("(sp)")) {
                *sp_unknown = true;
            }
        }
        _ => {}
    }
}

pub(super) fn run_pass(lines: &[String]) -> (Vec<String>, bool) {
    let kinds: Vec<LineKind> = lines.iter().map(|l| classify_line(l)).collect();
    let label_pos = build_label_positions(&kinds);
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut changed = false;
    let mut i = 0usize;
    let mut a_is_zero = false;
    let mut in_inline_asm = false;
    let mut in_volatile = false;
    let mut sp_depth: isize = 0;
    let mut sp_unknown = false;

    while i < lines.len() {
        match &kinds[i] {
            LineKind::Inst { mnemonic, ops } => {
                if in_inline_asm || in_volatile {
                    out.push(lines[i].clone());
                    update_sp_state(mnemonic, ops, &mut sp_depth, &mut sp_unknown);
                    a_is_zero = false;
                    i += 1;
                    continue;
                }
                // Rule 0: track whether `A == 0` in the current linear basic block and fold
                // `ld (ix + d), 0` -> `ld (ix + d), a` or drop redundant `ld a, 0` / `xor a`.
                if a_is_zero {
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && parse_ix_disp(&ops[0]).is_some()
                        && is_zero_imm(&ops[1])
                    {
                        out.push(format!("    ld {}, a", ops[0]));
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
                let next_a_is_zero = if (mnemonic == "xor"
                    && ops.len() == 1
                    && ops[0].eq_ignore_ascii_case("a"))
                    || (mnemonic == "ld"
                        && ops.len() == 2
                        && ops[0].eq_ignore_ascii_case("a")
                        && is_zero_imm(&ops[1]))
                {
                    true
                } else if !a_is_zero
                    || matches!(
                        mnemonic.as_str(),
                        "call" | "jp" | "jr" | "djnz" | "ret" | "reti" | "retn" | "rst"
                            | "halt" | "exx" | "ex"
                    )
                    || inst_writes_a_without_reading(mnemonic, ops)
                    || matches!(
                        mnemonic.as_str(),
                        "and" | "or" | "xor" | "sub" | "sbc" | "adc" | "add" | "neg" | "cpl"
                            | "rla" | "rra" | "rlca" | "rrca"
                    )
                    || (matches!(
                        mnemonic.as_str(),
                        "inc" | "dec" | "sla" | "sra" | "srl" | "rl" | "rr"
                    ) && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("a")))
                {
                    false
                } else {
                    true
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
                    out.push("    or a".to_string());
                    changed = true;
                    i += 1;
                    continue;
                }

                // Rule 2b: Redundant `or a` elimination:
                // - After `and`/`or`/`xor` (unless `daa` reads H): `Z/S/P/V/N/C` are already identical to `or a`.
                // - After `sub`/`add a`/`inc a`/`dec a`/`srl a`/`sla a`/`sra a`: drop `or a` when
                //   the immediately next instruction only reads Z/NZ (or flags are dead).
                if let Some(ni) = next_non_comment(&kinds, i + 1)
                    && let LineKind::Inst {
                        mnemonic: nm,
                        ops: nops,
                    } = &kinds[ni]
                    && nm == "or"
                    && nops.len() == 1
                    && nops[0].eq_ignore_ascii_case("a")
                {
                    let is_bitwise_a = matches!(mnemonic.as_str(), "and" | "or" | "xor");
                    let next_is_daa = next_non_comment(&kinds, ni + 1).is_some_and(|nn| {
                        matches!(&kinds[nn], LineKind::Inst { mnemonic: dm, .. } if dm == "daa")
                    });
                    let sets_z_from_a = (mnemonic == "sub")
                        || (mnemonic == "add"
                            && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("a")))
                        || (matches!(
                            mnemonic.as_str(),
                            "inc" | "dec" | "srl" | "sla" | "sra"
                        ) && ops.first().is_some_and(|o| o.eq_ignore_ascii_case("a")));
                    let only_z_after = next_non_comment(&kinds, ni + 1).is_some_and(|nn| {
                        matches!(
                            &kinds[nn],
                            LineKind::Inst { mnemonic: jm, ops: jops }
                            if matches!(jm.as_str(), "jp" | "jr" | "call" | "ret")
                                && jops.first().is_some_and(|c| matches!(c.to_ascii_lowercase().as_str(), "z" | "nz"))
                        )
                    }) || flags_dead_after(&kinds, ni + 1);
                    if (is_bitwise_a && !next_is_daa) || (sets_z_from_a && only_z_after) {
                        out.push(lines[i].clone());
                        a_is_zero = next_a_is_zero;
                        changed = true;
                        i = ni + 1;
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
                    out.push("    xor a".to_string());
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
                    && let LineKind::Inst {
                        mnemonic: nm,
                        ops: nops,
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
                    && let LineKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && ops1[0].eq_ignore_ascii_case("a")
                    && parse_ix_disp(&ops1[1]).is_some()
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[1].eq_ignore_ascii_case("a")
                    && matches!(
                        ops2[0].to_ascii_lowercase().as_str(),
                        "b" | "c" | "d" | "e" | "h" | "l"
                    )
                    && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                    && let LineKind::Inst {
                        mnemonic: m3,
                        ops: ops3,
                    } = &kinds[n3]
                    && m3 == "pop"
                    && ops3.len() == 1
                    && ops3[0].eq_ignore_ascii_case("af")
                {
                    let dst_r = ops2[0].to_ascii_lowercase();
                    out.push(format!("    ld {dst_r}, {}", ops1[1]));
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
                    && let LineKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(MemAddr::Uchiguri(off)) = parse_mem_ref(&ops1[1])
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[1].eq_ignore_ascii_case("a")
                    && let Some(n3) = next_non_comment(&kinds, n2 + 1)
                    && let LineKind::Inst {
                        mnemonic: m3,
                        ops: ops3,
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
                        out.push(format!(
                            "    ld {rr}, ({})",
                            MemAddr::Uchiguri(load_off).format_imm()
                        ));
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
                            LineKind::EmptyOrComment => {
                                let t = lines[j].trim();
                                if t.starts_with("; @aun:") {
                                    break;
                                }
                                j += 1;
                            }
                            LineKind::Inst {
                                mnemonic: mj,
                                ops: oj,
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

                // Rule 3g: `ld a, <src>; ld <r>, a` -> `ld <r>, <src>` when `A` is dead afterward and
                // `<src>` is directly encodable for `ld <r>, <src>` (`b/c/d/e/h/l`, `(hl)`, `(ix/iy+d)`, imm).
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(ni) = next_non_comment(&kinds, i + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[ni]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[1].eq_ignore_ascii_case("a")
                    && matches!(
                        ops2[0].trim().to_ascii_lowercase().as_str(),
                        "b" | "c" | "d" | "e" | "h" | "l"
                    )
                    && !lines[i + 1..ni].iter().any(|l| {
                        matches!(
                            l.trim(),
                            "; @aun:asm_begin"
                                | "; @aun:asm_end"
                                | "; @aun:volatile_begin"
                                | "; @aun:volatile_end"
                        )
                    })
                {
                    let src_l = ops[1].trim().to_ascii_lowercase();
                    let valid_src = matches!(
                        src_l.as_str(),
                        "b" | "c" | "d" | "e" | "h" | "l" | "(hl)"
                    ) || parse_ix_disp(&ops[1]).is_some()
                        || parse_iy_disp(&ops[1]).is_some()
                        || (!is_mem_operand(&ops[1])
                            && !matches!(src_l.as_str(), "a" | "i" | "r" | "(bc)" | "(de)"));
                    if valid_src && reg8_dead_after(lines, 0, lines.len(), ni + 1, 'a') {
                        let dst_r = ops2[0].trim().to_ascii_lowercase();
                        out.push(format!("    ld {dst_r}, {}", ops[1].trim()));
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
                // when `a` is dead afterward (next instruction overwrites `a` or jumps to a `_bb` label).
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(disp) = parse_ix_disp(&ops[1])
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let LineKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && parse_ix_disp(&ops2[0]) == Some(disp)
                    && ops2[1].eq_ignore_ascii_case("a")
                {
                    let ix_op = ops[1].clone();
                    // Check if immediately followed by `ld a, (ix + d); or a; jp/jr z/nz _bb`
                    let mut folded_test = false;
                    if let Some(n3) = next_non_comment(&kinds, n2 + 1)
                        && let LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } = &kinds[n3]
                        && m3 == "ld"
                        && ops3.len() == 2
                        && ops3[0].eq_ignore_ascii_case("a")
                        && parse_ix_disp(&ops3[1]) == Some(disp)
                        && let Some(n4) = next_non_comment(&kinds, n3 + 1)
                        && let LineKind::Inst {
                            mnemonic: m4,
                            ops: ops4,
                        } = &kinds[n4]
                        && m4 == "or"
                        && ops4.len() == 1
                        && ops4[0].eq_ignore_ascii_case("a")
                        && let Some(n5) = next_non_comment(&kinds, n4 + 1)
                        && let LineKind::Inst {
                            mnemonic: m5,
                            ops: ops5,
                        } = &kinds[n5]
                        && matches!(m5.as_str(), "jp" | "jr")
                        && ops5.len() == 2
                        && matches!(ops5[0].to_ascii_lowercase().as_str(), "z" | "nz")
                        && is_bb_label(&ops5[1])
                    {
                        out.push(format!("    {m1} {ix_op}"));
                        changed = true;
                        i = n4 + 1;
                        folded_test = true;
                    }
                    if folded_test {
                        continue;
                    }
                    let a_dead = next_non_comment(&kinds, n2 + 1).is_some_and(|n3| match &kinds[n3] {
                        LineKind::Label(lbl) => is_bb_label(lbl),
                        LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } => {
                            (m3 == "ld"
                                && ops3.len() == 2
                                && ops3[0].eq_ignore_ascii_case("a")
                                && !ops3[1].eq_ignore_ascii_case("a"))
                                || (m3 == "xor"
                                    && ops3.len() == 1
                                    && ops3[0].eq_ignore_ascii_case("a"))
                                || (matches!(m3.as_str(), "jp" | "jr")
                                    && ops3.len() == 1
                                    && is_bb_label(&ops3[0]))
                        }
                        _ => false,
                    });
                    if a_dead {
                        out.push(format!("    {m1} {ix_op}"));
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
                    && let LineKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[0].eq_ignore_ascii_case("(hl)")
                    && ops2[1].eq_ignore_ascii_case("a")
                {
                    let a_dead = next_non_comment(&kinds, n2 + 1).is_some_and(|n3| match &kinds[n3] {
                        LineKind::Label(lbl) => is_bb_label(lbl),
                        LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } => {
                            (m3 == "ld"
                                && ops3.len() == 2
                                && ops3[0].eq_ignore_ascii_case("a")
                                && !ops3[1].eq_ignore_ascii_case("a"))
                                || (m3 == "xor"
                                    && ops3.len() == 1
                                    && ops3[0].eq_ignore_ascii_case("a"))
                                || (matches!(m3.as_str(), "jp" | "jr")
                                    && ops3.len() == 1
                                    && is_bb_label(&ops3[0]))
                        }
                        _ => false,
                    });
                    if a_dead {
                        out.push(format!("    {m1} (hl)"));
                        changed = true;
                        i = n2 + 1;
                        continue;
                    }
                }

                // Rule 3d: `ld a, c/b; inc/dec a; ld c/b, a` -> `inc/dec c/b` (3B -> 1B!) when `a` is dead
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && (ops[1].eq_ignore_ascii_case("c") || ops[1].eq_ignore_ascii_case("b"))
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let LineKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && ops2[0].eq_ignore_ascii_case(&ops[1])
                    && ops2[1].eq_ignore_ascii_case("a")
                {
                    let reg = ops[1].to_ascii_lowercase();
                    let a_dead = next_non_comment(&kinds, n2 + 1).is_some_and(|n3| match &kinds[n3] {
                        LineKind::Label(lbl) => is_bb_label(lbl),
                        LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } => {
                            (m3 == "ld"
                                && ops3.len() == 2
                                && ops3[0].eq_ignore_ascii_case("a")
                                && !ops3[1].eq_ignore_ascii_case("a"))
                                || (m3 == "xor"
                                    && ops3.len() == 1
                                    && ops3[0].eq_ignore_ascii_case("a"))
                                || (matches!(m3.as_str(), "jp" | "jr")
                                    && ops3.len() == 1
                                    && is_bb_label(&ops3[0]))
                        }
                        _ => false,
                    });
                    if a_dead {
                        out.push(format!("    {m1} {reg}"));
                        changed = true;
                        i = n2 + 1;
                        continue;
                    }
                }

                // Rule 3d2: `ld a, (addr); inc/dec a; ld (addr), a` -> `ld hl, addr; inc/dec (hl)` (7B -> 4B!)
                // when `A` and `HL` are provably overwritten before read (`inc/dec (hl)` sets identical flags).
                if mnemonic == "ld"
                    && ops.len() == 2
                    && ops[0].eq_ignore_ascii_case("a")
                    && let Some(addr) = parse_mem_ref(&ops[1])
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let LineKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                    } = &kinds[n1]
                    && matches!(m1.as_str(), "inc" | "dec")
                    && ops1.len() == 1
                    && ops1[0].eq_ignore_ascii_case("a")
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && parse_mem_ref(&ops2[0]) == Some(addr)
                    && ops2[1].eq_ignore_ascii_case("a")
                    && reg_a_dead_after(&kinds, &label_pos, n2 + 1)
                    && reg_hl_dead_after(&kinds, &label_pos, n2 + 1)
                {
                    out.push(format!("    ld hl, {}", addr.format_imm()));
                    out.push(format!("    {m1} (hl)"));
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
                    && let Some((src, dst)) = match (ops[0].to_ascii_lowercase().as_str(), ops[1].to_ascii_lowercase().as_str()) {
                        ("h", "d") => Some(("de", "hl")),
                        ("d", "h") => Some(("hl", "de")),
                        _ => None,
                    }
                    && let Some(n1) = next_non_comment(&kinds, i + 1)
                    && let LineKind::Inst {
                        mnemonic: m1,
                        ops: ops1,
                    } = &kinds[n1]
                    && m1 == "ld"
                    && ops1.len() == 2
                    && ops1[0].eq_ignore_ascii_case(&dst[1..])
                    && ops1[1].eq_ignore_ascii_case(&src[1..])
                    && let Some(n2) = next_non_comment(&kinds, n1 + 1)
                    && let LineKind::Inst {
                        mnemonic: m2,
                        ops: ops2,
                    } = &kinds[n2]
                    && m2 == "ld"
                    && ops2.len() == 2
                    && let Some(addr) = parse_mem_ref(&ops2[0])
                    && ops2[1].eq_ignore_ascii_case(dst)
                    && (if dst == "hl" {
                        reg_hl_dead_after(&kinds, &label_pos, n2 + 1)
                    } else {
                        reg8_dead_after(lines, 0, lines.len(), n2 + 1, 'd')
                            && reg8_dead_after(lines, 0, lines.len(), n2 + 1, 'e')
                    })
                {
                    out.push(format!("    ld ({}), {src}", addr.format_imm()));
                    changed = true;
                    i = n2 + 1;
                    continue;
                }

                // Rule 3e: zero-init runs of `ld (ix + d), 0` (spanning A/flag-preserving `ld (ix+d), imm`) -> `xor a; ld (ix + d), a ...`
                if mnemonic == "ld"
                    && ops.len() == 2
                    && parse_ix_disp(&ops[0]).is_some()
                    && is_zero_imm(&ops[1])
                {
                    let mut span_idxs = vec![i];
                    let mut zero_count = 1usize;
                    let mut last_zero_end = span_idxs.len();
                    let mut cur = i;
                    while let Some(ni) = next_non_comment(&kinds, cur + 1) {
                        if let LineKind::Inst {
                            mnemonic: nm,
                            ops: nops,
                        } = &kinds[ni]
                            && nm == "ld"
                            && nops.len() == 2
                            && parse_ix_disp(&nops[0]).is_some()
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
                        let a_dead = reg_a_dead_after(&kinds, &label_pos, last_idx + 1)
                            || next_non_comment(&kinds, last_idx + 1).is_some_and(|n3| {
                                matches!(&kinds[n3], LineKind::Label(lbl) if is_bb_label(lbl))
                            });
                        if a_dead && flags_dead_after(&kinds, last_idx + 1) {
                            out.push("    xor a".to_string());
                            for &ri in &span_idxs {
                                if let LineKind::Inst { ops: rops, .. } = &kinds[ri] {
                                    if is_zero_imm(&rops[1]) {
                                        out.push(format!("    ld {}, a", rops[0]));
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

                // Look ahead to the next non-comment line for 2-instruction patterns
                if let Some(ni) = next_non_comment(&kinds, i + 1) {
                    // Rule 1d: dead consecutive `ld dst1, src1; ld dst2, src2` where `dst2`
                    // completely overwrites `dst1` without `src2` reading any byte of `dst1`.
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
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
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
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
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                        && ops2[1].eq_ignore_ascii_case("a")
                        && matches!(
                            ops2[0].to_ascii_lowercase().as_str(),
                            "b" | "c" | "d" | "e" | "h" | "l"
                        )
                        && reg_a_dead_after(&kinds, &label_pos, ni + 1)
                    {
                        let r1 = ops[1].to_ascii_lowercase();
                        let r2 = ops2[0].to_ascii_lowercase();
                        if r1 != r2 {
                            out.push(format!("    ld {r2}, {r1}"));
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
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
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
                        && let LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } = &kinds[ni2]
                        && matches!(m3.as_str(), "xor" | "and" | "or")
                        && ops3.len() == 1
                        && ops3[0].eq_ignore_ascii_case(&ops[0])
                    {
                        out.push(lines[i].clone());
                        out.push(format!("    {m3} {}", ops2[1]));
                        changed = true;
                        i = ni2 + 1;
                        continue;
                    }

                    // Rule 4: `ld (addr), reg` followed by `ld reg, (addr)` (reg in {a, hl, de})
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && is_mem_operand(&ops[0])
                        && matches!(
                            ops[1].to_ascii_lowercase().as_str(),
                            "a" | "hl" | "de"
                        )
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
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
                        && is_mem_operand(&ops[0])
                        && ops[1].eq_ignore_ascii_case("hl")
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                        } = &kinds[ni]
                        && m2 == "ld"
                        && ops2.len() == 2
                    {
                        if ops2[0].eq_ignore_ascii_case("hl")
                            && !ops2[1].eq_ignore_ascii_case(&ops[0])
                            && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                            && let LineKind::Inst {
                                mnemonic: m3,
                                ops: ops3,
                            } = &kinds[ni2]
                            && m3 == "ld"
                            && ops3.len() == 2
                            && ops3[0].eq_ignore_ascii_case("de")
                            && ops3[1].eq_ignore_ascii_case(&ops[0])
                        {
                            out.push(lines[i].clone());
                            out.push("    ex de, hl".to_string());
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
                            && let LineKind::Inst {
                                mnemonic: m3,
                                ops: ops3,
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
                            && let LineKind::Inst {
                                mnemonic: m4,
                                ops: ops4,
                            } = &kinds[ni3]
                            && m4 == "ld"
                            && ops4.len() == 2
                            && ops4[0].eq_ignore_ascii_case("de")
                            && ops4[1].eq_ignore_ascii_case(&ops[0])
                        {
                            out.push(lines[i].clone());
                            out.push("    ex de, hl".to_string());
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
                        && let LineKind::Inst {
                            mnemonic: m1,
                            ops: ops1,
                        } = &kinds[ni]
                        && m1 == "ld"
                        && ops1.len() == 2
                        && ops1[0].eq_ignore_ascii_case("h")
                        && (ops1[1].starts_with("(ix") || ops1[1].starts_with("(iy"))
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                        } = &kinds[ni2]
                        && m2 == "ex"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case("de")
                        && ops2[1].eq_ignore_ascii_case("hl")
                        && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                    {
                        if let LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } = &kinds[ni3]
                            && m3 == "ld"
                            && ops3.len() == 2
                            && ops3[0].eq_ignore_ascii_case("l")
                            && (ops3[1].starts_with("(ix") || ops3[1].starts_with("(iy"))
                            && let Some(ni4) = next_non_comment(&kinds, ni3 + 1)
                            && let LineKind::Inst {
                                mnemonic: m4,
                                ops: ops4,
                            } = &kinds[ni4]
                            && m4 == "ld"
                            && ops4.len() == 2
                            && ops4[0].eq_ignore_ascii_case("h")
                            && (ops4[1].starts_with("(ix") || ops4[1].starts_with("(iy"))
                        {
                            if let Some(ni5) = next_non_comment(&kinds, ni4 + 1)
                                && let LineKind::Inst {
                                    mnemonic: m5,
                                    ops: ops5,
                                } = &kinds[ni5]
                                && m5 == "ex"
                                && ops5.len() == 2
                                && ops5[0].eq_ignore_ascii_case("de")
                                && ops5[1].eq_ignore_ascii_case("hl")
                            {
                                // Pattern A
                                out.push(format!("    ld e, {}", ops3[1]));
                                out.push(format!("    ld d, {}", ops4[1]));
                                out.push(format!("    ld l, {}", ops[1]));
                                out.push(format!("    ld h, {}", ops1[1]));
                                changed = true;
                                i = ni5 + 1;
                                continue;
                            } else {
                                // Pattern B (followed by ld l,(ix+..); ld h,(ix+..))
                                out.push(format!("    ld e, {}", ops[1]));
                                out.push(format!("    ld d, {}", ops1[1]));
                                changed = true;
                                i = ni2 + 1;
                                continue;
                            }
                        } else if let LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } = &kinds[ni3]
                            && m3 == "ld"
                            && ops3.len() == 2
                            && ops3[0].eq_ignore_ascii_case("hl")
                        {
                            // Pattern B (followed by `ld hl, ...`, which fully overwrites HL)
                            out.push(format!("    ld e, {}", ops[1]));
                            out.push(format!("    ld d, {}", ops1[1]));
                            changed = true;
                            i = ni2 + 1;
                            continue;
                        }
                    }

                    // Rule 4c: cancel consecutive `ex de, hl; ex de, hl` (-2 B, -8 T)
                    if mnemonic == "ex"
                        && ops.len() == 2
                        && ops[0].eq_ignore_ascii_case("de")
                        && ops[1].eq_ignore_ascii_case("hl")
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                        } = &kinds[ni]
                        && m2 == "ex"
                        && ops2.len() == 2
                        && ops2[0].eq_ignore_ascii_case("de")
                        && ops2[1].eq_ignore_ascii_case("hl")
                    {
                        for line in &lines[i + 1..ni] {
                            out.push(line.clone());
                        }
                        changed = true;
                        i = ni + 1;
                        continue;
                    }

                    // Rule 4d: `ld h, b; ld l, c; inc/dec hl; ld b, h; ld c, l` -> `inc/dec bc` (5B/22T -> 1B/6T!)
                    // when `HL` is dead afterward (`inc/dec bc` modifies no flags).
                    if mnemonic == "ld"
                        && ops.len() == 2
                        && ops[0].eq_ignore_ascii_case("h")
                        && ops[1].eq_ignore_ascii_case("b")
                        && let LineKind::Inst {
                            mnemonic: m1,
                            ops: ops1,
                        } = &kinds[ni]
                        && m1 == "ld"
                        && ops1.len() == 2
                        && ops1[0].eq_ignore_ascii_case("l")
                        && ops1[1].eq_ignore_ascii_case("c")
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                        } = &kinds[ni2]
                        && matches!(m2.as_str(), "inc" | "dec")
                        && ops2.len() == 1
                        && ops2[0].eq_ignore_ascii_case("hl")
                        && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                        && let LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } = &kinds[ni3]
                        && m3 == "ld"
                        && ops3.len() == 2
                        && ops3[0].eq_ignore_ascii_case("b")
                        && ops3[1].eq_ignore_ascii_case("h")
                        && let Some(ni4) = next_non_comment(&kinds, ni3 + 1)
                        && let LineKind::Inst {
                            mnemonic: m4,
                            ops: ops4,
                        } = &kinds[ni4]
                        && m4 == "ld"
                        && ops4.len() == 2
                        && ops4[0].eq_ignore_ascii_case("c")
                        && ops4[1].eq_ignore_ascii_case("l")
                        && reg_hl_dead_after(&kinds, &label_pos, ni4 + 1)
                    {
                        out.push(format!("    {m2} bc"));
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
                        && let LineKind::Inst {
                            mnemonic: m1,
                            ops: ops1,
                        } = &kinds[ni]
                        && m1 == "call"
                        && ops1.len() == 1
                        && let Some(ni2) = next_non_comment(&kinds, ni + 1)
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                        } = &kinds[ni2]
                        && m2 == "pop"
                        && ops2.len() == 1
                        && ops2[0].eq_ignore_ascii_case("bc")
                        && let Some(ni3) = next_non_comment(&kinds, ni2 + 1)
                        && let LineKind::Inst {
                            mnemonic: m3,
                            ops: ops3,
                        } = &kinds[ni3]
                        && m3 == "ret"
                        && ops3.is_empty()
                        && !lines[i + 1..ni3].iter().any(|l| {
                            matches!(
                                l.trim(),
                                "; @aun:asm_begin"
                                    | "; @aun:asm_end"
                                    | "; @aun:volatile_begin"
                                    | "; @aun:volatile_end"
                            )
                        })
                    {
                        out.push(format!(
                            "    jp {}{}",
                            ops1[0],
                            tail_jump_annot(&lines[ni], &lines[ni3])
                        ));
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
                                LineKind::EmptyOrComment => {
                                    if lines[k].trim().starts_with("; @aun:") {
                                        break;
                                    }
                                }
                                LineKind::Label(_) | LineKind::Directive => break,
                                LineKind::Inst {
                                    mnemonic: km,
                                    ops: kops,
                                } => {
                                    if matches!(
                                        km.as_str(),
                                        "call" | "rst" | "jp" | "jr" | "djnz" | "ret" | "reti"
                                            | "retn" | "halt" | "exx"
                                    ) {
                                        break;
                                    }
                                    if kops.iter().any(|o| o.trim().eq_ignore_ascii_case("(sp)"))
                                        || (matches!(km.as_str(), "ld" | "inc" | "dec" | "add")
                                            && kops
                                                .first()
                                                .is_some_and(|o| o.trim().eq_ignore_ascii_case("sp")))
                                    {
                                        break;
                                    }
                                    if km == "push" {
                                        depth += 1;
                                        continue;
                                    }
                                    if km == "pop" {
                                        if depth == 0 {
                                            if kops.len() == 1
                                                && kops[0].eq_ignore_ascii_case(&rr)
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
                                            && (inst_reads_writes_reg8(&lines[k], r0).1
                                                || inst_reads_writes_reg8(&lines[k], r1).1)
                                        {
                                            writes_rr = true;
                                        }
                                        continue;
                                    }
                                    if inst_reads_writes_reg8(&lines[k], r0).1
                                        || inst_reads_writes_reg8(&lines[k], r1).1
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
                                    .find(|&idx| !matches!(kinds[idx], LineKind::EmptyOrComment));
                                let prev2 = prev1.and_then(|p1| {
                                    (i + 1..p1)
                                        .rev()
                                        .find(|&idx| !matches!(kinds[idx], LineKind::EmptyOrComment))
                                });
                                if let (Some(p2), Some(p1)) = (prev2, prev1)
                                    && let (
                                        LineKind::Inst {
                                            mnemonic: m1,
                                            ops: o1,
                                        },
                                        LineKind::Inst {
                                            mnemonic: m2,
                                            ops: o2,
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
                                    for k in (i + 1)..p2 {
                                        if !matches!(kinds[k], LineKind::Inst { .. }) {
                                            continue;
                                        }
                                        if inst_reads_writes_reg8(&lines[k], 'd') != (false, false)
                                            || inst_reads_writes_reg8(&lines[k], 'e') != (false, false)
                                        {
                                            de_untouched_and_hl_redef = false;
                                            break;
                                        }
                                        let (rh, wh) = inst_reads_writes_reg8(&lines[k], 'h');
                                        let (rl, wl) = inst_reads_writes_reg8(&lines[k], 'l');
                                        if (!h_written && rh) || (!l_written && rl) {
                                            de_untouched_and_hl_redef = false;
                                            break;
                                        }
                                        h_written |= wh;
                                        l_written |= wl;
                                    }
                                    if de_untouched_and_hl_redef && h_written && l_written {
                                        out.push("    ex de, hl".to_string());
                                        for line in &lines[i + 1..p2] {
                                            out.push(line.clone());
                                        }
                                        out.push("    ex de, hl".to_string());
                                        a_is_zero = false;
                                        changed = true;
                                        i = pj + 1;
                                        continue;
                                    }
                                }
                            }
                        }
                    }

                    // Rule 5: tail-call `call sym; ret` -> `jp sym`
                    if !in_inline_asm
                        && !sp_unknown
                        && sp_depth == 0
                        && mnemonic == "call"
                        && ops.len() == 1
                        && let LineKind::Inst {
                            mnemonic: m2,
                            ops: ops2,
                        } = &kinds[ni]
                        && m2 == "ret"
                        && ops2.is_empty()
                        && !lines[i + 1..ni].iter().any(|l| {
                            matches!(
                                l.trim(),
                                "; @aun:asm_begin"
                                    | "; @aun:asm_end"
                                    | "; @aun:volatile_begin"
                                    | "; @aun:volatile_end"
                            )
                        })
                    {
                        out.push(format!(
                            "    jp {}{}",
                            ops[0],
                            tail_jump_annot(&lines[i], &lines[ni])
                        ));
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
                    if let LineKind::Inst {
                        mnemonic: jm,
                        ops: jops,
                    } = &kinds[ni]
                        && (jm == "jp" || jm == "jr")
                        && jops.len() == 1
                        && is_bb_label(&jops[0])
                        && let Some(lbl_idx) = next_non_comment(&kinds, ni + 1)
                        && let LineKind::Label(else_lbl) = &kinds[lbl_idx]
                        && is_bb_label(else_lbl)
                        && let Some(else_inst_idx) = next_non_comment(&kinds, lbl_idx + 1)
                        && kinds[else_inst_idx] == kinds[i]
                        && let Some(after_else) = next_non_comment(&kinds, else_inst_idx + 1)
                        && let LineKind::Label(next_lbl) = &kinds[after_else]
                        && next_lbl == &jops[0]
                    {
                        changed = true;
                        i = lbl_idx;
                        continue;
                    }

                    // Rule 6: `jp lbl` / `jr lbl` falling through to an intra-function `_bb<digits>` label
                    // (never drops jumps targeting `__aun_noop_ret` or functions, preserving #[smc] stubs!)
                    if (mnemonic == "jp" || mnemonic == "jr")
                        && ops.len() == 1
                        && ops[0]
                            .rsplit_once("_bb")
                            .is_some_and(|(_, d)| !d.is_empty() && d.bytes().all(|b| b.is_ascii_digit()))
                    {
                        let target = &ops[0];
                        let mut k = ni;
                        let mut falls_through = false;
                        while k < kinds.len() {
                            match &kinds[k] {
                                LineKind::EmptyOrComment => k += 1,
                                LineKind::Label(lbl) => {
                                    if lbl == target {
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
                update_sp_state(mnemonic, ops, &mut sp_depth, &mut sp_unknown);
                a_is_zero = next_a_is_zero;
                i += 1;
            }
            LineKind::Label(_) | LineKind::Directive => {
                out.push(lines[i].clone());
                a_is_zero = false;
                if !in_inline_asm {
                    sp_depth = 0;
                    sp_unknown = false;
                }
                i += 1;
            }
            LineKind::EmptyOrComment => {
                let t = lines[i].trim();
                if t == "; @aun:asm_begin" {
                    in_inline_asm = true;
                    a_is_zero = false;
                } else if t == "; @aun:asm_end" {
                    in_inline_asm = false;
                    a_is_zero = false;
                } else if t == "; @aun:volatile_begin" {
                    in_volatile = true;
                    a_is_zero = false;
                } else if t == "; @aun:volatile_end" {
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
