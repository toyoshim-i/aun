//! Post-DSP ARM Thumb-2 peephole cleanups (#370, #371).

fn is_gp_reg(r: &str) -> bool {
    matches!(
        r,
        "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7" | "r8" | "r9" | "r10" | "r11" | "r12"
    )
}

fn is_scratch_temp(r: &str) -> bool {
    matches!(r, "r0" | "r1" | "r2" | "r3" | "r12")
}

/// Parses `mov rd, rs` where both operands are general-purpose registers (`r0..r12`).
fn parse_mov_rr(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let rest = t.strip_prefix("mov ")?;
    let (rd, rs) = rest.split_once(',')?;
    let (rd, rs) = (rd.trim(), rs.trim());
    (is_gp_reg(rd) && is_gp_reg(rs)).then_some((rd, rs))
}

/// Parses `str|strh|strb rVal, [rBase...]` (not IT-predicated), returning `(mn, val_reg, base_reg, mem_rest)`.
fn parse_store_base(line: &str) -> Option<(&str, &str, &str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "str" | "strh" | "strb") {
        return None;
    }
    let (val_r, mem) = rest.split_once(',')?;
    let val_r = val_r.trim();
    let mem = mem.trim();
    if !is_gp_reg(val_r) || !mem.starts_with('[') {
        return None;
    }
    let inner = mem.strip_prefix('[')?.split(']').next()?;
    let base_r = inner.split(',').next()?.trim();
    Some((mn, val_r, base_r, mem))
}

/// Splits an instruction line into `(mnemonic, operands)` when it is a plain non-label instruction.
fn split_insn(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    if t.is_empty() || t.starts_with("//") || t.starts_with('.') || t.ends_with(':') {
        return None;
    }
    match t.split_once(' ') {
        Some((mn, ops)) => Some((mn, ops.trim())),
        None => Some((t, "")),
    }
}

/// Returns `true` if `reg` appears as a register token in `text`.
fn mentions_reg(text: &str, reg: &str) -> bool {
    let bytes = text.as_bytes();
    let rb = reg.as_bytes();
    let mut i = 0usize;
    while i + rb.len() <= bytes.len() {
        if &bytes[i..i + rb.len()] == rb {
            let before_ok = i == 0 || !bytes[i - 1].is_ascii_alphanumeric() && bytes[i - 1] != b'_';
            let after_ok = i + rb.len() == bytes.len()
                || (!bytes[i + rb.len()].is_ascii_alphanumeric() && bytes[i + rb.len()] != b'_');
            if before_ok && after_ok {
                return true;
            }
        }
        i += 1;
    }
    false
}

/// Conservatively checks whether `reg` is definitely dead starting at `lines[start..]` within
/// the current basic block (overwritten before any read, or reaching a function return for `r2`/`r3`).
fn is_reg_dead_in_bb(lines: &[String], start: usize, reg: &str) -> bool {
    for line in &lines[start..] {
        let t = line.trim();
        if t.is_empty() || t.starts_with("//") {
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            return false;
        }
        let Some((mn, ops)) = split_insn(t) else {
            return false;
        };
        if mn == "bx" && ops == "lr" {
            return matches!(reg, "r2" | "r3");
        }
        if mn == "pop" && ops.contains("pc") {
            return matches!(reg, "r2" | "r3");
        }
        // Stop conservatively at any branch, call, IT block, or memory barrier.
        if mn.starts_with('b')
            || mn.starts_with("it")
            || mn == "cbz"
            || mn == "cbnz"
            || mn == "push"
            || mn == "pop"
        {
            return false;
        }
        // Store / compare instructions read all operands and write no GP register.
        if matches!(mn, "str" | "strh" | "strb" | "cmp" | "cmn" | "tst" | "teq") {
            if mentions_reg(ops, reg) {
                return false;
            }
            continue;
        }
        // `smull`/`umull` write first two registers and read the rest.
        if matches!(mn, "smull" | "umull") {
            let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
            if parts.len() == 4 {
                if mentions_reg(parts[2], reg) || mentions_reg(parts[3], reg) {
                    return false;
                }
                if parts[0] == reg || parts[1] == reg {
                    return true;
                }
                continue;
            }
            return false;
        }
        // `smlal`/`umlal` read AND write the first two registers.
        if matches!(mn, "smlal" | "umlal") {
            if mentions_reg(ops, reg) {
                return false;
            }
            continue;
        }
        // Standard 1-destination instructions: `mn rd, <rhs...>`.
        if matches!(
            mn,
            "mov"
                | "movs"
                | "movw"
                | "mvn"
                | "add"
                | "adds"
                | "sub"
                | "subs"
                | "rsb"
                | "rsbs"
                | "and"
                | "ands"
                | "orr"
                | "orrs"
                | "eor"
                | "eors"
                | "bic"
                | "lsl"
                | "lsls"
                | "lsr"
                | "lsrs"
                | "asr"
                | "asrs"
                | "mul"
                | "muls"
                | "sdiv"
                | "udiv"
                | "smulwb"
                | "smulbb"
                | "smulbt"
                | "smultb"
                | "smultt"
                | "sxtb"
                | "sxth"
                | "uxtb"
                | "uxth"
                | "usat"
                | "ssat"
                | "ubfx"
                | "sbfx"
                | "ldr"
                | "ldrh"
                | "ldrb"
                | "ldrsh"
                | "ldrsb"
        ) && let Some((dst, rhs)) = ops.split_once(',')
        {
            let dst = dst.trim();
            // Check reads in RHS first (handles `add r3, r3, #1` or `ldr r3, [r3, #0]`).
            if mentions_reg(rhs, reg) {
                return false;
            }
            if dst == reg {
                return true;
            }
            continue;
        }
        // Unknown / read-modify-write instruction (e.g. `movt`, `mla`, `mls`, `smlawb`):
        // conservatively check if `reg` is mentioned.
        if mentions_reg(ops, reg) {
            return false;
        }
    }
    false
}

/// Folds redundant `mov rT, rS` before `str`/`strh`/`strb` (#370) and redundant `mov rD, rT`
/// right after flag-free ALU instructions (#371) when `rT` is dead afterwards.
pub(crate) fn fold_mov_before_store_and_alu(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut i = 0usize;
    while i + 1 < n {
        // Skip instructions immediately after an `it*` prefix so we never alter IT blocks.
        if i > 0 && lines[i - 1].trim().starts_with("it") {
            i += 1;
            continue;
        }
        // Pattern 1 (#370): `mov rT, rS; str/strh/strb rT, [base, #off]` -> `str* rS, [base, #off]`
        if let Some((rt, rs)) = parse_mov_rr(&lines[i])
            && is_scratch_temp(rt)
            && rt != rs
            && let Some((smn, sval, sbase, smem)) = parse_store_base(&lines[i + 1])
            && sval == rt
            && !mentions_reg(smem, rt)
            && is_reg_dead_in_bb(&lines, i + 2, rt)
        {
            let _ = sbase;
            let new_store = format!("    {smn} {rs}, {smem}");
            lines[i].clear();
            lines[i + 1] = new_store;
            i += 2;
            continue;
        }
        // Pattern 2 (#371): `<alu> rT, <rhs>; mov rD, rT` -> `<alu> rD, <rhs>`
        if let Some((mn, ops)) = split_insn(&lines[i])
            && matches!(
                mn,
                "add"
                    | "sub"
                    | "rsb"
                    | "and"
                    | "orr"
                    | "eor"
                    | "bic"
                    | "lsl"
                    | "lsr"
                    | "asr"
                    | "mul"
                    | "smulwb"
                    | "usat"
                    | "ssat"
            )
            && let Some((rt, rhs)) = ops.split_once(',')
            && let rt = rt.trim()
            && is_scratch_temp(rt)
            && let Some((rd, rs)) = parse_mov_rr(&lines[i + 1])
            && rs == rt
            && rd != rt
            && is_reg_dead_in_bb(&lines, i + 2, rt)
        {
            let new_alu = format!("    {mn} {rd}, {}", rhs.trim());
            lines[i] = new_alu;
            lines[i + 1].clear();
            i += 2;
            continue;
        }
        i += 1;
    }
    let mut out = String::with_capacity(asm.len());
    for l in lines {
        if !l.is_empty() {
            out.push_str(&l);
            out.push('\n');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue370_folds_mov_before_strh_and_issue371_folds_orr_to_mov() {
        let asm = "\
sdm_tick:
    usat r6, #7, r3, asr #16
    mov r3, r6
    strh r3, [r4, #4]
    ldrsh r3, [r6, #0]
    orr r3, r12, r0, lsl #4
    mov r7, r3
    ldr r3, [r9, #8]
    rsb r7, r4, r7, lsl #1
    bx lr
";
        let out = fold_mov_before_store_and_alu(asm);
        assert!(
            out.contains("    usat r6, #7, r3, asr #16\n    strh r6, [r4, #4]\n"),
            "issue #370: expected mov r3, r6 folded into strh r6, [r4, #4]:\n{out}"
        );
        assert!(
            out.contains("    orr r7, r12, r0, lsl #4\n    ldr r3, [r9, #8]\n"),
            "issue #371: expected orr r3 + mov r7, r3 folded into orr r7:\n{out}"
        );
    }

    #[test]
    fn issue370_folds_interleaved_phi_add_and_mov_before_branch() {
        let asm = "\
// fn sdm_loop [r9_vals: 0..0]
sdm_loop:
__bb37:
    add r3, r8, #10
    add r2, r10, #5
    mov r6, r7
    mov r7, r12
    mov r8, r3
    add r4, r4, #20
    mov r10, r2
    b __bb12
";
        let out = crate::peephole::peephole_arm(asm);
        assert!(
            out.contains("    add r8, r8, #10\n") && out.contains("    add r10, r10, #5\n"),
            "issue #370: expected interleaved phi add+mov folded in place:\n{out}"
        );
        assert!(
            !out.contains("mov r8, r3") && !out.contains("mov r10, r2"),
            "issue #370: redundant phi movs should be eliminated:\n{out}"
        );
    }
}
