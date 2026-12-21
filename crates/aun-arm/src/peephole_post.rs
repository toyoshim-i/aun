//! Post-DSP ARM Thumb-2 peephole cleanups (#370, #371).
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Keep this pass strictly local to Thumb-2 encoding
//! cleanups. Put CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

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

fn store_has_writeback(mem: &str) -> bool {
    mem.ends_with('!') || mem.contains("],")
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
        if mn == "b" {
            return matches!(reg, "r0" | "r1" | "r2" | "r3");
        }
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
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(&lines);
    let n = lines.len();
    let mut i = 0usize;
    while i + 1 < n {
        if in_asm[i] || in_asm[i + 1] {
            i += 1;
            continue;
        }
        // Skip instructions immediately after an `it*` prefix so we never alter IT blocks.
        if i > 0 && lines[i - 1].trim().starts_with("it") {
            i += 1;
            continue;
        }
        // Pattern 1 (#370, #629): `mov rT, rS; str/strh/strb rT, [base, ...]` -> `str* rS, [base, ...]`
        // Works for any GP `rT` when `rT` dies right after the store and does not appear in the
        // addressing mode, guarding against ARM UNPREDICTABLE `Rt == Rn` with writeback.
        if let Some((rt, rs)) = parse_mov_rr(&lines[i])
            && rt != rs
            && let Some((smn, sval, sbase, smem)) = parse_store_base(&lines[i + 1])
            && sval == rt
            && !mentions_reg(smem, rt)
            && !(store_has_writeback(smem) && sbase == rs)
            && is_reg_dead_in_bb(&lines, i + 2, rt)
        {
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
        // Pattern 3 (#374): `mov rT, rS; ssat|usat rD, #imm, rT[, shift]` -> `ssat|usat rD, #imm, rS[, shift]`
        if let Some((rt, rs)) = parse_mov_rr(&lines[i])
            && is_scratch_temp(rt)
            && rt != rs
            && let Some((smn, sops)) = split_insn(&lines[i + 1])
            && matches!(smn, "ssat" | "usat")
        {
            let parts: Vec<&str> = sops.split(',').map(str::trim).collect();
            if parts.len() >= 3
                && parts[2] == rt
                && (parts[0] == rt || is_reg_dead_in_bb(&lines, i + 2, rt))
            {
                let tail = if parts.len() > 3 {
                    format!(", {}", parts[3..].join(", "))
                } else {
                    String::new()
                };
                let new_sat = format!("    {smn} {}, {}, {rs}{tail}", parts[0], parts[1]);
                lines[i].clear();
                lines[i + 1] = new_sat;
                i += 2;
                continue;
            }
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

fn reg_idx_0_12(r: &str) -> Option<usize> {
    match r {
        "r0" => Some(0),
        "r1" => Some(1),
        "r2" => Some(2),
        "r3" => Some(3),
        "r4" => Some(4),
        "r5" => Some(5),
        "r6" => Some(6),
        "r7" => Some(7),
        "r8" => Some(8),
        "r9" => Some(9),
        "r10" => Some(10),
        "r11" => Some(11),
        "r12" => Some(12),
        _ => None,
    }
}

fn parse_imm_u32_local(s: &str) -> Option<u32> {
    let s = s.trim().strip_prefix('#')?;
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u32::from_str_radix(hex, 16).ok()
    } else if let Some(neg) = s.strip_prefix('-') {
        neg.parse::<i32>().ok().map(|v| (-v) as u32)
    } else {
        s.parse::<u32>().ok()
    }
}

/// Collapses 3-BB unsigned 32-bit add-with-carry diamonds (`lo1 = lo + inc_lo;
/// carry = if lo1 < lo { 1 } else { 0 }; hi = hi + inc_hi + carry`) into 2-cycle
/// Thumb-2 `adds` + `adc` (#380).
fn collapse_add_with_carry(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut label_pos: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut ref_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (idx, l) in lines.iter().enumerate() {
        let t = l.trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            label_pos.insert(lbl.to_string(), idx);
        } else if let Some((mn, ops)) = split_insn(t)
            && matches!(
                mn,
                "b" | "beq" | "bne" | "blt" | "ble" | "bgt" | "bge" | "blo" | "bls" | "bhi" | "bhs"
            )
            && !ops.contains(' ')
        {
            *ref_counts.entry(ops.to_string()).or_insert(0) += 1;
        }
    }

    fn parse_add_rrr(line: &str) -> Option<(&str, &str, &str)> {
        let (mn, ops) = split_insn(line)?;
        if mn != "add" {
            return None;
        }
        let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
        if parts.len() == 3 && is_gp_reg(parts[0]) && is_gp_reg(parts[1]) && is_gp_reg(parts[2]) {
            Some((parts[0], parts[1], parts[2]))
        } else {
            None
        }
    }

    let parse_mov_imm01 = |slice: &[&str]| -> Option<(String, u32, usize)> {
        let (mn, ops) = split_insn(slice.first()?)?;
        if !matches!(mn, "mov" | "movs") {
            return None;
        }
        let (rt, imm_s) = ops.split_once(',')?;
        let rt = rt.trim();
        if !is_gp_reg(rt) {
            return None;
        }
        let v = parse_imm_u32_local(imm_s)?;
        if v > 1 {
            return None;
        }
        if slice.len() >= 2
            && let Some((rd, rs)) = parse_mov_rr(slice[1])
            && rs == rt
        {
            return Some((rd.to_string(), v, 2));
        }
        Some((rt.to_string(), v, 1))
    };

    let mut dead = vec![false; n];
    let mut fn_start = 0usize;
    while fn_start < n {
        let mut fn_end = fn_start + 1;
        while fn_end < n && !lines[fn_end].starts_with("// fn ") {
            fn_end += 1;
        }
        let mut i = fn_start;
        while i + 5 < fn_end {
            if dead[i] {
                i += 1;
                continue;
            }
            // Match `add rSum, rA, rB; cmp rSum, rLo; bhs|blo L_other`.
            let Some((rsum, ra, rb)) = parse_add_rrr(&lines[i]) else {
                i += 1;
                continue;
            };
            let (rsum, ra, rb) = (rsum.to_string(), ra.to_string(), rb.to_string());
            let Some(("cmp", cmp_ops)) = split_insn(&lines[i + 1]) else {
                i += 1;
                continue;
            };
            let Some((c0, c1)) = cmp_ops.split_once(',') else {
                i += 1;
                continue;
            };
            let (c0, c1) = (c0.trim(), c1.trim());
            let cmp_ok = c0 == rsum && (c1 == ra || c1 == rb);
            if !cmp_ok {
                i += 1;
                continue;
            }
            let rlo = c1.to_string();
            let rinclo = if rlo == ra { rb.clone() } else { ra.clone() };
            let Some((br_mn, other_lbl)) = split_insn(&lines[i + 2]) else {
                i += 1;
                continue;
            };
            if !matches!(br_mn, "bhs" | "blo")
                || ref_counts.get(other_lbl).copied().unwrap_or(0) != 1
            {
                i += 1;
                continue;
            }
            let Some(&other_pos) = label_pos.get(other_lbl) else {
                i += 1;
                continue;
            };
            if other_pos < fn_start || other_pos >= fn_end || dead[other_pos] {
                i += 1;
                continue;
            }
            let (want_fall_val, want_other_val) =
                if br_mn == "bhs" { (1u32, 0u32) } else { (0, 1) };

            // Fallthrough arm (optional unreferenced label): `movs rT, #1; [mov rC, rT]`.
            let mut a1 = i + 3;
            if a1 < fn_end
                && let Some(lbl) = lines[a1].trim().strip_suffix(':')
                && !lbl.contains(' ')
            {
                if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                    i += 1;
                    continue;
                }
                a1 += 1;
            }
            let s1: Vec<&str> = lines[a1..fn_end.min(a1 + 2)]
                .iter()
                .map(String::as_str)
                .collect();
            let Some((rc1, v1, na1)) = parse_mov_imm01(&s1) else {
                i += 1;
                continue;
            };
            if v1 != want_fall_val {
                i += 1;
                continue;
            }
            let join_pos = a1 + na1;
            if join_pos + 2 >= fn_end {
                i += 1;
                continue;
            }
            let Some(join_lbl) = lines[join_pos].trim().strip_suffix(':') else {
                i += 1;
                continue;
            };
            if join_lbl.contains(' ') || ref_counts.get(join_lbl).copied().unwrap_or(0) != 1 {
                i += 1;
                continue;
            }
            let join_lbl = join_lbl.to_string();

            // Verify out-of-line `L_other`: `movs rT2, #0; [mov rC, rT2]; b L_join`.
            let o_body = other_pos + 1;
            let so: Vec<&str> = lines[o_body..fn_end.min(o_body + 2)]
                .iter()
                .map(String::as_str)
                .collect();
            let Some((rc2, v2, nao)) = parse_mov_imm01(&so) else {
                i += 1;
                continue;
            };
            let o_term = o_body + nao;
            if rc2 != rc1
                || v2 != want_other_val
                || o_term >= fn_end
                || split_insn(&lines[o_term]) != Some(("b", join_lbl.as_str()))
            {
                i += 1;
                continue;
            }

            // Inside `L_join`: optional `ldr rX, [r9, #off]` reload(s) (which do not touch
            // CPSR flags, #390), followed by `add rHtmp, rHi, rIncHi; add rHiDst, rHtmp, rC`.
            let mut j0 = join_pos + 1;
            let mut opt_ldrs: Vec<String> = Vec::new();
            while opt_ldrs.len() < 2
                && j0 + 2 < fn_end
                && let Some(("ldr", rldr, _)) = parse_r9_word_mem(&lines[j0])
                && rldr != rc1
                && rldr != rlo
                && rldr != rsum
            {
                opt_ldrs.push(lines[j0].clone());
                j0 += 1;
            }
            if j0 + 1 >= fn_end {
                i += 1;
                continue;
            }
            let Some((rhtmp, rhi, rinchi)) = parse_add_rrr(&lines[j0]) else {
                i += 1;
                continue;
            };
            let (rhtmp, rhi, rinchi) = (rhtmp.to_string(), rhi.to_string(), rinchi.to_string());
            let Some((rhidst, h_lhs, h_rhs)) = parse_add_rrr(&lines[j0 + 1]) else {
                i += 1;
                continue;
            };
            let rhidst = rhidst.to_string();
            let carry_add_ok = (h_lhs == rhtmp && h_rhs == rc1) || (h_lhs == rc1 && h_rhs == rhtmp);
            if !carry_add_ok
                || rhi == rc1
                || rinchi == rc1
                || rhtmp == rc1
                || (rhtmp != rhidst && !is_reg_dead_in_bb(&lines, j0 + 2, &rhtmp))
            {
                i += 1;
                continue;
            }

            // Check optional trailing `mov rLo, rSum` right after `add rHiDst, rHtmp, rC`.
            let trailing_mov = j0 + 2 < fn_end
                && parse_mov_rr(&lines[j0 + 2]) == Some((rlo.as_str(), rsum.as_str()));
            let rc_dead = rc1 == rhidst
                || (trailing_mov && rc1 == rlo)
                || is_reg_dead_in_bb(&lines, j0 + 2, &rc1);
            if !rc_dead {
                i += 1;
                continue;
            }

            // Decide whether `adds` writes directly to `rlo` (folding trailing `mov rlo, rsum`)
            // or to `rsum`.
            let rsum_dead_after_mov = trailing_mov
                && (is_reg_dead_in_bb(&lines, j0 + 3, &rsum)
                    || !lines[fn_start..fn_end].iter().enumerate().any(|(off, kl)| {
                        let abs = fn_start + off;
                        abs != i + 1 && abs != j0 + 2 && !dead[abs] && insn_reads_reg(kl, &rsum)
                    }));

            let mid_ldrs = if opt_ldrs.is_empty() {
                String::new()
            } else {
                format!("{}\n", opt_ldrs.join("\n"))
            };
            if rsum_dead_after_mov && rlo != rhi && rlo != rinchi {
                lines[i] = format!("    adds {rlo}, {rlo}, {rinclo}");
                lines[i + 1] = format!("{mid_ldrs}    adc {rhidst}, {rhi}, {rinchi}");
                for d in &mut dead[i + 2..=j0 + 2] {
                    *d = true;
                }
                for d in &mut dead[other_pos..=o_term] {
                    *d = true;
                }
                i = j0 + 3;
                continue;
            } else if rsum != rhi && rsum != rinchi {
                lines[i] = format!("    adds {rsum}, {rlo}, {rinclo}");
                lines[i + 1] = format!("{mid_ldrs}    adc {rhidst}, {rhi}, {rinchi}");
                for d in &mut dead[i + 2..=j0 + 1] {
                    *d = true;
                }
                for d in &mut dead[other_pos..=o_term] {
                    *d = true;
                }
                i = j0 + 2;
                continue;
            }
            i += 1;
        }
        fn_start = fn_end;
    }

    let mut out = String::with_capacity(asm.len());
    for (idx, l) in lines.into_iter().enumerate() {
        if !dead[idx] && !l.is_empty() {
            out.push_str(&l);
            out.push('\n');
        }
    }
    out
}

/// Post-SAT / post-DSP cleanups:
/// 1. Elides redundant `sxth rD, rD` after `ssat #16` / `ldrsh` / `sxth` (#374).
/// 2. Folds `lsl rD, rN, #k1; asr rD2, rD, #k2` -> `asr rD2, rN, #(k2 - k1)` when `rN` is known
///    signed 16-bit (`ldrsh`/`sxth`/`ssat #16`) and `1 <= k1 <= 15 && k2 > k1` (#376).
/// 3. CSEs redundant `lsl rD, rN, #k` within a basic block (#376).
/// 4. Folds `add rA, rBase, #imm` (`0 < imm <= 4095`) into `[rBase, #imm]` for `[rA, #0]`
///    loads/stores in the same BB and deletes `add` if `rA` is dead afterwards (#374).
pub(crate) fn post_dsp_cleanups(asm: &str) -> String {
    let pass0 = collapse_add_with_carry(asm);
    let pass1 = fold_mov_before_store_and_alu(&pass0);
    let pass2 = elide_sxth_fold_shifts_and_cse_lsl(&pass1);
    let pass3 = fold_add_imm_base_zero_mem(&pass2);
    let pass4 = promote_bb_local_frame_spills(&pass3);
    let pass5 = crate::peephole_cfg::run_cfg_post_opts(&pass4);
    let pass5 = fuse_interleaved_smul_add(&pass5);
    if pass5 != pass4 {
        let pass6 = crate::peephole_dsp::cse_frame_loads(&pass5);
        let pass7 = crate::peephole_dsp::eliminate_dead_frame_stores_cfg(&pass6);
        fold_mov_before_store_and_alu(&pass7)
    } else {
        pass5
    }
}

/// Fuses `smulwb`/`smulwt`/`smmul` + `add` into `smlawb`/`smlawt`/`smmla` even when
/// independent instructions (such as `asr r10, r7, #5` in `render_voice_mix_ramp`, #727)
/// are interleaved between them.
pub(crate) fn fuse_interleaved_smul_add(asm: &str) -> String {
    fn rbit(tok: &str) -> Option<u16> {
        let idx: u8 = match tok.trim() {
            "sl" => 10,
            "fp" => 11,
            "ip" => 12,
            s => s
                .strip_prefix('r')?
                .parse::<u8>()
                .ok()
                .filter(|&n| n <= 12)?,
        };
        Some(1u16 << idx)
    }

    fn parse_3reg_strict<'a>(
        line: &'a str,
        expected_mn: &str,
    ) -> Option<(&'a str, &'a str, &'a str)> {
        let t = line.trim();
        let (mn, rest) = t.split_once(' ')?;
        if mn != expected_mn {
            return None;
        }
        let mut it = rest.split(',');
        let r0 = it.next()?.trim();
        let r1 = it.next()?.trim();
        let r2 = it.next()?.trim();
        if it.next().is_some() {
            return None;
        }
        if rbit(r0).is_none() || rbit(r1).is_none() || rbit(r2).is_none() {
            return None;
        }
        Some((r0, r1, r2))
    }

    fn parse_add_2or3reg(line: &str) -> Option<(&str, &str, &str)> {
        let t = line.trim();
        let (mn, rest) = t.split_once(' ')?;
        let mn = mn
            .strip_suffix(".w")
            .or_else(|| mn.strip_suffix(".n"))
            .unwrap_or(mn);
        if mn != "add" {
            return None;
        }
        let mut it = rest.split(',');
        let r0 = it.next()?.trim();
        let r1 = it.next()?.trim();
        let r2_opt = it.next().map(str::trim);
        if it.next().is_some() {
            return None;
        }
        match r2_opt {
            Some(r2) if rbit(r0).is_some() && rbit(r1).is_some() && rbit(r2).is_some() => {
                Some((r0, r1, r2))
            }
            None if rbit(r0).is_some() && rbit(r1).is_some() => Some((r0, r0, r1)),
            _ => None,
        }
    }

    fn simple_arm_rw(t: &str) -> Option<(u16, u16)> {
        let (mn_raw, rest) = t.split_once(' ')?;
        let mn = mn_raw
            .strip_suffix(".w")
            .or_else(|| mn_raw.strip_suffix(".n"))
            .unwrap_or(mn_raw);
        let mut all_mask = 0u16;
        for tok in rest.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if let Some(b) = rbit(tok) {
                all_mask |= b;
            }
        }
        let first_reg = rest.split(',').next().and_then(rbit);
        match mn {
            "cmp" | "cmn" | "tst" | "teq" => Some((all_mask, 0)),
            "str" | "strb" | "strh" => {
                let mut writes = 0u16;
                if (rest.contains("],") || rest.contains("]!"))
                    && let Some((_, addr)) = rest.split_once(',')
                    && let Some(br) = addr
                        .trim()
                        .strip_prefix('[')
                        .and_then(|s| s.split([',', ']']).next())
                    && let Some(b) = rbit(br)
                {
                    writes |= b;
                }
                Some((all_mask, writes))
            }
            "movt" => {
                let d = first_reg?;
                Some((all_mask | d, d))
            }
            "mov" | "movs" | "movw" | "mvn" | "add" | "adds" | "sub" | "subs" | "rsb" | "rsbs"
            | "and" | "ands" | "orr" | "orrs" | "eor" | "eors" | "bic" | "bics" | "lsl" | "lsr"
            | "asr" | "ror" | "mul" | "mla" | "mls" | "sdiv" | "udiv" | "smulwb" | "smulwt"
            | "smlawb" | "smlawt" | "smmul" | "smmla" | "smulbb" | "smulbt" | "smultb"
            | "smultt" | "smlabb" | "smlabt" | "smlatb" | "smlatt" | "pkhbt" | "pkhtb" | "ssat"
            | "usat" | "ubfx" | "sbfx" | "uxtb" | "uxth" | "sxtb" | "sxth" | "rev" | "rev16"
            | "rbit" | "clz" | "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh" => {
                let d = first_reg?;
                let (_, rhs) = rest.split_once(',')?;
                let mut reads = 0u16;
                for tok in rhs.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                    if let Some(b) = rbit(tok) {
                        reads |= b;
                    }
                }
                let mut writes = d;
                if mn.starts_with("ldr")
                    && (rhs.contains("],") || rhs.contains("]!"))
                    && let Some(br) = rhs
                        .trim()
                        .strip_prefix('[')
                        .and_then(|s| s.split([',', ']']).next())
                    && let Some(b) = rbit(br)
                {
                    writes |= b;
                }
                Some((reads, writes))
            }
            _ => None,
        }
    }

    fn is_reg_dead_cfg(
        lines: &[String],
        deleted: &[bool],
        in_asm: &[bool],
        label_pos: &std::collections::HashMap<String, usize>,
        after_idx: usize,
        reg_b: u16,
        overwritten_b: u16,
    ) -> bool {
        if reg_b == overwritten_b {
            return true;
        }
        let caller_saved_non_r0: u16 = (1 << 1) | (1 << 2) | (1 << 3) | (1 << 12);
        let mut visited: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let mut work: Vec<usize> = vec![after_idx + 1];
        let mut steps = 0usize;
        'work: while let Some(mut k) = work.pop() {
            while k < lines.len() {
                if !visited.insert(k) {
                    continue 'work;
                }
                steps += 1;
                if steps > 256 {
                    return false;
                }
                if deleted[k] {
                    k += 1;
                    continue;
                }
                if in_asm[k] {
                    return false;
                }
                let t = lines[k].trim();
                if t.is_empty()
                    || t.starts_with(['@', ';', '.'])
                    || t.starts_with("//")
                    || t.ends_with(':')
                {
                    k += 1;
                    continue;
                }
                let (mn_raw, rest) = t.split_once(' ').unwrap_or((t, ""));
                let mn = mn_raw
                    .strip_suffix(".w")
                    .or_else(|| mn_raw.strip_suffix(".n"))
                    .unwrap_or(mn_raw);
                if mn.starts_with("it")
                    && mn.len() <= 4
                    && mn[1..].bytes().all(|b| b == b't' || b == b'e')
                {
                    return false;
                }
                if mn == "pop" {
                    let mut pop_mask = 0u16;
                    let mut pops_pc = false;
                    for tok in rest.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
                        if tok == "pc" {
                            pops_pc = true;
                        } else if let Some(b) = rbit(tok) {
                            pop_mask |= b;
                        }
                    }
                    if (pop_mask & reg_b) != 0 || (pops_pc && (caller_saved_non_r0 & reg_b) != 0) {
                        continue 'work;
                    }
                    return false;
                }
                if mn == "bx" && rest.trim() == "lr" {
                    if (caller_saved_non_r0 & reg_b) != 0 {
                        continue 'work;
                    }
                    return false;
                }
                if mn == "b" {
                    let Some(&ti) = label_pos.get(rest.trim()) else {
                        return false;
                    };
                    work.push(ti + 1);
                    continue 'work;
                }
                if matches!(
                    mn,
                    "beq"
                        | "bne"
                        | "blt"
                        | "bge"
                        | "ble"
                        | "bgt"
                        | "blo"
                        | "bhs"
                        | "bls"
                        | "bhi"
                        | "bcc"
                        | "bcs"
                        | "bmi"
                        | "bpl"
                ) {
                    let Some(&ti) = label_pos.get(rest.trim()) else {
                        return false;
                    };
                    work.push(ti + 1);
                    k += 1;
                    continue;
                }
                if matches!(mn, "cbz" | "cbnz")
                    && let Some((rn_s, tgt)) = rest.split_once(',')
                {
                    if rbit(rn_s) == Some(reg_b) {
                        return false;
                    }
                    let Some(&ti) = label_pos.get(tgt.trim()) else {
                        return false;
                    };
                    work.push(ti + 1);
                    k += 1;
                    continue;
                }
                if matches!(mn, "bl" | "bx" | "blx" | "push") {
                    return false;
                }
                let Some((r, w)) = simple_arm_rw(t) else {
                    return false;
                };
                if (r & reg_b) != 0 {
                    return false;
                }
                if (w & reg_b) != 0 {
                    continue 'work;
                }
                k += 1;
            }
            return false;
        }
        true
    }

    let mut lines: Vec<String> = asm.lines().map(String::from).collect();
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(&lines);
    let label_pos: std::collections::HashMap<String, usize> = lines
        .iter()
        .enumerate()
        .filter_map(|(idx, l)| {
            let t = l.trim();
            t.strip_suffix(':')
                .filter(|s| !s.is_empty() && !s.contains(' ') && !s.starts_with('.'))
                .map(|s| (s.to_string(), idx))
        })
        .collect();
    let n = lines.len();
    let mut deleted = vec![false; n];
    let mut it_skip = 0usize;
    let mut changed = false;

    for i in 0..n {
        if deleted[i] || in_asm[i] {
            continue;
        }
        let ti = lines[i].trim().to_string();
        if ti.is_empty() || ti.starts_with("//") || ti.starts_with('@') || ti.starts_with(';') {
            continue;
        }
        if ti.ends_with(':') || ti.starts_with('.') {
            it_skip = 0;
            continue;
        }
        if it_skip > 0 {
            it_skip -= 1;
            continue;
        }
        if let Some(mn) = ti.split_whitespace().next()
            && mn.starts_with("it")
            && mn.len() <= 4
            && mn[1..].bytes().all(|b| b == b't' || b == b'e')
        {
            it_skip = mn.len() - 1;
            continue;
        }

        let Some((fused_mn, rt, rn, rm)) = parse_3reg_strict(&ti, "smulwb")
            .map(|(d, a, b)| ("smlawb", d, a, b))
            .or_else(|| parse_3reg_strict(&ti, "smulwt").map(|(d, a, b)| ("smlawt", d, a, b)))
            .or_else(|| parse_3reg_strict(&ti, "smmul").map(|(d, a, b)| ("smmla", d, a, b)))
        else {
            continue;
        };
        let (rt_b, rn_b, rm_b) = (rbit(rt).unwrap(), rbit(rn).unwrap(), rbit(rm).unwrap());
        let (rt_s, rn_s, rm_s) = (rt.to_string(), rn.to_string(), rm.to_string());

        let mut mid_reads = 0u16;
        let mut mid_writes = 0u16;
        let mut mid_count = 0usize;
        for j in (i + 1)..n {
            if deleted[j] {
                continue;
            }
            if in_asm[j] {
                break;
            }
            let tj = lines[j].trim();
            if tj.is_empty() || tj.starts_with("//") || tj.starts_with('@') || tj.starts_with(';') {
                continue;
            }
            if tj.ends_with(':') || tj.starts_with('.') {
                break;
            }
            if let Some(mn) = tj.split_whitespace().next()
                && mn.starts_with("it")
                && mn.len() <= 4
                && mn[1..].bytes().all(|b| b == b't' || b == b'e')
            {
                break;
            }
            if let Some((rd, a0, a1)) = parse_add_2or3reg(tj) {
                let (a0_b, a1_b) = (rbit(a0).unwrap(), rbit(a1).unwrap());
                let ra_opt = if a1_b == rt_b && a0_b != rt_b {
                    Some(a0)
                } else if a0_b == rt_b && a1_b != rt_b {
                    Some(a1)
                } else {
                    None
                };
                if let Some(ra) = ra_opt {
                    let rd_b = rbit(rd).unwrap();
                    let ra_b = rbit(ra).unwrap();
                    if crate::peephole_dsp::is_reg_dead_after(&lines, j, &rt_s, rd)
                        || is_reg_dead_cfg(&lines, &deleted, &in_asm, &label_pos, j, rt_b, rd_b)
                    {
                        let fused_line = format!("    {fused_mn} {rd}, {rn_s}, {rm_s}, {ra}");
                        if (mid_writes & ra_b) == 0 && ((mid_reads | mid_writes) & rd_b) == 0 {
                            lines[i] = fused_line;
                            deleted[j] = true;
                            changed = true;
                            break;
                        } else if (mid_writes & (rn_b | rm_b)) == 0 {
                            deleted[i] = true;
                            lines[j] = fused_line;
                            changed = true;
                            break;
                        }
                    }
                }
            }
            let Some((r, w)) = simple_arm_rw(tj) else {
                break;
            };
            if ((r | w) & rt_b) != 0 {
                break;
            }
            mid_reads |= r;
            mid_writes |= w;
            mid_count += 1;
            if mid_count >= 6 {
                break;
            }
        }
    }

    if !changed {
        return asm.to_string();
    }
    let mut out = String::with_capacity(asm.len());
    for (idx, line) in lines.iter().enumerate() {
        if !deleted[idx] {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

pub(crate) fn collect_referenced_bb_labels<'a>(
    chunk: &[&'a str],
) -> std::collections::HashSet<&'a str> {
    let mut referenced = std::collections::HashSet::new();
    for &l in chunk {
        let t = l.trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('@') || t.ends_with(':') {
            continue;
        }
        for tok in t.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_')) {
            if tok.contains("__bb") {
                referenced.insert(tok);
            }
        }
    }
    referenced
}

pub(crate) fn is_arm_uncond_term(t: &str) -> bool {
    t.starts_with("b ")
        || t == "bx lr"
        || (t.starts_with("pop {") && t.ends_with("pc}"))
        || t.starts_with("tbb ")
        || t.starts_with("tbh ")
}

/// Splits ARM assembly on `// fn ` markers and runs `opt_chunk` in parallel per function
/// via `aun_ir::lir_opt::run_parallel_text_peephole` while preserving exact canonical order,
/// bit-for-bit determinism across `--jobs`, and per-stream `(lines, fns)` `--timings`.
pub(crate) fn run_peephole_arm_parallel(
    asm: &str,
    opt_chunk: impl Fn(&str) -> String + Sync,
) -> String {
    aun_ir::lir_opt::run_parallel_text_peephole_cached(
        "arm::peephole",
        asm,
        |line| line.trim_start().starts_with("// fn "),
        opt_chunk,
    )
}

/// Runs loop scheduling, dual-multiply fusion, and post-scheduling cleanups (#723, #725, #727).
pub(crate) fn schedule_and_post_cleanup(asm: &str) -> String {
    let scheduled = crate::schedule::schedule_cortex_m33_loops(asm);
    let fused = crate::peephole_dsp::dual_mul::fuse(&scheduled);
    let fused = fuse_interleaved_smul_add(&fused);
    let cse = crate::peephole_dsp::cse_frame_loads(&fused);
    let cleaned = if cse != fused {
        crate::peephole_dsp::eliminate_dead_frame_stores_cfg(&cse)
    } else {
        cse
    };
    narrow_dead_flag_thumb_ops(&cleaned)
}

/// Narrows eligible low-register 32-bit Thumb-2 ALU/shift/mov instructions to flag-setting
/// 16-bit Thumb forms (`adds`, `subs`, `lsls`, `lsrs`, `asrs`, `ands`, `orrs`, `eors`, `mvns`,
/// `muls`, `movs`) when NZCV flags are provably dead and the instruction is outside `IT` blocks
/// and inline asm (#725).
pub(crate) fn narrow_dead_flag_thumb_ops(asm: &str) -> String {
    fn low_reg(tok: &str) -> Option<u8> {
        match tok.trim() {
            "r0" => Some(0),
            "r1" => Some(1),
            "r2" => Some(2),
            "r3" => Some(3),
            "r4" => Some(4),
            "r5" => Some(5),
            "r6" => Some(6),
            "r7" => Some(7),
            _ => None,
        }
    }

    fn parse_imm(tok: &str) -> Option<i64> {
        let s = tok.trim().strip_prefix('#')?;
        if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
            i64::from_str_radix(hex, 16).ok()
        } else {
            s.parse::<i64>().ok()
        }
    }

    let mut lines: Vec<String> = asm.lines().map(String::from).collect();
    let in_asm = crate::codegen::inline_asm::inline_asm_line_mask(&lines);
    let n = lines.len();

    // Forward pass: mark lines inside `IT` blocks (16-bit flag-setting ALU is illegal in IT).
    let mut in_it = vec![false; n];
    let mut it_rem = 0usize;
    for i in 0..n {
        if in_asm[i] {
            it_rem = 0;
            continue;
        }
        let t = lines[i].trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('@') || t.starts_with(';') {
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            it_rem = 0;
            continue;
        }
        if it_rem > 0 {
            in_it[i] = true;
            it_rem -= 1;
            continue;
        }
        if let Some(mn) = t.split_whitespace().next()
            && mn.starts_with("it")
            && mn.len() <= 4
            && mn[1..].bytes().all(|b| b == b't' || b == b'e')
        {
            in_it[i] = true;
            it_rem = mn.len() - 1;
        }
    }

    // Backward per-BB dead-flag liveness scan.
    let mut flags_live = true;
    for i in (0..n).rev() {
        if in_asm[i] {
            flags_live = true;
            continue;
        }
        let t = lines[i].trim();
        if t.is_empty() || t.starts_with("//") || t.starts_with('@') || t.starts_with(';') {
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            flags_live = true;
            continue;
        }
        if in_it[i] {
            flags_live = true;
            continue;
        }

        let (mn, rest) = match t.split_once(' ') {
            Some((m, r)) => (m, r.trim()),
            None => (t, ""),
        };

        // Returns and calls kill NZCV per AAPCS.
        if t == "bx lr"
            || (t.starts_with("pop {") && t.ends_with("pc}"))
            || matches!(mn, "bl" | "blx")
        {
            flags_live = false;
            continue;
        }

        // Flag readers make flags live above them.
        let reads_flags = matches!(
            mn,
            "beq"
                | "bne"
                | "bcs"
                | "bhs"
                | "bcc"
                | "blo"
                | "bmi"
                | "bpl"
                | "bvs"
                | "bvc"
                | "bhi"
                | "bls"
                | "bge"
                | "blt"
                | "bgt"
                | "ble"
                | "adc"
                | "adcs"
                | "sbc"
                | "sbcs"
                | "mrs"
        ) || (mn.starts_with("it")
            && mn.len() <= 4
            && mn[1..].bytes().all(|b| b == b't' || b == b'e'));
        if reads_flags {
            flags_live = true;
            continue;
        }

        // Unconditional/register branches conservatively keep flags live.
        if matches!(mn, "b" | "bx" | "cbz" | "cbnz" | "tbb" | "tbh") {
            flags_live = true;
            continue;
        }

        // Full NZCV flag writers kill incoming `flags_live` above them.
        if matches!(mn, "cmp" | "cmn" | "adds" | "subs" | "rsbs") {
            flags_live = false;
            continue;
        }

        if flags_live {
            continue;
        }

        // Flags are provably dead here: narrow eligible low-reg instructions to 16-bit Thumb.
        let ops: Vec<&str> = rest.split(',').map(str::trim).collect();
        let narrowed = match (mn, ops.as_slice()) {
            ("mov", [rd, imm_s]) => {
                if low_reg(rd).is_some()
                    && let Some(v) = parse_imm(imm_s)
                    && (0..=255).contains(&v)
                {
                    Some(format!("    movs {rd}, {imm_s}"))
                } else {
                    None
                }
            }
            ("add" | "sub", [rd, rn, op2]) => {
                if let (Some(d), Some(n)) = (low_reg(rd), low_reg(rn)) {
                    let smn = if mn == "add" { "adds" } else { "subs" };
                    if low_reg(op2).is_some() {
                        Some(format!("    {smn} {rd}, {rn}, {op2}"))
                    } else if let Some(v) = parse_imm(op2)
                        && ((0..=7).contains(&v) || (d == n && (0..=255).contains(&v)))
                    {
                        Some(format!("    {smn} {rd}, {rn}, {op2}"))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            ("lsl" | "lsr" | "asr", [rd, rn, op2]) => {
                if let (Some(d), Some(n)) = (low_reg(rd), low_reg(rn)) {
                    let smn = match mn {
                        "lsl" => "lsls",
                        "lsr" => "lsrs",
                        _ => "asrs",
                    };
                    if let Some(v) = parse_imm(op2) {
                        let ok = if mn == "lsl" {
                            (1..=31).contains(&v)
                        } else {
                            (1..=32).contains(&v)
                        };
                        if ok {
                            Some(format!("    {smn} {rd}, {rn}, {op2}"))
                        } else {
                            None
                        }
                    } else if d == n && low_reg(op2).is_some() {
                        Some(format!("    {smn} {rd}, {rn}, {op2}"))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            ("and" | "orr" | "eor" | "mul", [rd, rn, rm]) => {
                if let (Some(d), Some(n), Some(m)) = (low_reg(rd), low_reg(rn), low_reg(rm))
                    && (d == n || d == m)
                {
                    let smn = match mn {
                        "and" => "ands",
                        "orr" => "orrs",
                        "eor" => "eors",
                        _ => "muls",
                    };
                    Some(format!("    {smn} {rd}, {rn}, {rm}"))
                } else {
                    None
                }
            }
            ("mvn", [rd, rm]) => {
                if low_reg(rd).is_some() && low_reg(rm).is_some() {
                    Some(format!("    mvns {rd}, {rm}"))
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some(new_line) = narrowed {
            lines[i] = new_line;
        }
    }

    let mut out = lines.join("\n");
    if asm.ends_with('\n') {
        out.push('\n');
    }
    out
}

fn elide_sxth_fold_shifts_and_cse_lsl(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut sext16 = [false; 13];
    let mut last_lsl: [Option<(usize, u32)>; 13] = [None; 13];
    let mut it_skip = 0usize;
    let mut i = 0usize;
    let mut in_asm = false;
    while i < n {
        if crate::codegen::inline_asm::step_inline_asm_state(&lines[i], &mut in_asm) {
            last_lsl = [None; 13];
            i += 1;
            continue;
        }
        let t = lines[i].trim().to_string();
        if t.is_empty() || t.starts_with("//") {
            i += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            sext16 = [false; 13];
            last_lsl = [None; 13];
            it_skip = 0;
            i += 1;
            continue;
        }
        if it_skip > 0 {
            it_skip -= 1;
            sext16 = [false; 13];
            last_lsl = [None; 13];
            i += 1;
            continue;
        }
        let Some((mn, ops)) = split_insn(&t) else {
            i += 1;
            continue;
        };
        if mn.starts_with("it") && mn.len() <= 4 {
            it_skip = mn.len() - 1;
            sext16 = [false; 13];
            last_lsl = [None; 13];
            i += 1;
            continue;
        }
        if mn.starts_with('b') || mn == "cbz" || mn == "cbnz" || mn == "push" || mn == "pop" {
            sext16 = [false; 13];
            last_lsl = [None; 13];
            i += 1;
            continue;
        }

        // #374: redundant `sxth rd, rm` when `rm` is already sign-extended 16-bit.
        if mn == "sxth"
            && let Some((rd_s, rm_s)) = ops.split_once(',')
            && let (Some(rd), Some(rm)) = (reg_idx_0_12(rd_s.trim()), reg_idx_0_12(rm_s.trim()))
            && sext16[rm]
        {
            if rd == rm {
                lines[i].clear();
                i += 1;
                continue;
            }
            lines[i] = format!("    mov {}, {}", rd_s.trim(), rm_s.trim());
            sext16[rd] = true;
            last_lsl[rd] = None;
            for entry in &mut last_lsl {
                if entry.is_some_and(|(src, _)| src == rd) {
                    *entry = None;
                }
            }
            i += 1;
            continue;
        }

        // #376: `lsl rd, rn, #k1; asr rd2, rd, #k2` -> `asr rd2, rn, #(k2 - k1)` when `sext16[rn]`.
        if mn == "lsl" && i + 1 < n {
            let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
            if parts.len() == 3
                && let (Some(rd), Some(rn), Some(k1)) = (
                    reg_idx_0_12(parts[0]),
                    reg_idx_0_12(parts[1]),
                    parse_imm_u32_local(parts[2]),
                )
            {
                // First check #376 CSE: `lsl rd, rn, #k1` already in `rd`!
                if last_lsl[rd] == Some((rn, k1)) {
                    lines[i].clear();
                    i += 1;
                    continue;
                }
                if sext16[rn]
                    && (1..=15).contains(&k1)
                    && let Some((mn2, ops2)) = split_insn(&lines[i + 1])
                    && mn2 == "asr"
                {
                    let p2: Vec<&str> = ops2.split(',').map(str::trim).collect();
                    if p2.len() == 3
                        && p2[1] == parts[0]
                        && let Some(rd2) = reg_idx_0_12(p2[0])
                        && let Some(k2) = parse_imm_u32_local(p2[2])
                        && k2 > k1
                        && (p2[0] == parts[0] || is_reg_dead_in_bb(&lines, i + 2, parts[0]))
                    {
                        let net = k2 - k1;
                        lines[i] = format!("    asr {}, {}, #{net}", p2[0], parts[1]);
                        lines[i + 1].clear();
                        sext16[rd2] = true; // shifting signed 16-bit right stays signed 16-bit
                        last_lsl[rd2] = None;
                        for entry in &mut last_lsl {
                            if entry.is_some_and(|(src, _)| src == rd2) {
                                *entry = None;
                            }
                        }
                        i += 2;
                        continue;
                    }
                }
            }
        }

        // Update `sext16` and `last_lsl` state.
        let mov_src_sext = if mn == "mov"
            && let Some((_, rs_s)) = ops.split_once(',')
            && let Some(rs) = reg_idx_0_12(rs_s.trim())
        {
            sext16[rs]
        } else {
            false
        };
        let mut invalidate_reg = |r: usize, sext: bool, lsl_val: Option<(usize, u32)>| {
            sext16[r] = sext;
            last_lsl[r] = lsl_val;
            for (idx, entry) in last_lsl.iter_mut().enumerate() {
                if idx != r && entry.is_some_and(|(src, _)| src == r) {
                    *entry = None;
                }
            }
        };
        match mn {
            "str" | "strh" | "strb" | "cmp" | "cmn" | "tst" | "teq" => {}
            "ldrsh" | "ldrsb" | "sxth" | "sxtb" => {
                if let Some((rd_s, _)) = ops.split_once(',')
                    && let Some(rd) = reg_idx_0_12(rd_s.trim())
                {
                    invalidate_reg(rd, true, None);
                }
            }
            "ssat" => {
                let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
                if parts.len() >= 2
                    && let Some(rd) = reg_idx_0_12(parts[0])
                {
                    let w = parse_imm_u32_local(parts[1]).unwrap_or(32);
                    invalidate_reg(rd, w <= 16, None);
                }
            }
            "mov" => {
                if let Some((rd_s, _)) = ops.split_once(',')
                    && let Some(rd) = reg_idx_0_12(rd_s.trim())
                {
                    invalidate_reg(rd, mov_src_sext, None);
                }
            }
            "lsl" => {
                let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
                if parts.len() == 3
                    && let (Some(rd), Some(rn), Some(k)) = (
                        reg_idx_0_12(parts[0]),
                        reg_idx_0_12(parts[1]),
                        parse_imm_u32_local(parts[2]),
                    )
                {
                    let tracked = if rd != rn { Some((rn, k)) } else { None };
                    invalidate_reg(rd, false, tracked);
                } else if let Some((rd_s, _)) = ops.split_once(',')
                    && let Some(rd) = reg_idx_0_12(rd_s.trim())
                {
                    invalidate_reg(rd, false, None);
                }
            }
            "smull" | "umull" | "smlal" | "umlal" => {
                let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
                if parts.len() >= 2 {
                    if let Some(r0) = reg_idx_0_12(parts[0]) {
                        invalidate_reg(r0, false, None);
                    }
                    if let Some(r1) = reg_idx_0_12(parts[1]) {
                        invalidate_reg(r1, false, None);
                    }
                }
            }
            _ => {
                if let Some((rd_s, _)) = ops.split_once(',')
                    && let Some(rd) = reg_idx_0_12(rd_s.trim())
                {
                    invalidate_reg(rd, false, None);
                }
            }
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

/// Conservatively checks whether instruction `line` reads `reg` (ignoring prologue/epilogue
/// `push`/`pop` and pure destination writes like `add r8, r4, #384`, #378).
fn insn_reads_reg(line: &str, reg: &str) -> bool {
    let t = line.trim();
    if t.is_empty()
        || t.starts_with("//")
        || t.ends_with(':')
        || t.starts_with('.')
        || t.starts_with("push ")
        || t.starts_with("pop ")
    {
        return false;
    }
    let Some((mn, ops)) = split_insn(t) else {
        return false;
    };
    if matches!(mn, "bl" | "blx") {
        // Calls may read caller-saved argument regs `r0..r3` (and `blx r12` reads `r12`).
        return matches!(reg, "r0" | "r1" | "r2" | "r3") || mentions_reg(ops, reg);
    }
    if mn == "bx" && ops == "lr" {
        return matches!(reg, "r0" | "r1");
    }
    if matches!(mn, "smull" | "umull") {
        let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
        return parts.len() != 4 || mentions_reg(parts[2], reg) || mentions_reg(parts[3], reg);
    }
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
    ) && let Some((_, rhs)) = ops.split_once(',')
    {
        return mentions_reg(rhs, reg);
    }
    mentions_reg(ops, reg)
}

/// Folds `add rA, rBase, #imm` (`0 < imm <= 4095`) into `[rBase, #imm]` for subsequent
/// `[rA, #0]` loads/stores in the same BB, deleting `add` if `rA` is dead afterwards (#374, #378).
fn fold_add_imm_base_zero_mem(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut fn_start = 0usize;
    while fn_start < n {
        let mut fn_end = fn_start + 1;
        while fn_end < n && !lines[fn_end].starts_with("// fn ") {
            fn_end += 1;
        }
        // Pass A: rewrite all `[rA, #0]` -> `[rBase, #imm]` across the whole function first,
        // recording candidate `add` lines so multiple BBs writing the same reg (e.g. `r8` in
        // `bb15` and `bb19`, #378) both become dead together.
        let mut add_cands: Vec<(usize, String, bool, bool)> = Vec::new();
        let mut i = fn_start;
        while i < fn_end {
            if let Some((mn, ops)) = split_insn(&lines[i])
                && mn == "add"
            {
                let parts: Vec<&str> = ops.split(',').map(str::trim).collect();
                if parts.len() == 3
                    && is_gp_reg(parts[0])
                    && is_gp_reg(parts[1])
                    && parts[0] != parts[1]
                    && let Some(imm) = parse_imm_u32_local(parts[2])
                    && imm > 0
                    && imm <= 4095
                {
                    let ra = parts[0].to_string();
                    let rbase = parts[1].to_string();
                    let zero_pat = format!("[{ra}, #0]");
                    let new_pat = format!("[{rbase}, #{imm}]");
                    let mut rewritten: Vec<usize> = Vec::new();
                    let mut ra_used_other = false;
                    let mut ra_dead_in_bb = false;
                    let mut j = i + 1;
                    while j < fn_end {
                        let tj = lines[j].trim();
                        if tj.is_empty() || tj.starts_with("//") {
                            j += 1;
                            continue;
                        }
                        if tj.ends_with(':') || tj.starts_with('.') {
                            break;
                        }
                        let Some((jmn, jops)) = split_insn(tj) else {
                            break;
                        };
                        if jmn.starts_with('b')
                            || jmn.starts_with("it")
                            || jmn == "cbz"
                            || jmn == "cbnz"
                            || jmn == "push"
                            || jmn == "pop"
                        {
                            break;
                        }
                        if matches!(
                            jmn,
                            "ldr" | "ldrh" | "ldrb" | "ldrsh" | "ldrsb" | "str" | "strh" | "strb"
                        ) && let Some((val_r, mem)) = jops.split_once(',')
                            && mem.trim() == zero_pat
                            && val_r.trim() != ra
                            && val_r.trim() != rbase
                        {
                            rewritten.push(j);
                            j += 1;
                            continue;
                        }
                        // Check if `j` overwrites `ra` without reading it.
                        if !matches!(
                            jmn,
                            "str"
                                | "strh"
                                | "strb"
                                | "cmp"
                                | "cmn"
                                | "tst"
                                | "teq"
                                | "smlal"
                                | "umlal"
                        ) && let Some((dst_r, rhs)) = jops.split_once(',')
                            && dst_r.trim() == ra
                            && !mentions_reg(rhs, &ra)
                        {
                            ra_dead_in_bb = true;
                            break;
                        }
                        if mentions_reg(jops, &ra) {
                            ra_used_other = true;
                            break;
                        }
                        // Stop if `rbase` is written.
                        if !matches!(jmn, "str" | "strh" | "strb" | "cmp" | "cmn" | "tst" | "teq")
                            && let Some((dst_r, _)) = jops.split_once(',')
                            && dst_r.trim() == rbase
                        {
                            break;
                        }
                        j += 1;
                    }
                    if !rewritten.is_empty() {
                        for &idx in &rewritten {
                            lines[idx] = lines[idx].replacen(&zero_pat, &new_pat, 1);
                        }
                        add_cands.push((i, ra, ra_dead_in_bb, ra_used_other));
                    }
                }
            }
            i += 1;
        }
        // Pass B (#378): delete any rewritten `add rA, rBase, #imm` whose `rA` is dead.
        for (add_idx, ra, ra_dead_in_bb, ra_used_other) in add_cands {
            if ra_dead_in_bb
                || (!ra_used_other
                    && !lines[fn_start..fn_end]
                        .iter()
                        .any(|kl| insn_reads_reg(kl, &ra)))
            {
                lines[add_idx].clear();
            }
        }
        fn_start = fn_end;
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

/// Parses `// fn <name> [r9_vals: lo..hi]` returning `(lo, hi)`.
fn parse_r9_vals_range(line: &str) -> Option<(u32, u32)> {
    let idx = line.find("[r9_vals: ")?;
    let rest = &line[idx + 10..];
    let end = rest.find(']')?;
    let (lo_s, hi_s) = rest[..end].split_once("..")?;
    Some((lo_s.trim().parse().ok()?, hi_s.trim().parse().ok()?))
}

/// Parses `str|ldr rReg, [r9, #off]` returning `(mn, reg, off)`.
fn parse_r9_word_mem(line: &str) -> Option<(&str, &str, u32)> {
    let (mn, ops) = split_insn(line)?;
    if !matches!(mn, "str" | "ldr") {
        return None;
    }
    let (reg, mem) = ops.split_once(',')?;
    let reg = reg.trim();
    if !is_gp_reg(reg) {
        return None;
    }
    let inner = mem.trim().strip_prefix('[')?.strip_suffix(']')?;
    let (base, off_s) = inner.split_once(',')?;
    if base.trim() != "r9" {
        return None;
    }
    let off = parse_imm_u32_local(off_s)?;
    Some((mn, reg, off))
}

/// Promotes BB-local private `[r9, #off]` word spill+reload pairs (`str rSrc, [r9, #off]; ...;
/// ldr rDst, [r9, #off]`) into an already-saved callee-saved register that has zero reads/writes
/// in the function body (e.g. `r8` freed by #378 in `render_voice_mix`, #379).
fn promote_bb_local_frame_spills(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut fn_start = 0usize;
    while fn_start < n {
        let mut fn_end = fn_start + 1;
        while fn_end < n && !lines[fn_end].starts_with("// fn ") {
            fn_end += 1;
        }
        if let Some((v_lo, v_hi)) = parse_r9_vals_range(&lines[fn_start])
            && v_lo < v_hi
        {
            // Collect already-pushed callee-saved regs that are completely unused in the body.
            let mut pushed: Vec<&'static str> = Vec::new();
            for l in &lines[fn_start..fn_end] {
                let t = l.trim();
                if let Some(rest) = t.strip_prefix("push {")
                    && let Some(inner) = rest.strip_suffix('}')
                {
                    for &cand in &["r4", "r5", "r6", "r7", "r8", "r10", "r11"] {
                        if mentions_reg(inner, cand) && !pushed.contains(&cand) {
                            pushed.push(cand);
                        }
                    }
                    break;
                }
            }
            let free_regs: Vec<&'static str> = pushed
                .into_iter()
                .filter(|&r| {
                    !lines[fn_start..fn_end].iter().any(|l| {
                        let t = l.trim();
                        !t.is_empty()
                            && !t.starts_with("//")
                            && !t.ends_with(':')
                            && !t.starts_with('.')
                            && !t.starts_with("push ")
                            && !t.starts_with("pop ")
                            && mentions_reg(t, r)
                    })
                })
                .collect();

            if let Some(&rfree) = free_regs.first() {
                // Count total references to each `[r9, #off]` in `[v_lo..v_hi)` across the function.
                let mut slot_refs: std::collections::HashMap<u32, usize> =
                    std::collections::HashMap::new();
                for l in &lines[fn_start..fn_end] {
                    if let Some((_, _, off)) = parse_r9_word_mem(l)
                        && off >= v_lo
                        && off < v_hi
                    {
                        *slot_refs.entry(off).or_insert(0) += 1;
                    }
                }
                // Collect all BB-local `str rSrc, [r9, #off]; ...; ldr rDst, [r9, #off]` pairs
                // where `off` is in `[v_lo..v_hi)`, and promote `off` when 100% of its references
                // in the function are matched BB-local pairs (handles reuse across `bb15`/`bb19`!).
                let mut pairs: Vec<(usize, usize, String, String, u32)> = Vec::new();
                let mut matched_refs: std::collections::HashMap<u32, usize> =
                    std::collections::HashMap::new();
                let mut i = fn_start;
                while i < fn_end {
                    if let Some(("str", rsrc, off)) = parse_r9_word_mem(&lines[i])
                        && off >= v_lo
                        && off < v_hi
                    {
                        let rsrc = rsrc.to_string();
                        let mut load_idx: Option<(usize, String)> = None;
                        let mut j = i + 1;
                        while j < fn_end {
                            let tj = lines[j].trim();
                            if tj.is_empty() || tj.starts_with("//") {
                                j += 1;
                                continue;
                            }
                            if tj.ends_with(':') || tj.starts_with('.') {
                                break;
                            }
                            let Some((jmn, _)) = split_insn(tj) else {
                                break;
                            };
                            if jmn.starts_with('b')
                                || jmn.starts_with("it")
                                || jmn == "cbz"
                                || jmn == "cbnz"
                                || jmn == "push"
                                || jmn == "pop"
                            {
                                break;
                            }
                            if let Some((mmn, rdst, loff)) = parse_r9_word_mem(tj)
                                && loff == off
                            {
                                if mmn == "ldr" {
                                    load_idx = Some((j, rdst.to_string()));
                                }
                                break;
                            }
                            j += 1;
                        }
                        if let Some((li, rdst)) = load_idx {
                            *matched_refs.entry(off).or_insert(0) += 2;
                            pairs.push((i, li, rsrc, rdst, off));
                            i = li + 1;
                            continue;
                        }
                    }
                    i += 1;
                }
                let mut last_promoted_end = 0usize;
                for (si, li, rsrc, rdst, off) in pairs {
                    if matched_refs.get(&off) == slot_refs.get(&off) && si >= last_promoted_end {
                        lines[si] = format!("    mov {rfree}, {rsrc}");
                        lines[li] = format!("    mov {rdst}, {rfree}");
                        last_promoted_end = li + 1;
                    }
                }
            }
        }
        fn_start = fn_end;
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

/// Collapses fallthrough-arm1 + out-of-line-arm2 power-of-2 signed/unsigned clamps (including
/// 32-bit `movw+movt` bounds like `[-0x40000000, +0x3FFFFFFF]` -> `ssat rD, #31, rX`) (#373).
pub(crate) fn collapse_fallthrough_out_of_line_sat_clamps(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let n = lines.len();
    let mut label_pos: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    let mut ref_counts: std::collections::HashMap<String, usize> = std::collections::HashMap::new();
    for (idx, l) in lines.iter().enumerate() {
        let t = l.trim();
        if let Some(lbl) = t.strip_suffix(':')
            && !lbl.contains(' ')
        {
            label_pos.insert(lbl.to_string(), idx);
        } else if let Some((mn, ops)) = split_insn(t)
            && matches!(
                mn,
                "b" | "beq" | "bne" | "blt" | "ble" | "bgt" | "bge" | "blo" | "bls" | "bhi" | "bhs"
            )
            && !ops.contains(' ')
        {
            *ref_counts.entry(ops.to_string()).or_insert(0) += 1;
        }
    }

    let parse_const_ld = |slice: &[&str]| -> Option<(String, u32, usize)> {
        let (mn0, ops0) = split_insn(slice.first()?)?;
        if mn0 == "movw"
            && let Some((rd, imm_s)) = ops0.split_once(',')
            && let Some(lo) = parse_imm_u32_local(imm_s)
        {
            let rd = rd.trim();
            if slice.len() >= 2
                && let Some((mn1, ops1)) = split_insn(slice[1])
                && mn1 == "movt"
                && let Some((rd1, hi_s)) = ops1.split_once(',')
                && rd1.trim() == rd
                && let Some(hi) = parse_imm_u32_local(hi_s)
            {
                return Some((rd.to_string(), (hi << 16) | (lo & 0xFFFF), 2));
            }
            return Some((rd.to_string(), lo & 0xFFFF, 1));
        }
        if matches!(mn0, "mov" | "movs")
            && let Some((rd, imm_s)) = ops0.split_once(',')
            && is_gp_reg(rd.trim())
            && let Some(v) = parse_imm_u32_local(imm_s)
        {
            return Some((rd.trim().to_string(), v, 1));
        }
        None
    };

    let parse_cmp_const = |slice: &[&str]| -> Option<(String, i32, usize)> {
        if let Some((mn, ops)) = split_insn(slice.first()?)
            && mn == "cmp"
            && let Some((rx, imm_s)) = ops.split_once(',')
            && is_gp_reg(rx.trim())
            && let Some(v) = parse_imm_u32_local(imm_s)
        {
            return Some((rx.trim().to_string(), v as i32, 1));
        }
        if let Some((rt, v, nld)) = parse_const_ld(slice)
            && slice.len() > nld
            && let Some((mn, ops)) = split_insn(slice[nld])
            && mn == "cmp"
            && let Some((rx, rm)) = ops.split_once(',')
            && rm.trim() == rt
            && is_gp_reg(rx.trim())
            && rx.trim() != rt
        {
            return Some((rx.trim().to_string(), v as i32, nld + 1));
        }
        None
    };

    let parse_arm_assign = |slice: &[&str]| -> Option<(String, i32, usize)> {
        let (ra, v, nld) = parse_const_ld(slice)?;
        if slice.len() > nld
            && let Some((rd, rs)) = parse_mov_rr(slice[nld])
            && rs == ra
        {
            return Some((rd.to_string(), v as i32, nld + 1));
        }
        Some((ra, v as i32, nld))
    };

    let sat_bounds = |lo: i32, hi: i32| -> Option<(&'static str, u32)> {
        if lo == 0 && hi >= 0 {
            let span = (hi as u32).wrapping_add(1);
            if span.is_power_of_two() && span.trailing_zeros() <= 31 {
                return Some(("usat", span.trailing_zeros()));
            }
        }
        if lo < 0 && hi > 0 && lo == -(hi + 1) {
            let half = (hi as u32).wrapping_add(1);
            if half.is_power_of_two() {
                let k = half.trailing_zeros() + 1;
                if (2..=31).contains(&k) {
                    return Some(("ssat", k));
                }
            }
        }
        None
    };

    let mut dead = vec![false; n];
    let mut i = 0usize;
    while i < n {
        if dead[i] {
            i += 1;
            continue;
        }
        let s0: Vec<&str> = lines[i..n.min(i + 3)].iter().map(String::as_str).collect();
        let Some((rx, b1, n1)) = parse_cmp_const(&s0) else {
            i += 1;
            continue;
        };
        if i + n1 >= n {
            i += 1;
            continue;
        }
        let Some((br1_mn, arm2_lbl)) = split_insn(&lines[i + n1]) else {
            i += 1;
            continue;
        };
        if !matches!(br1_mn, "bge" | "ble") || ref_counts.get(arm2_lbl).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        let Some(&arm2_pos) = label_pos.get(arm2_lbl) else {
            i += 1;
            continue;
        };
        if dead[arm2_pos] {
            i += 1;
            continue;
        }
        // Fallthrough arm1 (optional unreferenced label).
        let mut a1 = i + n1 + 1;
        if a1 < n
            && let Some(lbl) = lines[a1].trim().strip_suffix(':')
            && !lbl.contains(' ')
        {
            if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                i += 1;
                continue;
            }
            a1 += 1;
        }
        let s1: Vec<&str> = lines[a1..n.min(a1 + 3)]
            .iter()
            .map(String::as_str)
            .collect();
        let Some((rd1, v1, na1)) = parse_arm_assign(&s1) else {
            i += 1;
            continue;
        };
        let bound_eq =
            |v: i32, b: i32| v == b || (b == -32768 && v == 0x8000) || (b == -128 && v == 0x80);
        if !bound_eq(v1, b1) {
            i += 1;
            continue;
        }
        let a1_term = a1 + na1;
        let (join_lbl, a1_end) = if a1_term < n {
            if let Some(("b", jl)) = split_insn(&lines[a1_term]) {
                (jl.to_string(), a1_term + 1)
            } else if let Some(jl) = lines[a1_term].trim().strip_suffix(':')
                && !jl.contains(' ')
            {
                (jl.to_string(), a1_term)
            } else {
                i += 1;
                continue;
            }
        } else {
            i += 1;
            continue;
        };

        // Out-of-line arm2: `<cmp rx, b2>; ble/bge else_lbl`.
        let a2 = arm2_pos + 1;
        let s2: Vec<&str> = lines[a2..n.min(a2 + 3)]
            .iter()
            .map(String::as_str)
            .collect();
        let Some((rx2, b2, n2)) = parse_cmp_const(&s2) else {
            i += 1;
            continue;
        };
        let exp_br2 = if br1_mn == "bge" { "ble" } else { "bge" };
        if rx2 != rx || a2 + n2 >= n {
            i += 1;
            continue;
        }
        let Some((br2_mn, else_lbl)) = split_insn(&lines[a2 + n2]) else {
            i += 1;
            continue;
        };
        if br2_mn != exp_br2 && !(br1_mn == "bge" && b1 >= 0 && br2_mn == "bls") {
            i += 1;
            continue;
        }
        let (lo, hi) = if br1_mn == "bge" { (b1, b2) } else { (b2, b1) };
        let Some((sat_mn, sat_w)) = sat_bounds(lo, hi) else {
            i += 1;
            continue;
        };
        let mut a2b = a2 + n2 + 1;
        if a2b < n
            && let Some(lbl) = lines[a2b].trim().strip_suffix(':')
            && !lbl.contains(' ')
            && ref_counts.get(lbl).copied().unwrap_or(0) == 0
        {
            a2b += 1;
        }
        let s2a: Vec<&str> = lines[a2b..n.min(a2b + 3)]
            .iter()
            .map(String::as_str)
            .collect();
        let Some((rd2, v2, na2)) = parse_arm_assign(&s2a) else {
            i += 1;
            continue;
        };
        if rd2 != rd1 || !bound_eq(v2, b2) {
            i += 1;
            continue;
        }
        let a2b_term = a2b + na2;
        if a2b_term >= n || split_insn(&lines[a2b_term]) != Some(("b", join_lbl.as_str())) {
            i += 1;
            continue;
        }
        let a2_dead_end = a2b_term + 1;

        // Check `else_lbl`: either `else_lbl == join_lbl && rd1 == rx`, or single-ref block `mov rd1, rx; b join_lbl`.
        let mut else_dead_range: Option<(usize, usize)> = None;
        let else_ok = if else_lbl == join_lbl {
            rd1 == rx
        } else if ref_counts.get(else_lbl).copied().unwrap_or(0) == 1
            && let Some(&epos) = label_pos.get(else_lbl)
            && !dead[epos]
        {
            let eb = epos + 1;
            if rd1 == rx && eb < n && split_insn(&lines[eb]) == Some(("b", join_lbl.as_str())) {
                else_dead_range = Some((epos, eb + 1));
                true
            } else if eb + 1 < n
                && parse_mov_rr(&lines[eb]) == Some((rd1.as_str(), rx.as_str()))
                && split_insn(&lines[eb + 1]) == Some(("b", join_lbl.as_str()))
            {
                else_dead_range = Some((epos, eb + 2));
                true
            } else {
                false
            }
        } else {
            false
        };
        if !else_ok {
            i += 1;
            continue;
        }

        // Emit single-cycle `ssat`/`usat` and mark replaced + out-of-line blocks dead!
        lines[i] = format!("    {sat_mn} {rd1}, #{sat_w}, {rx}");
        for d in &mut dead[i + 1..a1_end] {
            *d = true;
        }
        for d in &mut dead[arm2_pos..a2_dead_end] {
            *d = true;
        }
        if let Some((es, ee)) = else_dead_range {
            for d in &mut dead[es..ee] {
                *d = true;
            }
        }
        i = a1_end;
    }

    let mut out = String::with_capacity(asm.len());
    for (idx, l) in lines.into_iter().enumerate() {
        if !dead[idx] && !l.is_empty() {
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
    fn issue502_reg_dead_after_looks_through_ite() {
        let mk = |v: &[&str]| {
            v.iter()
                .map(|s| format!("    {s}"))
                .collect::<Vec<String>>()
        };
        let l = mk(&[
            "smulwb r2, r2, r12",
            "add r3, r2, r3",
            "cmp r8, r6",
            "ite lo",
            "movlo r3, #1",
            "movhs r3, #0",
            "add r2, r7, r1",
        ]);
        assert!(crate::peephole_dsp::is_reg_dead_after(&l, 1, "r2", "r3"));
        assert!(crate::peephole_dsp::is_reg_dead_after(&l, 2, "r3", "r9")); // both ite arms write r3
        let l2 = mk(&[
            "add r3, r2, r3",
            "ite lo",
            "movlo r3, r2",
            "movhs r3, #0",
            "add r2, r7, r1",
        ]);
        assert!(!crate::peephole_dsp::is_reg_dead_after(&l2, 0, "r2", "r3")); // predicated read
    }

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

    #[test]
    fn issue373_collapses_fallthrough_out_of_line_31bit_ssat_clamp() {
        let asm = "\
// fn svf_clamp [r9_vals: 0..0]
svf_clamp:
__bb5:
    cmp r7, #3221225472
    bge __bb9
__bb8:
    mov r0, #3221225472
    mov r4, r0
    b __bb12
__bb12:
    add r4, r4, #1
    bx lr
__bb9:
    movw r1, #0xFFFF
    movt r1, #0x3FFF
    cmp r7, r1
    ble __bb11
__bb10:
    movw r0, #0xFFFF
    movt r0, #0x3FFF
    mov r4, r0
    b __bb12
__bb11:
    mov r4, r7
    b __bb12
";
        let out = crate::peephole::peephole_arm(asm);
        assert!(
            out.contains("    ssat r4, #31, r7\n"),
            "issue #373: expected single-cycle ssat r4, #31, r7:\n{out}"
        );
        assert!(
            !out.contains("__bb9:") && !out.contains("__bb10:") && !out.contains("__bb11:"),
            "issue #373: out-of-line clamp blocks should be removed:\n{out}"
        );
    }

    #[test]
    fn issue374_and_376_post_dsp_cleanups() {
        let asm = "\
// fn mix_and_reverb [r9_vals: 0..0]
mix_and_reverb:
    mov r0, r2
    ssat r3, #16, r0
    add r8, r4, #256
    ldr r11, [r8, #0]
    sxth r3, r3
    add r3, r11, r3
    str r3, [r8, #0]
    ldrsh r3, [r6, #0]
    lsl r5, r3, #3
    asr r5, r5, #7
    lsl r1, r4, #1
    add r3, r10, r1
    lsl r1, r4, #1
    add r2, r11, r1
    movs r0, #0
    bx lr
";
        let out = post_dsp_cleanups(asm);
        assert!(
            out.contains("    ssat r3, #16, r2\n"),
            "issue #374: expected mov+ssat folded:\n{out}"
        );
        assert!(
            !out.contains("sxth r3, r3"),
            "issue #374: expected redundant sxth after ssat #16 elided:\n{out}"
        );
        assert!(
            out.contains("    ldr r11, [r4, #256]\n")
                && out.contains("    str r3, [r4, #256]\n")
                && !out.contains("add r8, r4, #256"),
            "issue #374: expected add r8, r4, #256 folded into [r4, #256]:\n{out}"
        );
        assert!(
            out.contains("    asr r5, r3, #4\n") && !out.contains("lsl r5, r3, #3"),
            "issue #376: expected (ldrsh<<3)>>7 folded to asr #4:\n{out}"
        );
        assert_eq!(
            out.matches("lsl r1, r4, #1").count(),
            1,
            "issue #376: expected duplicate lsl r1, r4, #1 CSE'd:\n{out}"
        );
    }

    #[test]
    fn issue378_and_379_dce_multi_bb_add_r8_and_promote_filt_spill_to_r8() {
        let asm = "\
// fn render_voice_mix [r9_vals: 300..360]
render_voice_mix:
    push {r4, r7, r8, r11, lr}
__bb15:
    str r3, [r9, #324]
    smulwb r2, r7, r3
    ssat r3, #16, r2
    ldr r2, [r9, #324]
    add r8, r4, #256
    ldr r11, [r8, #0]
    add r3, r11, r3
    str r3, [r8, #0]
    b __bb20
__bb19:
    str r3, [r9, #324]
    smulwb r2, r7, r3
    ssat r3, #16, r2
    ldr r2, [r9, #324]
    add r8, r4, #384
    ldr r11, [r8, #0]
    add r3, r11, r3
    str r3, [r8, #0]
__bb20:
    pop {r4, r7, r8, r11, pc}
";
        let out = post_dsp_cleanups(asm);
        assert!(
            !out.contains("add r8, r4, #256") && !out.contains("add r8, r4, #384"),
            "issue #378: both dead add r8 instructions should be DCE'd:\n{out}"
        );
        assert!(
            !out.contains("[r9, #324]"),
            "issue #379: filt [r9, #324] spill+reload in bb15 & bb19 should promote to freed r8:\n{out}"
        );
        assert!(
            out.contains("    mov r8, r3\n") && out.contains("    mov r2, r8\n"),
            "issue #379: expected mov r8, r3 / mov r2, r8:\n{out}"
        );
    }

    #[test]
    fn issue380_collapses_u32_add_with_carry_diamond_to_adds_adc_and_assembles() {
        let asm = "\
// fn render_osc_16bit_fast [r9_vals: 0..0]
render_osc_16bit_fast:
    add r8, r6, r10
    cmp r8, r6
    bhs __bb6
__bb5:
    movs r0, #1
    mov r6, r0
__bb7:
    add r3, r7, r11
    add r7, r3, r6
    mov r6, r8
    bx lr
__bb6:
    movs r0, #0
    mov r6, r0
    b __bb7
";
        let out = post_dsp_cleanups(asm);
        assert!(
            out.contains("    adds r6, r6, r10\n    adc r7, r7, r11\n"),
            "issue #380: expected 2-insn adds + adc:\n{out}"
        );
        assert!(
            !out.contains("__bb5:") && !out.contains("__bb6:") && !out.contains("bhs __bb6"),
            "issue #380: diamond blocks should be eliminated:\n{out}"
        );
        // Verify our Thumb-2 assembler encodes `adds` and `adc` cleanly.
        crate::asm::assemble_arm(&out, 0x1000_0000, 0x2008_1000, None, None)
            .expect("adds/adc should assemble cleanly");
    }

    #[test]
    fn issue390_collapses_add_with_carry_when_inc_lo_and_inc_hi_loaded_from_r9() {
        let asm = "\
// fn render_osc_16bit_fast [r9_vals: 300..380]
render_osc_16bit_fast:
    ldr r1, [r9, #356]
    add r8, r6, r1
    cmp r8, r6
    bhs __bb6
__bb5:
    movs r0, #1
    mov r6, r0
__bb7:
    ldr r1, [r9, #360]
    add r3, r7, r1
    add r7, r3, r6
    mov r6, r8
    bx lr
__bb6:
    movs r0, #0
    mov r6, r0
    b __bb7
";
        let out = post_dsp_cleanups(asm);
        assert!(
            out.contains("    ldr r1, [r9, #356]\n    adds r6, r6, r1\n    ldr r1, [r9, #360]\n    adc r7, r7, r1\n"),
            "issue #390: expected adds + ldr [r9, #360] + adc:\n{out}"
        );
        assert!(
            !out.contains("__bb5:") && !out.contains("__bb6:"),
            "issue #390: diamond blocks should be removed:\n{out}"
        );
    }
}
