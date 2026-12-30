//! Strictly local Motorola 68000 encoding peephole pass.
//!
//! Runs per function in parallel via `aun_ir::lir_opt::run_parallel_text_peephole`
//! (preserving canonical ordering and `--jobs` determinism). Performs only 1-2 instruction
//! ISA-encoding cleanups with no CFG reconstruction and strict 68000 CCR/volatile preservation.

/// Runs strictly local M68k peephole cleanups over an emitted assembly listing.
pub(crate) fn optimize_asm(asm: &str) -> String {
    aun_ir::lir_opt::run_parallel_text_peephole("m68k.peephole", asm, is_fn_boundary, opt_chunk)
}

fn is_fn_boundary(line: &str) -> bool {
    let t = line.trim();
    if !t.ends_with(':') || t.starts_with(';') {
        return false;
    }
    let lbl = &t[..t.len() - 1];
    lbl == "__aun_start"
        || lbl == "__aun_halt"
        || lbl == "__aun_text_end"
        || lbl == "__aun_data_base"
        || lbl.starts_with("__aun_irq")
        || lbl.starts_with("__aun_mul")
        || lbl.starts_with("__aun_udiv")
        || lbl.starts_with("__aun_sdiv")
        || lbl.starts_with("__ind_")
        || (lbl.starts_with("__fn_") && !lbl.contains("_bb"))
}

fn opt_chunk(chunk: &str) -> String {
    let first = chunk.lines().next().map(str::trim).unwrap_or("");
    if first == "__aun_text_end:" || first == "__aun_data_base:" {
        return chunk.to_string();
    }
    let mut lines: Vec<String> = chunk.lines().map(ToString::to_string).collect();
    for _pass in 0..3 {
        let mut changed = false;
        let mut out: Vec<String> = Vec::with_capacity(lines.len());
        let mut i = 0usize;
        while i < lines.len() {
            let trimmed = lines[i].trim();

            // 1. Eliminate self `movea.l aN, aN` (never affects CCR).
            if let Some((src, dst)) = parse_two_op(trimmed, "movea.l ")
                && src == dst
                && is_areg(src)
            {
                changed = true;
                i += 1;
                continue;
            }

            // 1b. Replace `clr.l dN` (6 cyc) with `moveq #0, dN` (4 cyc, identical CCR) (#996).
            if let Some(dst) = trimmed.strip_prefix("clr.l ")
                && is_dreg(dst.trim())
            {
                out.push(format!("    moveq #0, {}", dst.trim()));
                changed = true;
                i += 1;
                continue;
            }

            // 1c. Eliminate back-to-back reg-to-reg pingpong `move.{s} dA, dB; move.{s} dB, dA` (#997).
            // Both instructions set identical N/Z/V=0/C=0 flags for width `{s}`.
            if i + 1 < lines.len()
                && let Some((sz, a, b)) = parse_two_op_sized(trimmed, "move")
                && is_dreg(a)
                && is_dreg(b)
                && a != b
                && let Some((nsz, na, nb)) = parse_two_op_sized(lines[i + 1].trim(), "move")
                && nsz == sz
                && na == b
                && nb == a
            {
                out.push(lines[i].clone());
                changed = true;
                i += 2;
                continue;
            }

            // 2. Fold `move.l #imm, dN` -> `moveq #imm, dN` when imm fits signed 8-bit.
            if let Some((src, dst)) = parse_two_op(trimmed, "move.l ")
                && is_dreg(dst)
                && let Some(v8) = parse_imm_i8(src)
            {
                out.push(format!("    moveq #{v8}, {dst}"));
                changed = true;
                i += 1;
                continue;
            }

            // 3. Eliminate fall-through `bra <lbl>` immediately before `<lbl>:`.
            if let Some(target) = trimmed.strip_prefix("bra ")
                && i + 1 < lines.len()
            {
                let next_t = lines[i + 1].trim();
                if next_t
                    .strip_suffix(':')
                    .is_some_and(|lbl| lbl == target.trim())
                {
                    changed = true;
                    i += 1;
                    continue;
                }
            }

            // 3b. Direct tail-call optimization: `bsr <target>; rts` -> `bra <target>` (#1004).
            // Restrict to compiler-emitted function/runtime symbols so hand-written `asm!`
            // tricks that inspect `(sp)` are never rewritten.
            if let Some(target) = trimmed.strip_prefix("bsr ")
                && (target.trim().starts_with("__fn_") || target.trim().starts_with("__aun_"))
                && i + 1 < lines.len()
                && lines[i + 1].trim() == "rts"
            {
                out.push(format!("    bra {}", target.trim()));
                changed = true;
                i += 2;
                continue;
            }

            // 4. Eliminate dead `moveq #0, dN` immediately overwritten by `moveq #k, dN` or
            //    `move.l src, dN` (when `src` does not reference `dN`).
            if let Some((src, dst)) = parse_two_op(trimmed, "moveq ")
                && src == "#0"
                && is_dreg(dst)
                && i + 1 < lines.len()
            {
                let next_t = lines[i + 1].trim();
                let overwrites_full = parse_two_op(next_t, "moveq ")
                    .is_some_and(|(_, nd)| nd == dst)
                    || parse_two_op(next_t, "move.l ")
                        .is_some_and(|(ns, nd)| nd == dst && !ns.contains(dst));
                if overwrites_full {
                    changed = true;
                    i += 1;
                    continue;
                }
            }

            // 5. Immediate store-to-reload cleanup on non-volatile `a5`-relative `.bss`/RAM (#999):
            //    (a) `move.{s} r1, d16(a5)` followed by `move.{s} d16(a5), r2` (or `movea.l`).
            //    (b) `move.{s} #imm, d16(a5)` followed by `move.{s} d16(a5), r2` (or `movea.l`).
            //    (c) `move.{s} mem_src, d16(a5)` followed by `move.{s} d16(a5), dN` -> load `dN`
            //        directly from `mem_src` then store `dN` to `d16(a5)` (saves 1 memory read).
            if let Some((sz, r1, ea)) = parse_move_reg_to_a5(trimmed)
                && i + 1 < lines.len()
            {
                let next_t = lines[i + 1].trim();
                if let Some((nsz, nea, r2)) = parse_move_a5_to_reg(next_t)
                    && nsz == sz
                    && nea == ea
                {
                    if r1 == r2 {
                        // Store already set identical N/Z flags for dN (or no flags for movea.l).
                        out.push(lines[i].clone());
                        changed = true;
                        i += 2;
                        continue;
                    }
                    if is_areg(r2) && sz == "l" && r2 != "a5" {
                        out.push(lines[i].clone());
                        out.push(format!("    movea.l {r1}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    if is_dreg(r2) && !(sz == "b" && is_areg(r1)) {
                        out.push(lines[i].clone());
                        out.push(format!("    move.{sz} {r1}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                }
            }
            if i + 1 < lines.len()
                && let Some((sz, src, ea)) = parse_two_op_sized(trimmed, "move")
                && is_a5_ea(ea)
                && let Some((nsz, nea, r2)) = parse_move_a5_to_reg(lines[i + 1].trim())
                && nsz == sz
                && nea == ea
            {
                if src.starts_with('#') {
                    if is_areg(r2) && sz == "l" && r2 != "a5" {
                        out.push(lines[i].clone());
                        out.push(format!("    movea.l {src}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    if is_dreg(r2) {
                        out.push(lines[i].clone());
                        out.push(format!("    move.{sz} {src}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                } else if is_dreg(r2)
                    && !is_dreg(src)
                    && !is_areg(src)
                    && !src.contains(r2)
                    && !src.ends_with(")+")
                    && !src.starts_with("-(")
                {
                    out.push(format!("    move.{sz} {src}, {r2}"));
                    out.push(format!("    move.{sz} {r2}, {ea}"));
                    changed = true;
                    i += 2;
                    continue;
                }
            }

            // 6. Elide redundant `tst.{b,w,l} <op>` immediately after an instruction that
            //    already established the required 68000 condition codes for `<op>` at the same
            //    width (#992).
            if i + 1 < lines.len()
                && let Some((tst_sz, tst_op)) = parse_tst(lines[i + 1].trim())
            {
                let elide = match ccr_effect_for_tst(trimmed, tst_sz, tst_op) {
                    CcrTstMatch::None => false,
                    CcrTstMatch::FullMatch => true,
                    CcrTstMatch::NzOnly => {
                        let c1 = lines.get(i + 2).map(|s| s.trim()).unwrap_or("");
                        let c2 = lines.get(i + 3).map(|s| s.trim()).unwrap_or("");
                        is_nz_only_consumer(c1, c2)
                    }
                };
                if elide {
                    out.push(lines[i].clone());
                    changed = true;
                    i += 2;
                    continue;
                }
            }

            out.push(lines[i].clone());
            i += 1;
        }
        lines = out;
        if !changed {
            break;
        }
    }
    let mut res = lines.join("\n");
    if chunk.ends_with('\n') {
        res.push('\n');
    }
    res
}

fn split_operands(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    let mut sep = None;
    for (i, c) in s.bytes().enumerate() {
        match c {
            b'(' => depth += 1,
            b')' => depth = depth.checked_sub(1)?,
            b',' if depth == 0 => {
                if sep.replace(i).is_some() {
                    return None;
                }
            }
            _ => {}
        }
    }
    let i = sep?;
    (depth == 0).then(|| (&s[..i], &s[i + 1..]))
}

fn parse_two_op<'a>(trimmed: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let rest = trimmed.strip_prefix(prefix)?;
    let (lhs, rhs) = split_operands(rest)?;
    Some((lhs.trim(), rhs.trim()))
}

fn is_dreg(s: &str) -> bool {
    matches!(s, "d0" | "d1" | "d2" | "d3" | "d4" | "d5" | "d6" | "d7")
}

fn is_areg(s: &str) -> bool {
    matches!(s, "a0" | "a1" | "a2" | "a3" | "a4" | "a5" | "a6")
}

fn is_a5_ea(s: &str) -> bool {
    if s == "(a5)" {
        return true;
    }
    let Some(disp) = s.strip_suffix("(a5)") else {
        return false;
    };
    !disp.is_empty() && disp.parse::<i16>().is_ok()
}

fn parse_move_reg_to_a5(trimmed: &str) -> Option<(&'static str, &str, &str)> {
    for (pref, sz) in [("move.b ", "b"), ("move.w ", "w"), ("move.l ", "l")] {
        if let Some((src, dst)) = parse_two_op(trimmed, pref)
            && (is_dreg(src) || (is_areg(src) && src != "a5"))
            && is_a5_ea(dst)
        {
            return Some((sz, src, dst));
        }
    }
    None
}

fn parse_move_a5_to_reg(trimmed: &str) -> Option<(&'static str, &str, &str)> {
    if let Some((src, dst)) = parse_two_op(trimmed, "movea.l ")
        && is_a5_ea(src)
        && is_areg(dst)
        && dst != "a5"
    {
        return Some(("l", src, dst));
    }
    for (pref, sz) in [("move.b ", "b"), ("move.w ", "w"), ("move.l ", "l")] {
        if let Some((src, dst)) = parse_two_op(trimmed, pref)
            && is_a5_ea(src)
            && is_dreg(dst)
        {
            return Some((sz, src, dst));
        }
    }
    None
}

fn parse_imm_i8(s: &str) -> Option<i8> {
    let rest = s.strip_prefix('#')?;
    let v: u32 = if let Some(hex) = rest.strip_prefix('$') {
        u32::from_str_radix(hex, 16).ok()?
    } else if let Ok(signed) = rest.parse::<i32>() {
        signed as u32
    } else {
        return None;
    };
    let s32 = v as i32;
    i8::try_from(s32).ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CcrTstMatch {
    None,
    /// Previous instruction sets identical `N`, `Z`, `V = 0`, `C = 0` for `(tst_sz, tst_op)`.
    FullMatch,
    /// Previous instruction sets identical `N` and `Z`, but may leave `V` or `C` non-zero.
    NzOnly,
}

fn parse_tst(trimmed: &str) -> Option<(&'static str, &str)> {
    for (pref, sz) in [("tst.b ", "b"), ("tst.w ", "w"), ("tst.l ", "l")] {
        if let Some(op) = trimmed.strip_prefix(pref) {
            let op = op.trim();
            if is_dreg(op) || is_a5_ea(op) {
                return Some((sz, op));
            }
        }
    }
    None
}

fn parse_one_op_sized<'a>(trimmed: &'a str, base: &str) -> Option<(&'static str, &'a str)> {
    let rest = trimmed.strip_prefix(base)?;
    for (pref, sz) in [(".b ", "b"), (".w ", "w"), (".l ", "l")] {
        if let Some(op) = rest.strip_prefix(pref) {
            return Some((sz, op.trim()));
        }
    }
    None
}

fn parse_two_op_sized<'a>(
    trimmed: &'a str,
    base: &str,
) -> Option<(&'static str, &'a str, &'a str)> {
    let rest = trimmed.strip_prefix(base)?;
    for (pref, sz) in [(".b ", "b"), (".w ", "w"), (".l ", "l")] {
        if let Some(ops) = rest.strip_prefix(pref)
            && let Some((lhs, rhs)) = split_operands(ops)
        {
            return Some((sz, lhs.trim(), rhs.trim()));
        }
    }
    None
}

/// Classifies how a 68000 instruction sets CCR relative to an immediately following
/// `tst.{tst_sz} {tst_op}`. Address-register destinations (`movea`/`adda`/`suba`/`addq An`/
/// `subq An`) never affect CCR on Motorola 68000 and always return `CcrTstMatch::None`.
fn ccr_effect_for_tst(prev: &str, tst_sz: &str, tst_op: &str) -> CcrTstMatch {
    // `move.{sz} src, dst` (excluding `movea` and SR/CCR/USP): sets N/Z at width `sz`, V=0, C=0.
    if let Some((sz, src, dst)) = parse_two_op_sized(prev, "move")
        && sz == tst_sz
        && !is_areg(dst)
        && !matches!(dst, "sr" | "ccr" | "usp")
        && !matches!(src, "sr" | "ccr" | "usp")
        && (dst == tst_op || (src == tst_op && is_dreg(tst_op)))
    {
        return CcrTstMatch::FullMatch;
    }

    // `moveq #imm, dN`: sign-extends 8-bit imm to 32-bit, setting N/Z identically for b/w/l, V=0, C=0.
    if let Some((_, dst)) = parse_two_op(prev, "moveq ")
        && is_dreg(dst)
        && dst == tst_op
    {
        return CcrTstMatch::FullMatch;
    }

    // Bitwise logical ops: set N/Z at width `sz`, clear V=0, C=0.
    for base in ["andi", "ori", "eori", "and", "or", "eor"] {
        if let Some((sz, _, dst)) = parse_two_op_sized(prev, base)
            && sz == tst_sz
            && dst == tst_op
            && (is_dreg(dst) || is_a5_ea(dst))
        {
            return CcrTstMatch::FullMatch;
        }
    }

    // `not.{sz} dst`: sets N/Z at width `sz`, clears V=0, C=0.
    if let Some((sz, dst)) = parse_one_op_sized(prev, "not")
        && sz == tst_sz
        && dst == tst_op
        && (is_dreg(dst) || is_a5_ea(dst))
    {
        return CcrTstMatch::FullMatch;
    }

    // `clr.{sz} dst`: sets N=0, Z=1, V=0, C=0 (wider `clr` on `Dn` also covers narrower `tst`).
    if let Some((sz, dst)) = parse_one_op_sized(prev, "clr")
        && dst == tst_op
        && (sz == tst_sz || (is_dreg(dst) && (sz == "l" || (sz == "w" && tst_sz == "b"))))
    {
        return CcrTstMatch::FullMatch;
    }

    // `ext.w dN` / `ext.l dN` / `swap dN`: set N/Z, clear V=0, C=0.
    if let Some((sz, dst)) = parse_one_op_sized(prev, "ext")
        && sz == tst_sz
        && dst == tst_op
        && is_dreg(dst)
    {
        return CcrTstMatch::FullMatch;
    }
    if let Some(dst) = prev.strip_prefix("swap ")
        && tst_sz == "l"
        && dst.trim() == tst_op
        && is_dreg(tst_op)
    {
        return CcrTstMatch::FullMatch;
    }

    // `mulu.w` / `muls.w <ea>, dN`: 32-bit product in `dN`, sets N/Z (.l), clears V=0, C=0.
    for pref in ["mulu.w ", "muls.w "] {
        if let Some((_, dst)) = parse_two_op(prev, pref)
            && tst_sz == "l"
            && dst == tst_op
            && is_dreg(dst)
        {
            return CcrTstMatch::FullMatch;
        }
    }

    // Arithmetic / shift ops into `Dn` (never `An`): set N/Z at width `sz`, but may set V or C.
    for base in [
        "add", "addi", "addq", "sub", "subi", "subq", "lsl", "lsr", "asr",
    ] {
        if let Some((sz, _, dst)) = parse_two_op_sized(prev, base)
            && sz == tst_sz
            && dst == tst_op
            && is_dreg(dst)
        {
            return CcrTstMatch::NzOnly;
        }
    }
    if let Some((sz, dst)) = parse_one_op_sized(prev, "neg")
        && sz == tst_sz
        && dst == tst_op
        && is_dreg(dst)
    {
        return CcrTstMatch::NzOnly;
    }

    CcrTstMatch::None
}

fn is_nz_only_consumer(next1: &str, next2: &str) -> bool {
    let mnem1 = next1.split_whitespace().next().unwrap_or("");
    let base1 = mnem1.split('.').next().unwrap_or("");
    if matches!(base1, "beq" | "bne" | "bmi" | "bpl") {
        // Ensure the fall-through instruction does not also inspect V/C from the old CCR.
        let mnem2 = next2.split_whitespace().next().unwrap_or("");
        let base2 = mnem2.split('.').next().unwrap_or("");
        let next2_reads_ccr = matches!(
            base2,
            "bhi"
                | "bls"
                | "bcc"
                | "bhs"
                | "bcs"
                | "blo"
                | "bvc"
                | "bvs"
                | "bge"
                | "blt"
                | "bgt"
                | "ble"
                | "shi"
                | "sls"
                | "scc"
                | "shs"
                | "scs"
                | "slo"
                | "svc"
                | "svs"
                | "sge"
                | "slt"
                | "sgt"
                | "sle"
                | "addx"
                | "subx"
                | "negx"
                | "abcd"
                | "sbcd"
                | "roxl"
                | "roxr"
        );
        return !next2_reads_ccr;
    }
    if matches!(base1, "seq" | "sne" | "smi" | "spl") {
        // Scc does not modify CCR; require the next instruction to immediately clobber CCR
        // (e.g. `seq d0; neg.b d0` from branchless bool materialization).
        return next2.starts_with("neg.b ");
    }
    false
}

#[cfg(test)]
mod tests {
    use super::optimize_asm;
    #[test]
    fn indexed_operands_keep_internal_commas() {
        assert_eq!(
            super::parse_two_op("move.l 0(a3, d2.l), 4(a1,d0.w)", "move.l "),
            Some(("0(a3, d2.l)", "4(a1,d0.w)"))
        );
        assert!(!optimize_asm("    move.b 0(a3, d2.l), d5\n    tst.b d5\n").contains("tst.b"));
        assert!(optimize_asm("    moveq #0, d2\n    move.l 0(a3, d2.l), d2\n").contains("moveq"));
    }

    #[test]
    fn folds_local_m68k_peephole_patterns_safely() {
        let asm = "\
__fn_demo:
    movea.l a2, a2
    move.l #$00000005, d0
    move.l #$FFFFFFF0, d1
    moveq #0, d2
    move.l d0, d2
    move.l d2, -4(a5)
    move.l -4(a5), d2
    move.l d2, -8(a5)
    move.l -8(a5), d3
    move.l d2, -12(a5)
    movea.l -12(a5), a0
    bra __fn_demo_bb1
__fn_demo_bb1:
    rts
";
        let got = optimize_asm(asm);
        assert!(!got.contains("movea.l a2, a2"));
        assert!(got.contains("moveq #5, d0"));
        assert!(got.contains("moveq #-16, d1"));
        assert!(!got.contains("moveq #0, d2"));
        assert!(!got.contains("move.l -4(a5), d2"));
        assert!(got.contains("move.l d2, d3"));
        assert!(got.contains("movea.l d2, a0"));
        assert!(!got.contains("bra __fn_demo_bb1"));
    }

    #[test]
    fn elides_redundant_tst_with_strict_68000_ccr_rules() {
        let asm = "\
__fn_tst_cases:
    move.b -32697(a5), d0
    tst.b d0
    bne __fn_tst_cases_bb1
    andi.b #$00000080, d2
    tst.b d2
    bne __fn_tst_cases_bb2
    move.w d1, -4(a5)
    tst.w d1
    blt __fn_tst_cases_bb1
    addq.b #1, d0
    tst.b d0
    bne __fn_tst_cases_bb2
    add.b d1, d0
    tst.b d0
    blt __fn_tst_cases_bb1
    move.b -32697(a5), d0
    tst.w d0
    bne __fn_tst_cases_bb1
    movea.l -8(a5), a0
    tst.l d0
    bne __fn_tst_cases_bb1
    adda.l #4, a0
    tst.l d0
    beq __fn_tst_cases_bb1
    addq.l #1, a0
    tst.l d0
    bne __fn_tst_cases_bb1
__fn_tst_cases_bb1:
__fn_tst_cases_bb2:
    rts
";
        let got = optimize_asm(asm);
        // Eliminated: after move.b -> d0, andi.b -> d2, move.w d1 -> -4(a5), addq.b -> d0 + bne.
        assert!(
            !got.contains("tst.b d2"),
            "andi.b + tst.b d2 should elide:\n{got}"
        );
        assert!(
            !got.contains("tst.w d1"),
            "move.w + tst.w d1 should elide:\n{got}"
        );
        // Preserved: add.b + tst.b d0 + blt (V flag matters!), width mismatch move.b + tst.w d0,
        // and non-flag-setting movea/adda/addq An before tst.l d0.
        assert_eq!(
            got.matches("tst.b d0").count(),
            1,
            "only add.b + tst.b d0 + blt must remain:\n{got}"
        );
        assert!(
            got.contains("tst.w d0"),
            "mismatched move.b + tst.w d0 must remain:\n{got}"
        );
        assert_eq!(
            got.matches("tst.l d0").count(),
            3,
            "tst.l d0 after movea/adda/addq An must remain:\n{got}"
        );
    }

    #[test]
    fn folds_clr_l_pingpong_a5_reloads_and_tail_call_safely() {
        let asm = "\
__fn_peephole_opts:
    clr.l d0
    clr.w d1
    clr.l (a0)
    move.w d0, d3
    move.w d3, d0
    move.b d1, d2
    move.w d2, d1
    move.l #$00C00000, -4(a5)
    movea.l -4(a5), a0
    move.w (a1), -8(a5)
    move.w -8(a5), d4
    bsr __fn_callee
    rts
";
        let got = optimize_asm(asm);
        // #996: `clr.l d0` -> `moveq #0, d0`, while `clr.w d1` and `clr.l (a0)` remain.
        assert!(
            got.contains("moveq #0, d0"),
            "expected moveq #0, d0:\n{got}"
        );
        assert!(!got.contains("clr.l d0"), "clr.l d0 should fold:\n{got}");
        assert!(got.contains("clr.w d1"), "clr.w d1 must remain:\n{got}");
        assert!(got.contains("clr.l (a0)"), "clr.l (a0) must remain:\n{got}");
        // #997: same-size pingpong eliminated; mismatched widths preserved.
        assert!(
            !got.contains("move.w d3, d0"),
            "pingpong move.w d3, d0 should elide:\n{got}"
        );
        assert!(
            got.contains("move.w d2, d1"),
            "mismatched move.b/move.w must remain:\n{got}"
        );
        // #999: immediate & mem-src store-to-reload on d16(a5).
        assert!(
            got.contains("movea.l #$00C00000, a0"),
            "expected direct imm load to a0:\n{got}"
        );
        assert!(
            !got.contains("movea.l -4(a5), a0"),
            "redundant -4(a5) reload should fold:\n{got}"
        );
        assert!(
            got.contains("move.w (a1), d4") && got.contains("move.w d4, -8(a5)"),
            "expected mem-src load directly into d4:\n{got}"
        );
        assert!(
            !got.contains("move.w -8(a5), d4"),
            "redundant -8(a5) reload should fold:\n{got}"
        );
        // #1004: `bsr __fn_callee; rts` -> `bra __fn_callee`.
        assert!(
            got.contains("bra __fn_callee") && !got.contains("bsr __fn_callee"),
            "expected tail-call bra __fn_callee:\n{got}"
        );
    }
}
