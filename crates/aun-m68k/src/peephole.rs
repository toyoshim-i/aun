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
    for _pass in 0..2 {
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

            // 5. Immediate store-to-reload cleanup on non-volatile `a5`-relative `.bss`/RAM:
            //    `move.{s} r1, d16(a5)` followed by `move.{s} d16(a5), r2` (or `movea.l`).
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

fn parse_two_op<'a>(trimmed: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let rest = trimmed.strip_prefix(prefix)?;
    let (lhs, rhs) = rest.split_once(',')?;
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

#[cfg(test)]
mod tests {
    use super::optimize_asm;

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
}
