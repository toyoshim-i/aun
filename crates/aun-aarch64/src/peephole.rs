//! Lightweight AArch64 assembly peephole optimizer (#267, #275).
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Keep this pass strictly local to AArch64 encoding
//! cleanups. Put CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

/// Lightweight peephole optimizer (#267, #275):
/// - Drops self-moves (`mov xA, xA` / `mov wA, wA`).
/// - Drops back-to-back ping-pong moves (`mov A, B` immediately followed by `mov B, A`).
/// - Eliminates redundant immediate store-to-reload on Uchiguri frame slots (`[x19, #off]`).
pub(crate) fn peephole_aarch64(asm: &str) -> String {
    aun_ir::lir_opt::run_parallel_text_peephole_cached(
        "aarch64::peephole",
        asm,
        |line| {
            !line.starts_with(' ')
                && !line.starts_with('\t')
                && !line.starts_with('.')
                && line.trim().ends_with(':')
        },
        peephole_aarch64_chunk,
    )
}

fn peephole_aarch64_chunk(asm: &str) -> String {
    fn parse_mov(line: &str) -> Option<(&str, &str)> {
        let t = line.trim();
        let rest = t.strip_prefix("mov ")?;
        let (dst, src) = rest.split_once(',')?;
        let dst = dst.trim();
        let src = src.trim();
        if (dst.starts_with('x') || dst.starts_with('w'))
            && (src.starts_with('x') || src.starts_with('w'))
            && !src.starts_with('#')
        {
            Some((dst, src))
        } else {
            None
        }
    }

    fn parse_frame_mem(line: &str) -> Option<(&str, &str, &str)> {
        let t = line.trim();
        let (mn, rest) = t.split_once(' ')?;
        if !matches!(
            mn,
            "str" | "strb" | "strh" | "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh" | "ldrsw"
        ) {
            return None;
        }
        let (reg, addr) = rest.split_once(',')?;
        let reg = reg.trim();
        let addr = addr.trim();
        if addr.starts_with("[x19, #") && addr.ends_with(']') {
            Some((mn, reg, addr))
        } else {
            None
        }
    }

    let mut out = String::with_capacity(asm.len());
    let mut prev_mov: Option<(&str, &str)> = None;
    let mut prev_store: Option<(&str, &str, &str)> = None; // (mn, src_reg, addr)
    for line in asm.lines() {
        if let Some((mn, reg, addr)) = parse_frame_mem(line) {
            if matches!(mn, "str" | "strb" | "strh") {
                prev_store = Some((mn, reg, addr));
                prev_mov = None;
                out.push_str(line);
                out.push('\n');
                continue;
            }
            if let Some((smn, sreg, saddr)) = prev_store
                && saddr == addr
            {
                let folded: Option<Option<String>> = match (smn, mn) {
                    ("str", "ldr") if sreg.as_bytes()[0] == reg.as_bytes()[0] => {
                        if sreg == reg {
                            Some(None)
                        } else {
                            Some(Some(format!("    mov {reg}, {sreg}")))
                        }
                    }
                    ("str", "ldrsw") if sreg.starts_with('w') && reg.starts_with('x') => {
                        Some(Some(format!("    sxtw {reg}, {sreg}")))
                    }
                    ("strb", "ldrb") if sreg.starts_with('w') && reg.starts_with('w') => {
                        Some(Some(format!("    uxtb {reg}, {sreg}")))
                    }
                    ("strb", "ldrsb") if sreg.starts_with('w') => {
                        Some(Some(format!("    sxtb {reg}, {sreg}")))
                    }
                    ("strh", "ldrh") if sreg.starts_with('w') && reg.starts_with('w') => {
                        Some(Some(format!("    uxth {reg}, {sreg}")))
                    }
                    ("strh", "ldrsh") if sreg.starts_with('w') => {
                        Some(Some(format!("    sxth {reg}, {sreg}")))
                    }
                    _ => None,
                };
                if let Some(repl) = folded {
                    // If the load overwrites `sreg`, `prev_store` can no longer reference `sreg`.
                    if reg == sreg || (reg.len() > 1 && sreg.len() > 1 && reg[1..] == sreg[1..]) {
                        prev_store = None;
                    }
                    prev_mov = None;
                    if let Some(new_line) = repl {
                        out.push_str(&new_line);
                        out.push('\n');
                    }
                    continue;
                }
            }
            prev_store = None;
            prev_mov = None;
            out.push_str(line);
            out.push('\n');
            continue;
        }

        prev_store = None;
        if let Some((dst, src)) = parse_mov(line) {
            if dst == src {
                continue;
            }
            if let Some((pdst, psrc)) = prev_mov
                && pdst == src
                && psrc == dst
            {
                // `mov pdst, psrc` followed immediately by `mov psrc, pdst`: second is redundant.
                continue;
            }
            prev_mov = Some((dst, src));
        } else {
            prev_mov = None;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}
