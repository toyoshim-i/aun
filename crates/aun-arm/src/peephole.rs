//! Lightweight ARM32 Thumb-2 assembly peephole optimizer (#267, #275).

fn is_low_arm_reg(reg: &str) -> bool {
    matches!(reg, "r0" | "r1" | "r2" | "r3" | "r4" | "r5" | "r6" | "r7")
}

/// Lightweight peephole optimizer (#267, #275):
/// - Drops self-moves (`mov rA, rA`).
/// - Drops back-to-back ping-pong moves (`mov rB, rA` immediately followed by `mov rA, rB`).
/// - Eliminates redundant immediate store-to-reload on Uchiguri frame slots (`[r9, #off]`).
pub(crate) fn peephole_arm(asm: &str) -> String {
    fn parse_mov(line: &str) -> Option<(&str, &str)> {
        let t = line.trim();
        let rest = t.strip_prefix("mov ")?;
        let (dst, src) = rest.split_once(',')?;
        let dst = dst.trim();
        let src = src.trim();
        if dst.starts_with('r') && src.starts_with('r') && !src.starts_with('#') {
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
            "str" | "strb" | "strh" | "ldr" | "ldrb" | "ldrh" | "ldrsb" | "ldrsh"
        ) {
            return None;
        }
        let (reg, addr) = rest.split_once(',')?;
        let reg = reg.trim();
        let addr = addr.trim();
        if addr.starts_with("[r9, #") && addr.ends_with(']') {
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
                    ("str", "ldr") => {
                        if sreg == reg {
                            Some(None)
                        } else {
                            Some(Some(format!("    mov {reg}, {sreg}")))
                        }
                    }
                    ("strb", "ldrb") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    uxtb {reg}, {sreg}")))
                    }
                    ("strb", "ldrsb") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    sxtb {reg}, {sreg}")))
                    }
                    ("strh", "ldrh") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    uxth {reg}, {sreg}")))
                    }
                    ("strh", "ldrsh") if is_low_arm_reg(sreg) && is_low_arm_reg(reg) => {
                        Some(Some(format!("    sxth {reg}, {sreg}")))
                    }
                    _ => None,
                };
                if let Some(repl) = folded {
                    if reg == sreg {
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
