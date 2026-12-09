//! Post-codegen peephole optimizer for `pi32v2` assembly listings.
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Keep this pass strictly local to `pi32v2` encoding
//! cleanups. Put CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

/// Runs conservative line-level peephole passes on `pi32v2` assembly:
/// 1. Removes self-moves (`rX = rX`).
/// 2. Removes back-to-back ping-pong moves (`rA = rB` immediately followed by `rB = rA`).
/// 3. Eliminates immediate 32-bit Uchiguri store-to-reload (`[r15+off] = rA; rB = [r15+off]`).
/// 4. Removes unconditional `goto .L` immediately followed by `.L:`.
pub fn peephole_pi32v2(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut prev_mov: Option<(&str, &str)> = None;
    let mut prev_store: Option<(&str, &str)> = None; // (addr, src_reg)
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();

        // 1. Self-move & 2. Ping-pong move: `rA = rB`
        if let Some((lhs, rhs)) = trimmed.split_once(" = ") {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if is_gpr(lhs) && is_gpr(rhs) {
                if lhs == rhs {
                    i += 1;
                    continue;
                }
                if let Some((pl, pr)) = prev_mov
                    && pl == rhs
                    && pr == lhs
                {
                    i += 1;
                    continue;
                }
                prev_mov = Some((lhs, rhs));
                prev_store = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }
            // 3. Immediate 32-bit Uchiguri store-to-reload: `[r15+off] = rA` -> `rB = [r15+off]`
            if is_uchiguri_word_mem(lhs) && is_gpr(rhs) {
                prev_store = Some((lhs, rhs));
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }
            if is_gpr(lhs)
                && is_uchiguri_word_mem(rhs)
                && let Some((saddr, sreg)) = prev_store
                && saddr == rhs
            {
                if lhs == sreg {
                    prev_store = None;
                    prev_mov = None;
                    i += 1;
                    continue;
                }
                prev_store = None;
                prev_mov = Some((lhs, sreg));
                out.push(format!("\t{lhs} = {sreg}"));
                i += 1;
                continue;
            }
        }

        prev_mov = None;
        prev_store = None;

        // 4. Fallthrough branch: `goto .L` immediately before `.L:`
        if let Some(target) = trimmed.strip_prefix("goto ")
            && i + 1 < lines.len()
        {
            let next = lines[i + 1].trim();
            if let Some(lbl) = next.strip_suffix(':')
                && lbl == target.trim()
            {
                i += 1;
                continue;
            }
        }

        out.push(lines[i].to_string());
        i += 1;
    }
    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

fn is_gpr(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix('r')
        && let Ok(n) = rest.parse::<u8>()
    {
        return n <= 15;
    }
    false
}

fn is_uchiguri_word_mem(s: &str) -> bool {
    s.starts_with("[r15+") && s.ends_with(']')
}
