//! Post-codegen peephole optimizer for `pi32v2` assembly listings.

/// Runs conservative line-level peephole passes on `pi32v2` assembly:
/// 1. Removes self-moves (`rX = rX`).
/// 2. Removes unconditional `goto .L` immediately followed by `.L:`.
pub fn peephole_pi32v2(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out: Vec<&str> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();

        // 1. Self-move: `rN = rN`
        if let Some((lhs, rhs)) = trimmed.split_once(" = ")
            && is_gpr(lhs.trim())
            && lhs.trim() == rhs.trim()
        {
            i += 1;
            continue;
        }

        // 2. Fallthrough branch: `goto .L` immediately before `.L:`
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

        out.push(lines[i]);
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
