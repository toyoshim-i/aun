//! Local Thumb-2 dual signed multiply selection (#658). Keep all memory
//! operations intact, including unaligned and volatile halfword accesses.
use super::{is_arm_reg, mentions_reg, parse_3reg, parse_shift_imm};

fn extend<'a>(line: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let (d, s) = line.trim().strip_prefix(prefix)?.split_once(", ")?;
    (is_arm_reg(d) && is_arm_reg(s)).then_some((d, s))
}

fn pair(a: &str, b: &str, x: &str, y: &str) -> bool {
    (a == x && b == y) || (a == y && b == x)
}

// Prove that the most recent definitions are signed halfword loads.
// Stop at the first unfamiliar instruction, writeback or block boundary.
fn signed_load(lines: &[String], r: &str) -> bool {
    for line in lines.iter().rev().take(8) {
        let Some((op, rest)) = line.trim().split_once(' ') else {
            return false;
        };
        let Some((dst, _)) = rest.split_once(',') else {
            return false;
        };
        match op {
            "ldrsh" | "ldrsb" if rest.ends_with(']') => {
                if dst == r {
                    return true;
                }
            }
            "add" | "sub" | "mov" if dst != r => {}
            _ => return false,
        }
    }
    false
}

// Stop at control flow, predication and opaque instructions. In particular,
// MOVT reads the low half of its destination and cannot kill a temporary.
fn dead(lines: &[String], after: usize, r: &str, result: &str) -> bool {
    if r == result {
        return true;
    }
    for line in lines.iter().skip(after + 1).take(12) {
        let Some((mn, ops)) = line.trim().split_once(' ') else {
            return false;
        };
        if mn == "pop" {
            return mentions_reg(ops, r)
                || (mentions_reg(ops, "pc") && matches!(r, "r1" | "r2" | "r3" | "r12"));
        }
        if !matches!(
            mn,
            "mov"
                | "movw"
                | "add"
                | "sub"
                | "mul"
                | "lsl"
                | "lsr"
                | "asr"
                | "ldr"
                | "ldrh"
                | "ldrsh"
                | "ldrb"
                | "ldrsb"
                | "sxth"
                | "uxth"
        ) {
            return false;
        }
        let Some((dst, src)) = ops.split_once(',') else {
            return false;
        };
        if mentions_reg(src, r) {
            return false;
        }
        if dst == r {
            return true;
        }
    }
    false
}

fn select(lines: &[String], i: usize) -> Option<(usize, Vec<String>)> {
    let w = &lines[i..];
    let mut out = Vec::new();
    let bytes = w[0].trim().starts_with("sxtb ");
    let (x, y, p, q, n, mut killed) = if bytes || w[0].trim().starts_with("sxth ") {
        let prefix = if bytes { "sxtb " } else { "sxth " };
        let (l, x) = extend(&w[0], prefix)?;
        let (m, y) = extend(w.get(1)?, prefix)?;
        let (p, a, b) = parse_3reg(w.get(2)?, "mul")?;
        let ("asr", h, u, 16) = parse_shift_imm(w.get(3)?)? else {
            return None;
        };
        let ("asr", k, v, 16) = parse_shift_imm(w.get(if bytes { 5 } else { 4 })?)? else {
            return None;
        };
        let (hi, hj, n) = if bytes {
            let (hi, s) = extend(w.get(4)?, prefix)?;
            let (hj, t) = extend(w.get(6)?, prefix)?;
            if s != h || t != k {
                return None;
            }
            (hi, hj, 8)
        } else {
            (h, k, 6)
        };
        let (q, c, d) = parse_3reg(w.get(n - 1)?, "mul")?;
        if l == m
            || hi == hj
            || hi == k
            || !pair(a, b, l, m)
            || !pair(c, d, hi, hj)
            || !pair(x, y, u, v)
            || [l, m, p].iter().any(|r| [x, y].contains(r))
            || [h, k, hi, hj].contains(&p)
            || h == v
            || hi == v
        {
            return None;
        }
        let (x, y) = if bytes {
            out.push(format!("    sxtb16 {l}, {x}"));
            out.push(format!("    sxtb16 {m}, {y}"));
            (l, m)
        } else {
            (x, y)
        };
        (x, y, p, q, n, vec![l, m, h, k, hi, hj])
    } else {
        let (p, a, b) = parse_3reg(&w[0], "mul")?;
        let (q, c, d) = parse_3reg(w.get(1)?, "mul")?;
        if [c, d].contains(&p) || ![a, b, c, d].iter().all(|r| signed_load(&lines[..i], r)) {
            return None;
        }
        // Pack into the original product temporaries, reading p's input first.
        let (a, b) = if p == b { (b, a) } else { (a, b) };
        if p == b {
            return None;
        }
        out.push(format!("    pkhbt {p}, {a}, {c}, lsl #16"));
        out.push(format!("    pkhbt {q}, {b}, {d}, lsl #16"));
        (p, q, p, q, 2, vec![])
    };
    let (sum, a, b) = parse_3reg(w.get(n)?, "add")?;
    if p == q || !pair(a, b, p, q) {
        return None;
    }
    killed.extend([p, q]);
    let mut len = n + 1;
    let mut result = sum;
    if let Some((dst, l, r)) = w.get(len).and_then(|s| parse_3reg(s, "add"))
        && (l == sum || r == sum)
    {
        let acc = if l == sum { r } else { l };
        if acc != sum && !killed.contains(&acc) && dead(lines, i + len, sum, dst) {
            out.push(format!("    smlad {dst}, {x}, {y}, {acc}"));
            len += 1;
            result = dst;
        }
    }
    if len == n + 1 {
        // Two packs would erase the saving without an accumulator.
        if n == 2 {
            return None;
        }
        out.push(format!("    smuad {sum}, {x}, {y}"));
    }
    if killed.iter().any(|r| !dead(lines, i + len - 1, r, result)) {
        return None;
    }
    Some((len, out))
}

pub(crate) fn fuse(asm: &str) -> String {
    let lines: Vec<_> = asm.lines().map(str::to_owned).collect();
    let mask = crate::codegen::inline_asm::inline_asm_line_mask(&lines);
    let mut out = Vec::new();
    let mut i = 0;
    while i < lines.len() {
        if !mask[i]
            && let Some((n, seq)) = select(&lines, i)
            && !mask[i..i + n].contains(&true)
        {
            out.extend(seq);
            i += n;
        } else {
            out.push(lines[i].clone());
            i += 1;
        }
    }
    out.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn keep_unproven_lanes_and_live_products_scalar() {
        let code = "sxth r3, r4\nsxth r0, r5\nmul r3, r3, r0\nasr r2, r4, #16\nasr r12, r5, #16\nmul r2, r2, r12\nadd r0, r3, r2\npop {r4, r5, pc}\n";
        assert!(fuse(code).contains("smuad "));
        for original in [
            code.replace("asr r12", "lsr r12"),
            code.replace("r5, #16", "r6, #16"),
            code.replace("pop", "mov r0, r2\npop"),
            code.replace("pop", "movt r2, #1\npop"),
            code.replace("asr r2, r4", "asr r5, r4")
                .replace("mul r2, r2", "mul r2, r5"),
        ] {
            assert_eq!(fuse(&original), original);
        }
    }
}
