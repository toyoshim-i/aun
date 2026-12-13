//! Final AC79 load/multiply spacing, after parallel packing and inline asm expansion.
use super::{PackKind, classify_packable, line_mentions_reg, parse_gpr_idx};

fn instruction(line: &str) -> Option<&str> {
    let t = line.split(';').next()?.trim();
    (!t.is_empty() && !t.starts_with('.') && !t.ends_with(':') && t != "}" && !t.ends_with('{'))
        .then_some(t)
}

fn load(t: &str) -> bool {
    t.split('#').any(|slot| {
        slot.split_once('=').is_some_and(|(_, rhs)| {
            let rhs = rhs.trim_start();
            ["[", "h[", "b[", "d["]
                .iter()
                .any(|prefix| rhs.starts_with(prefix))
        })
    })
}

fn product(t: &str) -> Option<(&str, &str)> {
    t.split('#').find_map(|slot| {
        let (lhs, rhs) = slot.split_once('=')?;
        let (hi, lo) = lhs
            .trim()
            .trim_end_matches(['+', '-'])
            .trim()
            .split_once('_')?;
        let reg = |s: &str| {
            s.strip_prefix('r')
                .and_then(|n| n.parse::<u8>().ok())
                .is_some_and(|n| n < 16)
        };
        (reg(hi) && reg(lo) && rhs.contains('*')).then_some((hi, lo))
    })
}

fn consumes(t: &str, hi: &str, lo: &str) -> bool {
    t.split('#').any(|t| {
        let reads = t.split_once('=').map_or(t, |(lhs, rhs)| {
            if lhs.trim_end().ends_with(['+', '-', '>', '<']) || lhs.contains('[') {
                t
            } else {
                rhs
            }
        });
        line_mentions_reg(reads, hi) || line_mentions_reg(reads, lo)
    })
}

// Fill otherwise idle slots by moving a plain load above at most two
// independent ALU instructions. Never cross a packet, label or memory op.
fn schedule(lines: &mut [&str]) {
    for i in 1..lines.len() {
        if product(lines[i]).is_none() {
            continue;
        }
        let mut j = i - 1;
        if matches!(
            classify_packable(lines[j].trim()),
            Some((PackKind::Alu, ..))
        ) && j > 0
        {
            j -= 1;
        }
        let t = lines[j].trim();
        if !load(t) || t.contains(['#', ';']) || t.contains("++") || t.contains("--") {
            continue;
        }
        let Some((dst, addr)) = t.split_once(" = ") else {
            continue;
        };
        let Some(d) = parse_gpr_idx(dst) else {
            continue;
        };
        if !["[", "h[", "b["]
            .iter()
            .any(|prefix| addr.starts_with(prefix))
        {
            continue;
        }
        while j > 0 && i - j <= 2 {
            let Some((PackKind::Alu, reads, writes)) = classify_packable(lines[j - 1].trim())
            else {
                break;
            };
            if (reads | writes) & (1 << d) != 0
                || line_mentions_reg(addr, &format!("r{}", writes.trailing_zeros()))
            {
                break;
            }
            lines.swap(j - 1, j);
            j -= 1;
        }
    }
}

fn overwrites(t: &str, hi: &str, lo: &str) -> bool {
    t.split('#').any(|slot| {
        slot.split_once('=').is_some_and(|(lhs, _)| {
            !lhs.contains('[') && (line_mentions_reg(lhs, hi) || line_mentions_reg(lhs, lo))
        })
    })
}

fn predicate_boundary(line: &str) -> Option<bool> {
    let t = line.split(';').next()?.trim();
    if t.ends_with('{') {
        Some(true)
    } else if t == "}" {
        Some(false)
    } else {
        None
    }
}

pub(super) fn enforce(asm: &str) -> String {
    let mut out = String::with_capacity(asm.len());
    let mut gap = 0usize;
    let mut pending = None;
    let mut lines: Vec<_> = asm.lines().collect();
    schedule(&mut lines);
    let mut skipped = Vec::new();
    for line in lines {
        // A predicated read may never execute. Resolve pending products
        // on their own path and preserve the skipped path's load history.
        if let Some(open) = predicate_boundary(line) {
            if let Some((_, lo)) = pending.take() {
                out.push_str(&format!("\t{lo} = {lo}\n"));
            }
            if open {
                skipped.push(gap);
            } else {
                gap = gap.max(skipped.pop().unwrap_or_default());
            }
        }
        if let Some(t) = instruction(line) {
            if let Some((hi, lo)) = pending {
                if !load(t) && consumes(t, hi, lo) {
                    pending = None;
                } else if load(t) || product(t).is_some() || overwrites(t, hi, lo) {
                    // Force a real read of the product before another load. A nop
                    // after the multiply does not wait for its result on AC79.
                    out.push_str(&format!("\t{lo} = {lo}\n"));
                    gap = gap.saturating_sub(1);
                    pending = None;
                }
            }
            if let Some(pair) = product(t) {
                for _ in 0..gap {
                    out.push_str("\tnop\n");
                }
                gap = 0;
                pending = Some(pair);
            }
            gap = if load(t) { 2 } else { gap.saturating_sub(1) };
        }
        out.push_str(line);
        out.push('\n');
    }
    if !asm.ends_with('\n') {
        out.pop();
    }
    out
}

// Audit the final listing independently of the padding counter. This also
// rejects an unsplittable load and multiply in the same inline asm packet.
pub(crate) fn verify(asm: &str) -> Result<(), String> {
    let mut previous = [false; 2];
    let mut pending = None;
    let mut skipped = Vec::new();
    for (i, line) in asm.lines().enumerate() {
        if let Some(open) = predicate_boundary(line) {
            if pending.is_some() {
                return Err(format!(
                    "AC79 unread wide product at predicate boundary on line {}",
                    i + 1
                ));
            }
            if open {
                skipped.push(previous);
            } else if let Some(before) = skipped.pop() {
                previous[0] |= before[0];
                previous[1] |= before[1];
            }
        }
        let Some(t) = instruction(line) else { continue };
        if let Some((hi, lo)) = pending
            && !load(t)
            && consumes(t, hi, lo)
        {
            pending = None;
        }
        if (product(t).is_some() && (previous.contains(&true) || load(t)))
            || pending
                .is_some_and(|(hi, lo)| load(t) || overwrites(t, hi, lo) || product(t).is_some())
        {
            return Err(format!(
                "AC79 unsafe load near wide multiply at assembly line {}: {t}",
                i + 1
            ));
        }
        if let Some(pair) = product(t) {
            pending = Some(pair);
        }
        previous = [previous[1], load(t)];
    }
    Ok(())
}
