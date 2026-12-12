//! Final AC79 load/multiply spacing, after parallel packing and inline asm expansion.
use super::line_mentions_reg;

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

pub(super) fn enforce(asm: &str) -> String {
    let mut out = String::with_capacity(asm.len());
    let mut gap = 0usize;
    let mut pending = None;
    for line in asm.lines() {
        if let Some(t) = instruction(line) {
            if let Some((hi, lo)) = pending {
                if consumes(t, hi, lo) {
                    pending = None;
                } else if load(t) || product(t).is_some() {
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
    for (i, line) in asm.lines().enumerate() {
        let Some(t) = instruction(line) else { continue };
        if let Some((hi, lo)) = pending
            && consumes(t, hi, lo)
        {
            pending = None;
        }
        if (product(t).is_some() && (previous.contains(&true) || load(t)))
            || (pending.is_some() && load(t))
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
