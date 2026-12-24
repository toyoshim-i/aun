//! Dead store elimination for function-private SSA temporary offsets (`fn_ssa_offs`) (#445, #451, #539).

use super::{
    is_gpr, line_mentions_reg, parse_r15_imm_subword, parse_r15_imm_subword_rhs,
    parse_r15_imm_word, parse_r15_r14_load, parse_r15_r14_store_width, post_inc_base,
};
use std::collections::{HashMap, HashSet};

/// Deletes stores to function-private SSA temporary offsets (`fn_ssa_offs[fn_name]`) that
/// are never read anywhere in that function. Because SSA temporaries are never address-taken
/// and never read by callees, any unread store to such an offset is 100% dead.
pub(super) fn peephole_dead_ssa_stores(
    asm: &str,
    fn_ssa_offs: &HashMap<String, HashSet<u32>>,
) -> String {
    if fn_ssa_offs.is_empty() {
        return asm.to_string();
    }
    let lines: Vec<&str> = asm.lines().collect();
    let mut drop = vec![false; lines.len()];

    // Partition into top-level function spans.
    let mut fn_spans: Vec<(usize, usize, &str)> = Vec::new();
    let mut cur: Option<(usize, &str)> = None;
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim();
        if !line.starts_with('\t')
            && !line.starts_with(' ')
            && let Some(lbl) = t.strip_suffix(':')
            && !lbl.starts_with('.')
        {
            if let Some((s, name)) = cur {
                fn_spans.push((s, idx, name));
            }
            cur = Some((idx, lbl));
        }
    }
    if let Some((s, name)) = cur {
        fn_spans.push((s, lines.len(), name));
    }

    for &(start, end, fn_name) in &fn_spans {
        let Some(ssa_offs) = fn_ssa_offs.get(fn_name) else {
            continue;
        };
        if ssa_offs.is_empty() {
            continue;
        }

        // Collect all `[r15+off]` byte ranges read anywhere in `[start..end)`.
        let r14_barrier = |t: &str| -> bool {
            t.ends_with(':')
                || t.starts_with("call ")
                || t.starts_with("goto ")
                || t.starts_with("if ")
                || t.starts_with("ifs ")
                || t == "}"
                || t == "rts"
                || t.starts_with("{pc")
                || (t.starts_with("r14 ") && !t.starts_with("r14 = "))
        };
        let r14_dead_after = |drop: &[bool], from: usize| -> bool {
            for k in from..end {
                if drop[k] {
                    continue;
                }
                let t = lines[k].trim();
                if t.is_empty() || t.starts_with(';') {
                    continue;
                }
                if t == "rts"
                    || t.starts_with("{pc")
                    || t.starts_with("goto .L_f")
                    || t.starts_with(".L_f")
                {
                    return true;
                }
                if r14_barrier(t) {
                    return false;
                }
                if let Some((lhs, rhs)) = t.split_once(" = ") {
                    if line_mentions_reg(rhs.trim(), "r14") {
                        return false;
                    }
                    if lhs.trim() == "r14" {
                        return true;
                    }
                    if line_mentions_reg(lhs.trim(), "r14") {
                        return false;
                    }
                    continue;
                }
                if line_mentions_reg(t, "r14") {
                    return false;
                }
            }
            false
        };
        let mut read_offs: HashSet<u32> = HashSet::new();
        let mut r14_imm: Option<u32> = None;
        let mut unknown_r15_read = false;
        for &line in &lines[start..end] {
            let t = line.trim();
            if let Some(imm_s) = t.strip_prefix("r14 = ")
                && let Ok(off) = imm_s.trim().parse::<u32>()
            {
                r14_imm = Some(off);
                continue;
            }
            if r14_barrier(t) {
                r14_imm = None;
                continue;
            }
            if let Some((lhs, rhs)) = t.split_once(" = ") {
                let (lhs, rhs) = (lhs.trim(), rhs.trim());
                if lhs == "r14" || post_inc_base(lhs) == Some(14) || post_inc_base(rhs) == Some(14)
                {
                    r14_imm = None;
                }
                if let Some(off) = parse_r15_imm_word(rhs) {
                    for b in 0..4 {
                        read_offs.insert(off + b);
                    }
                } else if let Some((w, off)) = parse_r15_imm_subword_rhs(rhs) {
                    for b in 0..u32::from(w) {
                        read_offs.insert(off + b);
                    }
                } else if let Some((_, w, _)) = parse_r15_r14_load(t) {
                    if let Some(off) = r14_imm {
                        for b in 0..u32::from(w) {
                            read_offs.insert(off + b);
                        }
                    } else {
                        unknown_r15_read = true;
                    }
                }
                // Note (#445): `rX = r15 + rY` computes addresses of globals/allocas, never
                // function-private SSA scratch slots (`ssa_offs`), so it cannot alias `ssa_offs`.
            }
        }
        if unknown_r15_read {
            continue;
        }

        // Drop stores to any `off` in `ssa_offs` whose byte range is never in `read_offs`,
        // AND perform an intra-BB backward dead-store pass for reused SSA slots overwritten
        // in the same basic block before any intervening read (#451).
        let mut r14_imm: Option<(usize, u32)> = None;
        for idx in start..end {
            let t = lines[idx].trim();
            if let Some(imm_s) = t.strip_prefix("r14 = ")
                && let Ok(off) = imm_s.trim().parse::<u32>()
            {
                r14_imm = Some((idx, off));
                continue;
            }
            if r14_barrier(t) {
                r14_imm = None;
                continue;
            }
            if let Some((lhs, rhs)) = t.split_once(" = ") {
                let (lhs, rhs) = (lhs.trim(), rhs.trim());
                if let Some(off) = parse_r15_imm_word(lhs)
                    && is_gpr(rhs)
                    && ssa_offs.contains(&off)
                    && (0..4).all(|b| !read_offs.contains(&(off + b)))
                {
                    drop[idx] = true;
                    continue;
                }
                if let Some((w, off)) = parse_r15_imm_subword(lhs)
                    && is_gpr(rhs)
                    && ssa_offs.contains(&off)
                    && (0..u32::from(w)).all(|b| !read_offs.contains(&(off + b)))
                {
                    drop[idx] = true;
                    continue;
                }
                if let Some(w) = parse_r15_r14_store_width(lhs)
                    && is_gpr(rhs)
                    && let Some((r14_idx, off)) = r14_imm
                    && ssa_offs.contains(&off)
                    && (0..u32::from(w)).all(|b| !read_offs.contains(&(off + b)))
                {
                    drop[idx] = true;
                    // Only drop the immediately preceding `r14 = off` if `r14` is dead after (#539).
                    if r14_idx + 1 == idx && r14_dead_after(&drop, idx + 1) {
                        drop[r14_idx] = true;
                    }
                    continue;
                }
                if lhs == "r14" || post_inc_base(lhs) == Some(14) || post_inc_base(rhs) == Some(14)
                {
                    r14_imm = None;
                }
            }
        }

        // #451: Intra-BB backward dead-store elimination for reused SSA slots (`ssa_offs`).
        // Precompute `r14_imm_at[idx]` (forward) so backward scan knows `[r15+r14]` offsets.
        let mut r14_at: Vec<Option<(usize, u32)>> = vec![None; end - start];
        let mut cur_r14: Option<(usize, u32)> = None;
        for idx in start..end {
            if drop[idx] {
                continue;
            }
            let t = lines[idx].trim();
            if let Some(imm_s) = t.strip_prefix("r14 = ")
                && let Ok(off) = imm_s.trim().parse::<u32>()
            {
                r14_at[idx - start] = cur_r14;
                cur_r14 = Some((idx, off));
                continue;
            }
            if r14_barrier(t) {
                cur_r14 = None;
                continue;
            }
            r14_at[idx - start] = cur_r14;
            if let Some((lhs, rhs)) = t.split_once(" = ")
                && (lhs.trim() == "r14"
                    || post_inc_base(lhs) == Some(14)
                    || post_inc_base(rhs) == Some(14))
            {
                cur_r14 = None;
            }
        }

        // #476 / #484 / #485 / #512: a byte of an SSA slot that no BB reads before defining
        // it in that same BB is dead on entry to every BB, hence dead at every BB exit
        // (including inside loops). Tracked per byte so a wide read covers narrower slots, and
        // a store inside an `if`/`ifs (..) { .. }` body is not a definite def.
        let mut bb_def: HashSet<(usize, u32)> = HashSet::new();
        let mut read_without_def: HashSet<u32> = HashSet::new();
        let mut unknown_read = false;
        let mut cur_bb_id = 0usize;
        let mut fwd_pred_depth = 0usize;
        for (idx, &line) in lines[start..end].iter().enumerate() {
            let t = line.trim();
            if t.ends_with(':') {
                cur_bb_id += 1;
                fwd_pred_depth = 0;
                continue;
            }
            if (t.starts_with("if ") || t.starts_with("ifs ")) && t.ends_with('{') {
                fwd_pred_depth += 1;
                continue;
            }
            if t == "}" {
                fwd_pred_depth = fwd_pred_depth.saturating_sub(1);
                continue;
            }
            let Some((lhs, rhs)) = t.split_once(" = ") else {
                continue;
            };
            let (lhs, rhs) = (lhs.trim(), rhs.trim());
            let read = if let Some(off) = parse_r15_imm_word(rhs) {
                Some((off, 4))
            } else if let Some((w, off)) = parse_r15_imm_subword_rhs(rhs) {
                Some((off, u32::from(w)))
            } else if let Some((_, w, _)) = parse_r15_r14_load(t) {
                match r14_at[idx] {
                    Some((_, off)) => Some((off, u32::from(w))),
                    None => {
                        unknown_read = true;
                        None
                    }
                }
            } else {
                None
            };
            if let Some((off, w)) = read {
                for b in off..off + w {
                    if !bb_def.contains(&(cur_bb_id, b)) {
                        read_without_def.insert(b);
                    }
                }
            }
            if fwd_pred_depth > 0 {
                continue;
            }
            let def = if let Some(off) = parse_r15_imm_word(lhs) {
                Some((off, 4))
            } else if let Some((w, off)) = parse_r15_imm_subword(lhs) {
                Some((off, u32::from(w)))
            } else {
                parse_r15_r14_store_width(lhs)
                    .and_then(|w| r14_at[idx].map(|(_, off)| (off, u32::from(w))))
            };
            if let Some((off, w)) = def
                && ssa_offs.contains(&off)
            {
                for b in off..off + w {
                    bb_def.insert((cur_bb_id, b));
                }
            }
        }
        let mut exit_dead: HashMap<usize, HashSet<u32>> = HashMap::new();
        if !unknown_read {
            for &(bb, b) in &bb_def {
                if !read_without_def.contains(&b) {
                    exit_dead.entry(bb).or_default().insert(b);
                }
            }
        }
        let no_dead: HashSet<u32> = HashSet::new();

        let mut killed_bytes: HashSet<u32> = HashSet::new();
        let mut pred_depth = 0usize;
        let mut rev_bb_id = cur_bb_id;
        for idx in (start..end).rev() {
            if drop[idx] {
                continue;
            }
            let t = lines[idx].trim();
            if t.is_empty() || t.starts_with(';') {
                continue;
            }
            if t.ends_with(':') {
                // The line above falls through into this label: a BB exit of the previous BB.
                rev_bb_id = rev_bb_id.saturating_sub(1);
                killed_bytes = exit_dead.get(&rev_bb_id).cloned().unwrap_or_default();
                pred_depth = 0;
                continue;
            }
            if t == "rts" || t.starts_with("{pc") {
                killed_bytes.clear();
                for &off in ssa_offs {
                    for b in 0..4 {
                        killed_bytes.insert(off + b);
                    }
                }
                continue;
            }
            // Bytes this BB defines that are dead on entry to every BB.
            let bb_exit_dead = exit_dead.get(&rev_bb_id).unwrap_or(&no_dead);
            // #512: stores inside an `if`/`ifs (..) { ... }` body may not execute, so they
            // never kill.
            if t == "}" {
                pred_depth += 1;
                continue;
            }
            if (t.starts_with("if ") || t.starts_with("ifs ")) && t.ends_with('{') {
                pred_depth = pred_depth.saturating_sub(1);
                continue;
            }
            if (t.starts_with("goto ") && pred_depth == 0) || t.starts_with('.') {
                killed_bytes = bb_exit_dead.clone();
                continue;
            }
            // #512 / #539: a conditional branch (`if` or `ifs`) or call keeps the fallthrough
            // path live, so a byte stays killed only if it is also dead on the other path.
            if t.starts_with("call ")
                || t.starts_with("if ")
                || t.starts_with("ifs ")
                || t.starts_with("goto ")
            {
                killed_bytes.retain(|b| bb_exit_dead.contains(b));
                continue;
            }
            if let Some((lhs, rhs)) = t.split_once(" = ") {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                // Check reads first (if a line both reads and writes, the read happens before write).
                if let Some(off) = parse_r15_imm_word(rhs) {
                    for b in 0..4 {
                        killed_bytes.remove(&(off + b));
                    }
                    continue;
                }
                if let Some((w, off)) = parse_r15_imm_subword_rhs(rhs) {
                    for b in 0..u32::from(w) {
                        killed_bytes.remove(&(off + b));
                    }
                    continue;
                }
                if let Some((_, w, _)) = parse_r15_r14_load(t) {
                    if let Some((_, off)) = r14_at[idx - start] {
                        for b in 0..u32::from(w) {
                            killed_bytes.remove(&(off + b));
                        }
                    } else {
                        killed_bytes.clear();
                    }
                    continue;
                }
                // Check stores to `ssa_offs`.
                if let Some(off) = parse_r15_imm_word(lhs)
                    && is_gpr(rhs)
                    && ssa_offs.contains(&off)
                {
                    if (0..4).all(|b| killed_bytes.contains(&(off + b))) {
                        drop[idx] = true;
                    } else if pred_depth == 0 {
                        for b in 0..4 {
                            killed_bytes.insert(off + b);
                        }
                    }
                    continue;
                }
                if let Some((w, off)) = parse_r15_imm_subword(lhs)
                    && is_gpr(rhs)
                    && ssa_offs.contains(&off)
                {
                    if (0..u32::from(w)).all(|b| killed_bytes.contains(&(off + b))) {
                        drop[idx] = true;
                    } else if pred_depth == 0 {
                        for b in 0..u32::from(w) {
                            killed_bytes.insert(off + b);
                        }
                    }
                    continue;
                }
                if let Some(w) = parse_r15_r14_store_width(lhs)
                    && is_gpr(rhs)
                    && let Some((r14_idx, off)) = r14_at[idx - start]
                    && ssa_offs.contains(&off)
                {
                    if (0..u32::from(w)).all(|b| killed_bytes.contains(&(off + b))) {
                        drop[idx] = true;
                        if r14_idx + 1 == idx && r14_dead_after(&drop, idx + 1) {
                            drop[r14_idx] = true;
                        }
                    } else if pred_depth == 0 {
                        for b in 0..u32::from(w) {
                            killed_bytes.insert(off + b);
                        }
                    }
                }
            }
        }
    }

    // #916: Backward intra-BB dead pure GPR def sweep (e.g. `r1 = 350184; r0 = r15 + r1`
    // left behind after a dead `[r15+off] = r0` store is deleted).
    let mut changed = true;
    while changed {
        changed = false;
        for &(start, end, _) in &fn_spans {
            let mut overwritten: HashSet<&str> = HashSet::new();
            let mut pred_depth = 0usize;
            for idx in (start..end).rev() {
                if drop[idx] {
                    continue;
                }
                let t = lines[idx].trim();
                if t.is_empty() || t.starts_with(';') {
                    continue;
                }
                if t == "}" {
                    pred_depth += 1;
                    overwritten.clear();
                    continue;
                }
                if (t.starts_with("if ") || t.starts_with("ifs ")) && t.ends_with('{') {
                    pred_depth = pred_depth.saturating_sub(1);
                    overwritten.clear();
                    continue;
                }
                if pred_depth > 0
                    || t.ends_with(':')
                    || t.starts_with('.')
                    || t.starts_with("call ")
                    || t.starts_with("goto ")
                    || t.starts_with("if ")
                    || t.starts_with("ifs ")
                    || t == "rts"
                    || t.starts_with("{pc")
                {
                    overwritten.clear();
                    continue;
                }
                if let Some((lhs, rhs)) = t.split_once(" = ") {
                    let lhs = lhs.trim();
                    let rhs = rhs.trim();
                    let is_pure_addr_or_imm = is_gpr(lhs)
                        && lhs != "r15"
                        && (rhs.starts_with("r15 + ")
                            || rhs.starts_with("__aun_ro_")
                            || rhs.starts_with("0x")
                            || rhs.parse::<i64>().is_ok()
                            || rhs.split_once(" + ").is_some_and(|(base, imm)| {
                                is_gpr(base) && imm.parse::<i64>().is_ok()
                            }));
                    if is_pure_addr_or_imm && overwritten.contains(lhs) {
                        drop[idx] = true;
                        changed = true;
                        continue;
                    }
                    // If `lhs` is overwritten by a plain `rD = rhs` (without reading `rD` in `rhs`),
                    // `lhs` becomes dead above this line, while any GPR read in `rhs` becomes live.
                    if is_gpr(lhs) && lhs != "r15" && !line_mentions_reg(rhs, lhs) {
                        overwritten.insert(lhs);
                    }
                    overwritten.retain(|r| {
                        !line_mentions_reg(rhs, r) && (lhs == *r || !line_mentions_reg(lhs, r))
                    });
                } else {
                    overwritten.retain(|r| !line_mentions_reg(t, r));
                }
            }
        }
    }

    let out: Vec<&str> = lines
        .into_iter()
        .enumerate()
        .filter_map(|(i, l)| (!drop[i]).then_some(l))
        .collect();
    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}
