//! Post-codegen peephole optimizer for `pi32v2` assembly listings.
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Keep this pass strictly local to `pi32v2` encoding
//! cleanups. Put CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

use std::collections::{HashMap, HashSet};

/// Runs conservative line-level peephole passes on `pi32v2` assembly:
/// 1. Removes self-moves (`rX = rX`) and back-to-back ping-pong moves (`rA = rB; rB = rA`).
/// 2. Forwards Uchiguri `[r15+off]` / `h[r15+off]` / `b[r15+off]` / `r14 = off; b[r15+r14]`
///    store-to-reload within a basic block.
/// 3. Eliminates provably dead stores to function-private SSA temporary offsets (`fn_ssa_offs`)
///    that are never read anywhere in that function (along with dead `r14 = off` setup).
/// 4. Removes unconditional `goto .L` immediately followed by `.L:`.
pub fn peephole_pi32v2(asm: &str, fn_ssa_offs: &HashMap<String, HashSet<u32>>) -> String {
    let pass1 = peephole_forward_and_local(asm);
    peephole_dead_ssa_stores(&pass1, fn_ssa_offs)
}

fn peephole_forward_and_local(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut prev_mov: Option<(&str, &str)> = None;
    // Per-BB store cache: (width, offset) -> src_reg (only for 32-bit word stores, or matching
    // byte/halfword unsigned loads when no intervening instruction clobbers src_reg or memory).
    let mut word_stores: HashMap<u32, String> = HashMap::new();
    let mut last_r14_imm: Option<u32> = None;
    let mut last_r14_store: Option<(u8, u32, String)> = None; // (width, off, src_reg)

    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();

        // Labels, directives, calls, branches, or asm barriers clear per-BB tracking.
        if trimmed.is_empty()
            || trimmed.ends_with(':')
            || trimmed.starts_with('.')
            || trimmed.starts_with("call ")
            || trimmed.starts_with("goto ")
            || trimmed.starts_with("if ")
            || trimmed.starts_with("ifs ")
            || trimmed == "rts"
            || trimmed == "cli"
            || trimmed == "sti"
            || trimmed == "csync"
            || trimmed.starts_with("[--sp]")
            || trimmed.starts_with("{pc")
        {
            // 4. Fallthrough branch: `goto .L` immediately before `.L:`
            if let Some(target) = trimmed.strip_prefix("goto ")
                && i + 1 < lines.len()
                && let Some(lbl) = lines[i + 1].trim().strip_suffix(':')
                && lbl == target.trim()
            {
                prev_mov = None;
                word_stores.clear();
                last_r14_imm = None;
                last_r14_store = None;
                i += 1;
                continue;
            }
            prev_mov = None;
            word_stores.clear();
            last_r14_imm = None;
            last_r14_store = None;
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }

        // Track `r14 = imm` for large-offset `b[r15+r14]` / `h[r15+r14]` / `[r15+r14]` forwarding.
        if let Some(imm_s) = trimmed.strip_prefix("r14 = ")
            && let Ok(off) = imm_s.trim().parse::<u32>()
        {
            // Check if immediately followed by reload of the exact same `(width, off)` we just stored:
            //   `b[r15+r14] = r0; r14 = 354; r0 = b[r15+r14] (u)` -> drop `r14 = 354` + reload!
            if let Some((sw, soff, ref sreg)) = last_r14_store
                && soff == off
                && i + 1 < lines.len()
                && let Some((ld_dst, ld_w, ld_signed)) = parse_r15_r14_load(lines[i + 1].trim())
                && ld_w == sw
                && !ld_signed
            {
                if ld_dst == sreg.as_str() && ld_w == 4 {
                    // Exact 32-bit self-reload: drop both `r14 = off` and the reload.
                    last_r14_imm = Some(off);
                    i += 2;
                    continue;
                }
                if ld_dst != sreg.as_str() && ld_w == 4 {
                    out.push(format!("\t{ld_dst} = {sreg}"));
                    word_stores.retain(|_, v| v != ld_dst);
                    last_r14_store = None;
                    last_r14_imm = Some(off);
                    i += 2;
                    continue;
                }
                if ld_w == 1 {
                    // Zero-extend low byte from `sreg` instead of reloading `b[r15+r14] (u)`.
                    out.push(format!("\t{ld_dst} = {sreg}.b0 (u)"));
                    word_stores.retain(|_, v| v != ld_dst);
                    last_r14_store = None;
                    last_r14_imm = Some(off);
                    i += 2;
                    continue;
                }
                if ld_w == 2 {
                    out.push(format!("\t{ld_dst} = {sreg}.l (u)"));
                    word_stores.retain(|_, v| v != ld_dst);
                    last_r14_store = None;
                    last_r14_imm = Some(off);
                    i += 2;
                    continue;
                }
            }
            // Drop redundant `r14 = off` when `r14` already holds `off`.
            if last_r14_imm == Some(off) {
                i += 1;
                continue;
            }
            last_r14_imm = Some(off);
            prev_mov = None;
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }

        if let Some((lhs, rhs)) = trimmed.split_once(" = ") {
            let lhs = lhs.trim();
            let rhs = rhs.trim();

            // 1. Self-move & 2. Ping-pong move: `rA = rB`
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
                word_stores.retain(|_, v| v != lhs);
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if lhs == "r15" {
                    word_stores.clear();
                    last_r14_store = None;
                }
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // Store via `r15+r14`: record for immediate reload forwarding.
            if let Some(w) = parse_r15_r14_store_width(lhs)
                && is_gpr(rhs)
            {
                if let Some(off) = last_r14_imm {
                    // Kill any overlapping cached 32-bit word stores.
                    word_stores.retain(|&wo, _| off + u32::from(w) <= wo || wo + 4 <= off);
                    if w == 4 {
                        word_stores.insert(off, rhs.to_string());
                    }
                    last_r14_store = Some((w, off, rhs.to_string()));
                } else {
                    word_stores.clear();
                    last_r14_store = None;
                }
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // 3. Direct Uchiguri 32-bit store: `[r15+off] = rA`
            if let Some(off) = parse_r15_imm_word(lhs)
                && is_gpr(rhs)
            {
                word_stores.retain(|&wo, _| off + 4 <= wo || wo + 4 <= off);
                word_stores.insert(off, rhs.to_string());
                last_r14_store = None;
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // Direct Uchiguri 8/16-bit store invalidates overlapping word cache entries.
            if let Some((w, off)) = parse_r15_imm_subword(lhs) {
                word_stores.retain(|&wo, _| off + u32::from(w) <= wo || wo + 4 <= off);
                last_r14_store = None;
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // Arbitrary non-r15 memory store conservatively invalidates word cache.
            if lhs.starts_with('[') || lhs.starts_with("h[") || lhs.starts_with("b[") {
                word_stores.clear();
                last_r14_store = None;
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // 3b. Direct Uchiguri 32-bit reload: `rB = [r15+off]`
            if is_gpr(lhs)
                && let Some(off) = parse_r15_imm_word(rhs)
                && let Some(sreg) = word_stores.get(&off).cloned()
            {
                if lhs == sreg {
                    i += 1;
                    continue;
                }
                word_stores.retain(|_, v| v != lhs);
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                last_r14_store = None;
                prev_mov = Some((lhs, ""));
                out.push(format!("\t{lhs} = {sreg}"));
                i += 1;
                continue;
            }

            // General register write `rD = ...`: invalidate cached entries using `rD`.
            if is_gpr(lhs) {
                word_stores.retain(|_, v| v != lhs);
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if lhs == "r15" {
                    word_stores.clear();
                    last_r14_store = None;
                }
            }
        } else if let Some((lhs, _)) = trimmed.split_once(" += ") {
            let lhs = lhs.trim();
            if is_gpr(lhs) {
                word_stores.retain(|_, v| v != lhs);
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if lhs == "r15" {
                    word_stores.clear();
                    last_r14_store = None;
                }
            }
        } else {
            word_stores.clear();
            last_r14_imm = None;
            last_r14_store = None;
        }

        prev_mov = None;
        out.push(lines[i].to_string());
        i += 1;
    }

    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// Deletes stores to function-private SSA temporary offsets (`fn_ssa_offs[fn_name]`) that
/// are never read anywhere in that function. Because SSA temporaries are never address-taken
/// and never read by callees, any unread store to such an offset is 100% dead.
fn peephole_dead_ssa_stores(asm: &str, fn_ssa_offs: &HashMap<String, HashSet<u32>>) -> String {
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

    for (start, end, fn_name) in fn_spans {
        let Some(ssa_offs) = fn_ssa_offs.get(fn_name) else {
            continue;
        };
        if ssa_offs.is_empty() {
            continue;
        }

        // Collect all `[r15+off]` byte ranges read anywhere in `[start..end)`.
        let mut read_offs: HashSet<u32> = HashSet::new();
        let mut r14_imm: Option<u32> = None;
        let mut unknown_r15_read = false;
        for &line in &lines[start..end] {
            let t = line.trim();
            if t.ends_with(':') || t.starts_with("call ") {
                r14_imm = None;
                continue;
            }
            if let Some(imm_s) = t.strip_prefix("r14 = ")
                && let Ok(off) = imm_s.trim().parse::<u32>()
            {
                r14_imm = Some(off);
                continue;
            }
            if let Some((lhs, rhs)) = t.split_once(" = ") {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
                if lhs == "r14" {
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
                } else if rhs.contains("r15") {
                    // e.g. `r0 = r15 + r1` (dynamic address): conservatively keep all.
                    unknown_r15_read = true;
                }
            }
        }
        if unknown_r15_read {
            continue;
        }

        // Drop stores to any `off` in `ssa_offs` whose byte range is never in `read_offs`.
        let mut r14_imm: Option<(usize, u32)> = None;
        for idx in start..end {
            let t = lines[idx].trim();
            if t.ends_with(':') || t.starts_with("call ") {
                r14_imm = None;
                continue;
            }
            if let Some(imm_s) = t.strip_prefix("r14 = ")
                && let Ok(off) = imm_s.trim().parse::<u32>()
            {
                r14_imm = Some((idx, off));
                continue;
            }
            if let Some((lhs, rhs)) = t.split_once(" = ") {
                let lhs = lhs.trim();
                let rhs = rhs.trim();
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
                    // Also drop the immediately preceding `r14 = off` if it was only for this store.
                    if r14_idx + 1 == idx {
                        drop[r14_idx] = true;
                    }
                    continue;
                }
                if lhs == "r14" {
                    r14_imm = None;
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

fn is_gpr(s: &str) -> bool {
    if let Some(rest) = s.strip_prefix('r')
        && let Ok(n) = rest.parse::<u8>()
    {
        return n <= 15;
    }
    false
}

fn parse_r15_imm_word(s: &str) -> Option<u32> {
    s.strip_prefix("[r15+")
        .and_then(|r| r.strip_suffix(']'))
        .and_then(|n| n.parse::<u32>().ok())
}

fn parse_r15_imm_subword(s: &str) -> Option<(u8, u32)> {
    if let Some(rest) = s.strip_prefix("b[r15+").and_then(|r| r.strip_suffix(']')) {
        return rest.parse::<u32>().ok().map(|o| (1, o));
    }
    if let Some(rest) = s.strip_prefix("h[r15+").and_then(|r| r.strip_suffix(']')) {
        return rest.parse::<u32>().ok().map(|o| (2, o));
    }
    None
}

fn parse_r15_imm_subword_rhs(s: &str) -> Option<(u8, u32)> {
    let base = s
        .strip_suffix(" (u)")
        .or_else(|| s.strip_suffix(" (s)"))
        .unwrap_or(s);
    parse_r15_imm_subword(base)
}

fn parse_r15_r14_store_width(lhs: &str) -> Option<u8> {
    match lhs {
        "b[r15+r14]" => Some(1),
        "h[r15+r14]" => Some(2),
        "[r15+r14]" => Some(4),
        _ => None,
    }
}

fn parse_r15_r14_load(line: &str) -> Option<(&str, u8, bool)> {
    let (lhs, rhs) = line.split_once(" = ")?;
    let lhs = lhs.trim();
    if !is_gpr(lhs) {
        return None;
    }
    let rhs = rhs.trim();
    match rhs {
        "[r15+r14]" => Some((lhs, 4, false)),
        "h[r15+r14] (u)" => Some((lhs, 2, false)),
        "h[r15+r14] (s)" => Some((lhs, 2, true)),
        "b[r15+r14] (u)" => Some((lhs, 1, false)),
        "b[r15+r14] (s)" => Some((lhs, 1, true)),
        _ => None,
    }
}
