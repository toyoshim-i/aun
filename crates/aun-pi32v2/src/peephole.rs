//! Post-codegen peephole optimizer for `pi32v2` assembly listings.
//!
//! **IR-First Policy (see `CONTRIBUTING.md`)**: Keep this pass strictly local to `pi32v2` encoding
//! cleanups. Put CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

use std::collections::{HashMap, HashSet};

/// Runs conservative line-level peephole passes on `pi32v2` assembly:
/// 1. Removes self-moves (`rX = rX`) and back-to-back ping-pong moves (`rA = rB; rB = rA`).
/// 2. Forwards Uchiguri `[r15+off]` / `h[r15+off]` / `b[r15+off]` / `r14 = off; b[r15+r14]`
///    store-to-reload within a basic block and drops redundant `.b0`/`.l` extensions.
/// 3. Eliminates provably dead stores to function-private SSA temporary offsets (`fn_ssa_offs`)
///    that are never read anywhere in that function (along with dead `r14 = off` setup).
/// 4. Folds 3-instruction scratch register steps (`rT = rX; rT += imm; rX = rT` -> `rX += imm`)
///    and countdown loops (`rX += -1; if (rX != 0) goto L` -> `if (--rX != 0) goto L`).
/// 5. Removes unconditional `goto .L` immediately followed by `.L:`.
/// 6. Separates wide multiplies from loads after parallel packing.
pub fn peephole_pi32v2(asm: &str, fn_ssa_offs: &HashMap<String, HashSet<u32>>) -> String {
    let pass1 = peephole_forward_and_local(asm, fn_ssa_offs);
    let pass2 = peephole_dead_ssa_stores(&pass1, fn_ssa_offs);
    let pass2b = peephole_const_reg_tracking(&pass2);
    let pass3 = peephole_loop_and_step(&pass2b);
    let pass3b = peephole_const_reg_tracking(&pass3);
    let pass4 = peephole_rotate_loops(&pass3b);
    let pass4b = peephole_djnz_loops(&pass4);
    let pass4bc = copy_coalesce::peephole_coalesce_copy_into_def(&pass4b);
    let pass4bd = peephole_forward_and_local(&pass4bc, fn_ssa_offs);
    let pass4be = peephole_dead_ssa_stores(&pass4bd, fn_ssa_offs);
    let pass4bf = peephole_const_reg_tracking(&pass4be);
    let pass4bg = copy_coalesce::peephole_coalesce_copy_into_def(&pass4bf);
    let cursors = post_inc::fold_private_cursors(&pass4bg, fn_ssa_offs);
    let pass4c = loop_const::peephole_loop_const_r14(&cursors, fn_ssa_offs);
    let pass4d = peephole_thread_empty_gotos(&pass4c);
    let pass5 = peephole_parallel_pack(&pass4d);
    ac79::enforce(&pass5)
}

/// #520: Threads jumps past empty `.L_f*: goto .L_f*` trampolines left by self-move
/// and dead-store elimination, then drops fallthrough gotos.
fn peephole_thread_empty_gotos<'a>(asm: &'a str) -> String {
    let lines: Vec<&'a str> = asm.lines().collect();
    let mut tramp: HashMap<&'a str, &'a str> = HashMap::new();
    for i in 0..lines.len() {
        let t = lines[i].trim();
        let Some(lbl) = t.strip_suffix(':').filter(|l| l.starts_with(".L_f")) else {
            continue;
        };
        let mut j = i + 1;
        while j < lines.len() {
            let nt = lines[j].trim();
            if nt.is_empty() || nt.starts_with(';') {
                j += 1;
                continue;
            }
            if let Some(dst) = nt.strip_prefix("goto ").map(str::trim)
                && dst.starts_with(".L_f")
                && dst != lbl
            {
                tramp.insert(lbl, dst);
            }
            break;
        }
    }
    if tramp.is_empty() {
        return asm.to_string();
    }
    let resolve = |mut lbl: &'a str| -> &'a str {
        for _ in 0..16 {
            if let Some(&next) = tramp.get(lbl)
                && next != lbl
            {
                lbl = next;
            } else {
                break;
            }
        }
        lbl
    };
    let mut rewritten: Vec<String> = Vec::with_capacity(lines.len());
    for line in &lines {
        let t = line.trim();
        if let Some((prefix, raw_dst)) = t.rsplit_once("goto ") {
            let dst = raw_dst.trim();
            if tramp.contains_key(dst) {
                let target = resolve(dst);
                let indent_len = line.len() - line.trim_start().len();
                rewritten.push(format!("{}{}goto {}", &line[..indent_len], prefix, target));
                continue;
            }
        }
        rewritten.push((*line).to_string());
    }
    // Drop fallthrough `goto .L` immediately followed by `.L:` (ignoring blank/comment lines).
    let mut out: Vec<String> = Vec::with_capacity(rewritten.len());
    for i in 0..rewritten.len() {
        let t = rewritten[i].trim();
        if let Some(dst) = t.strip_prefix("goto ").map(str::trim)
            && dst.starts_with(".L_f")
        {
            let next_lbl = rewritten[i + 1..]
                .iter()
                .map(|l| l.trim())
                .find(|l| !l.is_empty() && !l.starts_with(';'))
                .and_then(|l| l.strip_suffix(':'));
            if next_lbl == Some(dst) {
                continue;
            }
        }
        out.push(rewritten[i].clone());
    }
    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// #466 / #475: Tracks known immediate constants and shift expressions (`rX = rY << k`)
/// per GPR within each basic block and elides redundant reloads/recomputations.
mod copy_coalesce;
mod loop_const;
mod post_inc;
mod rotate;
use rotate::peephole_rotate_loops;

fn peephole_const_reg_tracking(asm: &str) -> String {
    let mut out: Vec<&str> = Vec::with_capacity(asm.lines().count());
    let mut reg_const: [Option<u32>; 16] = [None; 16];
    let mut reg_shift: [Option<(usize, u8)>; 16] = [None; 16];
    // #480: Track `r{dst} == r{src}.b0/l (u)/(s)` within each basic block to drop duplicate extends.
    let mut reg_ext_from: [Option<(usize, u8, bool)>; 16] = [None; 16];
    // #537: Track `r{dst} == r15 + imm` and `r{dst} == __aun_ro_N` to drop duplicate remats.
    let mut reg_r15_add: [Option<u32>; 16] = [None; 16];
    let mut reg_sym: [Option<&str>; 16] = [None; 16];
    let mut pred_depth = 0usize;

    let clear_all = |rc: &mut [Option<u32>; 16],
                     rs: &mut [Option<(usize, u8)>; 16],
                     re: &mut [Option<(usize, u8, bool)>; 16],
                     ra: &mut [Option<u32>; 16],
                     ry: &mut [Option<&str>; 16]| {
        *rc = [None; 16];
        *rs = [None; 16];
        *re = [None; 16];
        *ra = [None; 16];
        *ry = [None; 16];
    };

    for line in asm.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with(';') {
            out.push(line);
            continue;
        }
        if t == "}" {
            pred_depth = pred_depth.saturating_sub(1);
            out.push(line);
            continue;
        }
        if (t.starts_with("if ") || t.starts_with("ifs ")) && t.ends_with('{') {
            pred_depth += 1;
            out.push(line);
            continue;
        }
        if pred_depth > 0 {
            // Conditional write inside predicated `{ ... }`: invalidate only written GPR(s) so
            // unaffected registers (e.g. `r1 = 0`, `r0 = r15 + 232`) survive across the block (#537).
            if t.starts_with("r1_r0") {
                invalidate_reg(0, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                invalidate_reg(1, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                reg_r15_add[0] = None;
                reg_r15_add[1] = None;
                reg_sym[0] = None;
                reg_sym[1] = None;
            } else if let Some((lhs, rhs)) = t.split_once(" = ") {
                if let Some(pn) = post_inc_base(lhs).or_else(|| post_inc_base(rhs)) {
                    invalidate_reg(pn, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                    reg_r15_add[pn] = None;
                    reg_sym[pn] = None;
                }
                if let Some(rn) = parse_gpr_idx(lhs.trim()) {
                    invalidate_reg(rn, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                    reg_r15_add[rn] = None;
                    reg_sym[rn] = None;
                    if rn == 15 {
                        reg_r15_add = [None; 16];
                    }
                }
            } else if let Some(lhs) = t.split_whitespace().next()
                && let Some(rn) = parse_gpr_idx(lhs)
            {
                invalidate_reg(rn, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                reg_r15_add[rn] = None;
                reg_sym[rn] = None;
                if rn == 15 {
                    reg_r15_add = [None; 16];
                }
            } else {
                clear_all(
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
            }
            out.push(line);
            continue;
        }
        if t.ends_with(':')
            || t.starts_with('.')
            || t.starts_with("call ")
            || t.starts_with("goto ")
            || t.starts_with("if ")
            || t.starts_with("ifs ")
            || t == "rts"
            || t.starts_with('{')
            || t.starts_with('[')
        {
            // Stores `[rB+...] = rV` and RMWs `[rB+...] += rV` (#501) do not modify GPRs
            // (except a post-increment base); everything else clears tracking.
            if t.starts_with('[') && t.contains("= ") {
                if let Some(rn) = post_inc_base(t) {
                    invalidate_reg(rn, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                    reg_r15_add[rn] = None;
                    reg_sym[rn] = None;
                }
            } else {
                clear_all(
                    &mut reg_const,
                    &mut reg_shift,
                    &mut reg_ext_from,
                    &mut reg_r15_add,
                    &mut reg_sym,
                );
            }
            out.push(line);
            continue;
        }
        if t.starts_with("b[") || t.starts_with("h[") {
            // Subword stores do not modify GPRs (except a post-increment base).
            if let Some(rn) = post_inc_base(t) {
                invalidate_reg(rn, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                reg_r15_add[rn] = None;
                reg_sym[rn] = None;
            }
            out.push(line);
            continue;
        }
        if t.starts_with("r1_r0") {
            invalidate_reg(0, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
            invalidate_reg(1, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
            reg_r15_add[0] = None;
            reg_r15_add[1] = None;
            reg_sym[0] = None;
            reg_sym[1] = None;
            out.push(line);
            continue;
        }
        if let Some((lhs, rhs)) = t.split_once(" = ") {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if let Some(pn) = post_inc_base(rhs) {
                invalidate_reg(pn, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
                reg_r15_add[pn] = None;
                reg_sym[pn] = None;
            }
            if let Some(rn) = parse_gpr_idx(lhs) {
                if let Ok(imm) = rhs.parse::<u32>() {
                    if reg_const[rn] == Some(imm) {
                        continue;
                    }
                    reg_const[rn] = Some(imm);
                    reg_shift[rn] = None;
                    reg_ext_from[rn] = None;
                    reg_r15_add[rn] = None;
                    reg_sym[rn] = None;
                } else if let Some(off_s) = rhs.strip_prefix("r15 + ")
                    && let Ok(off) = off_s.trim().parse::<u32>()
                    && rn != 15
                {
                    if reg_r15_add[rn] == Some(off) {
                        continue;
                    }
                    reg_const[rn] = None;
                    reg_shift[rn] = None;
                    reg_ext_from[rn] = None;
                    reg_r15_add[rn] = Some(off);
                    reg_sym[rn] = None;
                } else if rhs.starts_with("__aun_ro_") {
                    if reg_sym[rn] == Some(rhs) {
                        continue;
                    }
                    reg_const[rn] = None;
                    reg_shift[rn] = None;
                    reg_ext_from[rn] = None;
                    reg_r15_add[rn] = None;
                    reg_sym[rn] = Some(rhs);
                } else if let Some(sn) = parse_gpr_idx(rhs) {
                    reg_const[rn] = reg_const[sn];
                    reg_shift[rn] = reg_shift[sn];
                    reg_ext_from[rn] = if rn == sn { None } else { reg_ext_from[sn] };
                    reg_r15_add[rn] = reg_r15_add[sn];
                    reg_sym[rn] = reg_sym[sn];
                } else if let Some((sreg, sh_s)) = rhs.split_once(" << ")
                    && let Some(sn) = parse_gpr_idx(sreg.trim())
                    && let Ok(sh) = sh_s.trim().parse::<u8>()
                    && rn != sn
                {
                    if reg_shift[rn] == Some((sn, sh)) {
                        continue;
                    }
                    reg_const[rn] = None;
                    reg_shift[rn] = Some((sn, sh));
                    reg_ext_from[rn] = None;
                    reg_r15_add[rn] = None;
                    reg_sym[rn] = None;
                } else if let Some((sreg, ext_w, ext_signed)) = parse_reg_ext_rhs(rhs)
                    && let Some(sn) = parse_gpr_idx(sreg)
                    && rn != sn
                {
                    if reg_ext_from[rn] == Some((sn, ext_w, ext_signed)) {
                        continue;
                    }
                    reg_const[rn] = None;
                    reg_shift[rn] = None;
                    reg_ext_from[rn] = Some((sn, ext_w, ext_signed));
                    reg_r15_add[rn] = None;
                    reg_sym[rn] = None;
                } else {
                    reg_const[rn] = None;
                    reg_shift[rn] = None;
                    reg_ext_from[rn] = None;
                    reg_r15_add[rn] = None;
                    reg_sym[rn] = None;
                }
                if rn == 15 {
                    reg_r15_add = [None; 16];
                }
                for rs in &mut reg_shift {
                    if rs.is_some_and(|(s, _)| s == rn) {
                        *rs = None;
                    }
                }
                for re in &mut reg_ext_from {
                    if re.is_some_and(|(s, _, _)| s == rn) {
                        *re = None;
                    }
                }
            }
            out.push(line);
            continue;
        }
        // Compound updates (`rX += ...`, `rX -= ...`, etc.) invalidate `rX`.
        if let Some(lhs) = t.split_whitespace().next()
            && let Some(rn) = parse_gpr_idx(lhs)
        {
            invalidate_reg(rn, &mut reg_const, &mut reg_shift, &mut reg_ext_from);
            reg_r15_add[rn] = None;
            reg_sym[rn] = None;
            if rn == 15 {
                reg_r15_add = [None; 16];
            }
        }
        out.push(line);
    }

    let mut res = out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// `[rP++=k] = ...` / `h[rP++=k] = ...`: the post-incremented base register.
fn post_inc_base(t: &str) -> Option<usize> {
    let inner = t.split_once('[')?.1;
    let (reg, _) = inner.split_once("++")?;
    parse_gpr_idx(reg.trim())
}

fn invalidate_reg(
    rn: usize,
    reg_const: &mut [Option<u32>; 16],
    reg_shift: &mut [Option<(usize, u8)>; 16],
    reg_ext_from: &mut [Option<(usize, u8, bool)>; 16],
) {
    reg_const[rn] = None;
    reg_shift[rn] = None;
    reg_ext_from[rn] = None;
    for rs in reg_shift.iter_mut() {
        if rs.is_some_and(|(s, _)| s == rn) {
            *rs = None;
        }
    }
    for re in reg_ext_from.iter_mut() {
        if re.is_some_and(|(s, _, _)| s == rn) {
            *re = None;
        }
    }
}

fn parse_gpr_idx(s: &str) -> Option<usize> {
    let rest = s.strip_prefix('r')?;
    let n = rest.parse::<usize>().ok()?;
    (n <= 15).then_some(n)
}

fn peephole_forward_and_local(asm: &str, fn_ssa_offs: &HashMap<String, HashSet<u32>>) -> String {
    let no_private: HashSet<u32> = HashSet::new();
    let mut private: &HashSet<u32> = &no_private;
    let lines: Vec<&str> = asm.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut prev_mov: Option<(&str, &str)> = None;
    // Per-BB store cache: (width, offset) -> src_reg (only for 32-bit word stores, or matching
    // byte/halfword unsigned loads when no intervening instruction clobbers src_reg or memory).
    let mut word_stores: HashMap<u32, String> = HashMap::new();
    // Per-BB subword store cache: `(width_bytes, offset) -> src_reg` (#474).
    let mut subword_stores: HashMap<(u8, u32), String> = HashMap::new();
    // Per-BB known register width/sign extension: `reg -> (width_bytes, signed)`.
    let mut reg_ext: HashMap<String, (u8, bool)> = HashMap::new();
    let mut last_r14_imm: Option<u32> = None;
    let mut last_r14_store: Option<(u8, u32, String)> = None; // (width, off, src_reg)
    let mut pred_depth = 0usize;

    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim();

        if let Some(name) = trimmed.strip_suffix(':')
            && !name.starts_with('.')
        {
            private = fn_ssa_offs.get(name).unwrap_or(&no_private);
        }

        // #537: Predicated blocks `if/ifs (...) { ... }` are straight-line conditional writes;
        // preserve cached slots/loads for untouched registers instead of flushing the whole cache.
        if (trimmed.starts_with("if ") || trimmed.starts_with("ifs ")) && trimmed.ends_with('{') {
            pred_depth += 1;
            prev_mov = None;
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }
        if trimmed == "}" {
            pred_depth = pred_depth.saturating_sub(1);
            prev_mov = None;
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }
        if pred_depth > 0 {
            prev_mov = None;
            if let Some((lhs, _)) = trimmed.split_once(" = ") {
                let lhs = lhs.trim();
                if is_gpr(lhs) {
                    word_stores.retain(|_, v| v != lhs);
                    subword_stores.retain(|_, v| v != lhs);
                    reg_ext.remove(lhs);
                    if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                        last_r14_store = None;
                    }
                    if lhs == "r14" {
                        last_r14_imm = None;
                    }
                    if lhs == "r15" {
                        word_stores.clear();
                        subword_stores.clear();
                        last_r14_store = None;
                    }
                } else {
                    word_stores.clear();
                    subword_stores.clear();
                    last_r14_store = None;
                }
            } else {
                word_stores.clear();
                subword_stores.clear();
                reg_ext.clear();
                last_r14_imm = None;
                last_r14_store = None;
            }
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }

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
                subword_stores.clear();
                reg_ext.clear();
                last_r14_imm = None;
                last_r14_store = None;
                i += 1;
                continue;
            }
            prev_mov = None;
            word_stores.clear();
            subword_stores.clear();
            reg_ext.clear();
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
                    // `r14 = off` was NOT emitted, so `last_r14_imm` stays unchanged.
                    i += 2;
                    continue;
                }
                if ld_dst != sreg.as_str() && ld_w == 4 {
                    out.push(format!("\t{ld_dst} = {sreg}"));
                    word_stores.retain(|_, v| v != ld_dst);
                    subword_stores.retain(|_, v| v != ld_dst);
                    propagate_reg_ext(&mut reg_ext, ld_dst, sreg);
                    last_r14_store = None;
                    if ld_dst == "r14" {
                        last_r14_imm = None;
                    }
                    i += 2;
                    continue;
                }
                if ld_w == 1 {
                    // Zero-extend low byte from `sreg` instead of reloading `b[r15+r14] (u)`.
                    if ext_already_satisfied(reg_ext.get(sreg.as_str()).copied(), 1, false) {
                        if ld_dst != sreg.as_str() {
                            out.push(format!("\t{ld_dst} = {sreg}"));
                            word_stores.retain(|_, v| v != ld_dst);
                            subword_stores.retain(|_, v| v != ld_dst);
                            propagate_reg_ext(&mut reg_ext, ld_dst, sreg);
                        }
                    } else {
                        out.push(format!("\t{ld_dst} = {sreg}.b0 (u)"));
                        word_stores.retain(|_, v| v != ld_dst);
                        subword_stores.retain(|_, v| v != ld_dst);
                        reg_ext.insert(ld_dst.to_string(), (1, false));
                    }
                    last_r14_store = None;
                    if ld_dst == "r14" {
                        last_r14_imm = None;
                    }
                    i += 2;
                    continue;
                }
                if ld_w == 2 {
                    if ext_already_satisfied(reg_ext.get(sreg.as_str()).copied(), 2, false) {
                        if ld_dst != sreg.as_str() {
                            out.push(format!("\t{ld_dst} = {sreg}"));
                            word_stores.retain(|_, v| v != ld_dst);
                            subword_stores.retain(|_, v| v != ld_dst);
                            propagate_reg_ext(&mut reg_ext, ld_dst, sreg);
                        }
                    } else {
                        out.push(format!("\t{ld_dst} = {sreg}.l (u)"));
                        word_stores.retain(|_, v| v != ld_dst);
                        subword_stores.retain(|_, v| v != ld_dst);
                        reg_ext.insert(ld_dst.to_string(), (2, false));
                    }
                    last_r14_store = None;
                    if ld_dst == "r14" {
                        last_r14_imm = None;
                    }
                    i += 2;
                    continue;
                }
            }
            // Drop redundant `r14 = off` when `r14` already holds `off`.
            if last_r14_imm == Some(off) {
                i += 1;
                continue;
            }
            // #528: `r14 = off` overwrites `r14`; invalidate any cached store sourced from `r14`.
            word_stores.retain(|_, v| v != "r14");
            subword_stores.retain(|_, v| v != "r14");
            if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == "r14") {
                last_r14_store = None;
            }
            last_r14_imm = Some(off);
            reg_ext.remove("r14");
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
                subword_stores.retain(|_, v| v != lhs);
                propagate_reg_ext(&mut reg_ext, lhs, rhs);
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if lhs == "r15" {
                    word_stores.clear();
                    subword_stores.clear();
                    last_r14_store = None;
                }
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // 2b. Redundant sign/zero-extension elimination: `rD = rS.l (s)` / `rD = rS.b0 (u)`
            if is_gpr(lhs)
                && let Some((src, w, signed)) = parse_reg_ext_rhs(rhs)
            {
                if ext_already_satisfied(reg_ext.get(src).copied(), w, signed) {
                    if lhs == src {
                        i += 1;
                        continue;
                    }
                    word_stores.retain(|_, v| v != lhs);
                    subword_stores.retain(|_, v| v != lhs);
                    propagate_reg_ext(&mut reg_ext, lhs, src);
                    if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                        last_r14_store = None;
                    }
                    if lhs == "r14" {
                        last_r14_imm = None;
                    }
                    prev_mov = Some((lhs, src));
                    out.push(format!("\t{lhs} = {src}"));
                    i += 1;
                    continue;
                }
                word_stores.retain(|_, v| v != lhs);
                subword_stores.retain(|_, v| v != lhs);
                reg_ext.insert(lhs.to_string(), (w, signed));
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                prev_mov = None;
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
                    subword_stores.retain(|&(sw, so), _| {
                        off + u32::from(w) <= so || so + u32::from(sw) <= off
                    });
                    if w == 4 {
                        word_stores.insert(off, rhs.to_string());
                    }
                    last_r14_store = Some((w, off, rhs.to_string()));
                } else {
                    word_stores.clear();
                    subword_stores.clear();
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
                subword_stores.retain(|&(sw, so), _| off + 4 <= so || so + u32::from(sw) <= off);
                word_stores.insert(off, rhs.to_string());
                if last_r14_store
                    .as_ref()
                    .is_some_and(|&(sw, so, _)| !(off + 4 <= so || so + u32::from(sw) <= off))
                {
                    last_r14_store = None;
                }
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // Direct Uchiguri 8/16-bit store: cache for forwarding & invalidate overlapping entries (#474).
            if let Some((w, off)) = parse_r15_imm_subword(lhs) {
                word_stores.retain(|&wo, _| off + u32::from(w) <= wo || wo + 4 <= off);
                subword_stores
                    .retain(|&(sw, so), _| off + u32::from(w) <= so || so + u32::from(sw) <= off);
                if is_gpr(rhs) {
                    subword_stores.insert((w, off), rhs.to_string());
                }
                if last_r14_store.as_ref().is_some_and(|&(sw, so, _)| {
                    !(off + u32::from(w) <= so || so + u32::from(sw) <= off)
                }) {
                    last_r14_store = None;
                }
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // Arbitrary non-r15 memory store conservatively invalidates non-private cache entries;
            // it cannot alias a function-private SSA slot (#523, #537).
            if lhs.starts_with('[') || lhs.starts_with("h[") || lhs.starts_with("b[") {
                word_stores.retain(|&wo, _| private.contains(&wo));
                subword_stores.retain(|&(_, so), _| private.contains(&so));
                if last_r14_store
                    .as_ref()
                    .is_some_and(|&(_, so, _)| !private.contains(&so))
                {
                    last_r14_store = None;
                }
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // 3b. Direct Uchiguri 32-bit reload: `rB = [r15+off]` (also caches loads, #537).
            if is_gpr(lhs)
                && let Some(off) = parse_r15_imm_word(rhs)
            {
                if let Some(sreg) = word_stores.get(&off).cloned() {
                    if lhs == sreg {
                        i += 1;
                        continue;
                    }
                    word_stores.retain(|_, v| v != lhs);
                    subword_stores.retain(|_, v| v != lhs);
                    word_stores.insert(off, lhs.to_string());
                    propagate_reg_ext(&mut reg_ext, lhs, &sreg);
                    if lhs == "r14" {
                        last_r14_imm = None;
                    }
                    if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                        last_r14_store = None;
                    }
                    prev_mov = Some((lhs, ""));
                    out.push(format!("\t{lhs} = {sreg}"));
                    i += 1;
                    continue;
                }
                word_stores.retain(|_, v| v != lhs);
                subword_stores.retain(|_, v| v != lhs);
                word_stores.insert(off, lhs.to_string());
                reg_ext.remove(lhs);
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // 3c (#474, #537). Direct Uchiguri 8/16-bit reload forwarding + load caching:
            if is_gpr(lhs)
                && let Some((w, off, signed)) = parse_r15_imm_subword_rhs_ext(rhs)
            {
                if let Some(sreg) = subword_stores.get(&(w, off)).cloned() {
                    word_stores.retain(|_, v| v != lhs);
                    subword_stores.retain(|_, v| v != lhs);
                    if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                        last_r14_store = None;
                    }
                    if lhs == "r14" {
                        last_r14_imm = None;
                    }
                    if ext_already_satisfied(reg_ext.get(&sreg).copied(), w, signed) {
                        if lhs != sreg {
                            propagate_reg_ext(&mut reg_ext, lhs, &sreg);
                            subword_stores.insert((w, off), lhs.to_string());
                            prev_mov = Some((lhs, ""));
                            out.push(format!("\t{lhs} = {sreg}"));
                        }
                    } else {
                        let kind = if w == 1 { "b0" } else { "l" };
                        let sfx = if signed { "(s)" } else { "(u)" };
                        reg_ext.insert(lhs.to_string(), (w, signed));
                        subword_stores.insert((w, off), lhs.to_string());
                        prev_mov = None;
                        out.push(format!("\t{lhs} = {sreg}.{kind} {sfx}"));
                    }
                    i += 1;
                    continue;
                }
                word_stores.retain(|_, v| v != lhs);
                subword_stores.retain(|_, v| v != lhs);
                subword_stores.insert((w, off), lhs.to_string());
                reg_ext.insert(lhs.to_string(), (w, signed));
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                prev_mov = None;
                out.push(lines[i].to_string());
                i += 1;
                continue;
            }

            // 3d (#537). `rD = b/h/[r15+r14]` reload forwarding when `r14` already holds `off`:
            if let Some(off) = last_r14_imm
                && let Some((ld_dst, ld_w, ld_signed)) = parse_r15_r14_load(trimmed)
            {
                if ld_w == 4
                    && let Some(sreg) = word_stores.get(&off).cloned()
                {
                    if ld_dst != sreg {
                        word_stores.retain(|_, v| v != ld_dst);
                        subword_stores.retain(|_, v| v != ld_dst);
                        word_stores.insert(off, ld_dst.to_string());
                        propagate_reg_ext(&mut reg_ext, ld_dst, &sreg);
                        if ld_dst == "r14" {
                            last_r14_imm = None;
                        }
                        if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == ld_dst) {
                            last_r14_store = None;
                        }
                        out.push(format!("\t{ld_dst} = {sreg}"));
                    }
                    i += 1;
                    continue;
                }
                if matches!(ld_w, 1 | 2)
                    && let Some(sreg) = subword_stores.get(&(ld_w, off)).cloned()
                {
                    word_stores.retain(|_, v| v != ld_dst);
                    subword_stores.retain(|_, v| v != ld_dst);
                    if ld_dst == "r14" {
                        last_r14_imm = None;
                    }
                    if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == ld_dst) {
                        last_r14_store = None;
                    }
                    if ext_already_satisfied(reg_ext.get(&sreg).copied(), ld_w, ld_signed) {
                        if ld_dst != sreg {
                            propagate_reg_ext(&mut reg_ext, ld_dst, &sreg);
                            subword_stores.insert((ld_w, off), ld_dst.to_string());
                            out.push(format!("\t{ld_dst} = {sreg}"));
                        }
                    } else {
                        let kind = if ld_w == 1 { "b0" } else { "l" };
                        let sfx = if ld_signed { "(s)" } else { "(u)" };
                        reg_ext.insert(ld_dst.to_string(), (ld_w, ld_signed));
                        subword_stores.insert((ld_w, off), ld_dst.to_string());
                        out.push(format!("\t{ld_dst} = {sreg}.{kind} {sfx}"));
                    }
                    i += 1;
                    continue;
                }
            }

            // General register write `rD = ...`: invalidate cached entries using `rD`.
            if is_gpr(lhs) {
                word_stores.retain(|_, v| v != lhs);
                subword_stores.retain(|_, v| v != lhs);
                if let Some((w, signed)) = parse_subword_load_rhs(rhs) {
                    reg_ext.insert(lhs.to_string(), (w, signed));
                } else {
                    reg_ext.remove(lhs);
                }
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if lhs == "r15" {
                    word_stores.clear();
                    subword_stores.clear();
                    last_r14_store = None;
                }
            } else if lhs == "r1_r0" {
                word_stores.retain(|_, v| v != "r0" && v != "r1");
                subword_stores.retain(|_, v| v != "r0" && v != "r1");
                reg_ext.remove("r0");
                reg_ext.remove("r1");
                if last_r14_store
                    .as_ref()
                    .is_some_and(|(_, _, r)| r == "r0" || r == "r1")
                {
                    last_r14_store = None;
                }
            }
        } else if let Some((lhs, _)) = trimmed.split_once(" += ") {
            let lhs = lhs.trim();
            if is_gpr(lhs) {
                word_stores.retain(|_, v| v != lhs);
                subword_stores.retain(|_, v| v != lhs);
                reg_ext.remove(lhs);
                if last_r14_store.as_ref().is_some_and(|(_, _, r)| r == lhs) {
                    last_r14_store = None;
                }
                if lhs == "r14" {
                    last_r14_imm = None;
                }
                if lhs == "r15" {
                    word_stores.clear();
                    subword_stores.clear();
                    last_r14_store = None;
                }
            } else {
                // Memory RMW (`[rA+0] += rV`) or `sp += imm`: conservatively clear memory cache
                // except function-private SSA slots, which no pointer can reach (#523, #537).
                word_stores.retain(|&wo, _| private.contains(&wo));
                subword_stores.retain(|&(_, so), _| private.contains(&so));
                if last_r14_store
                    .as_ref()
                    .is_some_and(|&(_, so, _)| !private.contains(&so))
                {
                    last_r14_store = None;
                }
            }
        } else if trimmed.starts_with("r1_r0 >>>=") || trimmed.starts_with("r1_r0 >>=") {
            word_stores.retain(|_, v| v != "r0" && v != "r1");
            subword_stores.retain(|_, v| v != "r0" && v != "r1");
            reg_ext.remove("r0");
            reg_ext.remove("r1");
            if last_r14_store
                .as_ref()
                .is_some_and(|(_, _, r)| r == "r0" || r == "r1")
            {
                last_r14_store = None;
            }
        } else {
            word_stores.clear();
            subword_stores.clear();
            reg_ext.clear();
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

        // #451: Intra-BB backward dead-store elimination for reused SSA slots (`ssa_offs`).
        // Precompute `r14_imm_at[idx]` (forward) so backward scan knows `[r15+r14]` offsets.
        let mut r14_at: Vec<Option<(usize, u32)>> = vec![None; end - start];
        let mut cur_r14: Option<(usize, u32)> = None;
        for idx in start..end {
            if drop[idx] {
                continue;
            }
            let t = lines[idx].trim();
            if t.ends_with(':')
                || t.starts_with("call ")
                || t.starts_with("goto ")
                || t.starts_with("if ")
                || t.starts_with("ifs ")
                || t == "}"
                || t == "rts"
                || t.starts_with("{pc")
            {
                cur_r14 = None;
                continue;
            }
            r14_at[idx - start] = cur_r14;
            if let Some(imm_s) = t.strip_prefix("r14 = ")
                && let Ok(off) = imm_s.trim().parse::<u32>()
            {
                cur_r14 = Some((idx, off));
            } else if let Some((lhs, _)) = t.split_once(" = ")
                && lhs.trim() == "r14"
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
            // #512: a conditional branch or call keeps the fallthrough path live, so a
            // byte stays killed only if it is also dead on the other path.
            if t.starts_with("call ") || t.starts_with("if ") || t.starts_with("goto ") {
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
                        if r14_idx + 1 == idx {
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

fn parse_r15_imm_subword_rhs_ext(s: &str) -> Option<(u8, u32, bool)> {
    let (base, signed) = if let Some(b) = s.strip_suffix(" (s)") {
        (b.trim(), true)
    } else if let Some(b) = s.strip_suffix(" (u)") {
        (b.trim(), false)
    } else {
        return None;
    };
    let (w, off) = parse_r15_imm_subword(base)?;
    Some((w, off, signed))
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

fn propagate_reg_ext(reg_ext: &mut HashMap<String, (u8, bool)>, dst: &str, src: &str) {
    if let Some(&ext) = reg_ext.get(src) {
        reg_ext.insert(dst.to_string(), ext);
    } else {
        reg_ext.remove(dst);
    }
}

fn ext_already_satisfied(known: Option<(u8, bool)>, req_w: u8, req_signed: bool) -> bool {
    let Some((kw, ksigned)) = known else {
        return false;
    };
    (kw == req_w && ksigned == req_signed) || (kw < req_w && (!ksigned || req_signed))
}

fn parse_reg_ext_rhs(rhs: &str) -> Option<(&str, u8, bool)> {
    let (base, signed) = if let Some(b) = rhs.strip_suffix(" (s)") {
        (b.trim(), true)
    } else if let Some(b) = rhs.strip_suffix(" (u)") {
        (b.trim(), false)
    } else {
        return None;
    };
    let (src, kind) = base.split_once('.')?;
    if !is_gpr(src) {
        return None;
    }
    match kind {
        "b0" => Some((src, 1, signed)),
        "l" => Some((src, 2, signed)),
        _ => None,
    }
}

fn parse_subword_load_rhs(rhs: &str) -> Option<(u8, bool)> {
    let (base, signed) = if let Some(b) = rhs.strip_suffix(" (s)") {
        (b.trim(), true)
    } else if let Some(b) = rhs.strip_suffix(" (u)") {
        (b.trim(), false)
    } else {
        return None;
    };
    if base.starts_with("b[") && base.ends_with(']') {
        Some((1, signed))
    } else if base.starts_with("h[") && base.ends_with(']') {
        Some((2, signed))
    } else {
        None
    }
}

/// Folds 3-instruction scratch register steps (`rT = rX; rT += imm; rX = rT` -> `rX += imm`)
/// when `rT` is a scratch register (`r0`–`r3`) dead immediately after, and folds countdown
/// loops (`rX += -1; if (rX != 0) goto L` -> `if (--rX != 0) goto L`).
fn peephole_loop_and_step(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut step_out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0;
    while i < lines.len() {
        // #479: Fold 4-insn narrow counter step:
        //   `rT = rX; rT += imm; rC = rT.b0 (u); rX = rC` -> `rX += imm; rX = rX.b0 (u)`
        if i + 3 < lines.len()
            && let Some((rt, rx)) = parse_reg_mov(lines[i].trim())
            && rt != rx
            && is_scratch_gpr(rt)
            && let Some((rt2, imm)) = parse_reg_add_imm(lines[i + 1].trim())
            && rt2 == rt
            && let Some((rc_raw, ext_rhs)) = lines[i + 2].trim().split_once(" = ")
            && is_scratch_gpr(rc_raw.trim())
            && rc_raw.trim() != rx
            && let Some((ext_src, w, false)) = parse_reg_ext_rhs(ext_rhs.trim())
            && ext_src == rt
            && let Some((rx2, rc2)) = parse_reg_mov(lines[i + 3].trim())
            && rx2 == rx
            && rc2 == rc_raw.trim()
            && is_reg_dead_after(&lines[i + 4..], rt)
            && (rc_raw.trim() == rt || is_reg_dead_after(&lines[i + 4..], rc_raw.trim()))
        {
            let suffix = if w == 1 { "b0 (u)" } else { "l (u)" };
            step_out.push(format!("\t{rx} += {imm}"));
            step_out.push(format!("\t{rx} = {rx}.{suffix}"));
            i += 4;
            continue;
        }
        // #479: Fold 3-insn narrow counter step:
        //   `rT = rX; rT += imm; rX = rT.b0 (u)` -> `rX += imm; rX = rX.b0 (u)`
        if i + 2 < lines.len()
            && let Some((rt, rx)) = parse_reg_mov(lines[i].trim())
            && rt != rx
            && is_scratch_gpr(rt)
            && let Some((rt2, imm)) = parse_reg_add_imm(lines[i + 1].trim())
            && rt2 == rt
            && let Some((rx2, ext_rhs)) = lines[i + 2].trim().split_once(" = ")
            && rx2.trim() == rx
            && let Some((ext_src, w, false)) = parse_reg_ext_rhs(ext_rhs.trim())
            && ext_src == rt
            && is_reg_dead_after(&lines[i + 3..], rt)
        {
            let suffix = if w == 1 { "b0 (u)" } else { "l (u)" };
            step_out.push(format!("\t{rx} += {imm}"));
            step_out.push(format!("\t{rx} = {rx}.{suffix}"));
            i += 3;
            continue;
        }
        if i + 2 < lines.len()
            && let Some((rt, rx)) = parse_reg_mov(lines[i].trim())
            && rt != rx
            && is_scratch_gpr(rt)
            && let Some((rt2, imm)) = parse_reg_add_imm(lines[i + 1].trim())
            && rt2 == rt
        {
            // #481 / #488: Also fold when independent instructions sit between `rT += imm` and `rX = rT`.
            let max_k = (i + 12).min(lines.len());
            let mut matched_k: Option<usize> = None;
            for (k, raw) in lines.iter().enumerate().take(max_k).skip(i + 2) {
                let kt = raw.trim();
                if let Some((rx2, rt3)) = parse_reg_mov(kt)
                    && rx2 == rx
                    && rt3 == rt
                    && is_reg_dead_after(&lines[k + 1..], rt)
                {
                    matched_k = Some(k);
                    break;
                }
                if kt.is_empty()
                    || kt.starts_with(';')
                    || kt.starts_with('.')
                    || kt.ends_with(':')
                    || kt.starts_with("call ")
                    || kt.starts_with("goto ")
                    || kt.starts_with("if ")
                    || kt.starts_with("ifs ")
                    || kt.starts_with('{')
                    || kt == "}"
                    || kt == "rts"
                    || line_mentions_reg(kt, rt)
                    || line_mentions_reg(kt, rx)
                {
                    break;
                }
            }
            if let Some(k) = matched_k {
                for raw in &lines[i + 2..k] {
                    step_out.push((*raw).to_string());
                }
                step_out.push(format!("\t{rx} += {imm}"));
                i = k + 1;
                continue;
            }
        }
        step_out.push(lines[i].to_string());
        i += 1;
    }

    // Second sweep: fold `rX += -1; if (rX != 0) goto L` -> `if (--rX != 0) goto L`,
    // and `rI = rI << 1; rI = h[rB+rI] (s)/(u)` -> `rI = h[rB+rI<<1] (s)/(u)`
    // (and `rI = rI << 2; rI = [rB+rI]` -> `rI = [rB+rI<<2]`).
    let mut out: Vec<String> = Vec::with_capacity(step_out.len());
    let mut j = 0;
    while j < step_out.len() {
        if j + 1 < step_out.len()
            && let Some((rx, imm)) = parse_reg_add_imm(step_out[j].trim())
            && imm == -1
            && let Some((br_reg, tgt)) = parse_if_ne_zero(step_out[j + 1].trim())
            && br_reg == rx
        {
            out.push(format!("\tif (--{rx} != 0) goto {tgt}"));
            j += 2;
            continue;
        }
        if j + 1 < step_out.len()
            && let Some(folded) =
                try_fold_shift_into_load(step_out[j].trim(), step_out[j + 1].trim())
        {
            out.push(folded);
            j += 2;
            continue;
        }
        // #474: Fold `rD = b[...] (u); rD = rD.b0 (s)` -> `rD = b[...] (s)` (and `h[...] (u)` + `.l (s)`).
        if j + 1 < step_out.len()
            && let Some(folded) =
                try_fold_unsigned_load_to_signed(step_out[j].trim(), step_out[j + 1].trim())
        {
            out.push(folded);
            j += 2;
            continue;
        }
        // #479: Drop redundant `rT = rS.l (u)/(s)` before `h[...] = rT` (and `.b0` before `b[...] = rT`)
        // when `rT` is a dead scratch GPR and `<addr>` does not read `rT`.
        if j + 1 < step_out.len()
            && let Some((rt_raw, rhs)) = step_out[j].trim().split_once(" = ")
            && is_scratch_gpr(rt_raw.trim())
            && let Some((rs, ext_w, _)) = parse_reg_ext_rhs(rhs.trim())
            && let Some((store_lhs_raw, store_rhs)) = step_out[j + 1].trim().split_once(" = ")
            && store_rhs.trim() == rt_raw.trim()
            && ((store_lhs_raw.trim().starts_with("h[")
                && store_lhs_raw.trim().ends_with(']')
                && ext_w == 2)
                || (store_lhs_raw.trim().starts_with("b[")
                    && store_lhs_raw.trim().ends_with(']')
                    && ext_w == 1))
            && !line_mentions_reg(store_lhs_raw.trim(), rt_raw.trim())
            && is_reg_dead_after(&step_out[j + 2..], rt_raw.trim())
        {
            out.push(format!("\t{} = {rs}", store_lhs_raw.trim()));
            j += 2;
            continue;
        }
        // #455: Fold `rT = rS; <use rT>` when `rT` is a scratch GPR (`r0`..`r3`), `rS` is a GPR,
        // and `rT` is dead after the next instruction.
        if j + 1 < step_out.len()
            && let Some((rt, rs)) = parse_reg_mov(step_out[j].trim())
            && is_scratch_gpr(rt)
            && rt != rs
            && let Some(folded) =
                try_fold_scratch_copy_into_next(rt, rs, step_out[j + 1].trim(), &step_out[j + 2..])
        {
            if let Some(line) = folded {
                out.push(line);
            }
            j += 2;
            continue;
        }
        out.push(step_out[j].clone());
        j += 1;
    }

    // Third sweep (#481): Fold `[rP+0]` / `h[rP+0]` / `b[rP+0]` + `rP += 4|2|1`
    // into post-increment `[rP++=4]` / `h[rP++=2]` / `b[rP++=1]` when `rP` is untouched in between.
    post_inc::fold_copy_through_increment(&mut out);
    let mut final_out: Vec<String> = Vec::with_capacity(out.len());
    for line in out {
        let t = line.trim();
        if let Some((rp, step)) = parse_reg_add_imm(t)
            && matches!(step, 1 | 2 | 4)
            && try_fold_post_inc(&mut final_out, rp, step as u8)
        {
            continue;
        }
        final_out.push(line);
    }

    let mut res = final_out.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

fn try_fold_post_inc(prev_lines: &mut [String], rp: &str, step: u8) -> bool {
    let needle = format!("[{rp}+0]");
    let repl = format!("[{rp}++={step}]");
    let mut idx = prev_lines.len();
    while idx > 0 {
        idx -= 1;
        let t = prev_lines[idx].trim();
        if t.is_empty() || t.starts_with(';') {
            continue;
        }
        // #499: step over a predicated `if (...) { ... }` block that does not touch `rp`.
        if t == "}" {
            match post_inc::skip_pred_block_back(prev_lines, idx, rp) {
                Some(open) => {
                    idx = open;
                    continue;
                }
                None => return false,
            }
        }
        if t.ends_with(':')
            || t.starts_with('.')
            || t.starts_with("call ")
            || t.starts_with("goto ")
            || t.starts_with("if ")
            || t.starts_with("ifs ")
            || t.starts_with('{')
            || t == "}"
            || t == "rts"
            || t.starts_with("[--sp]")
        {
            return false;
        }
        if t.contains(&needle)
            && let Some((lhs, rhs)) = t.split_once(" = ")
        {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            let width_ok = match step {
                1 => lhs.starts_with("b[") || rhs.starts_with("b["),
                2 => lhs.starts_with("h[") || rhs.starts_with("h["),
                4 => lhs.starts_with('[') || rhs.starts_with('['),
                _ => false,
            };
            // Ensure the value being loaded into / stored from is not `rp` itself.
            let val_reg = if lhs.contains(&needle) { rhs } else { lhs };
            if width_ok && is_gpr(val_reg) && val_reg != rp {
                prev_lines[idx] = prev_lines[idx].replacen(&needle, &repl, 1);
                return true;
            }
            return false;
        }
        if line_mentions_reg(t, rp) {
            return false;
        }
    }
    false
}

fn parse_if_cmp_goto(line: &str) -> Option<(&str, &str, &str, &str, &str)> {
    let (kw, rest) = if let Some(r) = line.strip_prefix("ifs (") {
        ("ifs", r)
    } else if let Some(r) = line.strip_prefix("if (") {
        ("if", r)
    } else {
        return None;
    };
    let (cond, tgt) = rest.split_once(") goto ")?;
    let tgt = tgt.trim();
    if !tgt.starts_with(".L_") {
        return None;
    }
    let parts: Vec<&str> = cond.split_whitespace().collect();
    if parts.len() != 3 {
        return None;
    }
    let (lhs, op, rhs) = (parts[0], parts[1], parts[2]);
    if !matches!(op, "==" | "!=" | "<" | "<=" | ">" | ">=") {
        return None;
    }
    if !is_gpr(lhs) {
        return None;
    }
    if !(is_gpr(rhs) || rhs.parse::<u8>().is_ok_and(|n| n <= 63)) {
        return None;
    }
    Some((kw, lhs, op, rhs, tgt))
}

fn invert_cmp_op(op: &str) -> &'static str {
    match op {
        "==" => "!=",
        "!=" => "==",
        "<" => ">=",
        "<=" => ">",
        ">" => "<=",
        ">=" => "<",
        _ => unreachable!(),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PackKind {
    Alu,
    Mem,
}

/// #496: Converts rotated unused-counter loops:
///   `rIdx = 0; .L_hdr: if (rIdx >= rEnd) goto .L_exit; .L_body: ... rIdx += 1; if (rIdx < rEnd) goto .L_body`
/// into 1-instruction DJNZ countdown loops (`if (--rIdx != 0) goto .L_body`).
fn peephole_djnz_loops(asm: &str) -> String {
    let mut lines: Vec<String> = asm.lines().map(str::to_string).collect();
    let mut h = 0usize;
    while h + 5 < lines.len() {
        let Some(hdr_lbl) = lines[h].trim().strip_suffix(':') else {
            h += 1;
            continue;
        };
        if !hdr_lbl.starts_with(".L_") {
            h += 1;
            continue;
        }
        let Some((kw, r_idx, op, r_end, exit_lbl)) = parse_if_cmp_goto(lines[h + 1].trim()) else {
            h += 1;
            continue;
        };
        if kw != "if" || op != ">=" || !is_gpr(r_idx) || !is_gpr(r_end) || r_idx == r_end {
            h += 1;
            continue;
        }
        let Some(body_lbl) = lines[h + 2].trim().strip_suffix(':') else {
            h += 1;
            continue;
        };
        if !body_lbl.starts_with(".L_") {
            h += 1;
            continue;
        }

        // Scan single-BB body up to `rIdx += 1` + `if (rIdx < rEnd) goto .L_body`.
        let expected_latch = format!("if ({r_idx} < {r_end}) goto {body_lbl}");
        let expected_inc = format!("{r_idx} += 1");
        let mut l_opt: Option<usize> = None;
        let mut body_clean = true;
        for (k, line) in lines.iter().enumerate().skip(h + 3) {
            let kt = line.trim();
            if kt == expected_latch {
                l_opt = Some(k);
                break;
            }
            if kt.ends_with(':')
                || kt.starts_with("call ")
                || kt.starts_with("goto ")
                || kt.starts_with("if ")
                || kt.starts_with("ifs ")
                || kt == "rts"
            {
                body_clean = false;
                break;
            }
            if kt == expected_inc
                && lines.get(k + 1).map(|s| s.trim()) == Some(expected_latch.as_str())
            {
                continue;
            }
            if line_mentions_reg(kt, r_idx) || line_mentions_reg(kt, r_end) {
                body_clean = false;
                break;
            }
        }
        let Some(l) = l_opt else {
            h += 1;
            continue;
        };
        if !body_clean || l < h + 4 || lines[l - 1].trim() != expected_inc {
            h += 1;
            continue;
        }
        // Only safe if `rIdx` is dead after the loop (e.g. scratch or exit doesn't read it).
        let exit_idx_opt = lines
            .iter()
            .position(|s| s.trim().strip_suffix(':') == Some(exit_lbl));
        let r_idx_dead = exit_idx_opt.is_some_and(|ei| is_reg_dead_after(&lines[ei + 1..], r_idx));
        if !r_idx_dead {
            h += 1;
            continue;
        }

        // Find `rIdx = 0` in preheader.
        let zero_pat = format!("{r_idx} = 0");
        let mut zero_idx: Option<usize> = None;
        for p in (h.saturating_sub(8)..h).rev() {
            let pt = lines[p].trim();
            if pt == zero_pat {
                zero_idx = Some(p);
                break;
            }
            if pt.ends_with(':')
                || pt.starts_with("call ")
                || pt.starts_with("goto ")
                || pt.starts_with("if ")
                || pt.starts_with("ifs ")
                || line_mentions_reg(pt, r_idx)
                || line_mentions_reg(pt, r_end)
            {
                break;
            }
        }
        let Some(zi) = zero_idx else {
            h += 1;
            continue;
        };

        let r_idx_s = r_idx.to_string();
        let r_end_s = r_end.to_string();
        let exit_s = exit_lbl.to_string();
        let body_s = body_lbl.to_string();
        lines[zi] = format!("\t{r_idx_s} = {r_end_s}");
        lines[h + 1] = format!("\tif ({r_idx_s} == 0) goto {exit_s}");
        lines[l] = format!("\tif (--{r_idx_s} != 0) goto {body_s}");
        lines.remove(l - 1);
        h += 1;
    }

    let mut res = lines.join("\n");
    if asm.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// #490: Conservative intra-BB dual-issue parallel instruction packer (`insnA # insnB`).
/// Pairs independent adjacent ALU+ALU or ALU+Mem instructions while never packing
/// `r1_r0 = ...` (AC79 360 MHz silicon erratum) or two memory operations.
fn peephole_parallel_pack(asm: &str) -> String {
    let lines: Vec<&str> = asm.lines().collect();
    let mut out: Vec<String> = Vec::with_capacity(lines.len());
    let mut i = 0usize;
    let mut in_pred_block = false;

    while i < lines.len() {
        let t = lines[i].trim();
        if t.ends_with('{') {
            in_pred_block = true;
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }
        if t == "}" {
            in_pred_block = false;
            out.push(lines[i].to_string());
            i += 1;
            continue;
        }
        if !in_pred_block
            && i + 1 < lines.len()
            && let Some((ka, ra, wa)) = classify_packable(t)
            && let t2 = lines[i + 1].trim()
            && !t2.ends_with('{')
            && let Some((kb, rb, wb)) = classify_packable(t2)
            && ka != kb
            && (wa & wb) == 0
            && (wa & rb) == 0
            && (ra & wb) == 0
        {
            if ka == PackKind::Alu {
                out.push(format!("\t{t} # {t2}"));
            } else {
                out.push(format!("\t{t2} # {t}"));
            }
            i += 2;
            continue;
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

fn classify_packable(t: &str) -> Option<(PackKind, u16, u16)> {
    if t.is_empty()
        || t.starts_with(';')
        || t.starts_with('.')
        || t.ends_with(':')
        || t.contains('#')
        || t.starts_with("r1_r0")
        || t.starts_with("call ")
        || t.starts_with("goto ")
        || t.starts_with("if ")
        || t.starts_with("ifs ")
        || t == "rts"
        || t == "nop"
        || t.starts_with('[')
        || t.starts_with("b[")
        || t.starts_with("h[")
        || t.starts_with('{')
    {
        if let Some((lhs, rhs)) = t.split_once(" = ") {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if let Some(sn) = parse_gpr_idx(rhs)
                && sn <= 7
                && let Some((rmask, wmask)) = parse_pack_mem_store(lhs)
            {
                return Some((PackKind::Mem, rmask | (1u16 << sn), wmask));
            }
        }
        return None;
    }

    if let Some((lhs, imm_s)) = t.split_once(" += ") {
        let rn = parse_gpr_idx(lhs.trim())?;
        let imm: i32 = imm_s.trim().parse().ok()?;
        if (-8..=7).contains(&imm) {
            let bit = 1u16 << rn;
            return Some((PackKind::Alu, bit, bit));
        }
        return None;
    }

    let (lhs, rhs) = t.split_once(" = ")?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    let dn = parse_gpr_idx(lhs)?;
    let dbit = 1u16 << dn;

    // Small immediate load `rD = 0..=15`
    if let Ok(imm) = rhs.parse::<u32>() {
        return (imm <= 15).then_some((PackKind::Alu, 0, dbit));
    }
    // Register move `rD = rS`
    if let Some(sn) = parse_gpr_idx(rhs) {
        return Some((PackKind::Alu, 1u16 << sn, dbit));
    }
    // Simple short-form memory load (Slot B: `r0..=r7` only, unsigned subwords only).
    if dn <= 7
        && let Some((rmask, wmask)) = parse_pack_mem_load(rhs)
    {
        return Some((PackKind::Mem, rmask, wmask | dbit));
    }
    // `rD = smin(rD, rS)` / `rD = smax(rD, rS)`
    if let Some(inner) = rhs
        .strip_prefix("smin(")
        .or_else(|| rhs.strip_prefix("smax("))
        .and_then(|s| s.strip_suffix(')'))
        && let Some((a, b)) = inner.split_once(',')
        && let (Some(an), Some(bn)) = (parse_gpr_idx(a.trim()), parse_gpr_idx(b.trim()))
        && an == dn
    {
        return Some((PackKind::Alu, (1u16 << an) | (1u16 << bn), dbit));
    }
    // `rD = rS.l (u)` / `rD = rS.b0 (u)`
    if let Some((sreg, _, false)) = parse_reg_ext_rhs(rhs)
        && let Some(sn) = parse_gpr_idx(sreg)
    {
        return Some((PackKind::Alu, 1u16 << sn, dbit));
    }
    // 3-register ALU `rD = rA op rB`
    for op in [" + ", " - ", " & ", " | ", " ^ "] {
        if let Some((a, b)) = rhs.split_once(op)
            && let (Some(an), Some(bn)) = (parse_gpr_idx(a.trim()), parse_gpr_idx(b.trim()))
        {
            return Some((PackKind::Alu, (1u16 << an) | (1u16 << bn), dbit));
        }
    }
    // Immediate shift `rD = rA <<|>>|>>> k`
    for op in [" << ", " >>> ", " >> "] {
        if let Some((a, sh)) = rhs.split_once(op)
            && let Some(an) = parse_gpr_idx(a.trim())
            && let Ok(k) = sh.trim().parse::<u8>()
            && k <= 31
        {
            return Some((PackKind::Alu, 1u16 << an, dbit));
        }
    }
    None
}

fn parse_pack_mem_store(lhs: &str) -> Option<(u16, u16)> {
    if let Some(inner) = lhs.strip_prefix("b[").and_then(|s| s.strip_suffix(']')) {
        return parse_pack_addr(inner, 1, 15, false);
    }
    if let Some(inner) = lhs.strip_prefix("h[").and_then(|s| s.strip_suffix(']')) {
        return parse_pack_addr(inner, 2, 30, true);
    }
    if let Some(inner) = lhs.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return parse_pack_addr(inner, 4, 60, true);
    }
    None
}

fn parse_pack_mem_load(rhs: &str) -> Option<(u16, u16)> {
    if let Some(base) = rhs.strip_suffix(" (u)") {
        let base = base.trim();
        if let Some(inner) = base.strip_prefix("b[").and_then(|s| s.strip_suffix(']')) {
            return parse_pack_addr(inner, 1, 15, false);
        }
        if let Some(inner) = base.strip_prefix("h[").and_then(|s| s.strip_suffix(']')) {
            return parse_pack_addr(inner, 2, 30, false);
        }
        return None;
    }
    if rhs.ends_with(" (s)") {
        return None;
    }
    if let Some(inner) = rhs.strip_prefix('[').and_then(|s| s.strip_suffix(']')) {
        return parse_pack_addr(inner, 4, 60, true);
    }
    None
}

fn parse_pack_addr(
    inner: &str,
    step: u32,
    max_off: u32,
    allow_post_inc: bool,
) -> Option<(u16, u16)> {
    if allow_post_inc && let Some((rstr, st)) = inner.split_once("++=") {
        let rn = parse_gpr_idx(rstr.trim())?;
        let s: u32 = st.trim().parse().ok()?;
        if rn <= 7 && s == step {
            let bit = 1u16 << rn;
            return Some((bit, bit));
        }
        return None;
    }
    if let Some((rstr, off_s)) = inner.split_once('+') {
        let rn = parse_gpr_idx(rstr.trim())?;
        let off: u32 = off_s.trim().parse().ok()?;
        if rn <= 7 && off <= max_off && off.is_multiple_of(step) {
            return Some((1u16 << rn, 0));
        }
    }
    None
}

fn is_scratch_gpr(r: &str) -> bool {
    matches!(r, "r0" | "r1" | "r2" | "r3")
}

fn parse_reg_mov(line: &str) -> Option<(&str, &str)> {
    let (lhs, rhs) = line.split_once(" = ")?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    (is_gpr(lhs) && is_gpr(rhs)).then_some((lhs, rhs))
}

fn parse_reg_add_imm(line: &str) -> Option<(&str, i32)> {
    if let Some((lhs, rhs)) = line.split_once(" += ") {
        let lhs = lhs.trim();
        if is_gpr(lhs)
            && let Ok(imm) = rhs.trim().parse::<i32>()
        {
            return Some((lhs, imm));
        }
    }
    if let Some((lhs, rhs)) = line.split_once(" = ") {
        let lhs = lhs.trim();
        if is_gpr(lhs)
            && let Some(rest) = rhs.trim().strip_prefix(lhs)
            && let Some(imm_s) = rest.strip_prefix(" + ")
            && let Ok(imm) = imm_s.trim().parse::<i32>()
        {
            return Some((lhs, imm));
        }
    }
    None
}

fn parse_if_ne_zero(line: &str) -> Option<(&str, &str)> {
    let rest = line.strip_prefix("if (")?;
    let (cond, tgt) = rest.split_once(") goto ")?;
    let reg = cond.trim().strip_suffix(" != 0")?.trim();
    is_gpr(reg).then_some((reg, tgt.trim()))
}

/// Folds `rI = rS << 1; rI = h[rB+rI] (s)/(u)` -> `rI = h[rB+rS<<1] (s)/(u)`
/// and `rI = rS << 2; rI = [rB+rI]` -> `rI = [rB+rS<<2]` when `rI` is overwritten by the load.
fn try_fold_shift_into_load(shift_line: &str, load_line: &str) -> Option<String> {
    let (slhs, srhs) = shift_line.split_once(" = ")?;
    let ri = slhs.trim();
    if !is_gpr(ri) {
        return None;
    }
    let (src, sh_s) = srhs.trim().split_once(" << ")?;
    let src = src.trim();
    if !is_gpr(src) {
        return None;
    }
    let sh: u8 = sh_s.trim().parse().ok()?;
    if sh != 1 && sh != 2 {
        return None;
    }
    let (llhs, lrhs) = load_line.split_once(" = ")?;
    if llhs.trim() != ri {
        return None;
    }
    let lrhs = lrhs.trim();
    if sh == 1 {
        let (body, sfx) = if let Some(b) = lrhs.strip_suffix(" (s)") {
            (b.trim(), " (s)")
        } else if let Some(b) = lrhs.strip_suffix(" (u)") {
            (b.trim(), " (u)")
        } else {
            return None;
        };
        let inner = body.strip_prefix("h[")?.strip_suffix(']')?;
        let (base, idx) = inner.split_once('+')?;
        if is_gpr(base.trim()) && idx.trim() == ri && base.trim() != ri {
            return Some(format!("\t{ri} = h[{}+{src}<<1]{sfx}", base.trim()));
        }
    } else if sh == 2 {
        let inner = lrhs.strip_prefix('[')?.strip_suffix(']')?;
        let (base, idx) = inner.split_once('+')?;
        if is_gpr(base.trim()) && idx.trim() == ri && base.trim() != ri {
            return Some(format!("\t{ri} = [{}+{src}<<2]", base.trim()));
        }
    }
    None
}

/// #474: Folds `rD = b[...] (u); rD = rD.b0 (s)` -> `rD = b[...] (s)` and
/// `rD = h[...] (u); rD = rD.l (s)` -> `rD = h[...] (s)`.
fn try_fold_unsigned_load_to_signed(load_line: &str, ext_line: &str) -> Option<String> {
    let (dlhs, drhs) = load_line.split_once(" = ")?;
    let rd = dlhs.trim();
    if !is_gpr(rd) {
        return None;
    }
    let body = drhs.trim().strip_suffix(" (u)")?.trim();
    let is_byte = body.starts_with("b[") && body.ends_with(']');
    let is_half = body.starts_with("h[") && body.ends_with(']');
    if !is_byte && !is_half {
        return None;
    }
    let (elhs, erhs) = ext_line.split_once(" = ")?;
    if elhs.trim() != rd {
        return None;
    }
    let expected = if is_byte {
        format!("{rd}.b0 (s)")
    } else {
        format!("{rd}.l (s)")
    };
    if erhs.trim() == expected {
        Some(format!("\t{rd} = {body} (s)"))
    } else {
        None
    }
}

/// #455: Folds `rT = rS; <next>` into `<next with rT replaced by rS>` when `rT` (`r0`/`r1`)
/// is dead after `<next>` and `<next>` is a pure GPR/memory/mul64 instruction where `rS` is
/// unconditionally valid in place of `rT`.
///
/// Returns `Some(Some(new_line))` to replace both lines, `Some(None)` if both lines cancel
/// out (e.g. `r0 = r4; r4 = r0`), or `None` if folding is not safe.
fn try_fold_scratch_copy_into_next(
    rt: &str,
    rs: &str,
    next: &str,
    rest: &[String],
) -> Option<Option<String>> {
    if next.is_empty()
        || next.starts_with(';')
        || next.starts_with('.')
        || next.ends_with(':')
        || next.starts_with("call ")
        || next.starts_with("goto ")
        || next.starts_with("if ")
        || next.starts_with("ifs ")
        || next.starts_with('{')
        || next == "}"
        || next == "rts"
    {
        return None;
    }

    // 1. `r1_r0 = rA * rB (s)/(u)`: overwrites both r0 and r1; for r2/r3 require dead after.
    if let Some(rhs) = next.strip_prefix("r1_r0 = ") {
        if !line_mentions_reg(rhs, rt) {
            return None;
        }
        if !matches!(rt, "r0" | "r1") && !is_reg_dead_after(rest, rt) {
            return None;
        }
        let new_rhs = replace_reg_token(rhs, rt, rs);
        return Some(Some(format!("\tr1_r0 = {new_rhs}")));
    }

    // 2. Compound assignment `rD op= rT` where `rD != rT` and `rT` is dead after.
    for op in [" += ", " -= ", " &= ", " |= ", " ^= "] {
        if let Some((lhs, rhs)) = next.split_once(op) {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if is_gpr(lhs) && lhs != rt && rhs == rt && is_reg_dead_after(rest, rt) {
                return Some(Some(format!("\t{lhs}{op}{rs}")));
            }
            return None;
        }
    }

    // 3. Plain assignment `lhs = rhs`.
    let (lhs, rhs) = next.split_once(" = ")?;
    let lhs = lhs.trim();
    let rhs = rhs.trim();
    if rhs.contains("r1_r0") || lhs.contains("r1_r0") {
        return None;
    }

    // 3a. GPR destination: `rD = <rhs>`.
    if is_gpr(lhs) {
        if !line_mentions_reg(rhs, rt) {
            return None;
        }
        // `rD = smin(rD, rS)` / `rD = smax(rD, rS)` requires 1st arg == rD; don't rewrite 1st arg.
        if (rhs.starts_with("smin(") || rhs.starts_with("smax(")) && lhs == rt {
            return None;
        }
        if lhs != rt && !is_reg_dead_after(rest, rt) {
            return None;
        }
        let new_rhs = replace_reg_token(rhs, rt, rs);
        if lhs == new_rhs {
            return Some(None);
        }
        return Some(Some(format!("\t{lhs} = {new_rhs}")));
    }

    // 3b. Memory store: `[...] = rV` / `h[...] = rV` / `b[...] = rV`.
    let is_mem_store = (lhs.starts_with('[') || lhs.starts_with("h[") || lhs.starts_with("b["))
        && lhs.ends_with(']')
        && is_gpr(rhs);
    if is_mem_store && (line_mentions_reg(lhs, rt) || rhs == rt) && is_reg_dead_after(rest, rt) {
        let new_lhs = replace_reg_token(lhs, rt, rs);
        let new_rhs = if rhs == rt { rs } else { rhs };
        return Some(Some(format!("\t{new_lhs} = {new_rhs}")));
    }

    None
}

/// Replaces whole-token occurrences of register `from` (e.g. `"r0"`) with `to` (e.g. `"r4"`),
/// never matching substrings of longer identifiers like `r10` or `r1_r0`.
fn replace_reg_token(s: &str, from: &str, to: &str) -> String {
    let bytes = s.as_bytes();
    let fb = from.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(fb) {
            let before_ok =
                i == 0 || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_');
            let after_idx = i + fb.len();
            let after_ok = after_idx == bytes.len()
                || !(bytes[after_idx].is_ascii_alphanumeric() || bytes[after_idx] == b'_');
            if before_ok && after_ok {
                out.push_str(to);
                i = after_idx;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

/// Conservative forward check: returns `true` if `reg` is definitely overwritten or
/// unreachable before any read in the immediately following straight-line instructions.
fn is_reg_dead_after<S: AsRef<str>>(rest: &[S], reg: &str) -> bool {
    for raw in rest.iter().take(6) {
        let t = raw.as_ref().trim();
        if t.is_empty() || t.starts_with(';') {
            continue;
        }
        // Calls read their register arguments implicitly. A following label
        // cannot prove that an argument register was dead before the call.
        if t.starts_with("call ") {
            return false;
        }
        if t == "rts" || t.starts_with("{pc") {
            // Note: `r0` is the return value at `rts` / `{pc,...}`, so never treat `r0` as dead there.
            return reg != "r0";
        }
        if t.starts_with("goto .L_f") || t.starts_with(".L_f") {
            // In generated Aun functions, `r0..r3` are strictly intra-BB scratch registers
            // and are never live across block boundaries.
            return is_scratch_gpr(reg);
        }
        if t.starts_with("goto ") || t.ends_with(':') {
            return false;
        }
        if t.starts_with("if ") || t.starts_with("ifs ") {
            if line_mentions_reg(t, reg) {
                return false;
            }
            if t.contains(" goto .L_f") && is_scratch_gpr(reg) {
                continue;
            }
            // Branch target might read `reg`; stop conservatively.
            return false;
        }
        if let Some((lhs, rhs)) = t.split_once(" = ") {
            let lhs = lhs.trim();
            let rhs = rhs.trim();
            if line_mentions_reg(rhs, reg) {
                return false;
            }
            if lhs == reg {
                return true;
            }
            if line_mentions_reg(lhs, reg) {
                return false;
            }
            continue;
        }
        if line_mentions_reg(t, reg) {
            return false;
        }
    }
    false
}

fn line_mentions_reg(text: &str, reg: &str) -> bool {
    let bytes = text.as_bytes();
    let rbytes = reg.as_bytes();
    let mut pos = 0;
    while let Some(idx) = text[pos..].find(reg) {
        let abs = pos + idx;
        let before_ok = abs == 0 || !bytes[abs - 1].is_ascii_alphanumeric();
        let after = abs + rbytes.len();
        let after_ok = after >= bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        pos = abs + 1;
    }
    false
}

pub(crate) mod ac79;

#[cfg(test)]
mod tests;
