//! Strictly local Motorola 68000 encoding peephole pass.
//!
//! Runs per function in parallel via `aun_ir::lir_opt::run_parallel_text_peephole`
//! (preserving canonical ordering and `--jobs` determinism). Performs only 1-2 instruction
//! ISA-encoding cleanups with no CFG reconstruction and strict 68000 CCR/volatile preservation.

/// Runs strictly local M68k peephole cleanups over an emitted assembly listing.
pub(crate) fn optimize_asm(asm: &str) -> String {
    aun_ir::lir_opt::run_parallel_text_peephole("m68k.peephole", asm, is_fn_boundary, opt_chunk)
}

fn is_fn_boundary(line: &str) -> bool {
    let t = line.trim();
    if !t.ends_with(':') || t.starts_with(';') {
        return false;
    }
    let lbl = &t[..t.len() - 1];
    lbl == "__aun_start"
        || lbl == "__aun_halt"
        || lbl == "__aun_text_end"
        || lbl == "__aun_data_base"
        || lbl.starts_with("__aun_irq")
        || lbl.starts_with("__aun_mul")
        || lbl.starts_with("__aun_udiv")
        || lbl.starts_with("__aun_sdiv")
        || lbl.starts_with("__ind_")
        || (lbl.starts_with("__fn_") && !lbl.contains("_bb"))
}

fn opt_chunk(chunk: &str) -> String {
    let first = chunk.lines().next().map(str::trim).unwrap_or("");
    if first == "__aun_text_end:" || first == "__aun_data_base:" {
        return chunk.to_string();
    }
    let mut lines: Vec<String> = chunk.lines().map(ToString::to_string).collect();
    for _pass in 0..3 {
        let mut changed = forward_frame_stores(&mut lines);
        let before = lines.len();
        drop_unread_frame_stores(&mut lines);
        changed |= lines.len() != before;
        let mut out: Vec<String> = Vec::with_capacity(lines.len());
        let mut i = 0usize;
        while i < lines.len() {
            let trimmed = lines[i].trim();

            // 1. Eliminate self `movea.l aN, aN` (never affects CCR).
            if let Some((src, dst)) = parse_two_op(trimmed, "movea.l ")
                && src == dst
                && is_areg(src)
            {
                changed = true;
                i += 1;
                continue;
            }

            // 1a. A register tested, or moved to itself, whose condition codes nobody reads.
            //     Hand-written code may still pass them to a routine or return them.
            if let Some((_, op)) = parse_tst(trimmed)
                && is_dreg(op)
                && ccr_overwriter(&lines[i + 1..])
                    .is_some_and(|by| !matches!(by, "bsr" | "jsr" | "rts"))
            {
                changed = true;
                i += 1;
                continue;
            }

            // 1b. Replace `clr.l dN` (6 cyc) with `moveq #0, dN` (4 cyc, identical CCR) (#996).
            if let Some(dst) = trimmed.strip_prefix("clr.l ")
                && is_dreg(dst.trim())
            {
                out.push(format!("    moveq #0, {}", dst.trim()));
                changed = true;
                i += 1;
                continue;
            }

            // 1c. Eliminate back-to-back reg-to-reg pingpong `move.{s} dA, dB; move.{s} dB, dA` (#997).
            // Both instructions set identical N/Z/V=0/C=0 flags for width `{s}`.
            if i + 1 < lines.len()
                && let Some((sz, a, b)) = parse_two_op_sized(trimmed, "move")
                && is_dreg(a)
                && is_dreg(b)
                && a != b
                && let Some((nsz, na, nb)) = parse_two_op_sized(lines[i + 1].trim(), "move")
                && nsz == sz
                && na == b
                && nb == a
            {
                out.push(lines[i].clone());
                changed = true;
                i += 2;
                continue;
            }

            // 2. Fold `move.l #imm, dN` -> `moveq #imm, dN` when imm fits signed 8-bit.
            if let Some((src, dst)) = parse_two_op(trimmed, "move.l ")
                && is_dreg(dst)
                && let Some(v8) = parse_imm_i8(src)
            {
                out.push(format!("    moveq #{v8}, {dst}"));
                changed = true;
                i += 1;
                continue;
            }

            // 3. Eliminate fall-through `bra <lbl>` immediately before `<lbl>:`.
            if let Some(target) = trimmed.strip_prefix("bra ")
                && i + 1 < lines.len()
            {
                let next_t = lines[i + 1].trim();
                if next_t
                    .strip_suffix(':')
                    .is_some_and(|lbl| lbl == target.trim())
                {
                    changed = true;
                    i += 1;
                    continue;
                }
            }

            // 3b. Direct tail-call optimization: `bsr <target>; rts` -> `bra <target>` (#1004).
            // Restrict to compiler-emitted function/runtime symbols so hand-written `asm!`
            // tricks that inspect `(sp)` are never rewritten.
            if let Some(target) = trimmed.strip_prefix("bsr ")
                && (target.trim().starts_with("__fn_") || target.trim().starts_with("__aun_"))
                && i + 1 < lines.len()
                && lines[i + 1].trim() == "rts"
            {
                out.push(format!("    bra {}", target.trim()));
                changed = true;
                i += 2;
                continue;
            }

            // 4. Eliminate dead `moveq #0, dN` immediately overwritten by `moveq #k, dN` or
            //    `move.l src, dN` (when `src` does not reference `dN`).
            if let Some((src, dst)) = parse_two_op(trimmed, "moveq ")
                && src == "#0"
                && is_dreg(dst)
                && i + 1 < lines.len()
            {
                let next_t = lines[i + 1].trim();
                let overwrites_full = parse_two_op(next_t, "moveq ")
                    .is_some_and(|(_, nd)| nd == dst)
                    || parse_two_op(next_t, "move.l ")
                        .is_some_and(|(ns, nd)| nd == dst && !ns.contains(dst));
                if overwrites_full {
                    changed = true;
                    i += 1;
                    continue;
                }
            }

            // 5. Immediate store-to-reload cleanup on non-volatile `a5`-relative `.bss`/RAM (#999):
            //    (a) `move.{s} r1, d16(a5)` followed by `move.{s} d16(a5), r2` (or `movea.l`).
            //    (b) `move.{s} #imm, d16(a5)` followed by `move.{s} d16(a5), r2` (or `movea.l`).
            //    (c) `move.{s} mem_src, d16(a5)` followed by `move.{s} d16(a5), dN` -> load `dN`
            //        directly from `mem_src` then store `dN` to `d16(a5)` (saves 1 memory read).
            if let Some((sz, r1, ea)) = parse_move_reg_to_a5(trimmed)
                && i + 1 < lines.len()
            {
                let next_t = lines[i + 1].trim();
                if let Some((nsz, nea, r2)) = parse_move_a5_to_reg(next_t)
                    && nsz == sz
                    && nea == ea
                {
                    if r1 == r2 {
                        // Store already set identical N/Z flags for dN (or no flags for movea.l).
                        out.push(lines[i].clone());
                        changed = true;
                        i += 2;
                        continue;
                    }
                    if is_areg(r2) && sz == "l" && r2 != "a5" {
                        out.push(lines[i].clone());
                        out.push(format!("    movea.l {r1}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    if is_dreg(r2) && !(sz == "b" && is_areg(r1)) {
                        out.push(lines[i].clone());
                        out.push(format!("    move.{sz} {r1}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                }
            }
            if i + 1 < lines.len()
                && let Some((sz, src, ea)) = parse_two_op_sized(trimmed, "move")
                && is_a5_ea(ea)
                && let Some((nsz, nea, r2)) = parse_move_a5_to_reg(lines[i + 1].trim())
                && nsz == sz
                && nea == ea
            {
                if src.starts_with('#') {
                    if is_areg(r2) && sz == "l" && r2 != "a5" {
                        out.push(lines[i].clone());
                        out.push(format!("    movea.l {src}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                    if is_dreg(r2) {
                        out.push(lines[i].clone());
                        out.push(format!("    move.{sz} {src}, {r2}"));
                        changed = true;
                        i += 2;
                        continue;
                    }
                } else if is_dreg(r2)
                    && !is_dreg(src)
                    && !is_areg(src)
                    && !src.contains(r2)
                    && !src.ends_with(")+")
                    && !src.starts_with("-(")
                {
                    out.push(format!("    move.{sz} {src}, {r2}"));
                    out.push(format!("    move.{sz} {r2}, {ea}"));
                    changed = true;
                    i += 2;
                    continue;
                }
            }

            // 6. Elide redundant `tst.{b,w,l} <op>` immediately after an instruction that
            //    already established the required 68000 condition codes for `<op>` at the same
            //    width (#992).
            if i + 1 < lines.len()
                && let Some((tst_sz, tst_op)) = parse_tst(lines[i + 1].trim())
            {
                let elide = match ccr_effect_for_tst(trimmed, tst_sz, tst_op) {
                    CcrTstMatch::None => false,
                    CcrTstMatch::FullMatch => true,
                    CcrTstMatch::NzOnly => {
                        let c1 = lines.get(i + 2).map(|s| s.trim()).unwrap_or("");
                        let c2 = lines.get(i + 3).map(|s| s.trim()).unwrap_or("");
                        is_nz_only_consumer(c1, c2)
                    }
                };
                if elide {
                    out.push(lines[i].clone());
                    changed = true;
                    i += 2;
                    continue;
                }
            }

            out.push(lines[i].clone());
            i += 1;
        }
        lines = out;
        if !changed {
            break;
        }
    }
    drop_unread_frame_stores(&mut lines);
    merge_masks(&mut lines);
    fold_post_increments(&mut lines);
    let mut res = lines.join("\n");
    if chunk.ends_with('\n') {
        res.push('\n');
    }
    res
}

/// Merges a mask with the zero-extension that follows it:
/// `andi.w #A, dN; andi.l #$FFFF, dN` -> `andi.l #A, dN`.
fn merge_masks(lines: &mut Vec<String>) {
    lines.dedup_by(|next, prev| {
        let Some((sz, a, reg)) = parse_two_op_sized(prev.trim(), "andi") else {
            return false;
        };
        let Some(("l", b, to)) = parse_two_op_sized(next.trim(), "andi") else {
            return false;
        };
        let (Some(a), Some(b)) = (parse_imm_hex(a), parse_imm_hex(b)) else {
            return false;
        };
        let covered = size_bytes(sz) == 4 || b >> (8 * size_bytes(sz)) == 0;
        if !is_dreg(reg) || to != reg || !covered {
            return false;
        }
        *prev = format!("    andi.l #${:08X}, {reg}", a & b);
        true
    });
}

/// Merges `addq.l #size, aN` into the preceding access through `(aN)` as `(aN)+`, if only
/// instructions without `aN` stand between them.
fn fold_post_increments(lines: &mut Vec<String>) {
    const MAX_DISTANCE: usize = 8;
    let mut keep = vec![true; lines.len()];
    for i in 0..lines.len() {
        let Some((step, reg)) = parse_two_op(lines[i].trim(), "addq.l #") else {
            continue;
        };
        if !is_areg(reg) {
            continue;
        }
        let access = lines[..i]
            .iter()
            .enumerate()
            .rev()
            .filter(|(at, _)| keep[*at])
            .take(MAX_DISTANCE)
            .find(|(_, line)| line.contains(reg) || !is_plain_step(line.trim()))
            .map(|(at, _)| at);
        let Some(at) = access else { continue };
        let line = &lines[at];
        let step_size = match step {
            "1" => ".b ",
            "2" => ".w ",
            "4" => ".l ",
            _ => continue,
        };
        let ea = format!("({reg})");
        if is_plain_step(line.trim())
            && line.contains(step_size)
            && line.matches(reg).count() == 1
            && line
                .find(&ea)
                .is_some_and(|p| line[..p].ends_with(' ') && !line[p + ea.len()..].starts_with('+'))
        {
            lines[at] = line.replace(&ea, &format!("{ea}+"));
            keep[i] = false;
        }
    }
    let mut keep = keep.into_iter();
    lines.retain(|_| keep.next().unwrap());
}

/// A sized instruction that continues with the next line and names every register it uses.
fn is_plain_step(t: &str) -> bool {
    let base = t.split(['.', ' ']).next().unwrap_or("");
    matches!(
        base,
        "move"
            | "movea"
            | "moveq"
            | "add"
            | "adda"
            | "addi"
            | "addq"
            | "sub"
            | "suba"
            | "subi"
            | "subq"
            | "and"
            | "andi"
            | "or"
            | "ori"
            | "eor"
            | "eori"
            | "cmp"
            | "cmpa"
            | "cmpi"
            | "tst"
            | "clr"
            | "not"
            | "neg"
            | "ext"
            | "swap"
            | "lsl"
            | "lsr"
            | "asr"
            | "asl"
            | "rol"
            | "ror"
            | "mulu"
            | "muls"
            | "lea"
            | "btst"
            | "bset"
            | "bclr"
            | "bchg"
    )
}

const FRAME_MARKER: &str = "    ; frame ";

/// Comment that starts a function body and tells the peephole which `d16(a5)` range is the
/// function's own static frame, if any.
pub(crate) fn frame_marker(range: Option<(i16, i16)>) -> String {
    range.map_or_else(
        || format!("{FRAME_MARKER}none"),
        |(lo, hi)| format!("{FRAME_MARKER}{lo}..={hi}"),
    )
}

/// Parses a frame marker into its inclusive displacement range.
fn parse_frame_marker(line: &str) -> Option<(i32, i32)> {
    let (lo, hi) = line.strip_prefix(FRAME_MARKER)?.split_once("..=")?;
    Some((lo.parse().ok()?, hi.parse().ok()?))
}

/// Instructions after a register store to a frame slot searched for a reload.
const FORWARD_WINDOW: usize = 8;

/// Lets straight-line readers of an own-frame slot use the register just stored to it.
fn forward_frame_stores(lines: &mut Vec<String>) -> bool {
    let mut changed = false;
    let mut merged = false;
    let mut frame = None;
    for i in 0..lines.len() {
        if lines[i].starts_with(FRAME_MARKER) {
            frame = parse_frame_marker(&lines[i]);
            continue;
        }
        let Some((lo, hi)) = frame else { continue };
        let Some((sz, reg, ea)) = parse_move_reg_to_a5(lines[i].trim()) else {
            continue;
        };
        let (disp, len) = (a5_disp(ea), size_bytes(sz));
        if disp < lo || disp + len - 1 > hi {
            continue;
        }
        let reg = reg.to_string();
        // Big-endian: the register's low bytes sit at the end of the slot.
        let reads_low_part = |rsz: &str, rea: &str| {
            let rlen = size_bytes(rsz);
            is_a5_ea(rea) && rlen <= len && a5_disp(rea) + rlen == disp + len
        };
        let end = (i + 1 + FORWARD_WINDOW).min(lines.len());
        for j in i + 1..end {
            let t = lines[j].trim().to_string();
            if t.starts_with(';') {
                continue;
            }
            // `moveq #0, Dn; move.{b,w} slot, Dn` zero-extends the stored register in place.
            if let Some(("#0", d)) = parse_two_op(&t, "moveq ")
                && d == reg
            {
                if j + 1 < end
                    && let Some((rsz, rea, rd)) = parse_move_a5_to_reg(lines[j + 1].trim())
                    && rd == reg
                    && rsz != "l"
                    && reads_low_part(rsz, rea)
                {
                    let mask = if rsz == "b" { "FF" } else { "FFFF" };
                    lines[j] = format!("    andi.l #$0000{mask:0>4}, {reg}");
                    lines[j + 1].clear();
                    merged = true;
                }
                break;
            }
            let Some(step) = parse_step(&t) else { break };
            if t.contains(&format!("({reg})+")) || t.contains(&format!("-({reg})")) {
                break;
            }
            if let Some(src) = step.src
                && reads_low_part(step.size, src)
                && step.takes_register_source(&reg)
            {
                let at = t.find(src).expect("operand of the line");
                lines[j] = format!("    {}{reg}{}", &t[..at], &t[at + src.len()..]);
                changed = true;
            }
            if step.dst == reg {
                break;
            }
            if !is_dreg(step.dst) && !is_areg(step.dst) {
                // Another slot is fine; any other store may alias this one.
                let to = a5_disp(step.dst);
                if !is_a5_ea(step.dst) || (to < disp + len && disp < to + 4) {
                    break;
                }
            }
        }
    }
    if merged {
        lines.retain(|l| !l.is_empty());
    }
    changed || merged
}

/// A straight-line instruction whose only register or memory result is `dst`, apart from
/// address-register side effects of its addressing modes.
struct Step<'a> {
    mnemonic: &'a str,
    size: &'a str,
    /// Source operand, if there are two operands or the only one is just read.
    src: Option<&'a str>,
    /// `""` if nothing is written.
    dst: &'a str,
}

impl Step<'_> {
    /// Whether the source operand may be the register `reg` instead of memory.
    fn takes_register_source(&self, reg: &str) -> bool {
        match self.mnemonic {
            "move" => is_dreg(reg) || self.size == "l",
            "movea" => self.size == "l",
            "add" | "sub" | "cmp" => is_dreg(self.dst) && (is_dreg(reg) || self.size == "l"),
            "and" | "or" | "mulu" | "muls" => is_dreg(self.dst) && is_dreg(reg),
            "adda" | "suba" | "cmpa" => self.size == "l",
            "tst" => is_dreg(reg),
            _ => false,
        }
    }
}

fn parse_step(t: &str) -> Option<Step<'_>> {
    let (head, rest) = t.split_once(' ')?;
    if rest.contains("pc") || rest.contains("sr") || rest.contains("ccr") || rest.contains("sp") {
        return None;
    }
    let (mnemonic, size) = head.split_once('.').unwrap_or((head, ""));
    let (src, dst) = match split_operands(rest) {
        Some((a, b)) => (Some(a.trim()), b.trim()),
        None => (None, rest.trim()),
    };
    let (src, dst) = match (mnemonic, src) {
        ("cmp" | "cmpi", Some(_)) => (src, if is_dreg(dst) { dst } else { "" }),
        ("cmpa" | "btst", Some(_)) => (src, ""),
        ("tst", None) => (Some(dst), ""),
        (
            "move" | "movea" | "moveq" | "lea" | "add" | "adda" | "addi" | "addq" | "sub" | "suba"
            | "subi" | "subq" | "and" | "andi" | "or" | "ori" | "eor" | "eori" | "mulu" | "muls"
            | "lsl" | "lsr" | "asl" | "asr" | "rol" | "ror",
            Some(_),
        )
        | ("ext" | "swap" | "neg" | "not" | "clr", None) => (src, dst),
        _ => return None,
    };
    Some(Step {
        mnemonic,
        size,
        src,
        dst,
    })
}

/// Deletes register and immediate stores to bytes of the own frame that the function never
/// mentions otherwise. The frame is private: its callers write only parameters into it, and its
/// callees reach it only through addresses this function forms.
fn drop_unread_frame_stores(lines: &mut Vec<String>) {
    // A chunk holds several functions when their labels are exported names such as `main`.
    let starts: Vec<usize> = (0..lines.len())
        .filter(|&i| lines[i].starts_with(FRAME_MARKER))
        .collect();
    let mut dead = vec![false; lines.len()];
    for (k, &start) in starts.iter().enumerate() {
        let end = starts.get(k + 1).copied().unwrap_or(lines.len());
        mark_unread_frame_stores(&lines[start..end], &mut dead[start..end]);
    }
    let mut it = dead.into_iter();
    lines.retain(|_| !it.next().unwrap());
}

/// Marks the stores to delete in one function, whose first line is its frame marker.
fn mark_unread_frame_stores(lines: &[String], dead: &mut [bool]) {
    let Some((lo, hi)) = parse_frame_marker(&lines[0]) else {
        return;
    };
    let mut read = vec![false; (hi - lo + 1) as usize];
    let mut stores: Vec<(usize, i32, i32)> = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if !t.contains("a5") || t.starts_with(';') {
            continue;
        }
        let store = parse_two_op_sized(t, "move").filter(|&(_, src, ea)| {
            is_a5_ea(ea) && (is_dreg(src) || is_areg(src) || src.starts_with('#'))
        });
        if let Some((sz, src, ea)) = store
            && !src.contains("a5")
        {
            let disp = a5_disp(ea);
            stores.push((i, disp, size_bytes(sz)));
            continue;
        }
        let Some(access) = a5_access(t) else {
            // An address of unknown extent, or the base register itself.
            return;
        };
        match access {
            A5Access::AddrOf(disp) => {
                // `lea`/`pea` of an unrelated global outside `[lo..=hi]` cannot alias this
                // function's private static frame (#1067). Only addresses formed inside `[lo..=hi]`
                // conservatively mark `[disp..=hi]` as read.
                if disp >= lo && disp <= hi {
                    read[(disp - lo) as usize..].fill(true);
                }
            }
            A5Access::Span(disp, len) => {
                let from = (disp - lo).max(0);
                let to = (disp - lo).saturating_add(len).min(read.len() as i32);
                for b in from..to {
                    read[b as usize] = true;
                }
            }
        }
    }
    // A later read elsewhere in the function need not keep a store
    // alive if a straight-line overwrite covers it first. Stop at every
    // unknown operation, label, or memory access that might observe it.
    for (i, disp, len) in stores {
        let overwritten = || {
            for line in lines.iter().skip(i + 1).take(FORWARD_WINDOW) {
                let t = line.trim();
                if let Some((sz, src, ea)) = parse_two_op_sized(t, "move")
                    && is_a5_ea(ea)
                    && (is_dreg(src) || src.starts_with('#'))
                {
                    let d = a5_disp(ea);
                    if d <= disp && d + size_bytes(sz) >= disp + len {
                        return true;
                    }
                    continue;
                }
                let Some(step) = parse_step(t) else {
                    return false;
                };
                if !(is_dreg(step.dst) && step.src.is_none_or(|s| is_dreg(s) || s.starts_with('#')))
                {
                    return false;
                }
            }
            false
        };
        dead[i] = disp >= lo
            && disp + len - 1 <= hi
            && (!read[(disp - lo) as usize..(disp - lo + len) as usize].contains(&true)
                || overwritten())
            && ccr_overwritten_after(&lines[i + 1..]);
    }
}

fn size_bytes(sz: &str) -> i32 {
    match sz {
        "b" => 1,
        "w" => 2,
        _ => 4,
    }
}

fn a5_disp(ea: &str) -> i32 {
    ea.trim_end_matches("(a5)").parse().unwrap_or(0)
}

enum A5Access {
    /// Concrete byte span `[disp .. disp + len)`.
    Span(i32, i32),
    /// Pointer formation (`lea`/`pea`) at `disp(a5)`.
    AddrOf(i32),
}

fn movem_reg_idx(tok: &str) -> Option<u8> {
    let t = tok.trim();
    if t.eq_ignore_ascii_case("sp") {
        return Some(15);
    }
    let b = t.as_bytes();
    if b.len() != 2 || !(b'0'..=b'7').contains(&b[1]) {
        return None;
    }
    let n = b[1] - b'0';
    match b[0].to_ascii_lowercase() {
        b'd' => Some(n),
        b'a' => Some(8 + n),
        _ => None,
    }
}

fn movem_reglist_count(s: &str) -> Option<i32> {
    let mut mask = 0u16;
    for part in s.trim().split('/') {
        let p = part.trim();
        if let Some((a, b)) = p.split_once('-') {
            let lo = movem_reg_idx(a)?;
            let hi = movem_reg_idx(b)?;
            if lo > hi {
                return None;
            }
            for bit in lo..=hi {
                mask |= 1u16 << bit;
            }
        } else {
            mask |= 1u16 << movem_reg_idx(p)?;
        }
    }
    (mask != 0).then_some(mask.count_ones() as i32)
}

/// The bytes a line may touch through its `a5` operands, or `None` if that cannot be told.
fn a5_access(t: &str) -> Option<A5Access> {
    let (mnemonic, rest) = t.split_once(' ')?;
    let raw_ops = match split_operands(rest) {
        Some((a, b)) => vec![a.trim(), b.trim()],
        None => vec![rest.trim()],
    };
    let mut ops = raw_ops.clone();
    ops.retain(|op| op.contains("a5"));
    if ops.is_empty() || !ops.iter().all(|op| is_a5_ea(op)) {
        return None;
    }
    if matches!(mnemonic, "lea" | "pea") {
        if ops.len() != 1 {
            return None;
        }
        return Some(A5Access::AddrOf(a5_disp(ops[0])));
    }
    if mnemonic.starts_with("movem") {
        if ops.len() != 1 || raw_ops.len() != 2 {
            return None;
        }
        let disp = a5_disp(ops[0]);
        let elem = match mnemonic.rsplit_once('.') {
            Some((_, "w")) => 2,
            Some((_, "l")) | None => 4,
            _ => return None,
        };
        let other = if raw_ops[0] == ops[0] {
            raw_ops[1]
        } else {
            raw_ops[0]
        };
        let len = movem_reglist_count(other)
            .and_then(|n| n.checked_mul(elem))
            .unwrap_or(i32::MAX);
        return Some(A5Access::Span(disp, len));
    }
    let len = match mnemonic.rsplit_once('.') {
        Some((_, "b")) => 1,
        Some((_, "w")) => 2,
        Some((_, "l")) => 4,
        // `scc`, `btst` and friends on memory.
        None => 1,
        _ => return None,
    };
    let lo = ops.iter().map(|op| a5_disp(op)).min()?;
    let hi = ops.iter().map(|op| a5_disp(op)).max()?;
    Some(A5Access::Span(lo, (hi - lo).saturating_add(len)))
}

/// Whether the straight-line code at `rest` sets the condition codes before it reads them.
fn ccr_overwritten_after(rest: &[String]) -> bool {
    ccr_overwriter(rest).is_some()
}

/// The mnemonic that sets the condition codes in the straight-line code at `rest` before
/// anything reads them. Calls and returns count: no calling convention passes them.
fn ccr_overwriter(rest: &[String]) -> Option<&str> {
    for line in rest {
        let head = line.split_whitespace().next().unwrap_or("");
        let base = head.split('.').next().unwrap_or("");
        match base {
            "lea" | "movea" | "movem" | "pea" | "adda" | "suba" => {}
            "move" | "moveq" | "add" | "addi" | "sub" | "subi" | "and" | "andi" | "or" | "ori"
            | "eor" | "eori" | "cmp" | "cmpi" | "cmpa" | "tst" | "clr" | "not" | "neg" | "ext"
            | "swap" | "lsl" | "lsr" | "asl" | "asr" | "rol" | "ror" | "mulu" | "muls" | "bsr"
            | "jsr" | "rts" => {
                return (!line.contains("ccr") && !line.contains("sr")).then_some(base);
            }
            _ => return None,
        }
    }
    None
}

fn split_operands(s: &str) -> Option<(&str, &str)> {
    let mut depth = 0usize;
    let mut sep = None;
    for (i, c) in s.bytes().enumerate() {
        match c {
            b'(' => depth += 1,
            b')' => depth = depth.checked_sub(1)?,
            b',' if depth == 0 => {
                if sep.replace(i).is_some() {
                    return None;
                }
            }
            _ => {}
        }
    }
    let i = sep?;
    (depth == 0).then(|| (&s[..i], &s[i + 1..]))
}

fn parse_two_op<'a>(trimmed: &'a str, prefix: &str) -> Option<(&'a str, &'a str)> {
    let rest = trimmed.strip_prefix(prefix)?;
    let (lhs, rhs) = split_operands(rest)?;
    Some((lhs.trim(), rhs.trim()))
}

fn is_dreg(s: &str) -> bool {
    matches!(s, "d0" | "d1" | "d2" | "d3" | "d4" | "d5" | "d6" | "d7")
}

fn is_areg(s: &str) -> bool {
    matches!(s, "a0" | "a1" | "a2" | "a3" | "a4" | "a5" | "a6")
}

fn is_a5_ea(s: &str) -> bool {
    if s == "(a5)" {
        return true;
    }
    let Some(disp) = s.strip_suffix("(a5)") else {
        return false;
    };
    !disp.is_empty() && disp.parse::<i16>().is_ok()
}

fn parse_move_reg_to_a5(trimmed: &str) -> Option<(&'static str, &str, &str)> {
    for (pref, sz) in [("move.b ", "b"), ("move.w ", "w"), ("move.l ", "l")] {
        if let Some((src, dst)) = parse_two_op(trimmed, pref)
            && (is_dreg(src) || (is_areg(src) && src != "a5"))
            && is_a5_ea(dst)
        {
            return Some((sz, src, dst));
        }
    }
    None
}

fn parse_move_a5_to_reg(trimmed: &str) -> Option<(&'static str, &str, &str)> {
    if let Some((src, dst)) = parse_two_op(trimmed, "movea.l ")
        && is_a5_ea(src)
        && is_areg(dst)
        && dst != "a5"
    {
        return Some(("l", src, dst));
    }
    for (pref, sz) in [("move.b ", "b"), ("move.w ", "w"), ("move.l ", "l")] {
        if let Some((src, dst)) = parse_two_op(trimmed, pref)
            && is_a5_ea(src)
            && is_dreg(dst)
        {
            return Some((sz, src, dst));
        }
    }
    None
}

fn parse_imm_hex(s: &str) -> Option<u32> {
    u32::from_str_radix(s.strip_prefix("#$")?, 16).ok()
}

fn parse_imm_i8(s: &str) -> Option<i8> {
    let rest = s.strip_prefix('#')?;
    let v: u32 = if let Some(hex) = rest.strip_prefix('$') {
        u32::from_str_radix(hex, 16).ok()?
    } else if let Ok(signed) = rest.parse::<i32>() {
        signed as u32
    } else {
        return None;
    };
    let s32 = v as i32;
    i8::try_from(s32).ok()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CcrTstMatch {
    None,
    /// Previous instruction sets identical `N`, `Z`, `V = 0`, `C = 0` for `(tst_sz, tst_op)`.
    FullMatch,
    /// Previous instruction sets identical `N` and `Z`, but may leave `V` or `C` non-zero.
    NzOnly,
}

/// The size and operand of a `tst`, or of the equivalent move of a data register to itself.
fn parse_tst(trimmed: &str) -> Option<(&'static str, &str)> {
    for (pref, sz) in [("tst.b ", "b"), ("tst.w ", "w"), ("tst.l ", "l")] {
        if let Some(op) = trimmed.strip_prefix(pref) {
            let op = op.trim();
            if is_dreg(op) || is_a5_ea(op) {
                return Some((sz, op));
            }
        }
    }
    match parse_two_op_sized(trimmed, "move") {
        Some((sz, src, dst)) if src == dst && is_dreg(src) => Some((sz, src)),
        _ => None,
    }
}

fn parse_one_op_sized<'a>(trimmed: &'a str, base: &str) -> Option<(&'static str, &'a str)> {
    let rest = trimmed.strip_prefix(base)?;
    for (pref, sz) in [(".b ", "b"), (".w ", "w"), (".l ", "l")] {
        if let Some(op) = rest.strip_prefix(pref) {
            return Some((sz, op.trim()));
        }
    }
    None
}

fn parse_two_op_sized<'a>(
    trimmed: &'a str,
    base: &str,
) -> Option<(&'static str, &'a str, &'a str)> {
    let rest = trimmed.strip_prefix(base)?;
    for (pref, sz) in [(".b ", "b"), (".w ", "w"), (".l ", "l")] {
        if let Some(ops) = rest.strip_prefix(pref)
            && let Some((lhs, rhs)) = split_operands(ops)
        {
            return Some((sz, lhs.trim(), rhs.trim()));
        }
    }
    None
}

/// Classifies how a 68000 instruction sets CCR relative to an immediately following
/// `tst.{tst_sz} {tst_op}`. Address-register destinations (`movea`/`adda`/`suba`/`addq An`/
/// `subq An`) never affect CCR on Motorola 68000 and always return `CcrTstMatch::None`.
fn ccr_effect_for_tst(prev: &str, tst_sz: &str, tst_op: &str) -> CcrTstMatch {
    // `move.{sz} src, dst` (excluding `movea` and SR/CCR/USP): sets N/Z at width `sz`, V=0, C=0.
    if let Some((sz, src, dst)) = parse_two_op_sized(prev, "move")
        && sz == tst_sz
        && !is_areg(dst)
        && !matches!(dst, "sr" | "ccr" | "usp")
        && !matches!(src, "sr" | "ccr" | "usp")
        && (dst == tst_op || (src == tst_op && is_dreg(tst_op)))
    {
        return CcrTstMatch::FullMatch;
    }

    // `moveq #imm, dN`: sign-extends 8-bit imm to 32-bit, setting N/Z identically for b/w/l, V=0, C=0.
    if let Some((_, dst)) = parse_two_op(prev, "moveq ")
        && is_dreg(dst)
        && dst == tst_op
    {
        return CcrTstMatch::FullMatch;
    }

    // Bitwise logical ops: set N/Z at width `sz`, clear V=0, C=0.
    for base in ["andi", "ori", "eori", "and", "or", "eor"] {
        if let Some((sz, _, dst)) = parse_two_op_sized(prev, base)
            && sz == tst_sz
            && dst == tst_op
            && (is_dreg(dst) || is_a5_ea(dst))
        {
            return CcrTstMatch::FullMatch;
        }
    }

    // `not.{sz} dst`: sets N/Z at width `sz`, clears V=0, C=0.
    if let Some((sz, dst)) = parse_one_op_sized(prev, "not")
        && sz == tst_sz
        && dst == tst_op
        && (is_dreg(dst) || is_a5_ea(dst))
    {
        return CcrTstMatch::FullMatch;
    }

    // `clr.{sz} dst`: sets N=0, Z=1, V=0, C=0 (wider `clr` on `Dn` also covers narrower `tst`).
    if let Some((sz, dst)) = parse_one_op_sized(prev, "clr")
        && dst == tst_op
        && (sz == tst_sz || (is_dreg(dst) && (sz == "l" || (sz == "w" && tst_sz == "b"))))
    {
        return CcrTstMatch::FullMatch;
    }

    // `ext.w dN` / `ext.l dN` / `swap dN`: set N/Z, clear V=0, C=0.
    if let Some((sz, dst)) = parse_one_op_sized(prev, "ext")
        && sz == tst_sz
        && dst == tst_op
        && is_dreg(dst)
    {
        return CcrTstMatch::FullMatch;
    }
    if let Some(dst) = prev.strip_prefix("swap ")
        && tst_sz == "l"
        && dst.trim() == tst_op
        && is_dreg(tst_op)
    {
        return CcrTstMatch::FullMatch;
    }

    // `mulu.w` / `muls.w <ea>, dN`: 32-bit product in `dN`, sets N/Z (.l), clears V=0, C=0.
    for pref in ["mulu.w ", "muls.w "] {
        if let Some((_, dst)) = parse_two_op(prev, pref)
            && tst_sz == "l"
            && dst == tst_op
            && is_dreg(dst)
        {
            return CcrTstMatch::FullMatch;
        }
    }

    // Arithmetic / shift ops into `Dn` (never `An`): set N/Z at width `sz`, but may set V or C.
    for base in [
        "add", "addi", "addq", "sub", "subi", "subq", "lsl", "lsr", "asr", "rol", "ror",
    ] {
        if let Some((sz, _, dst)) = parse_two_op_sized(prev, base)
            && sz == tst_sz
            && dst == tst_op
            && is_dreg(dst)
        {
            return CcrTstMatch::NzOnly;
        }
    }
    if let Some((sz, dst)) = parse_one_op_sized(prev, "neg")
        && sz == tst_sz
        && dst == tst_op
        && is_dreg(dst)
    {
        return CcrTstMatch::NzOnly;
    }

    CcrTstMatch::None
}

fn is_nz_only_consumer(next1: &str, next2: &str) -> bool {
    let mnem1 = next1.split_whitespace().next().unwrap_or("");
    let base1 = mnem1.split('.').next().unwrap_or("");
    if matches!(base1, "beq" | "bne" | "bmi" | "bpl") {
        // Ensure the fall-through instruction does not also inspect V/C from the old CCR.
        let mnem2 = next2.split_whitespace().next().unwrap_or("");
        let base2 = mnem2.split('.').next().unwrap_or("");
        let next2_reads_ccr = matches!(
            base2,
            "bhi"
                | "bls"
                | "bcc"
                | "bhs"
                | "bcs"
                | "blo"
                | "bvc"
                | "bvs"
                | "bge"
                | "blt"
                | "bgt"
                | "ble"
                | "shi"
                | "sls"
                | "scc"
                | "shs"
                | "scs"
                | "slo"
                | "svc"
                | "svs"
                | "sge"
                | "slt"
                | "sgt"
                | "sle"
                | "addx"
                | "subx"
                | "negx"
                | "abcd"
                | "sbcd"
                | "roxl"
                | "roxr"
        );
        return !next2_reads_ccr;
    }
    if matches!(base1, "seq" | "sne" | "smi" | "spl") {
        // Scc does not modify CCR; require the next instruction to immediately clobber CCR
        // (e.g. `seq d0; neg.b d0` from branchless bool materialization).
        return next2.starts_with("neg.b ");
    }
    false
}

#[cfg(test)]
mod tests {
    use super::optimize_asm;
    #[test]
    fn indexed_operands_keep_internal_commas() {
        assert_eq!(
            super::parse_two_op("move.l 0(a3, d2.l), 4(a1,d0.w)", "move.l "),
            Some(("0(a3, d2.l)", "4(a1,d0.w)"))
        );
        assert!(!optimize_asm("    move.b 0(a3, d2.l), d5\n    tst.b d5\n").contains("tst.b"));
        assert!(optimize_asm("    moveq #0, d2\n    move.l 0(a3, d2.l), d2\n").contains("moveq"));
    }

    #[test]
    fn folds_local_m68k_peephole_patterns_safely() {
        let asm = "\
__fn_demo:
    movea.l a2, a2
    move.l #$00000005, d0
    move.l #$FFFFFFF0, d1
    moveq #0, d2
    move.l d0, d2
    move.l d2, -4(a5)
    move.l -4(a5), d2
    move.l d2, -8(a5)
    move.l -8(a5), d3
    move.l d2, -12(a5)
    movea.l -12(a5), a0
    bra __fn_demo_bb1
__fn_demo_bb1:
    rts
";
        let got = optimize_asm(asm);
        assert!(!got.contains("movea.l a2, a2"));
        assert!(got.contains("moveq #5, d0"));
        assert!(got.contains("moveq #-16, d1"));
        assert!(!got.contains("moveq #0, d2"));
        assert!(!got.contains("move.l -4(a5), d2"));
        assert!(got.contains("move.l d2, d3"));
        assert!(got.contains("movea.l d2, a0"));
        assert!(!got.contains("bra __fn_demo_bb1"));
    }

    #[test]
    fn elides_redundant_tst_with_strict_68000_ccr_rules() {
        let asm = "\
__fn_tst_cases:
    move.b -32697(a5), d0
    tst.b d0
    bne __fn_tst_cases_bb1
    andi.b #$00000080, d2
    tst.b d2
    bne __fn_tst_cases_bb2
    move.w d1, -4(a5)
    tst.w d1
    blt __fn_tst_cases_bb1
    addq.b #1, d0
    tst.b d0
    bne __fn_tst_cases_bb2
    add.b d1, d0
    tst.b d0
    blt __fn_tst_cases_bb1
    move.b -32697(a5), d0
    tst.w d0
    bne __fn_tst_cases_bb1
    movea.l -8(a5), a0
    tst.l d0
    bne __fn_tst_cases_bb1
    adda.l #4, a0
    tst.l d0
    beq __fn_tst_cases_bb1
    addq.l #1, a0
    tst.l d0
    bne __fn_tst_cases_bb1
__fn_tst_cases_bb1:
__fn_tst_cases_bb2:
    rts
";
        let got = optimize_asm(asm);
        // Eliminated: after move.b -> d0, andi.b -> d2, move.w d1 -> -4(a5), addq.b -> d0 + bne.
        assert!(
            !got.contains("tst.b d2"),
            "andi.b + tst.b d2 should elide:\n{got}"
        );
        assert!(
            !got.contains("tst.w d1"),
            "move.w + tst.w d1 should elide:\n{got}"
        );
        // Preserved: add.b + tst.b d0 + blt (V flag matters!), width mismatch move.b + tst.w d0,
        // and non-flag-setting movea/adda/addq An before tst.l d0.
        assert_eq!(
            got.matches("tst.b d0").count(),
            1,
            "only add.b + tst.b d0 + blt must remain:\n{got}"
        );
        assert!(
            got.contains("tst.w d0"),
            "mismatched move.b + tst.w d0 must remain:\n{got}"
        );
        assert_eq!(
            got.matches("tst.l d0").count(),
            3,
            "tst.l d0 after movea/adda/addq An must remain:\n{got}"
        );
    }

    #[test]
    fn folds_clr_l_pingpong_a5_reloads_and_tail_call_safely() {
        let asm = "\
__fn_peephole_opts:
    clr.l d0
    clr.w d1
    clr.l (a0)
    move.w d0, d3
    move.w d3, d0
    move.b d1, d2
    move.w d2, d1
    move.l #$00C00000, -4(a5)
    movea.l -4(a5), a0
    move.w (a1), -8(a5)
    move.w -8(a5), d4
    bsr __fn_callee
    rts
";
        let got = optimize_asm(asm);
        // #996: `clr.l d0` -> `moveq #0, d0`, while `clr.w d1` and `clr.l (a0)` remain.
        assert!(
            got.contains("moveq #0, d0"),
            "expected moveq #0, d0:\n{got}"
        );
        assert!(!got.contains("clr.l d0"), "clr.l d0 should fold:\n{got}");
        assert!(got.contains("clr.w d1"), "clr.w d1 must remain:\n{got}");
        assert!(got.contains("clr.l (a0)"), "clr.l (a0) must remain:\n{got}");
        // #997: same-size pingpong eliminated; mismatched widths preserved.
        assert!(
            !got.contains("move.w d3, d0"),
            "pingpong move.w d3, d0 should elide:\n{got}"
        );
        assert!(
            got.contains("move.w d2, d1"),
            "mismatched move.b/move.w must remain:\n{got}"
        );
        // #999: immediate & mem-src store-to-reload on d16(a5).
        assert!(
            got.contains("movea.l #$00C00000, a0"),
            "expected direct imm load to a0:\n{got}"
        );
        assert!(
            !got.contains("movea.l -4(a5), a0"),
            "redundant -4(a5) reload should fold:\n{got}"
        );
        assert!(
            got.contains("move.w (a1), d4") && got.contains("move.w d4, -8(a5)"),
            "expected mem-src load directly into d4:\n{got}"
        );
        assert!(
            !got.contains("move.w -8(a5), d4"),
            "redundant -8(a5) reload should fold:\n{got}"
        );
        // #1004: `bsr __fn_callee; rts` -> `bra __fn_callee`.
        assert!(
            got.contains("bra __fn_callee") && !got.contains("bsr __fn_callee"),
            "expected tail-call bra __fn_callee:\n{got}"
        );
    }

    #[test]
    fn merges_a_mask_with_the_following_zero_extension() {
        let opt = |a: &str, b: &str| super::optimize_asm(&format!("__fn_f:\n    {a}\n    {b}\n"));
        for (a, b, want) in [
            ("andi.w #$0FFF, d0", "andi.l #$0000FFFF, d0", "$00000FFF"),
            ("andi.b #$0F, d0", "andi.l #$000000FF, d0", "$0000000F"),
            (
                "andi.l #$00FF00FF, d0",
                "andi.l #$0000FFFF, d0",
                "$000000FF",
            ),
        ] {
            let got = opt(a, b);
            assert!(got.contains(&format!("andi.l #{want}, d0")), "{got}");
            assert_eq!(got.matches("andi").count(), 1, "{got}");
        }
        for (a, b) in [
            // The byte mask leaves bits 8..15 for the second one to keep.
            ("andi.b #$0F, d0", "andi.l #$0000FFFF, d0"),
            ("andi.w #$0FFF, d1", "andi.l #$0000FFFF, d0"),
        ] {
            assert_eq!(opt(a, b).matches("andi").count(), 2);
        }
    }

    #[test]
    fn drops_only_stores_to_own_frame_bytes_nobody_reads() {
        let marker = super::frame_marker(Some((-100, -61)));
        let opt = |body: &str| super::optimize_asm(&format!("__fn_f:\n{marker}\n{body}    rts\n"));
        let dead = "    move.l d0, -80(a5)\n";
        assert!(!opt(dead).contains("-80(a5)"));
        let read = "    move.l -80(a5), d3\n";
        let replace = "    move.l d2, -80(a5)\n";
        assert!(!opt(&format!("{read}{dead}    move.l d0, d7\n{replace}")).contains("d0, -80(a5)"));
        for barrier in [
            "    move.w d2, -80(a5)\n",
            "    bra next\nnext:\n",
            "    jsr other\n",
        ] {
            let tail = if barrier.contains("move.w") {
                ""
            } else {
                replace
            };
            assert!(
                opt(&format!("{read}{dead}    move.l d0, d7\n{barrier}{tail}"))
                    .contains("d0, -80(a5)")
            );
        }
        // Partly read, through an address, by a wider access, or with `a5` escaping.
        for read in [
            "    move.b -77(a5), d1\n",
            "    lea -90(a5), a0\n",
            "    addq.w #1, -78(a5)\n",
            "    movea.l a5, a0\n",
        ] {
            assert!(
                opt(&format!("{read}{dead}")).contains("d0, -80(a5)"),
                "{read}"
            );
        }
        assert!(!opt(&format!("    move.b -81(a5), d1\n{dead}")).contains("-80(a5)"));
        // Another function in the same chunk, a callee's parameter, and flags in use.
        let main = super::frame_marker(None);
        assert!(opt(&format!("    rts\nmain:\n{main}\n{dead}")).contains("d0, -80(a5)"));
        assert!(opt("    move.l d0, -60(a5)\n").contains("-60(a5)"));
        assert!(opt("    move.b d0, -80(a5)\n    bmi __fn_f_bb1\n").contains("-80(a5)"));
    }

    #[test]
    fn issue1067_out_of_frame_lea_pea_movem_do_not_disable_dead_frame_store_dropping() {
        // Real-world RinGoTo layout: private frame at -32354..=-32331, unrelated global DISK2 at -32768.
        let marker = super::frame_marker(Some((-32354, -32331)));
        let opt = |body: &str| super::optimize_asm(&format!("__fn_f:\n{marker}\n{body}    rts\n"));

        // `lea` / `pea` / bounded `movem` below `frame_lo` (and above `frame_hi`) must not mark
        // private frame slots as read.
        let body = "\
    lea -32768(a5), a6
    pea -32764(a5)
    movem.l -32760(a5), d0-d2
    lea -32000(a5), a1
    move.b d2, d0
    andi.b #$00000003, d0
    move.b d0, -32336(a5)
    move.l 44(a3), d0
    move.l d0, -32352(a5)
    move.l d0, -32348(a5)
";
        let got = opt(body);
        assert!(
            !got.contains("-32336(a5)")
                && !got.contains("-32352(a5)")
                && !got.contains("-32348(a5)"),
            "expected dead frame stores dropped despite out-of-frame lea/pea/movem:\n{got}"
        );

        // An in-frame `lea` or overlapping `movem` must still protect the addressed bytes.
        assert!(
            opt("    lea -32354(a5), a0\n    move.l d0, -32352(a5)\n").contains("-32352(a5)"),
            "in-frame lea must protect subsequent frame bytes"
        );
        assert!(
            opt("    movem.l -32360(a5), d0-d2\n    move.l d0, -32352(a5)\n")
                .contains("-32352(a5)"),
            "movem overlapping -32352 must protect it"
        );
        assert!(
            !opt("    movem.l -32360(a5), d0-d1\n    move.l d0, -32352(a5)\n")
                .contains("-32352(a5)"),
            "movem ending at -32353 must not protect -32352"
        );
    }

    #[test]
    fn folds_pointer_steps_into_the_access() {
        let opt = |body: &str| super::optimize_asm(&format!("__fn_f:\n{body}    rts\n"));
        for (body, want) in [
            (
                "    move.b (a3), d7\n    addq.l #1, a3\n",
                "    move.b (a3)+, d7\n",
            ),
            (
                "    add.w d0, (a2)\n    lsr.w #1, d0\n    addq.l #2, a2\n",
                "    add.w d0, (a2)+\n    lsr.w #1, d0\n",
            ),
        ] {
            assert_eq!(opt(body), format!("__fn_f:\n{want}    rts\n"));
        }
        for body in [
            "    move.b (a3), d7\n    addq.l #2, a3\n",
            "    move.w 2(a3), d7\n    addq.l #2, a3\n",
            "    move.l (a3), 4(a3)\n    addq.l #4, a3\n",
            "    move.b (a3), d7\n    move.l a3, d0\n    addq.l #1, a3\n",
            "    move.b (a3), d7\n__fn_f_bb1:\n    addq.l #1, a3\n",
            "    move.b (a3), d7\n    bsr g\n    addq.l #1, a3\n",
        ] {
            assert!(opt(body).contains(body), "{body}");
        }
    }

    #[test]
    fn drops_register_tests_without_a_reader() {
        let opt = |body: &str| super::optimize_asm(&format!("__fn_f:\n{body}    rts\n"));
        for (body, want) in [
            (
                "    move.w d0, d0\n    lsl.w #1, d0\n",
                "    lsl.w #1, d0\n",
            ),
            // The preceding store sets the same condition codes.
            (
                "    move.l d0, 8(a0)\n    move.l d0, d0\n    bge __fn_f_bb1\n",
                "    move.l d0, 8(a0)\n    bge __fn_f_bb1\n",
            ),
        ] {
            assert_eq!(opt(body), format!("__fn_f:\n{want}    rts\n"));
        }
        for body in [
            "    lea 10(sp), sp\n    move.l d0, d0\n    beq __fn_f_bb1\n",
            "    subi.w #$0104, d0\n    move.w d0, d0\n    bhi __fn_f_bb1\n",
            "    tst.l d0\n    bsr handler\n",
            "    tst.l d0\n",
        ] {
            assert!(opt(body).contains(body), "{body}");
        }
    }

    #[test]
    fn forwards_registers_to_nearby_frame_slot_readers() {
        let marker = super::frame_marker(Some((-100, -61)));
        let opt = |body: &str| super::optimize_asm(&format!("__fn_f:\n{marker}\n{body}    rts\n"));
        for (body, want) in [
            // Low part of the stored longword, past an unrelated instruction.
            (
                "    move.l d0, -80(a5)\n    moveq #1, d1\n    add.b -77(a5), d1\n",
                "    moveq #1, d1\n    add.b d0, d1\n",
            ),
            (
                "    move.b d0, -80(a5)\n    moveq #0, d0\n    move.b -80(a5), d0\n",
                "    andi.l #$000000FF, d0\n",
            ),
            (
                "    move.l a0, -80(a5)\n    move.b d1, d2\n    movea.l -80(a5), a1\n",
                "    move.b d1, d2\n    movea.l a0, a1\n",
            ),
        ] {
            assert_eq!(opt(body), format!("__fn_f:\n{marker}\n{want}    rts\n"));
        }
        for body in [
            // The register or the slot changes, or the read is not the register's low part.
            "    move.w d0, -80(a5)\n    addq.w #1, d0\n    move.w -80(a5), d1\n",
            "    move.w d0, -80(a5)\n    move.b d1, (a0)\n    move.w -80(a5), d1\n",
            "    move.w d0, -80(a5)\n    moveq #1, d1\n    move.b -80(a5), d1\n",
            "    move.l a0, -80(a5)\n    move.b (a0)+, d1\n    movea.l -80(a5), a1\n",
            // Not the function's own frame.
            "    move.w d0, -10(a5)\n    moveq #1, d2\n    move.w -10(a5), d1\n",
        ] {
            assert!(opt(body).contains(body), "{body}");
        }
    }
}
