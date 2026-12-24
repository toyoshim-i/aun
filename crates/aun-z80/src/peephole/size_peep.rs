//! Z80 size & branch peepholes (#306, #307).
//!
//! - Direct branch on BCD equality/inequality compare (`#306`): eliminates boolean `0/1`
//!   materialization (`xor a; jr done; diff: ld a, 1; done: or a; jr nz, tgt`) when the
//!   result is immediately consumed by a zero/non-zero branch.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use super::buffer::LineBuffer;
use crate::lir::LirLine;

thread_local! {
    /// Precomputed per-callee entry dead-register bitmasks (`a=1, b=2, c=4, d=8, e=16, h=32, l=64`)
    /// so per-function parallel peephole chunks preserve `#340.2` cross-function dead-reg checks.
    static CALLEE_ENTRY_DEAD_REGS: RefCell<Option<Arc<HashMap<String, u8>>>> =
        const { RefCell::new(None) };
}

fn dead_reg_mask_bit(reg: &str) -> u8 {
    match reg {
        "a" => 1 << 0,
        "b" => 1 << 1,
        "c" => 1 << 2,
        "d" => 1 << 3,
        "e" => 1 << 4,
        "h" => 1 << 5,
        "l" => 1 << 6,
        _ => 0,
    }
}

pub(super) fn compute_callee_entry_dead_regs(lines: &[LirLine]) -> Arc<HashMap<String, u8>> {
    use super::RuleKind;
    use super::liveness::{build_label_pos, collect_fn_spans, is_overwritten_on_entry};
    use crate::lir::{LirInst, Reg8, RegSet};
    use std::collections::HashSet;

    let kinds: Vec<RuleKind> = lines.iter().map(super::rule_view).collect();
    let mut called_targets: HashSet<&str> = HashSet::new();
    for k in &kinds {
        if let RuleKind::Inst {
            inst: LirInst::Call { target, cond: None },
            ..
        } = k
        {
            called_targets.insert(target.as_str());
        }
    }
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut map: HashMap<String, u8> = HashMap::new();
    for (fn_s, fn_e) in fn_spans {
        let RuleKind::Label(lbl) = &kinds[fn_s] else {
            continue;
        };
        if !called_targets.contains(lbl.as_str()) {
            continue;
        }
        let label_pos = build_label_pos(&kinds, fn_s, fn_e);
        let mut mask = 0u8;
        for (reg_name, r8) in [
            ("a", Reg8::A),
            ("b", Reg8::B),
            ("c", Reg8::C),
            ("d", Reg8::D),
            ("e", Reg8::E),
            ("h", Reg8::H),
            ("l", Reg8::L),
        ] {
            if is_overwritten_on_entry(lines, &kinds, fn_e, &label_pos, fn_s + 1, RegSet::r8(r8)) {
                mask |= dead_reg_mask_bit(reg_name);
            }
        }
        if mask != 0 {
            map.insert(lbl.clone(), mask);
        }
    }
    Arc::new(map)
}

pub(super) fn with_callee_entry_dead_regs<R>(
    map: Arc<HashMap<String, u8>>,
    f: impl FnOnce() -> R,
) -> R {
    struct Guard(Option<Arc<HashMap<String, u8>>>);
    impl Drop for Guard {
        fn drop(&mut self) {
            CALLEE_ENTRY_DEAD_REGS.with(|c| *c.borrow_mut() = self.0.take());
        }
    }
    let prev = CALLEE_ENTRY_DEAD_REGS.with(|c| c.borrow_mut().replace(map));
    let _guard = Guard(prev);
    f()
}

pub(super) fn is_trimmed_inst(line: &str, expected: &str) -> bool {
    line.split(';')
        .next()
        .unwrap_or("")
        .trim()
        .eq_ignore_ascii_case(expected)
}

pub(super) fn parse_cond_jump(line: &str) -> Option<(&str, &str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "jr" | "jp") {
        return None;
    }
    let (cc, tgt) = rest.split_once(',')?;
    let cc = cc.trim();
    let tgt = tgt.trim();
    if matches!(cc, "z" | "nz" | "c" | "nc") && !tgt.is_empty() {
        Some((mn, cc, tgt))
    } else {
        None
    }
}

pub(super) fn parse_uncond_jump(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let (mn, rest) = t.split_once(' ')?;
    if !matches!(mn, "jr" | "jp") || rest.contains(',') {
        return None;
    }
    let tgt = rest.trim();
    if !tgt.is_empty() {
        Some((mn, tgt))
    } else {
        None
    }
}

pub(super) fn parse_label(line: &str) -> Option<&str> {
    let t = line.trim();
    if t.ends_with(':') && !t.ends_with("::") && !t.contains(' ') {
        Some(&t[..t.len() - 1])
    } else {
        None
    }
}

pub(super) const DELETED_LINE: &str = "\0";

/// Collapses BCD equality/inequality compare tails that materialize `0/1` into `A` and
/// immediately test `or a; jr/jp nz|z, target` into a direct branch from the compare loop (#306).
pub(super) fn optimize_bcd_direct_branch(lines: &LineBuffer) -> (LineBuffer, bool) {
    use crate::lir::{AluOp8, Cond, LirInst, LirItem, Op8, Reg8};

    let n = lines.len();
    if n < 7 {
        return (LineBuffer::from(lines.to_vec()), false);
    }

    let is_xor_a = |line: &LirLine| {
        matches!(
            line.item,
            LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            })
        )
    };
    let is_ld_a_1 = |line: &LirLine| {
        matches!(
            line.item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Imm(1),
            })
        )
    };
    let is_or_a = |line: &LirLine| {
        matches!(
            line.item,
            LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::A),
            })
        )
    };
    fn uncond_jmp(line: &LirLine) -> Option<&str> {
        match &line.item {
            LirItem::Inst(
                LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target },
            ) => Some(target.as_str()),
            _ => None,
        }
    }
    fn cond_jmp(line: &LirLine) -> Option<(bool, Cond, &str)> {
        match &line.item {
            LirItem::Inst(LirInst::Jr {
                cond: Some(c),
                target,
            }) => Some((true, *c, target.as_str())),
            LirItem::Inst(LirInst::Jp {
                cond: Some(c),
                target,
            }) => Some((false, *c, target.as_str())),
            _ => None,
        }
    }
    fn label_name(line: &LirLine) -> Option<&str> {
        match &line.item {
            LirItem::Label(l) => Some(l.as_str()),
            _ => None,
        }
    }

    let mut out: Vec<Option<LirLine>> = lines.iter().cloned().map(Some).collect();
    let mut changed = false;
    let mut i = 0usize;
    while i + 6 < n {
        let (Some(l0), Some(l1), Some(l2), Some(l3), Some(l4), Some(l5), Some(l6)) = (
            &out[i],
            &out[i + 1],
            &out[i + 2],
            &out[i + 3],
            &out[i + 4],
            &out[i + 5],
            &out[i + 6],
        ) else {
            i += 1;
            continue;
        };
        let is_ne_pat = is_xor_a(l0) && is_ld_a_1(l3);
        let is_eq_pat = is_ld_a_1(l0) && is_xor_a(l3);
        if !(is_ne_pat || is_eq_pat) {
            i += 1;
            continue;
        }
        let Some(done_jmp) = uncond_jmp(l1) else {
            i += 1;
            continue;
        };
        let Some(diff_lbl) = label_name(l2) else {
            i += 1;
            continue;
        };
        let Some(done_lbl) = label_name(l4) else {
            i += 1;
            continue;
        };
        if done_jmp != done_lbl
            || !diff_lbl.contains("_bcd_cmp_diff_")
            || !done_lbl.contains("_bcd_cmp_done_")
            || !is_or_a(l5)
        {
            i += 1;
            continue;
        }
        let Some((br_is_jr, br_cc, tgt)) = cond_jmp(l6) else {
            i += 1;
            continue;
        };
        if !matches!(br_cc, Cond::Z | Cond::NZ) {
            i += 1;
            continue;
        }

        let diff_lbl_s = diff_lbl.to_string();
        let done_lbl_s = done_lbl.to_string();
        let tgt_s = tgt.to_string();
        let diff_jumps_to_tgt = (is_ne_pat && br_cc == Cond::NZ) || (is_eq_pat && br_cc == Cond::Z);

        let scan_start = i.saturating_sub(24);
        let mut diff_refs: Vec<(usize, bool)> = Vec::new();
        for (idx, slot) in out.iter().enumerate().take(i).skip(scan_start) {
            if let Some(line) = slot
                && let Some((j_is_jr, jcc, jtgt)) = cond_jmp(line)
                && jcc == Cond::NZ
                && jtgt == diff_lbl_s
            {
                diff_refs.push((idx, j_is_jr));
            }
        }
        if diff_refs.is_empty() {
            i += 1;
            continue;
        }

        let other_refs = out.iter().enumerate().any(|(idx, slot)| {
            if idx == i + 1
                || idx == i + 2
                || idx == i + 4
                || diff_refs.iter().any(|&(r, _)| r == idx)
            {
                return false;
            }
            slot.as_ref()
                .is_some_and(|l| l.contains(&diff_lbl_s) || l.contains(&done_lbl_s))
        });
        if other_refs {
            i += 1;
            continue;
        }

        let make_jmp = |is_jr: bool, cond: Option<Cond>, target: String| -> LirLine {
            if is_jr {
                LirLine::from(LirInst::Jr { cond, target })
            } else {
                LirLine::from(LirInst::Jp { cond, target })
            }
        };

        if diff_jumps_to_tgt {
            for (idx, _) in diff_refs {
                out[idx] = Some(make_jmp(br_is_jr, Some(Cond::NZ), tgt_s.clone()));
            }
            for slot in &mut out[i..=i + 6] {
                *slot = None;
            }
        } else {
            for (idx, j_is_jr) in diff_refs {
                out[idx] = Some(make_jmp(j_is_jr, Some(Cond::NZ), done_lbl_s.clone()));
            }
            out[i] = Some(make_jmp(br_is_jr, None, tgt_s));
            out[i + 1] = None;
            out[i + 2] = None;
            out[i + 3] = None;
            // keep out[i + 4] (`<done>:`)
            out[i + 5] = None;
            out[i + 6] = None;
        }
        changed = true;
        i += 7;
    }

    if !changed {
        return (LineBuffer::from(lines.to_vec()), false);
    }
    (
        LineBuffer::from(out.into_iter().flatten().collect::<Vec<_>>()),
        true,
    )
}

pub(super) fn is_gpr8(s: &str) -> bool {
    matches!(s, "b" | "c" | "d" | "e" | "h" | "l")
}

pub(super) fn parse_u8_imm(s: &str) -> Option<(u8, bool)> {
    let t = s.trim();
    let (has_hash, body) = match t.strip_prefix('#') {
        Some(b) => (true, b.trim()),
        None => (false, t),
    };
    let val = if let Some(hex) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()?
    } else if body.bytes().all(|b| b.is_ascii_digit()) && !body.is_empty() {
        body.parse::<u16>().ok()?
    } else {
        return None;
    };
    if val <= 0xFF {
        Some((val as u8, has_hash))
    } else {
        None
    }
}

pub(super) fn parse_ld_pair(line: &str) -> Option<(&str, &str)> {
    let t = line.trim();
    let rest = t.strip_prefix("ld ")?;
    let (dst, src) = rest.split_once(',')?;
    Some((dst.trim(), src.trim()))
}

fn reg8_to_regset(reg: &str) -> Option<crate::lir::RegSet> {
    use crate::lir::{Reg8, RegSet};
    match reg {
        "a" => Some(RegSet::r8(Reg8::A)),
        "b" => Some(RegSet::r8(Reg8::B)),
        "c" => Some(RegSet::r8(Reg8::C)),
        "d" => Some(RegSet::r8(Reg8::D)),
        "e" => Some(RegSet::r8(Reg8::E)),
        "h" => Some(RegSet::r8(Reg8::H)),
        "l" => Some(RegSet::r8(Reg8::L)),
        _ => None,
    }
}

fn str_dead_with_callees(
    lines: &[String],
    start_idx: usize,
    regs: crate::lir::RegSet,
    assume_abi_ret: bool,
) -> bool {
    use super::liveness::{CalleeLiveness, str_is_dead_at_with_options};
    use crate::lir::FlagSet;
    CALLEE_ENTRY_DEAD_REGS.with(|c| {
        let borrow = c.borrow();
        let sum = borrow.as_deref().map(|m| CalleeLiveness {
            fn_entry_dead_mask: Some(m),
            ..CalleeLiveness::default()
        });
        str_is_dead_at_with_options(
            lines,
            start_idx,
            regs,
            FlagSet::NONE,
            assume_abi_ret,
            sum.as_ref(),
        )
    })
}

/// Conservatively checks whether 8-bit register `reg` (`"a"` or `"b".."l"`) is
/// definitely overwritten before any read starting at `start_idx`.
pub(super) fn is_reg8_dead_forward(lines: &[String], start_idx: usize, reg: &str) -> bool {
    let Some(regs) = reg8_to_regset(reg) else {
        return false;
    };
    str_dead_with_callees(lines, start_idx, regs, true)
}

/// Stricter variant that does NOT assume unannotated `ret` kills `b`/`c` (safe for dead-move
/// elimination in functions with IPRA or inline-asm blocks).
fn is_reg8_dead_forward_strict(lines: &[String], start_idx: usize, reg: &str) -> bool {
    let Some(regs) = reg8_to_regset(reg) else {
        return false;
    };
    str_dead_with_callees(lines, start_idx, regs, false)
}

/// Conservatively checks whether both `h` and `l` are dead starting at `start_idx`.
pub(super) fn is_hl_dead_forward(lines: &[String], start_idx: usize) -> bool {
    use crate::lir::{Reg16, RegSet};
    str_dead_with_callees(lines, start_idx, RegSet::r16(Reg16::HL), true)
}

/// Parses a static direct memory operand `(0xFE68)` or `(__aun_ram + 888)` or `(_sym)`,
/// returning `(base_sym, offset, is_pure_hex)` where `base_sym` is empty for pure numeric addresses.
fn parse_static_addr_mem(s: &str) -> Option<(String, u16, bool)> {
    let t = s.trim();
    let inner = t.strip_prefix('(')?.strip_suffix(')')?.trim();
    if inner.is_empty()
        || matches!(inner, "hl" | "de" | "bc" | "sp" | "ix" | "iy")
        || inner.starts_with("ix")
        || inner.starts_with("iy")
    {
        return None;
    }
    if let Some(hex) = inner
        .strip_prefix("0x")
        .or_else(|| inner.strip_prefix("0X"))
    {
        let v = u16::from_str_radix(hex, 16).ok()?;
        return Some((String::new(), v, true));
    }
    if inner.bytes().all(|b| b.is_ascii_digit()) {
        let v = inner.parse::<u16>().ok()?;
        return Some((String::new(), v, false));
    }
    if let Some((sym, off_s)) = inner.split_once('+') {
        let sym = sym.trim();
        let off_s = off_s.trim();
        let off = if let Some(hex) = off_s
            .strip_prefix("0x")
            .or_else(|| off_s.strip_prefix("0X"))
        {
            u16::from_str_radix(hex, 16).ok()?
        } else {
            off_s.parse::<u16>().ok()?
        };
        if !sym.is_empty() && !sym.contains(' ') {
            return Some((sym.to_string(), off, false));
        }
        return None;
    }
    if !inner.contains(' ') && !inner.contains('-') {
        return Some((inner.to_string(), 0, false));
    }
    None
}

/// Parses `ld a, imm8` (or `xor a` -> `0`, returning `(val, has_hash, is_xor)`).
fn parse_load_a_imm8(line: &str) -> Option<(u8, bool, bool)> {
    if is_trimmed_inst(line, "xor a") {
        return Some((0, false, true));
    }
    let (dst, src) = parse_ld_pair(line)?;
    if dst != "a" {
        return None;
    }
    let (v, h) = parse_u8_imm(src)?;
    Some((v, h, false))
}

/// Parses an 8-bit ALU instruction whose sole register operand is `r` in `{b,c,d,e,h,l}`:
/// returns `(prefix_before_reg, reg)` (e.g. `("add a, ", "d")` or `("cp ", "d")`).
fn parse_alu_reg8(line: &str) -> Option<(&'static str, &str)> {
    let t = line.trim();
    for (prefix, mn_prefix) in [
        ("add a, ", "add a, "),
        ("adc a, ", "adc a, "),
        ("sbc a, ", "sbc a, "),
        ("sub ", "sub "),
        ("and ", "and "),
        ("or ", "or "),
        ("xor ", "xor "),
        ("cp ", "cp "),
    ] {
        if let Some(rest) = t.strip_prefix(prefix) {
            let r = rest.trim();
            if is_gpr8(r) {
                return Some((mn_prefix, r));
            }
        }
    }
    None
}

/// Returns `true` if starting at `start_idx`, flags are only consumed by `jr/jp z|nz`
/// (never carry/parity/overflow) after optional flag-preserving `ld` instructions (#325.4).
fn next_flag_consumer_is_z_only(lines: &[String], start_idx: usize) -> bool {
    let limit = (start_idx + 8).min(lines.len());
    for line in lines.iter().take(limit).skip(start_idx) {
        let t = line.trim();
        if t.is_empty() || t.starts_with(';') {
            continue;
        }
        if let Some((_, cc, _)) = parse_cond_jump(t) {
            return matches!(cc, "z" | "nz");
        }
        if parse_ld_pair(t).is_some() {
            continue;
        }
        return false;
    }
    false
}

pub(super) fn find_label_idx(lines: &[String], lbl: &str) -> Option<usize> {
    lines.iter().position(|l| parse_label(l) == Some(lbl))
}

/// Applies the three Z80 size peepholes from #307:
/// 1. Commutable `==`/`!=` comparison via temporary register (`-2 B`, `-8 T`).
/// 2. Adjacent 8-bit immediate loads to register pairs (`ld bc/de/hl, imm16`, `-1 B`, `-4 T`).
/// 3. `A`-targeted ternary `u8` immediate select (`-1 B`, `-4 T`).
pub(super) fn optimize_z80_size_peepholes(lines: &LineBuffer) -> (LineBuffer, bool) {
    let mut out: Vec<String> = lines.iter().map(|l| l.to_string()).collect();
    let n = out.len();
    let mut changed = false;
    let mut i = 0usize;
    let mut in_inline_asm = false;

    while i < n {
        if out[i].contains("@aun:asm_begin") {
            in_inline_asm = true;
            i += 1;
            continue;
        }
        if out[i].contains("@aun:asm_end") {
            in_inline_asm = false;
            i += 1;
            continue;
        }
        if in_inline_asm || out[i].is_empty() || out[i] == DELETED_LINE {
            i += 1;
            continue;
        }

        // Pattern 1: Commutable `==`/`!=` comparison via temporary register (#307).
        if i + 4 < n
            && let Some(("a", mem_src)) = parse_ld_pair(&out[i])
            && mem_src.starts_with('(')
            && mem_src.ends_with(')')
            && let Some((tmp, "a")) = parse_ld_pair(&out[i + 1])
            && is_gpr8(tmp)
            && let Some(("a", r2)) = parse_ld_pair(&out[i + 2])
            && is_gpr8(r2)
            && r2 != tmp
            && out[i + 3].trim() == format!("cp {tmp}")
            && let Some((_, cc, tgt)) = parse_cond_jump(&out[i + 4])
            && matches!(cc, "z" | "nz")
        {
            let tmp_s = tmp.to_string();
            let r2_s = r2.to_string();
            let tgt_s = tgt.to_string();
            let tgt_idx = find_label_idx(&out, &tgt_s);
            let tmp_dead = is_reg8_dead_forward(&out, i + 5, &tmp_s)
                && tgt_idx.is_some_and(|ti| is_reg8_dead_forward(&out, ti + 1, &tmp_s));
            let a_dead = is_reg8_dead_forward(&out, i + 5, "a")
                && tgt_idx.is_some_and(|ti| is_reg8_dead_forward(&out, ti + 1, "a"));
            if tmp_dead && a_dead {
                out[i + 1] = DELETED_LINE.to_string();
                out[i + 2] = DELETED_LINE.to_string();
                out[i + 3] = format!("    cp {r2_s}");
                changed = true;
                i += 5;
                continue;
            }
        }

        // Pattern 2: Adjacent 8-bit immediate loads to register pairs (#307).
        if i + 1 < n
            && let Some((r1, imm1_s)) = parse_ld_pair(&out[i])
            && let Some((r2, imm2_s)) = parse_ld_pair(&out[i + 1])
            && let Some((v1, h1)) = parse_u8_imm(imm1_s)
            && let Some((v2, h2)) = parse_u8_imm(imm2_s)
        {
            let pair_val: Option<(&str, u16)> = match (r1, r2) {
                ("c", "b") => Some(("bc", (u16::from(v2) << 8) | u16::from(v1))),
                ("b", "c") => Some(("bc", (u16::from(v1) << 8) | u16::from(v2))),
                ("e", "d") => Some(("de", (u16::from(v2) << 8) | u16::from(v1))),
                ("d", "e") => Some(("de", (u16::from(v1) << 8) | u16::from(v2))),
                ("l", "h") => Some(("hl", (u16::from(v2) << 8) | u16::from(v1))),
                ("h", "l") => Some(("hl", (u16::from(v1) << 8) | u16::from(v2))),
                _ => None,
            };
            if let Some((pair, val)) = pair_val {
                let prefix = if h1 || h2 { "#" } else { "" };
                out[i] = format!("    ld {pair}, {prefix}0x{val:04X}");
                out[i + 1] = DELETED_LINE.to_string();
                changed = true;
                i += 2;
                continue;
            }
        }

        // Pattern 3: Ternary u8 immediate select into non-A register followed by `ld a, r` (#307).
        if i + 4 < n
            && let Some((r1, imm1_s)) = parse_ld_pair(&out[i])
            && is_gpr8(r1)
            && parse_u8_imm(imm1_s).is_some()
            && let Some((_, _, lbl_jmp)) = parse_cond_jump(&out[i + 1])
            && let Some((r2, imm2_s)) = parse_ld_pair(&out[i + 2])
            && r2 == r1
            && parse_u8_imm(imm2_s).is_some()
            && let Some(lbl_def) = parse_label(&out[i + 3])
            && lbl_def == lbl_jmp
            && let Some(("a", r3)) = parse_ld_pair(&out[i + 4])
            && r3 == r1
        {
            let r_s = r1.to_string();
            let lbl_s = lbl_def.to_string();
            let imm1_owned = imm1_s.to_string();
            let imm2_owned = imm2_s.to_string();
            let other_lbl_refs = out
                .iter()
                .enumerate()
                .any(|(idx, line)| idx != i + 1 && idx != i + 3 && line.contains(&lbl_s));
            if !other_lbl_refs && is_reg8_dead_forward(&out, i + 5, &r_s) {
                out[i] = format!("    ld a, {imm1_owned}");
                out[i + 2] = format!("    ld a, {imm2_owned}");
                out[i + 4] = DELETED_LINE.to_string();
                changed = true;
                i += 5;
                continue;
            }
        }

        // Pattern 4 (#322): Coalesce adjacent 8-bit immediate stores to consecutive static
        // addresses (`ld a, lo; ld (m), a; ld a, hi; ld (m+1), a` -> `ld hl, imm16; ld (m), hl`).
        if i + 3 < n
            && let Some((v1, h1, is_xor1)) = parse_load_a_imm8(&out[i])
            && let Some((addr1, "a")) = parse_ld_pair(&out[i + 1])
            && let Some((sym1, off1, _)) = parse_static_addr_mem(addr1)
            && let Some((v2, h2, is_xor2)) = parse_load_a_imm8(&out[i + 2])
            && let Some((addr2, "a")) = parse_ld_pair(&out[i + 3])
            && let Some((sym2, off2, _)) = parse_static_addr_mem(addr2)
            && sym1 == sym2
            && off1.checked_add(1) == Some(off2)
            && (!is_xor1 && !is_xor2
                || out
                    .get(i + 4)
                    .is_some_and(|nx| parse_cond_jump(nx).is_none()))
            && is_hl_dead_forward(&out, i + 4)
            && is_reg8_dead_forward(&out, i + 4, "a")
        {
            let addr1_s = addr1.to_string();
            let val16 = (u16::from(v2) << 8) | u16::from(v1);
            let prefix = if h1 || h2 { "#" } else { "" };
            out[i] = format!("    ld hl, {prefix}0x{val16:04X}");
            out[i + 1] = format!("    ld {addr1_s}, hl");
            out[i + 2] = DELETED_LINE.to_string();
            out[i + 3] = DELETED_LINE.to_string();
            changed = true;
            i += 4;
            continue;
        }

        // Pattern 5 (#323): Lower static 8-bit inc/dec (`ld a, (m); inc/dec a; ld (m), a`)
        // to `ld hl, m; inc/dec (hl)` when `HL` and `A` are dead afterward.
        if i + 2 < n
            && let Some(("a", addr1)) = parse_ld_pair(&out[i])
            && parse_static_addr_mem(addr1).is_some()
            && let Some(op_mn) = if is_trimmed_inst(&out[i + 1], "inc a") {
                Some("inc")
            } else if is_trimmed_inst(&out[i + 1], "dec a") {
                Some("dec")
            } else {
                None
            }
            && let Some((addr2, "a")) = parse_ld_pair(&out[i + 2])
            && addr2 == addr1
            && is_hl_dead_forward(&out, i + 3)
            && is_reg8_dead_forward(&out, i + 3, "a")
        {
            let inner = addr1[1..addr1.len() - 1].trim().to_string();
            out[i] = format!("    ld hl, {inner}");
            out[i + 1] = format!("    {op_mn} (hl)");
            out[i + 2] = DELETED_LINE.to_string();
            changed = true;
            i += 3;
            continue;
        }

        // Pattern 6 (#325.2): Non-destructive `bit b, a` for single-bit `and (1<<b)` followed
        // by a Z/NZ branch and reload of the same static address into `A`.
        if i + 3 < n
            && let Some(("a", addr1)) = parse_ld_pair(&out[i])
            && parse_static_addr_mem(addr1).is_some()
            && let Some(and_rest) = out[i + 1].trim().strip_prefix("and ")
            && let Some((mask, _)) = parse_u8_imm(and_rest)
            && mask.count_ones() == 1
            && let Some((_, cc, tgt)) = parse_cond_jump(&out[i + 2])
            && matches!(cc, "z" | "nz")
            && let Some(("a", addr2)) = parse_ld_pair(&out[i + 3])
            && addr2 == addr1
        {
            let tgt_s = tgt.to_string();
            if find_label_idx(&out, &tgt_s)
                .is_some_and(|ti| is_reg8_dead_forward(&out, ti + 1, "a"))
            {
                let bit = mask.trailing_zeros();
                out[i + 1] = format!("    bit {bit}, a");
                out[i + 3] = DELETED_LINE.to_string();
                changed = true;
                i += 4;
                continue;
            }
        }

        // Pattern 7 (#325.3, #401.3): `ld a, r; ld (hl)|(ix±d)|(iy±d), a` -> `ld (dst), r`
        // for `r in {b,c,d,e}` (and `h,l` when dst is `(ix±d)`/`(iy±d)`) when `A` is dead afterward.
        if i + 1 < n
            && let Some(("a", r)) = parse_ld_pair(&out[i])
            && is_gpr8(r)
            && let Some((mem_dst, "a")) = parse_ld_pair(&out[i + 1])
            && (mem_dst == "(hl)" && matches!(r, "b" | "c" | "d" | "e")
                || ((mem_dst.starts_with("(ix ") || mem_dst.starts_with("(iy "))
                    && mem_dst.ends_with(')')))
            && is_reg8_dead_forward(&out, i + 2, "a")
        {
            let r_s = r.to_string();
            let dst_s = mem_dst.to_string();
            out[i] = format!("    ld {dst_s}, {r_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 7b (#557): `ld a, (hl)|(ix±d)|(iy±d); ld r, a` -> `ld r, (src)`
        // for `r in {b,c,d,e,h,l}` when `A` is dead afterward (-1 B, -4 T).
        if i + 1 < n
            && let Some(("a", mem_src)) = parse_ld_pair(&out[i])
            && (mem_src == "(hl)"
                || ((mem_src.starts_with("(ix ") || mem_src.starts_with("(iy "))
                    && mem_src.ends_with(')')))
            && let Some((r, "a")) = parse_ld_pair(&out[i + 1])
            && is_gpr8(r)
            && is_reg8_dead_forward(&out, i + 2, "a")
        {
            let r_s = r.to_string();
            let src_s = mem_src.to_string();
            out[i] = format!("    ld {r_s}, {src_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 7c (#576): `ld r, (ix±d)|(iy±d)|(hl); ld a, r` -> `ld a, (src)`
        // for `r in {b,c,d,e,h,l}` when `r` is dead afterward (-1 B, -4 T).
        if i + 1 < n
            && let Some((r, mem_src)) = parse_ld_pair(&out[i])
            && is_gpr8(r)
            && (mem_src == "(hl)"
                || ((mem_src.starts_with("(ix ") || mem_src.starts_with("(iy "))
                    && mem_src.ends_with(')')))
            && let Some(("a", r2)) = parse_ld_pair(&out[i + 1])
            && r2 == r
            && is_reg8_dead_forward(&out, i + 2, r)
        {
            let src_s = mem_src.to_string();
            out[i] = format!("    ld a, {src_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 8 (#325.4): Drop redundant `or a` after `inc a` / `dec a` when only Z/NZ
        // is tested afterward.
        if i + 1 < n
            && (is_trimmed_inst(&out[i], "inc a") || is_trimmed_inst(&out[i], "dec a"))
            && is_trimmed_inst(&out[i + 1], "or a")
            && next_flag_consumer_is_z_only(&out, i + 2)
        {
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 9 (#325.5): `ld r1, r2; <alu> r1` -> `<alu> r2` when `r1` is dead afterward.
        if i + 1 < n
            && let Some((r1, r2)) = parse_ld_pair(&out[i])
            && is_gpr8(r1)
            && is_gpr8(r2)
            && r1 != r2
            && let Some((alu_prefix, alu_r)) = parse_alu_reg8(&out[i + 1])
            && alu_r == r1
            && is_reg8_dead_forward(&out, i + 2, r1)
        {
            let r2_s = r2.to_string();
            out[i] = format!("    {alu_prefix}{r2_s}");
            out[i + 1] = DELETED_LINE.to_string();
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 9b (#397.3): `ld r1, r2; ld a, (mem); <alu> r1` -> `ld a, (mem); <alu> r2`
        // when `r1` is dead afterward.
        if i + 2 < n
            && let Some((r1, r2)) = parse_ld_pair(&out[i])
            && is_gpr8(r1)
            && is_gpr8(r2)
            && r1 != r2
            && let Some(("a", mem_src)) = parse_ld_pair(&out[i + 1])
            && mem_src.starts_with('(')
            && mem_src.ends_with(')')
            && !mem_src.contains(r1)
            && let Some((alu_prefix, alu_r)) = parse_alu_reg8(&out[i + 2])
            && alu_r == r1
            && is_reg8_dead_forward(&out, i + 3, r1)
        {
            let r2_s = r2.to_string();
            out[i] = DELETED_LINE.to_string();
            out[i + 2] = format!("    {alu_prefix}{r2_s}");
            changed = true;
            i += 3;
            continue;
        }

        // Pattern 12 (#396.2): `ld (ram), hl; ld ix, (ram)` -> `ld (ram), hl; push hl; pop ix` (-1 B),
        // and also drop `ld (ram), hl` (-4 B total) when `(ram)` is overwritten in the same block.
        if i + 1 < n
            && let Some((addr1, "hl")) = parse_ld_pair(&out[i])
            && addr1.starts_with("(__aun_ram")
            && let Some(("ix", addr2)) = parse_ld_pair(&out[i + 1])
            && addr2 == addr1
        {
            if is_static_mem_overwritten_in_block(&out, i + 2, addr1) {
                out[i] = "    push hl".to_string();
                out[i + 1] = "    pop ix".to_string();
            } else {
                // Keep `out[i]` (`ld (ram), hl`) intact for global/escaped static soundness,
                // and replace `ld ix, (ram)` (4 B) with `push hl; pop ix` (3 B) if we can't
                // prove `(ram)` is dead. (Handled by emitting two lines at final filter? Skip
                // unless we can overwrite in place — here we only rewrite when dead in block.)
                i += 1;
                continue;
            }
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 13a (#397.1): Dead `ld hl, (mem)` / `ld hl, imm` immediately overwritten by
        // `ld l, r1; ld h, r2` (or `ld h, r1; ld l, r2`) where neither reads `h`/`l` (-3 B).
        if i + 2 < n
            && let Some(("hl", _)) = parse_ld_pair(&out[i])
            && let Some((d1, s1)) = parse_ld_pair(&out[i + 1])
            && let Some((d2, s2)) = parse_ld_pair(&out[i + 2])
            && ((d1 == "l" && d2 == "h") || (d1 == "h" && d2 == "l"))
            && !matches!(s1, "h" | "l" | "(hl)")
            && !matches!(s2, "h" | "l" | "(hl)")
        {
            out[i] = DELETED_LINE.to_string();
            changed = true;
            i += 1;
            continue;
        }

        // Pattern 13b (#397.3): Dead `ld r, src` where `r` in `{b,c,d,e,h,l}` and `src` is an
        // 8-bit register (`a,b,c,d,e,h,l`), and `r` is strictly dead forward (-1 B).
        if let Some((dst, src)) = parse_ld_pair(&out[i])
            && is_gpr8(dst)
            && (is_gpr8(src) || src == "a")
            && is_reg8_dead_forward_strict(&out, i + 1, dst)
        {
            out[i] = DELETED_LINE.to_string();
            changed = true;
            i += 1;
            continue;
        }

        // Pattern 11 (#393): Eliminate `push af; <body not touching r/sp/cf>; ex (sp), hl; ld r, h; pop hl`
        // for `r in {"b", "d"}` by replacing `push af` with `ld r, a` (and folding preceding
        // `ld a, src` -> `ld r, src` when `a` is dead in body).
        if is_trimmed_inst(&out[i], "push af") {
            let mut match_end: Option<(usize, &str)> = None;
            let mut k = i + 1;
            let mut steps = 0usize;
            while k + 2 < n && steps < 16 {
                if out[k] == DELETED_LINE {
                    k += 1;
                    continue;
                }
                let tk = out[k].split(';').next().unwrap_or("").trim();
                if tk.is_empty() {
                    k += 1;
                    continue;
                }
                if tk == "ex (sp), hl" {
                    // Find next two non-deleted lines: `ld r, h` and `pop hl`.
                    let mut k1 = k + 1;
                    while k1 < n && out[k1] == DELETED_LINE {
                        k1 += 1;
                    }
                    let mut k2 = k1 + 1;
                    while k2 < n && out[k2] == DELETED_LINE {
                        k2 += 1;
                    }
                    if k2 < n
                        && let Some((r, "h")) = parse_ld_pair(&out[k1])
                        && matches!(r, "b" | "d")
                        && is_trimmed_inst(&out[k2], "pop hl")
                    {
                        match_end = Some((k, r));
                    }
                    break;
                }
                // Stop if control flow, stack op, or label intervenes.
                if tk.ends_with(':')
                    || tk.starts_with('.')
                    || tk.starts_with("push ")
                    || tk.starts_with("pop ")
                    || tk.starts_with("call ")
                    || tk.starts_with("jp ")
                    || tk.starts_with("jr ")
                    || tk.starts_with("djnz ")
                    || tk.starts_with("ret")
                    || tk.contains("sp")
                {
                    break;
                }
                steps += 1;
                k += 1;
            }
            if let Some((ex_idx, target_r)) = match_end {
                let target_r_owned = target_r.to_string();
                let pair = if target_r == "b" { "bc" } else { "de" };
                let body_touches_r = (i + 1..ex_idx).any(|m| {
                    if out[m] == DELETED_LINE {
                        return false;
                    }
                    let tm = out[m].split(';').next().unwrap_or("").trim();
                    if tm.is_empty() {
                        return false;
                    }
                    if let Some((lhs, rhs)) = parse_ld_pair(&out[m]) {
                        lhs == target_r
                            || rhs == target_r
                            || lhs == pair
                            || rhs == pair
                            || lhs.contains(pair)
                            || rhs.contains(pair)
                    } else {
                        tm.split(|c: char| !c.is_ascii_alphanumeric())
                            .any(|tok| tok == target_r || tok == pair)
                    }
                });
                if !body_touches_r {
                    let mut k1 = ex_idx + 1;
                    while k1 < n && out[k1] == DELETED_LINE {
                        k1 += 1;
                    }
                    let mut k2 = k1 + 1;
                    while k2 < n && out[k2] == DELETED_LINE {
                        k2 += 1;
                    }
                    out[i] = format!("    ld {target_r_owned}, a");
                    out[ex_idx] = DELETED_LINE.to_string();
                    out[k1] = DELETED_LINE.to_string();
                    out[k2] = DELETED_LINE.to_string();
                    // Fold immediately preceding `ld a, src; ld r, a` -> `ld r, src` when `a` is dead.
                    if i > 0
                        && out[i - 1] != DELETED_LINE
                        && let Some(("a", src)) = parse_ld_pair(&out[i - 1])
                        && (is_gpr8(src)
                            || src == "(hl)"
                            || src.starts_with("(ix")
                            || src.starts_with("(iy")
                            || parse_u8_imm(src).is_some())
                        && is_reg8_dead_forward(&out, i + 1, "a")
                    {
                        let src_s = src.to_string();
                        out[i - 1] = format!("    ld {target_r_owned}, {src_s}");
                        out[i] = DELETED_LINE.to_string();
                    }
                    changed = true;
                    i += 1;
                    continue;
                }
            }
        }

        // Pattern 15 (#403.2): Drop useless `push hl; <1..=8 insns not touching hl/sp/cf>; pop hl` (-2 B).
        if is_trimmed_inst(&out[i], "push hl") {
            let mut pop_idx: Option<usize> = None;
            let mut k = i + 1;
            let mut steps = 0usize;
            while k < n && steps < 8 {
                if out[k] == DELETED_LINE {
                    k += 1;
                    continue;
                }
                let tk = out[k].split(';').next().unwrap_or("").trim();
                if tk.is_empty() {
                    k += 1;
                    continue;
                }
                if tk == "pop hl" {
                    pop_idx = Some(k);
                    break;
                }
                if line_touches_hl_or_barrier(tk)
                    || tk.starts_with("push ")
                    || tk.starts_with("pop ")
                    || tk.contains("sp")
                {
                    break;
                }
                steps += 1;
                k += 1;
            }
            if let Some(pidx) = pop_idx {
                out[i] = DELETED_LINE.to_string();
                out[pidx] = DELETED_LINE.to_string();
                changed = true;
                i += 1;
                continue;
            }
        }

        i += 1;
    }

    // Pattern 10 (#351): Track known numeric constant `HL` across `ld (addr), hl` (and any
    // non-HL-touching instruction) to drop duplicate `ld hl, imm16` (-3 B) and fold ±1 deltas
    // into `inc hl` / `dec hl` (-2 B, flags unaffected).
    let mut known_hl: Option<u16> = None;
    for line in &mut out {
        if line == DELETED_LINE {
            continue;
        }
        let t = line.split(';').next().unwrap_or("").trim();
        if t.is_empty() {
            continue;
        }
        if let Some(("hl", rhs)) = parse_ld_pair(line)
            && !rhs.starts_with('(')
            && let Some(val) = parse_u16_lit(rhs)
        {
            if let Some(prev) = known_hl {
                if val == prev {
                    *line = DELETED_LINE.to_string();
                    changed = true;
                    continue;
                } else if val == prev.wrapping_add(1) {
                    *line = "    inc hl".to_string();
                    known_hl = Some(val);
                    changed = true;
                    continue;
                } else if val == prev.wrapping_sub(1) {
                    *line = "    dec hl".to_string();
                    known_hl = Some(val);
                    changed = true;
                    continue;
                }
            }
            known_hl = Some(val);
            continue;
        }
        // `ld (addr), hl` reads `HL` without modifying it.
        if let Some((lhs, "hl")) = parse_ld_pair(line)
            && lhs.starts_with('(')
            && lhs.ends_with(')')
        {
            continue;
        }
        if line_touches_hl_or_barrier(t) {
            known_hl = None;
        }
    }

    // Pattern 13d (#397.3): Track known-zero 8-bit registers and elide `ld a, r; or z; ld r, a`
    // when `z` is known `0x00`, `a` is dead afterward, and no conditional jump reads flags (-3 B).
    let mut zero_mask: u8 = 0; // bit 0=a, 1=b, 2=c, 3=d, 4=e, 5=h, 6=l
    let reg_bit = |r: &str| -> Option<u8> {
        match r {
            "a" => Some(0),
            "b" => Some(1),
            "c" => Some(2),
            "d" => Some(3),
            "e" => Some(4),
            "h" => Some(5),
            "l" => Some(6),
            _ => None,
        }
    };
    let mut zi = 0usize;
    while zi < n {
        if out[zi] == DELETED_LINE {
            zi += 1;
            continue;
        }
        let tz = out[zi].split(';').next().unwrap_or("").trim();
        if tz.is_empty() {
            zi += 1;
            continue;
        }
        if tz.ends_with(':')
            || tz.starts_with('.')
            || tz.starts_with("call ")
            || tz.starts_with("jp ")
            || tz.starts_with("jr ")
            || tz.starts_with("djnz ")
            || tz.starts_with("ret")
            || tz == "ex de, hl"
            || tz == "ex (sp), hl"
            || tz == "ldir"
            || tz == "lddr"
        {
            zero_mask = 0;
            zi += 1;
            continue;
        }
        if zi + 2 < n
            && out[zi + 1] != DELETED_LINE
            && out[zi + 2] != DELETED_LINE
            && let Some(("a", r1)) = parse_ld_pair(&out[zi])
            && is_gpr8(r1)
            && let Some(zreg) = out[zi + 1]
                .split(';')
                .next()
                .unwrap_or("")
                .trim()
                .strip_prefix("or ")
                .map(str::trim)
            && let Some(zb) = reg_bit(zreg)
            && (zero_mask & (1 << zb)) != 0
            && let Some((r2, "a")) = parse_ld_pair(&out[zi + 2])
            && r2 == r1
            && is_reg8_dead_forward(&out, zi + 3, "a")
            && out
                .get(zi + 3)
                .is_none_or(|nx| parse_cond_jump(nx).is_none())
        {
            out[zi] = DELETED_LINE.to_string();
            out[zi + 1] = DELETED_LINE.to_string();
            out[zi + 2] = DELETED_LINE.to_string();
            changed = true;
            zi += 3;
            continue;
        }
        if tz == "xor a" {
            zero_mask |= 1 << 0;
        } else if let Some((dst, src)) = parse_ld_pair(&out[zi]) {
            if let Some(db) = reg_bit(dst) {
                if parse_u8_imm(src).is_some_and(|(v, _)| v == 0) {
                    zero_mask |= 1 << db;
                } else if let Some(sb) = reg_bit(src) {
                    if (zero_mask & (1 << sb)) != 0 {
                        zero_mask |= 1 << db;
                    } else {
                        zero_mask &= !(1 << db);
                    }
                } else {
                    zero_mask &= !(1 << db);
                }
            } else if dst == "hl" {
                zero_mask &= !((1 << 5) | (1 << 6));
                if parse_u16_lit(src) == Some(0) {
                    zero_mask |= (1 << 5) | (1 << 6);
                }
            } else if dst == "bc" {
                zero_mask &= !((1 << 1) | (1 << 2));
                if parse_u16_lit(src) == Some(0) {
                    zero_mask |= (1 << 1) | (1 << 2);
                }
            } else if dst == "de" {
                zero_mask &= !((1 << 3) | (1 << 4));
                if parse_u16_lit(src) == Some(0) {
                    zero_mask |= (1 << 3) | (1 << 4);
                }
            }
        } else if tz.starts_with("pop ") {
            zero_mask = 0;
        } else if tz.starts_with("add ")
            || tz.starts_with("adc ")
            || tz.starts_with("sub ")
            || tz.starts_with("sbc ")
            || tz.starts_with("and ")
            || tz.starts_with("or ")
            || tz.starts_with("xor ")
            || tz.starts_with("inc ")
            || tz.starts_with("dec ")
            || tz.starts_with("sla ")
            || tz.starts_with("sra ")
            || tz.starts_with("srl ")
            || tz == "rla"
            || tz == "rra"
            || tz == "rlca"
            || tz == "rrca"
            || tz == "cpl"
            || tz == "neg"
            || tz == "daa"
        {
            if let Some((_, op)) = tz.split_once(' ') {
                let op = op.trim();
                if let Some(b) = reg_bit(op) {
                    zero_mask &= !(1 << b);
                } else if op.starts_with("hl") {
                    zero_mask &= !((1 << 5) | (1 << 6));
                } else if op.starts_with("bc") {
                    zero_mask &= !((1 << 1) | (1 << 2));
                } else if op.starts_with("de") {
                    zero_mask &= !((1 << 3) | (1 << 4));
                } else {
                    zero_mask &= !(1 << 0);
                }
            } else {
                zero_mask &= !(1 << 0);
            }
        } else if tz.starts_with("cp ")
            || tz.starts_with("bit ")
            || tz.starts_with("push ")
            || tz == "scf"
            || tz == "ccf"
            || tz == "nop"
        {
            // Pure flag/stack reads — preserve `zero_mask`.
        } else {
            zero_mask = 0;
        }
        zi += 1;
    }

    // Pattern 14 (#394, #403.1): Reuse `HL` via `inc hl` / `inc l` when consecutive static/fixed
    // or `#[align(256)]` page-aligned base+index calculations compute `base + (idx + k)` and
    // `base + (idx + k + 1)`.
    let mut hl_idx: Option<(String, String, u8, bool)> = None; // (base_key, idx_src, off, is_page_aligned)
    let mut hi = 0usize;
    while hi < n {
        if out[hi] == DELETED_LINE {
            hi += 1;
            continue;
        }
        let th = out[hi].split(';').next().unwrap_or("").trim();
        if th.is_empty() {
            hi += 1;
            continue;
        }
        if let Some(("a", idx_src)) = parse_ld_pair(&out[hi])
            && (is_gpr8(idx_src) || parse_static_addr_mem(idx_src).is_some())
        {
            let mut next_k = hi + 1;
            let mut off = 0u8;
            let mut inc_count = 0u8;
            while next_k < n && out[next_k] != DELETED_LINE && inc_count < 3 {
                let tn = out[next_k].split(';').next().unwrap_or("").trim();
                if tn == "inc a" {
                    off = off.wrapping_add(1);
                    inc_count += 1;
                    next_k += 1;
                } else if inc_count == 0
                    && let Some(imm_s) = tn.strip_prefix("add a,")
                    && let Some((v, _)) = parse_u8_imm(imm_s.trim())
                {
                    off = v;
                    next_k += 1;
                    break;
                } else {
                    break;
                }
            }
            // Variant A (#394): `ld l, a; ld h, 0x00; ld de, <base>; add hl, de` (GPR idx only).
            let seq_end = next_k + 4;
            if is_gpr8(idx_src)
                && seq_end <= n
                && (next_k..seq_end).all(|k| out[k] != DELETED_LINE)
                && parse_ld_pair(&out[next_k]) == Some(("l", "a"))
                && let Some(("h", h_imm)) = parse_ld_pair(&out[next_k + 1])
                && parse_u8_imm(h_imm).is_some_and(|(v, _)| v == 0)
                && let Some(("de", base_expr)) = parse_ld_pair(&out[next_k + 2])
                && !base_expr.starts_with('(')
                && is_trimmed_inst(&out[next_k + 3], "add hl, de")
            {
                let idx_s = idx_src.to_string();
                let base_s = base_expr.to_string();
                if let Some((ref prev_base, ref prev_idx, prev_off, false)) = hl_idx
                    && prev_base == &base_s
                    && prev_idx == &idx_s
                    && prev_off < 255
                    && off == prev_off + 1
                    && is_reg8_dead_forward(&out, seq_end, "a")
                    && is_reg8_dead_forward(&out, seq_end, "d")
                    && is_reg8_dead_forward(&out, seq_end, "e")
                {
                    out[hi] = "    inc hl".to_string();
                    for slot in &mut out[hi + 1..seq_end] {
                        *slot = DELETED_LINE.to_string();
                    }
                    hl_idx = Some((base_s, idx_s, off, false));
                    changed = true;
                    hi = seq_end;
                    continue;
                }
                hl_idx = Some((base_s, idx_s, off, false));
                hi = seq_end;
                continue;
            }
            // Variant B (#403.1, #409.3): `#[align(256)]` page-aligned `ld l, a; [ld h, <HI>]` (`HI != 0`).
            // Also handles the case where `reg_cache` already removed the redundant `ld h, <HI>`
            // when `hl_idx` already tracks the same page.
            let has_explicit_h = next_k + 2 <= n
                && out[next_k] != DELETED_LINE
                && out[next_k + 1] != DELETED_LINE
                && parse_ld_pair(&out[next_k]) == Some(("l", "a"))
                && parse_ld_pair(&out[next_k + 1]).is_some_and(|(lhs, rhs)| {
                    lhs == "h" && parse_u8_imm(rhs).is_some_and(|(v, _)| v != 0)
                });
            let has_implicit_h = !has_explicit_h
                && next_k < n
                && out[next_k] != DELETED_LINE
                && parse_ld_pair(&out[next_k]) == Some(("l", "a"))
                && matches!(hl_idx, Some((_, _, _, true)));
            if has_explicit_h || has_implicit_h {
                let page_end = if has_explicit_h {
                    next_k + 2
                } else {
                    next_k + 1
                };
                let idx_s = idx_src.to_string();
                let base_s = if has_explicit_h {
                    let (_, h_imm) = parse_ld_pair(&out[next_k + 1]).unwrap();
                    format!("PAGE:{h_imm}")
                } else {
                    hl_idx.as_ref().unwrap().0.clone()
                };
                if let Some((ref prev_base, ref prev_idx, prev_off, true)) = hl_idx
                    && prev_base == &base_s
                    && prev_idx == &idx_s
                    && prev_off < 255
                    && off == prev_off + 1
                    && is_reg8_dead_forward(&out, page_end, "a")
                {
                    out[hi] = "    inc l".to_string();
                    for slot in &mut out[hi + 1..page_end] {
                        *slot = DELETED_LINE.to_string();
                    }
                    hl_idx = Some((base_s, idx_s, off, true));
                    changed = true;
                    hi = page_end;
                    continue;
                }
                hl_idx = Some((base_s, idx_s, off, true));
                hi = page_end;
                continue;
            }
        } else if hi + 1 < n
            && out[hi + 1] != DELETED_LINE
            && let Some(("l", idx_reg)) = parse_ld_pair(&out[hi])
            && is_gpr8(idx_reg)
            && idx_reg != "a"
            && let Some(("h", h_imm)) = parse_ld_pair(&out[hi + 1])
            && parse_u8_imm(h_imm).is_some_and(|(v, _)| v != 0)
        {
            hl_idx = Some((format!("PAGE:{h_imm}"), idx_reg.to_string(), 0, true));
            hi += 2;
            continue;
        }
        // Invalidate `hl_idx` if `HL` or `idx_src` is clobbered, or at any control-flow barrier.
        if let Some((ref base_s, ref idx_s, prev_off, is_page)) = hl_idx.clone() {
            if (is_page && th == "inc l") || (!is_page && th == "inc hl") {
                if prev_off < 255 {
                    hl_idx = Some((base_s.clone(), idx_s.clone(), prev_off + 1, is_page));
                } else {
                    hl_idx = None;
                }
                hi += 1;
                continue;
            }
            let kills_hl = line_touches_hl_or_barrier(th)
                && !matches!(
                    parse_ld_pair(&out[hi]),
                    Some(("(hl)", _)) | Some((_, "(hl)"))
                );
            let kills_idx = if idx_s.starts_with('(') {
                parse_ld_pair(&out[hi]).is_some_and(|(lhs, _)| lhs == idx_s)
            } else {
                parse_ld_pair(&out[hi]).is_some_and(|(lhs, _)| lhs == idx_s)
                    || th == format!("inc {idx_s}")
                    || th == format!("dec {idx_s}")
            };
            if kills_hl || kills_idx {
                hl_idx = None;
            }
        }
        hi += 1;
    }

    if !changed {
        return (
            LineBuffer::from(lines.iter().cloned().collect::<Vec<_>>()),
            false,
        );
    }
    let filtered: Vec<String> = out.into_iter().filter(|l| l != DELETED_LINE).collect();
    (
        LineBuffer::from(LirLine::parse_legacy_lines(&filtered)),
        true,
    )
}

fn is_static_mem_overwritten_in_block(lines: &[String], start_idx: usize, mem: &str) -> bool {
    let mut j = start_idx;
    let mut steps = 0usize;
    while j < lines.len() && steps < 32 {
        let t = lines[j].split(';').next().unwrap_or("").trim();
        if t.is_empty() || lines[j] == DELETED_LINE {
            j += 1;
            continue;
        }
        if t.ends_with(':') || t.starts_with('.') {
            return false;
        }
        steps += 1;
        if let Some((lhs, rhs)) = parse_ld_pair(&lines[j]) {
            if rhs == mem {
                return false;
            }
            if lhs == mem {
                return true;
            }
            j += 1;
            continue;
        }
        if t == "ret" || t.starts_with("call ") || t.starts_with("jp ") || t.starts_with("jr ") {
            return false;
        }
        j += 1;
    }
    false
}

pub(super) fn parse_u16_lit(s: &str) -> Option<u16> {
    let raw = s.trim().strip_prefix('#').unwrap_or(s.trim());
    if let Some(hex) = raw.strip_prefix("0x").or_else(|| raw.strip_prefix("0X")) {
        u16::from_str_radix(hex, 16).ok()
    } else if raw.chars().all(|c| c.is_ascii_digit()) && !raw.is_empty() {
        raw.parse::<u16>().ok()
    } else {
        None
    }
}

/// Returns `true` if `line` touches `HL` or is a control-flow / barrier / label / directive.
fn lir_touches_hl_or_barrier(line: &LirLine) -> bool {
    use crate::lir::{ControlFlow, LirItem, LirRegion, Reg16, RegSet};
    if line.inline_asm
        || line.annotations.barrier
        || matches!(
            line.annotations.region,
            Some(
                LirRegion::VolatileBegin
                    | LirRegion::VolatileEnd
                    | LirRegion::AsmBegin
                    | LirRegion::AsmEnd
            )
        )
    {
        return true;
    }
    match &line.item {
        LirItem::Blank | LirItem::Comment(_) => false,
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.unknown
                || eff.flow != ControlFlow::Next
                || (eff.reads | eff.writes).intersects(RegSet::r16(Reg16::HL))
        }
        _ => true,
    }
}

fn line_touches_hl_or_barrier(t: &str) -> bool {
    let trimmed = t.trim();
    if trimmed.is_empty() {
        return false;
    }
    if trimmed.starts_with(';') {
        return trimmed.contains("@aun:volatile_") || trimmed.contains("@aun:asm_");
    }
    lir_touches_hl_or_barrier(&LirLine::from_cached_spelling(trimmed.to_string(), false))
}

fn sym_expr_base_off(expr: &crate::lir::SymExpr) -> Option<(String, i32)> {
    use crate::lir::SymExpr;
    match expr {
        SymExpr::Sym(s) => Some((s.clone(), 0)),
        SymExpr::SymOffset(s, off) => Some((s.clone(), i32::from(*off))),
        SymExpr::Addr(a) => Some((String::new(), i32::from(*a))),
    }
}

/// Shares an `HL` base pointer (`ld hl, base` + `inc hl`/`dec hl`) across consecutive
/// static 8-bit loads/stores within `±2` bytes of each other in an `HL`-free span when
/// strictly smaller in encoded bytes (#342).
pub(super) fn share_hl_static_base(lines: &LineBuffer) -> (LineBuffer, bool) {
    use super::liveness::{build_label_pos, collect_fn_spans, is_dead_at_for_bc_removal};
    use crate::lir::{FlagSet, LirInst, LirItem, Op8, Reg8, Reg16, RegSet, SymExpr};

    let n = lines.len();
    if n < 3 {
        return (LineBuffer::from(lines.to_vec()), false);
    }

    let kinds: Vec<super::RuleKind> = lines.iter().map(super::rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let label_maps: Vec<HashMap<&str, usize>> = fn_spans
        .iter()
        .map(|&(s, e)| build_label_pos(&kinds, s, e))
        .collect();
    let is_dead_in_fn = |idx: usize, regs: RegSet| -> bool {
        let Some(fi) = fn_spans.iter().position(|&(s, e)| idx >= s && idx < e) else {
            return false;
        };
        is_dead_at_for_bc_removal(
            lines,
            &kinds,
            fn_spans[fi].1,
            &label_maps[fi],
            idx,
            regs,
            FlagSet::NONE,
        )
    };

    #[derive(Clone)]
    enum AccessKind {
        LoadA,
        StoreA,
        StoreImm(usize, u8),
    }
    #[derive(Clone)]
    struct Access {
        inst_idx: usize,
        sym: String,
        off: i32,
        addr: SymExpr,
        kind: AccessKind,
    }

    let mut inserts_before: HashMap<usize, Vec<LirLine>> = HashMap::new();
    let mut replace_line: HashMap<usize, Option<LirLine>> = HashMap::new();
    let mut changed = false;

    let mut pos = 0usize;
    while pos < n {
        while pos < n && lir_touches_hl_or_barrier(&lines[pos]) {
            pos += 1;
        }
        let span_start = pos;
        while pos < n && !lir_touches_hl_or_barrier(&lines[pos]) {
            pos += 1;
        }
        let span_end = pos;
        if span_end <= span_start + 1 {
            continue;
        }

        let mut accesses: Vec<Access> = Vec::new();
        let mut k = span_start;
        while k < span_end {
            if let LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) = &lines[k].item
                && let Some((sym, off)) = sym_expr_base_off(addr)
            {
                accesses.push(Access {
                    inst_idx: k,
                    sym,
                    off,
                    addr: addr.clone(),
                    kind: AccessKind::LoadA,
                });
                k += 1;
                continue;
            }
            if k + 1 < span_end
                && let LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Imm(imm),
                }) = &lines[k].item
                && let LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A }) = &lines[k + 1].item
                && let Some((sym, off)) = sym_expr_base_off(addr)
                && is_dead_in_fn(k + 2, RegSet::r8(Reg8::A))
            {
                accesses.push(Access {
                    inst_idx: k + 1,
                    sym,
                    off,
                    addr: addr.clone(),
                    kind: AccessKind::StoreImm(k, *imm),
                });
                k += 2;
                continue;
            }
            if let LirItem::Inst(LirInst::StMem8 { addr, src: Reg8::A }) = &lines[k].item
                && let Some((sym, off)) = sym_expr_base_off(addr)
            {
                accesses.push(Access {
                    inst_idx: k,
                    sym,
                    off,
                    addr: addr.clone(),
                    kind: AccessKind::StoreA,
                });
            }
            k += 1;
        }

        let mut r = 0usize;
        while r < accesses.len() {
            let mut end = r + 1;
            while end < accesses.len()
                && accesses[end].sym == accesses[end - 1].sym
                && (accesses[end].off - accesses[end - 1].off).abs() <= 2
            {
                end += 1;
            }
            let run = &accesses[r..end];
            if run.len() >= 2 {
                let mut orig_bytes = 0usize;
                let mut new_bytes = 3usize; // `ld hl, first`
                for (ri, acc) in run.iter().enumerate() {
                    if ri > 0 {
                        new_bytes += (acc.off - run[ri - 1].off).unsigned_abs() as usize;
                    }
                    match acc.kind {
                        AccessKind::LoadA | AccessKind::StoreA => {
                            orig_bytes += 3;
                            new_bytes += 1;
                        }
                        AccessKind::StoreImm(_, _) => {
                            orig_bytes += 5;
                            new_bytes += 2;
                        }
                    }
                }
                let last_idx = run.last().unwrap().inst_idx;
                if new_bytes < orig_bytes && is_dead_in_fn(last_idx + 1, RegSet::r16(Reg16::HL)) {
                    let first = &run[0];
                    let first_pos = match first.kind {
                        AccessKind::StoreImm(ld_idx, _) => ld_idx,
                        _ => first.inst_idx,
                    };
                    inserts_before
                        .entry(first_pos)
                        .or_default()
                        .push(LirLine::from(LirInst::Ld16Imm {
                            dst: Reg16::HL,
                            val: first.addr.clone(),
                        }));
                    for (ri, acc) in run.iter().enumerate() {
                        if ri > 0 {
                            let delta = acc.off - run[ri - 1].off;
                            let step_inst = if delta > 0 {
                                LirInst::Inc16(Reg16::HL)
                            } else {
                                LirInst::Dec16(Reg16::HL)
                            };
                            let target_pos = match acc.kind {
                                AccessKind::StoreImm(ld_idx, _) => ld_idx,
                                _ => acc.inst_idx,
                            };
                            for _ in 0..delta.abs() {
                                inserts_before
                                    .entry(target_pos)
                                    .or_default()
                                    .push(LirLine::from(step_inst.clone()));
                            }
                        }
                        match acc.kind {
                            AccessKind::LoadA => {
                                replace_line.insert(
                                    acc.inst_idx,
                                    Some(LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::A,
                                        src: Op8::HlInd,
                                    })),
                                );
                            }
                            AccessKind::StoreA => {
                                replace_line.insert(
                                    acc.inst_idx,
                                    Some(LirLine::from(LirInst::StHlInd8 {
                                        src: Op8::Reg(Reg8::A),
                                    })),
                                );
                            }
                            AccessKind::StoreImm(ld_idx, imm) => {
                                replace_line.insert(ld_idx, None);
                                replace_line.insert(
                                    acc.inst_idx,
                                    Some(LirLine::from(LirInst::StHlInd8 { src: Op8::Imm(imm) })),
                                );
                            }
                        }
                    }
                    changed = true;
                }
            }
            r = end;
        }
    }

    if !changed {
        return (LineBuffer::from(lines.to_vec()), false);
    }

    let mut out: Vec<LirLine> = Vec::with_capacity(n + 16);
    for (idx, line) in lines.iter().enumerate() {
        if let Some(ins) = inserts_before.remove(&idx) {
            out.extend(ins);
        }
        if let Some(rep) = replace_line.remove(&idx) {
            if let Some(l) = rep {
                out.push(l);
            }
        } else {
            out.push(line.clone());
        }
    }

    // Fold newly exposed `ld a, (hl); ld r, a` -> `ld r, (hl)` and
    // `ld a, r; [inc/dec hl]*; ld (hl), a` -> `[inc/dec hl]*; ld (hl), r` when `A` is dead (#557).
    let out_kinds: Vec<super::RuleKind> = out.iter().map(super::rule_view).collect();
    let out_spans = collect_fn_spans(&out, &out_kinds);
    let out_label_maps: Vec<HashMap<&str, usize>> = out_spans
        .iter()
        .map(|&(s, e)| build_label_pos(&out_kinds, s, e))
        .collect();
    let a_dead_out = |idx: usize| -> bool {
        let Some(fi) = out_spans.iter().position(|&(s, e)| idx >= s && idx < e) else {
            return false;
        };
        is_dead_at_for_bc_removal(
            &out,
            &out_kinds,
            out_spans[fi].1,
            &out_label_maps[fi],
            idx,
            RegSet::r8(Reg8::A),
            FlagSet::NONE,
        )
    };
    let mut keep = vec![true; out.len()];
    let mut edits: HashMap<usize, LirLine> = HashMap::new();
    let mut j = 0usize;
    while j < out.len() {
        if j + 1 < out.len()
            && matches!(
                out[j].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd
                })
            )
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L),
                src: Op8::Reg(Reg8::A),
            }) = out[j + 1].item
            && a_dead_out(j + 2)
        {
            edits.insert(
                j,
                LirLine::from(LirInst::Ld8 {
                    dst: r,
                    src: Op8::HlInd,
                }),
            );
            keep[j + 1] = false;
            j += 2;
            continue;
        }
        if let LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Reg(r @ (Reg8::B | Reg8::C | Reg8::D | Reg8::E)),
        }) = out[j].item
        {
            let mut k = j + 1;
            while k < out.len()
                && matches!(
                    out[k].item,
                    LirItem::Inst(LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL))
                )
            {
                k += 1;
            }
            if k < out.len()
                && matches!(
                    out[k].item,
                    LirItem::Inst(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::A)
                    })
                )
                && a_dead_out(k + 1)
            {
                keep[j] = false;
                edits.insert(k, LirLine::from(LirInst::StHlInd8 { src: Op8::Reg(r) }));
                j = k + 1;
                continue;
            }
        }
        j += 1;
    }
    let final_out: Vec<LirLine> = out
        .into_iter()
        .enumerate()
        .filter_map(|(idx, l)| {
            if !keep[idx] {
                None
            } else {
                Some(edits.remove(&idx).unwrap_or(l))
            }
        })
        .collect();
    (LineBuffer::from(final_out), true)
}

#[cfg(test)]
#[path = "size_peep_tests.rs"]
mod tests;
