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

/// Conservatively checks whether both `h` and `l` are dead starting at `start_idx`.
pub(super) fn is_hl_dead_forward(lines: &[String], start_idx: usize) -> bool {
    use crate::lir::{Reg16, RegSet};
    str_dead_with_callees(lines, start_idx, RegSet::r16(Reg16::HL), true)
}

fn lir_dead_with_callees(
    lines: &[Option<LirLine>],
    start_idx: usize,
    regs: crate::lir::RegSet,
    assume_abi_ret: bool,
) -> bool {
    use super::liveness::{CalleeLiveness, opt_lines_is_dead_at};
    use crate::lir::FlagSet;
    CALLEE_ENTRY_DEAD_REGS.with(|c| {
        let borrow = c.borrow();
        let sum = borrow.as_deref().map(|m| CalleeLiveness {
            fn_entry_dead_mask: Some(m),
            ..CalleeLiveness::default()
        });
        opt_lines_is_dead_at(
            lines,
            start_idx,
            regs,
            FlagSet::NONE,
            assume_abi_ret,
            sum.as_ref(),
        )
    })
}

fn is_reg8_dead_lir(
    lines: &[Option<LirLine>],
    start_idx: usize,
    reg: crate::lir::Reg8,
    assume_abi_ret: bool,
) -> bool {
    lir_dead_with_callees(
        lines,
        start_idx,
        crate::lir::RegSet::r8(reg),
        assume_abi_ret,
    )
}

fn is_hl_dead_lir(lines: &[Option<LirLine>], start_idx: usize) -> bool {
    lir_dead_with_callees(
        lines,
        start_idx,
        crate::lir::RegSet::r16(crate::lir::Reg16::HL),
        true,
    )
}

fn is_gpr8_reg(r: crate::lir::Reg8) -> bool {
    use crate::lir::Reg8;
    matches!(r, Reg8::B | Reg8::C | Reg8::D | Reg8::E | Reg8::H | Reg8::L)
}

fn find_label_idx_lir(lines: &[Option<LirLine>], lbl: &str) -> Option<usize> {
    lines.iter().position(|slot| {
        matches!(
            slot.as_ref().map(|l| &l.item),
            Some(crate::lir::LirItem::Label(l)) if l == lbl
        )
    })
}

fn cond_jump_lir(line: &LirLine) -> Option<(crate::lir::Cond, &str)> {
    use crate::lir::{LirInst, LirItem};
    match &line.item {
        LirItem::Inst(
            LirInst::Jr {
                cond: Some(cc),
                target,
            }
            | LirInst::Jp {
                cond: Some(cc),
                target,
            },
        ) => Some((*cc, target.as_str())),
        _ => None,
    }
}

fn load_a_imm8_lir(line: &LirLine) -> Option<(u8, bool)> {
    use crate::lir::{AluOp8, LirInst, LirItem, Op8, Reg8};
    match &line.item {
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Xor,
            src: Op8::Reg(Reg8::A),
        }) => Some((0, true)),
        LirItem::Inst(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(v),
        }) => Some((*v, false)),
        _ => None,
    }
}

/// Returns `true` if `line` is `ld a, (<mem>)` (static, `(hl)`, `(ix±d)`, `(iy±d)`, `(bc)`, `(de)`).
fn is_ld_a_mem_lir(line: &LirLine) -> bool {
    use crate::lir::{LirInst, LirItem, Op8, Reg8, Reg16};
    matches!(
        line.item,
        LirItem::Inst(
            LirInst::LdMem8 { dst: Reg8::A, .. }
                | LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::HlInd | Op8::Indexed(_, _),
                }
                | LirInst::LdAInd16(Reg16::BC | Reg16::DE)
        )
    )
}

/// Returns `true` if starting at `start_idx`, flags are only consumed by `jr/jp z|nz`
/// (never carry/parity/overflow) after optional flag-preserving `ld` instructions (#325.4).
fn next_flag_consumer_is_z_only_lir(lines: &[Option<LirLine>], start_idx: usize) -> bool {
    use crate::lir::{Cond, LirInst, LirItem};
    let limit = (start_idx + 8).min(lines.len());
    for slot in lines.iter().take(limit).skip(start_idx) {
        let Some(line) = slot else {
            continue;
        };
        match &line.item {
            LirItem::Blank | LirItem::Comment(_) => continue,
            LirItem::Inst(
                LirInst::Jr { cond: Some(cc), .. } | LirInst::Jp { cond: Some(cc), .. },
            ) => return matches!(cc, Cond::Z | Cond::NZ),
            LirItem::Inst(
                LirInst::Ld8 { .. }
                | LirInst::Ld8SymHi { .. }
                | LirInst::LdAInd16(_)
                | LirInst::StInd16A(_)
                | LirInst::LdMem8 { .. }
                | LirInst::StMem8 { .. }
                | LirInst::LdInd8 { .. }
                | LirInst::StHlInd8 { .. }
                | LirInst::Ld16Imm { .. }
                | LirInst::Ld16Mem { .. }
                | LirInst::St16Mem { .. }
                | LirInst::LdSp(_),
            ) => continue,
            _ => return false,
        }
    }
    false
}

pub(super) fn find_label_idx(lines: &[String], lbl: &str) -> Option<usize> {
    lines.iter().position(|l| parse_label(l) == Some(lbl))
}

/// Applies Z80 size peepholes (#307, #322, #323, #325, #351, #393, #394, #396, #397, #403, #557, #576).
pub(super) fn optimize_z80_size_peepholes(lines: &LineBuffer) -> (LineBuffer, bool) {
    use crate::lir::{
        AluOp8, Cond, ControlFlow, LirInst, LirItem, LirRegion, Op8, Reg8, Reg16, RegSet, SymExpr,
    };

    let mut out: Vec<Option<LirLine>> = lines.iter().cloned().map(Some).collect();
    let n = out.len();
    let mut changed = false;
    let mut i = 0usize;
    let mut in_inline_asm = false;

    while i < n {
        let Some(cur_line) = out[i].clone() else {
            i += 1;
            continue;
        };
        if matches!(cur_line.annotations.region, Some(LirRegion::AsmBegin)) {
            in_inline_asm = true;
            i += 1;
            continue;
        }
        if matches!(cur_line.annotations.region, Some(LirRegion::AsmEnd)) {
            in_inline_asm = false;
            i += 1;
            continue;
        }
        if in_inline_asm || matches!(cur_line.item, LirItem::Blank) {
            i += 1;
            continue;
        }

        // Pattern 1: Commutable `==`/`!=` comparison via temporary register (#307).
        if i + 4 < n
            && is_ld_a_mem_lir(&cur_line)
            && let (Some(l1), Some(l2), Some(l3), Some(l4)) =
                (&out[i + 1], &out[i + 2], &out[i + 3], &out[i + 4])
            && let LirItem::Inst(LirInst::Ld8 {
                dst: tmp,
                src: Op8::Reg(Reg8::A),
            }) = l1.item
            && is_gpr8_reg(tmp)
            && let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r2),
            }) = l2.item
            && is_gpr8_reg(r2)
            && r2 != tmp
            && let LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Cp,
                src: Op8::Reg(cp_r),
            }) = l3.item
            && cp_r == tmp
            && let Some((cc, tgt)) = cond_jump_lir(l4)
            && matches!(cc, Cond::Z | Cond::NZ)
        {
            let tgt_s = tgt.to_string();
            let tgt_idx = find_label_idx_lir(&out, &tgt_s);
            let tmp_dead = is_reg8_dead_lir(&out, i + 5, tmp, true)
                && tgt_idx.is_some_and(|ti| is_reg8_dead_lir(&out, ti + 1, tmp, true));
            let a_dead = is_reg8_dead_lir(&out, i + 5, Reg8::A, true)
                && tgt_idx.is_some_and(|ti| is_reg8_dead_lir(&out, ti + 1, Reg8::A, true));
            if tmp_dead && a_dead {
                out[i + 1] = None;
                out[i + 2] = None;
                out[i + 3] = Some(LirLine::from(LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Reg(r2),
                }));
                changed = true;
                i += 5;
                continue;
            }
        }

        // Pattern 2: Adjacent 8-bit immediate loads to register pairs (#307).
        if i + 1 < n
            && let Some(l1) = &out[i + 1]
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r1,
                src: Op8::Imm(v1),
            }) = cur_line.item
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r2,
                src: Op8::Imm(v2),
            }) = l1.item
        {
            let pair_val: Option<(Reg16, u16)> = match (r1, r2) {
                (Reg8::C, Reg8::B) => Some((Reg16::BC, (u16::from(v2) << 8) | u16::from(v1))),
                (Reg8::B, Reg8::C) => Some((Reg16::BC, (u16::from(v1) << 8) | u16::from(v2))),
                (Reg8::E, Reg8::D) => Some((Reg16::DE, (u16::from(v2) << 8) | u16::from(v1))),
                (Reg8::D, Reg8::E) => Some((Reg16::DE, (u16::from(v1) << 8) | u16::from(v2))),
                (Reg8::L, Reg8::H) => Some((Reg16::HL, (u16::from(v2) << 8) | u16::from(v1))),
                (Reg8::H, Reg8::L) => Some((Reg16::HL, (u16::from(v1) << 8) | u16::from(v2))),
                _ => None,
            };
            if let Some((pair, val)) = pair_val {
                out[i] = Some(LirLine::from(LirInst::Ld16Imm {
                    dst: pair,
                    val: SymExpr::Addr(val),
                }));
                out[i + 1] = None;
                changed = true;
                i += 2;
                continue;
            }
        }

        // Pattern 3: Ternary u8 immediate select into non-A register followed by `ld a, r` (#307).
        if i + 4 < n
            && let (Some(l1), Some(l2), Some(l3), Some(l4)) =
                (&out[i + 1], &out[i + 2], &out[i + 3], &out[i + 4])
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r1,
                src: Op8::Imm(v1),
            }) = cur_line.item
            && is_gpr8_reg(r1)
            && let Some((_, lbl_jmp)) = cond_jump_lir(l1)
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r2,
                src: Op8::Imm(v2),
            }) = l2.item
            && r2 == r1
            && let LirItem::Label(lbl_def) = &l3.item
            && lbl_def == lbl_jmp
            && let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r3),
            }) = l4.item
            && r3 == r1
        {
            let lbl_s = lbl_def.clone();
            let other_lbl_refs = out.iter().enumerate().any(|(idx, slot)| {
                idx != i + 1 && idx != i + 3 && slot.as_ref().is_some_and(|l| l.contains(&lbl_s))
            });
            if !other_lbl_refs && is_reg8_dead_lir(&out, i + 5, r1, true) {
                out[i] = Some(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Imm(v1),
                }));
                out[i + 2] = Some(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Imm(v2),
                }));
                out[i + 4] = None;
                changed = true;
                i += 5;
                continue;
            }
        }

        // Pattern 4 (#322): Coalesce adjacent 8-bit immediate stores to consecutive static
        // addresses (`ld a, lo; ld (m), a; ld a, hi; ld (m+1), a` -> `ld hl, imm16; ld (m), hl`).
        if i + 3 < n
            && let (Some(l1), Some(l2), Some(l3)) = (&out[i + 1], &out[i + 2], &out[i + 3])
            && let Some((v1, is_xor1)) = load_a_imm8_lir(&cur_line)
            && let LirItem::Inst(LirInst::StMem8 {
                addr: addr1,
                src: Reg8::A,
            }) = &l1.item
            && let Some((sym1, off1)) = sym_expr_base_off(addr1)
            && off1 >= 0
            && let Some((v2, is_xor2)) = load_a_imm8_lir(l2)
            && let LirItem::Inst(LirInst::StMem8 {
                addr: addr2,
                src: Reg8::A,
            }) = &l3.item
            && let Some((sym2, off2)) = sym_expr_base_off(addr2)
            && sym1 == sym2
            && off1.checked_add(1) == Some(off2)
            && (!is_xor1 && !is_xor2
                || out
                    .get(i + 4)
                    .is_some_and(|nx| nx.as_ref().is_none_or(|l| cond_jump_lir(l).is_none())))
            && is_hl_dead_lir(&out, i + 4)
            && is_reg8_dead_lir(&out, i + 4, Reg8::A, true)
        {
            let addr1_owned = addr1.clone();
            let val16 = (u16::from(v2) << 8) | u16::from(v1);
            out[i] = Some(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: SymExpr::Addr(val16),
            }));
            out[i + 1] = Some(LirLine::from(LirInst::St16Mem {
                addr: addr1_owned,
                src: Reg16::HL,
            }));
            out[i + 2] = None;
            out[i + 3] = None;
            changed = true;
            i += 4;
            continue;
        }

        // Pattern 5 (#323): Lower static 8-bit inc/dec (`ld a, (m); inc/dec a; ld (m), a`)
        // to `ld hl, m; inc/dec (hl)` when `HL` and `A` are dead afterward.
        if i + 2 < n
            && let (Some(l1), Some(l2)) = (&out[i + 1], &out[i + 2])
            && let LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: addr1,
            }) = &cur_line.item
            && let Some(is_inc) = match l1.item {
                LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A))) => Some(true),
                LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::A))) => Some(false),
                _ => None,
            }
            && let LirItem::Inst(LirInst::StMem8 {
                addr: addr2,
                src: Reg8::A,
            }) = &l2.item
            && addr2 == addr1
            && is_hl_dead_lir(&out, i + 3)
            && is_reg8_dead_lir(&out, i + 3, Reg8::A, true)
        {
            let addr_owned = addr1.clone();
            out[i] = Some(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::HL,
                val: addr_owned,
            }));
            out[i + 1] = Some(LirLine::from(if is_inc {
                LirInst::Inc8(Op8::HlInd)
            } else {
                LirInst::Dec8(Op8::HlInd)
            }));
            out[i + 2] = None;
            changed = true;
            i += 3;
            continue;
        }

        // Pattern 6 (#325.2): Non-destructive `bit b, a` for single-bit `and (1<<b)` followed
        // by a Z/NZ branch and reload of the same static address into `A`.
        if i + 3 < n
            && let (Some(l1), Some(l2), Some(l3)) = (&out[i + 1], &out[i + 2], &out[i + 3])
            && let LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: addr1,
            }) = &cur_line.item
            && let LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::And,
                src: Op8::Imm(mask),
            }) = l1.item
            && mask.count_ones() == 1
            && let Some((cc, tgt)) = cond_jump_lir(l2)
            && matches!(cc, Cond::Z | Cond::NZ)
            && let LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: addr2,
            }) = &l3.item
            && addr2 == addr1
        {
            let tgt_s = tgt.to_string();
            if find_label_idx_lir(&out, &tgt_s)
                .is_some_and(|ti| is_reg8_dead_lir(&out, ti + 1, Reg8::A, true))
            {
                let bit = mask.trailing_zeros() as u8;
                out[i + 1] = Some(LirLine::from(LirInst::Bit {
                    bit,
                    target: Op8::Reg(Reg8::A),
                }));
                out[i + 3] = None;
                changed = true;
                i += 4;
                continue;
            }
        }

        // Pattern 7 (#325.3, #401.3): `ld a, r; ld (hl)|(ix±d)|(iy±d), a` -> `ld (dst), r`
        // for `r in {b,c,d,e}` (and `h,l` when dst is `(ix±d)`/`(iy±d)`) when `A` is dead afterward.
        if i + 1 < n
            && let Some(l1) = &out[i + 1]
            && let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            }) = cur_line.item
            && is_gpr8_reg(r)
        {
            let folded = match l1.item {
                LirItem::Inst(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::A),
                }) if matches!(r, Reg8::B | Reg8::C | Reg8::D | Reg8::E) => {
                    Some(LirInst::StHlInd8 { src: Op8::Reg(r) })
                }
                LirItem::Inst(LirInst::LdInd8 {
                    reg,
                    disp,
                    src: Op8::Reg(Reg8::A),
                }) => Some(LirInst::LdInd8 {
                    reg,
                    disp,
                    src: Op8::Reg(r),
                }),
                _ => None,
            };
            if let Some(new_inst) = folded
                && is_reg8_dead_lir(&out, i + 2, Reg8::A, true)
            {
                out[i] = Some(LirLine::from(new_inst));
                out[i + 1] = None;
                changed = true;
                i += 2;
                continue;
            }
        }

        // Pattern 7b (#557): `ld a, (hl)|(ix±d)|(iy±d); ld r, a` -> `ld r, (src)`
        // for `r in {b,c,d,e,h,l}` when `A` is dead afterward (-1 B, -4 T).
        if i + 1 < n
            && let Some(l1) = &out[i + 1]
            && let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: mem_src @ (Op8::HlInd | Op8::Indexed(_, _)),
            }) = cur_line.item
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r,
                src: Op8::Reg(Reg8::A),
            }) = l1.item
            && is_gpr8_reg(r)
            && is_reg8_dead_lir(&out, i + 2, Reg8::A, true)
        {
            out[i] = Some(LirLine::from(LirInst::Ld8 {
                dst: r,
                src: mem_src,
            }));
            out[i + 1] = None;
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 7c (#576): `ld r, (ix±d)|(iy±d)|(hl); ld a, r` -> `ld a, (src)`
        // for `r in {b,c,d,e,h,l}` when `r` is dead afterward (-1 B, -4 T).
        if i + 1 < n
            && let Some(l1) = &out[i + 1]
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r,
                src: mem_src @ (Op8::HlInd | Op8::Indexed(_, _)),
            }) = cur_line.item
            && is_gpr8_reg(r)
            && let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r2),
            }) = l1.item
            && r2 == r
            && is_reg8_dead_lir(&out, i + 2, r, true)
        {
            out[i] = Some(LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: mem_src,
            }));
            out[i + 1] = None;
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 8 (#325.4): Drop redundant `or a` after `inc a` / `dec a` when only Z/NZ
        // is tested afterward.
        if i + 1 < n
            && let Some(l1) = &out[i + 1]
            && matches!(
                cur_line.item,
                LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A)) | LirInst::Dec8(Op8::Reg(Reg8::A)))
            )
            && matches!(
                l1.item,
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                })
            )
            && next_flag_consumer_is_z_only_lir(&out, i + 2)
        {
            out[i + 1] = None;
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 9 (#325.5): `ld r1, r2; <alu> r1` -> `<alu> r2` when `r1` is dead afterward.
        if i + 1 < n
            && let Some(l1) = &out[i + 1]
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r1,
                src: Op8::Reg(r2),
            }) = cur_line.item
            && is_gpr8_reg(r1)
            && is_gpr8_reg(r2)
            && r1 != r2
            && let LirItem::Inst(LirInst::Alu8 {
                op,
                src: Op8::Reg(alu_r),
            }) = l1.item
            && alu_r == r1
            && is_reg8_dead_lir(&out, i + 2, r1, true)
        {
            out[i] = Some(LirLine::from(LirInst::Alu8 {
                op,
                src: Op8::Reg(r2),
            }));
            out[i + 1] = None;
            changed = true;
            i += 2;
            continue;
        }

        // Pattern 9b (#397.3): `ld r1, r2; ld a, (mem); <alu> r1` -> `ld a, (mem); <alu> r2`
        // when `r1` is dead afterward.
        if i + 2 < n
            && let (Some(l1), Some(l2)) = (&out[i + 1], &out[i + 2])
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r1,
                src: Op8::Reg(r2),
            }) = cur_line.item
            && is_gpr8_reg(r1)
            && is_gpr8_reg(r2)
            && r1 != r2
            && is_ld_a_mem_lir(l1)
            && let LirItem::Inst(ref mem_inst) = l1.item
            && !mem_inst.effects().reads.intersects(RegSet::r8(r1))
            && let LirItem::Inst(LirInst::Alu8 {
                op,
                src: Op8::Reg(alu_r),
            }) = l2.item
            && alu_r == r1
            && is_reg8_dead_lir(&out, i + 3, r1, true)
        {
            out[i] = None;
            out[i + 2] = Some(LirLine::from(LirInst::Alu8 {
                op,
                src: Op8::Reg(r2),
            }));
            changed = true;
            i += 3;
            continue;
        }

        // Pattern 12 (#396.2): `ld (ram), hl; ld ix, (ram)` -> `push hl; pop ix` (-4 B)
        // when `(ram)` is overwritten in the same block.
        if i + 1 < n
            && let Some(l1) = &out[i + 1]
            && let LirItem::Inst(LirInst::St16Mem {
                addr: addr1,
                src: Reg16::HL,
            }) = &cur_line.item
            && matches!(addr1, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s.starts_with("__aun_ram"))
            && let LirItem::Inst(LirInst::Ld16Mem {
                dst: Reg16::IX,
                addr: addr2,
            }) = &l1.item
            && addr2 == addr1
        {
            if is_static_mem_overwritten_in_block_lir(&out, i + 2, addr1) {
                out[i] = Some(LirLine::from(LirInst::Push(Reg16::HL)));
                out[i + 1] = Some(LirLine::from(LirInst::Pop(Reg16::IX)));
                changed = true;
                i += 2;
                continue;
            }
            i += 1;
            continue;
        }

        // Pattern 13a (#397.1): Dead `ld hl, (mem)` / `ld hl, imm` immediately overwritten by
        // `ld l, r1; ld h, r2` (or `ld h, r1; ld l, r2`) where neither reads `h`/`l` (-3 B).
        if i + 2 < n
            && let (Some(l1), Some(l2)) = (&out[i + 1], &out[i + 2])
            && matches!(
                cur_line.item,
                LirItem::Inst(
                    LirInst::Ld16Imm { dst: Reg16::HL, .. }
                        | LirInst::Ld16Mem { dst: Reg16::HL, .. }
                )
            )
            && let LirItem::Inst(LirInst::Ld8 { dst: d1, src: s1 }) = l1.item
            && let LirItem::Inst(LirInst::Ld8 { dst: d2, src: s2 }) = l2.item
            && matches!((d1, d2), (Reg8::L, Reg8::H) | (Reg8::H, Reg8::L))
            && !matches!(s1, Op8::Reg(Reg8::H | Reg8::L) | Op8::HlInd)
            && !matches!(s2, Op8::Reg(Reg8::H | Reg8::L) | Op8::HlInd)
        {
            out[i] = None;
            changed = true;
            i += 1;
            continue;
        }

        // Pattern 13b (#397.3): Dead `ld r, src` where `r` in `{b,c,d,e,h,l}` and `src` is an
        // 8-bit register (`a,b,c,d,e,h,l`), and `r` is strictly dead forward (-1 B).
        if let LirItem::Inst(LirInst::Ld8 {
            dst,
            src: Op8::Reg(_),
        }) = cur_line.item
            && is_gpr8_reg(dst)
            && is_reg8_dead_lir(&out, i + 1, dst, false)
        {
            out[i] = None;
            changed = true;
            i += 1;
            continue;
        }

        // Pattern 11 (#393): Eliminate `push af; <body not touching r/sp/cf>; ex (sp), hl; ld r, h; pop hl`
        // for `r in {B, D}` by replacing `push af` with `ld r, a` (and folding preceding
        // `ld a, src` -> `ld r, src` when `a` is dead in body).
        if matches!(cur_line.item, LirItem::Inst(LirInst::Push(Reg16::AF))) {
            let mut match_end: Option<(usize, usize, usize, Reg8)> = None;
            let mut k = i + 1;
            let mut steps = 0usize;
            while k + 2 < n && steps < 16 {
                let Some(lk) = &out[k] else {
                    k += 1;
                    continue;
                };
                match &lk.item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        k += 1;
                        continue;
                    }
                    LirItem::Inst(LirInst::ExSpHl) => {
                        let mut k1 = k + 1;
                        while k1 < n && out[k1].is_none() {
                            k1 += 1;
                        }
                        let mut k2 = k1 + 1;
                        while k2 < n && out[k2].is_none() {
                            k2 += 1;
                        }
                        if k2 < n
                            && let (Some(lk1), Some(lk2)) = (&out[k1], &out[k2])
                            && let LirItem::Inst(LirInst::Ld8 {
                                dst: r @ (Reg8::B | Reg8::D),
                                src: Op8::Reg(Reg8::H),
                            }) = lk1.item
                            && matches!(lk2.item, LirItem::Inst(LirInst::Pop(Reg16::HL)))
                        {
                            match_end = Some((k, k1, k2, r));
                        }
                        break;
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if lk.inline_asm
                            || eff.unknown
                            || eff.flow != ControlFlow::Next
                            || matches!(inst, LirInst::Push(_) | LirInst::Pop(_))
                            || (eff.reads | eff.writes).intersects(RegSet::r16(Reg16::SP))
                        {
                            break;
                        }
                        steps += 1;
                        k += 1;
                    }
                    _ => break,
                }
            }
            if let Some((ex_idx, k1, k2, target_r)) = match_end {
                let touch_mask = RegSet::r8(target_r);
                let body_touches_r = (i + 1..ex_idx).any(|m| {
                    let Some(lm) = &out[m] else {
                        return false;
                    };
                    match &lm.item {
                        LirItem::Blank | LirItem::Comment(_) => false,
                        LirItem::Inst(inst) => {
                            let eff = inst.effects();
                            eff.unknown || (eff.reads | eff.writes).intersects(touch_mask)
                        }
                        _ => true,
                    }
                });
                if !body_touches_r {
                    out[i] = Some(LirLine::from(LirInst::Ld8 {
                        dst: target_r,
                        src: Op8::Reg(Reg8::A),
                    }));
                    out[ex_idx] = None;
                    out[k1] = None;
                    out[k2] = None;
                    // Fold immediately preceding `ld a, src; ld r, a` -> `ld r, src` when `a` is dead.
                    if i > 0
                        && let Some(prev) = &out[i - 1]
                        && let LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::A,
                            src:
                                prev_src @ (Op8::Reg(_) | Op8::HlInd | Op8::Indexed(_, _) | Op8::Imm(_)),
                        }) = prev.item
                        && !matches!(prev_src, Op8::Reg(Reg8::A))
                        && is_reg8_dead_lir(&out, i + 1, Reg8::A, true)
                    {
                        out[i - 1] = Some(LirLine::from(LirInst::Ld8 {
                            dst: target_r,
                            src: prev_src,
                        }));
                        out[i] = None;
                    }
                    changed = true;
                    i += 1;
                    continue;
                }
            }
        }

        // Pattern 15 (#403.2): Drop useless `push hl; <1..=8 insns not touching hl/sp/cf>; pop hl` (-2 B).
        if matches!(cur_line.item, LirItem::Inst(LirInst::Push(Reg16::HL))) {
            let mut pop_idx: Option<usize> = None;
            let mut k = i + 1;
            let mut steps = 0usize;
            while k < n && steps < 8 {
                let Some(lk) = &out[k] else {
                    k += 1;
                    continue;
                };
                match &lk.item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        k += 1;
                        continue;
                    }
                    LirItem::Inst(LirInst::Pop(Reg16::HL)) => {
                        pop_idx = Some(k);
                        break;
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if lir_touches_hl_or_barrier(lk)
                            || matches!(inst, LirInst::Push(_) | LirInst::Pop(_))
                            || (eff.reads | eff.writes).intersects(RegSet::r16(Reg16::SP))
                        {
                            break;
                        }
                        steps += 1;
                        k += 1;
                    }
                    _ => break,
                }
            }
            if let Some(pidx) = pop_idx {
                out[i] = None;
                out[pidx] = None;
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
    for slot in &mut out {
        let Some(line) = slot else {
            continue;
        };
        if matches!(line.item, LirItem::Blank | LirItem::Comment(_)) {
            if lir_touches_hl_or_barrier(line) {
                known_hl = None;
            }
            continue;
        }
        if let LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::HL,
            val: SymExpr::Addr(val),
        }) = line.item
        {
            if let Some(prev) = known_hl {
                if val == prev {
                    *slot = None;
                    changed = true;
                    continue;
                } else if val == prev.wrapping_add(1) {
                    *slot = Some(LirLine::from(LirInst::Inc16(Reg16::HL)));
                    known_hl = Some(val);
                    changed = true;
                    continue;
                } else if val == prev.wrapping_sub(1) {
                    *slot = Some(LirLine::from(LirInst::Dec16(Reg16::HL)));
                    known_hl = Some(val);
                    changed = true;
                    continue;
                }
            }
            known_hl = Some(val);
            continue;
        }
        // `ld (addr), hl` reads `HL` without modifying it.
        if matches!(
            line.item,
            LirItem::Inst(LirInst::St16Mem { src: Reg16::HL, .. })
        ) {
            continue;
        }
        if lir_touches_hl_or_barrier(line) {
            known_hl = None;
        }
    }

    // Pattern 13d (#397.3): Track known-zero 8-bit registers and elide `ld a, r; or z; ld r, a`
    // when `z` is known `0x00`, `a` is dead afterward, and no conditional jump reads flags (-3 B).
    let mut zero_regs = RegSet::NONE;
    let mut zi = 0usize;
    while zi < n {
        let Some(line) = out[zi].clone() else {
            zi += 1;
            continue;
        };
        if matches!(line.item, LirItem::Blank | LirItem::Comment(_)) {
            if line.annotations.barrier
                || matches!(
                    line.annotations.region,
                    Some(LirRegion::AsmBegin | LirRegion::AsmEnd)
                )
            {
                zero_regs = RegSet::NONE;
            }
            zi += 1;
            continue;
        }
        let LirItem::Inst(ref inst) = line.item else {
            zero_regs = RegSet::NONE;
            zi += 1;
            continue;
        };
        let eff = inst.effects();
        if line.inline_asm
            || eff.unknown
            || eff.flow != ControlFlow::Next
            || matches!(
                inst,
                LirInst::ExDeHl
                    | LirInst::ExSpHl
                    | LirInst::ExSpIndex(_)
                    | LirInst::Exx
                    | LirInst::Ldir
                    | LirInst::Lddr
                    | LirInst::Pop(_)
            )
        {
            zero_regs = RegSet::NONE;
            zi += 1;
            continue;
        }
        if zi + 2 < n
            && let (Some(l1), Some(l2)) = (&out[zi + 1], &out[zi + 2])
            && let LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r1),
            } = *inst
            && is_gpr8_reg(r1)
            && let LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(zreg),
            }) = l1.item
            && zero_regs.contains(RegSet::r8(zreg))
            && let LirItem::Inst(LirInst::Ld8 {
                dst: r2,
                src: Op8::Reg(Reg8::A),
            }) = l2.item
            && r2 == r1
            && is_reg8_dead_lir(&out, zi + 3, Reg8::A, true)
            && out
                .get(zi + 3)
                .is_none_or(|nx| nx.as_ref().is_none_or(|l| cond_jump_lir(l).is_none()))
        {
            out[zi] = None;
            out[zi + 1] = None;
            out[zi + 2] = None;
            changed = true;
            zi += 3;
            continue;
        }
        match inst {
            LirInst::Alu8 {
                op: AluOp8::Xor,
                src: Op8::Reg(Reg8::A),
            } => {
                zero_regs |= RegSet::r8(Reg8::A);
            }
            LirInst::Ld8 {
                dst,
                src: Op8::Imm(0),
            } => {
                zero_regs |= RegSet::r8(*dst);
            }
            LirInst::Ld8 {
                dst,
                src: Op8::Reg(src),
            } => {
                if zero_regs.contains(RegSet::r8(*src)) {
                    zero_regs |= RegSet::r8(*dst);
                } else {
                    zero_regs = zero_regs.without(RegSet::r8(*dst));
                }
            }
            LirInst::Ld16Imm {
                dst: dst @ (Reg16::HL | Reg16::BC | Reg16::DE),
                val,
            } => {
                let pair = RegSet::r16(*dst);
                if matches!(val, SymExpr::Addr(0)) {
                    zero_regs |= pair;
                } else {
                    zero_regs = zero_regs.without(pair);
                }
            }
            _ => {
                zero_regs = zero_regs.without(eff.writes);
            }
        }
        zi += 1;
    }

    // Pattern 14 (#394, #403.1): Reuse `HL` via `inc hl` / `inc l` when consecutive static/fixed
    // or `#[align(256)]` page-aligned base+index calculations compute `base + (idx + k)` and
    // `base + (idx + k + 1)`.
    #[derive(Clone, PartialEq, Eq)]
    enum BaseKey {
        Sym(SymExpr),
        Page(u8),
    }
    #[derive(Clone, PartialEq, Eq)]
    enum IdxSrc {
        Reg(Reg8),
        Mem(SymExpr),
    }
    let mut hl_idx: Option<(BaseKey, IdxSrc, u8, bool)> = None;
    let mut hi = 0usize;
    while hi < n {
        let Some(line) = out[hi].clone() else {
            hi += 1;
            continue;
        };
        if matches!(line.item, LirItem::Blank | LirItem::Comment(_)) {
            if lir_touches_hl_or_barrier(&line) {
                hl_idx = None;
            }
            hi += 1;
            continue;
        }
        let idx_loaded = match &line.item {
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            }) if is_gpr8_reg(*r) => Some(IdxSrc::Reg(*r)),
            LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) => {
                Some(IdxSrc::Mem(addr.clone()))
            }
            _ => None,
        };
        if let Some(idx_src) = idx_loaded {
            let mut next_k = hi + 1;
            let mut off = 0u8;
            let mut inc_count = 0u8;
            while next_k < n && inc_count < 3 {
                let Some(lk) = &out[next_k] else {
                    break;
                };
                match lk.item {
                    LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::A))) => {
                        off = off.wrapping_add(1);
                        inc_count += 1;
                        next_k += 1;
                    }
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Add,
                        src: Op8::Imm(v),
                    }) if inc_count == 0 => {
                        off = v;
                        next_k += 1;
                        break;
                    }
                    _ => break,
                }
            }
            // Variant A (#394): `ld l, a; ld h, 0x00; ld de, <base>; add hl, de` (GPR idx only).
            let seq_end = next_k + 4;
            if matches!(idx_src, IdxSrc::Reg(_))
                && seq_end <= n
                && let (Some(k0), Some(k1), Some(k2), Some(k3)) = (
                    &out[next_k],
                    &out[next_k + 1],
                    &out[next_k + 2],
                    &out[next_k + 3],
                )
                && matches!(
                    k0.item,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    })
                )
                && matches!(
                    k1.item,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::H,
                        src: Op8::Imm(0),
                    })
                )
                && let LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: base_expr,
                }) = &k2.item
                && matches!(
                    k3.item,
                    LirItem::Inst(LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    })
                )
            {
                let base_key = BaseKey::Sym(base_expr.clone());
                if let Some((ref prev_base, ref prev_idx, prev_off, false)) = hl_idx
                    && prev_base == &base_key
                    && prev_idx == &idx_src
                    && prev_off < 255
                    && off == prev_off + 1
                    && is_reg8_dead_lir(&out, seq_end, Reg8::A, true)
                    && is_reg8_dead_lir(&out, seq_end, Reg8::D, true)
                    && is_reg8_dead_lir(&out, seq_end, Reg8::E, true)
                {
                    out[hi] = Some(LirLine::from(LirInst::Inc16(Reg16::HL)));
                    for slot in &mut out[hi + 1..seq_end] {
                        *slot = None;
                    }
                    hl_idx = Some((base_key, idx_src, off, false));
                    changed = true;
                    hi = seq_end;
                    continue;
                }
                hl_idx = Some((base_key, idx_src, off, false));
                hi = seq_end;
                continue;
            }
            // Variant B (#403.1, #409.3): `#[align(256)]` page-aligned `ld l, a; [ld h, <HI>]` (`HI != 0`).
            let explicit_h = if next_k + 2 <= n
                && let (Some(k0), Some(k1)) = (&out[next_k], &out[next_k + 1])
                && matches!(
                    k0.item,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::L,
                        src: Op8::Reg(Reg8::A),
                    })
                )
                && let LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Imm(h_val),
                }) = k1.item
                && h_val != 0
            {
                Some(h_val)
            } else {
                None
            };
            let has_implicit_h = explicit_h.is_none()
                && next_k < n
                && out[next_k].as_ref().is_some_and(|k0| {
                    matches!(
                        k0.item,
                        LirItem::Inst(LirInst::Ld8 {
                            dst: Reg8::L,
                            src: Op8::Reg(Reg8::A),
                        })
                    )
                })
                && matches!(hl_idx, Some((_, _, _, true)));
            if explicit_h.is_some() || has_implicit_h {
                let page_end = if explicit_h.is_some() {
                    next_k + 2
                } else {
                    next_k + 1
                };
                let base_key = if let Some(h_val) = explicit_h {
                    BaseKey::Page(h_val)
                } else {
                    hl_idx.as_ref().unwrap().0.clone()
                };
                if let Some((ref prev_base, ref prev_idx, prev_off, true)) = hl_idx
                    && prev_base == &base_key
                    && prev_idx == &idx_src
                    && prev_off < 255
                    && off == prev_off + 1
                    && is_reg8_dead_lir(&out, page_end, Reg8::A, true)
                {
                    out[hi] = Some(LirLine::from(LirInst::Inc8(Op8::Reg(Reg8::L))));
                    for slot in &mut out[hi + 1..page_end] {
                        *slot = None;
                    }
                    hl_idx = Some((base_key, idx_src, off, true));
                    changed = true;
                    hi = page_end;
                    continue;
                }
                hl_idx = Some((base_key, idx_src, off, true));
                hi = page_end;
                continue;
            }
        } else if hi + 1 < n
            && let Some(l1) = &out[hi + 1]
            && let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::L,
                src: Op8::Reg(idx_reg),
            }) = line.item
            && is_gpr8_reg(idx_reg)
            && let LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::H,
                src: Op8::Imm(h_val),
            }) = l1.item
            && h_val != 0
        {
            hl_idx = Some((BaseKey::Page(h_val), IdxSrc::Reg(idx_reg), 0, true));
            hi += 2;
            continue;
        }
        // Invalidate `hl_idx` if `HL` or `idx_src` is clobbered, or at any control-flow barrier.
        if let Some((ref base_k, ref idx_s, prev_off, is_page)) = hl_idx.clone() {
            if (is_page && matches!(line.item, LirItem::Inst(LirInst::Inc8(Op8::Reg(Reg8::L)))))
                || (!is_page && matches!(line.item, LirItem::Inst(LirInst::Inc16(Reg16::HL))))
            {
                if prev_off < 255 {
                    hl_idx = Some((base_k.clone(), idx_s.clone(), prev_off + 1, is_page));
                } else {
                    hl_idx = None;
                }
                hi += 1;
                continue;
            }
            let is_hl_ind_rw = matches!(
                line.item,
                LirItem::Inst(
                    LirInst::Ld8 {
                        src: Op8::HlInd,
                        ..
                    } | LirInst::StHlInd8 { .. }
                )
            );
            let kills_hl = lir_touches_hl_or_barrier(&line) && !is_hl_ind_rw;
            let kills_idx = match (idx_s, &line.item) {
                (IdxSrc::Mem(addr), LirItem::Inst(LirInst::StMem8 { addr: a, .. })) => a == addr,
                (IdxSrc::Mem(addr), LirItem::Inst(LirInst::St16Mem { addr: a, .. })) => a == addr,
                (IdxSrc::Reg(r), LirItem::Inst(inst)) => {
                    inst.effects().writes.intersects(RegSet::r8(*r))
                }
                _ => false,
            };
            if kills_hl || kills_idx {
                hl_idx = None;
            }
        }
        hi += 1;
    }

    if !changed {
        return (LineBuffer::from(lines.to_vec()), false);
    }
    (
        LineBuffer::from(out.into_iter().flatten().collect::<Vec<_>>()),
        true,
    )
}

fn is_static_mem_overwritten_in_block_lir(
    lines: &[Option<LirLine>],
    start_idx: usize,
    mem: &crate::lir::SymExpr,
) -> bool {
    use crate::lir::{ControlFlow, LirInst, LirItem};
    let mut j = start_idx;
    let mut steps = 0usize;
    while j < lines.len() && steps < 32 {
        let Some(line) = &lines[j] else {
            j += 1;
            continue;
        };
        match &line.item {
            LirItem::Blank | LirItem::Comment(_) => {
                j += 1;
                continue;
            }
            LirItem::Inst(inst) => {
                steps += 1;
                match inst {
                    LirInst::Ld16Mem { addr, .. } | LirInst::LdMem8 { addr, .. } if addr == mem => {
                        return false;
                    }
                    LirInst::St16Mem { addr, .. } | LirInst::StMem8 { addr, .. } if addr == mem => {
                        return true;
                    }
                    _ => {}
                }
                if inst.effects().flow != ControlFlow::Next {
                    return false;
                }
                j += 1;
            }
            _ => return false,
        }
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
