//! Single-line matchers, line navigation, and whole-function liveness queries of the size rules.

use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet,
    SymExpr,
};
use crate::peephole::{RuleKind, liveness, rule_view};
use std::collections::HashMap;

pub(super) fn is_blank_or_comment(line: &LirLine) -> bool {
    matches!(line.item, LirItem::Blank | LirItem::Comment(_))
}

pub(super) fn next_code(lines: &[LirLine], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        if !is_blank_or_comment(&lines[i]) {
            return Some(i);
        }
        i += 1;
    }
    None
}

pub(super) fn next_live_code(lines: &[LirLine], deleted: &[bool], mut i: usize) -> Option<usize> {
    while i < lines.len() {
        if !deleted[i] && !is_blank_or_comment(&lines[i]) {
            return Some(i);
        }
        i += 1;
    }
    None
}

pub(super) fn inst_of(line: &LirLine) -> Option<&LirInst> {
    match &line.item {
        LirItem::Inst(inst) => Some(inst),
        _ => None,
    }
}

pub(super) fn label_of(line: &LirLine) -> Option<&str> {
    match &line.item {
        LirItem::Label(l) => Some(l.as_str()),
        _ => None,
    }
}

pub(super) fn uncond_jump(line: &LirLine) -> Option<&str> {
    match &line.item {
        LirItem::Inst(LirInst::Jr { cond: None, target } | LirInst::Jp { cond: None, target }) => {
            Some(target.as_str())
        }
        _ => None,
    }
}

pub(super) fn cond_jump_with_form(line: &LirLine) -> Option<(bool, Cond, &str)> {
    match &line.item {
        LirItem::Inst(LirInst::Jr {
            cond: Some(cc),
            target,
        }) => Some((true, *cc, target.as_str())),
        LirItem::Inst(LirInst::Jp {
            cond: Some(cc),
            target,
        }) => Some((false, *cc, target.as_str())),
        _ => None,
    }
}

pub(super) fn is_terminator(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(
            LirInst::Ret(None)
                | LirInst::Reti
                | LirInst::Retn
                | LirInst::JpInd(_)
                | LirInst::Jp { cond: None, .. }
                | LirInst::Jr { cond: None, .. }
        )
    )
}

/// `__aun_ram` and the per-overlay RAM symbols that share its prefix.
pub(super) fn is_aun_ram_sym(expr: &SymExpr) -> bool {
    matches!(expr, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s.starts_with("__aun_ram"))
}

/// Only the shared `__aun_ram` block itself.
pub(super) fn is_shared_ram_sym(sym: &SymExpr) -> bool {
    matches!(sym, SymExpr::Sym(s) | SymExpr::SymOffset(s, _) if s == "__aun_ram")
}

/// Source of a 16-bit immediate or absolute-address load.
#[derive(Clone, PartialEq, Eq)]
pub(super) enum Ld16Src {
    Imm(SymExpr),
    Mem(SymExpr),
}

pub(super) fn ld16_src(line: &LirLine, expected_dst: Reg16) -> Option<Ld16Src> {
    match &line.item {
        LirItem::Inst(LirInst::Ld16Imm { dst, val }) if *dst == expected_dst => {
            Some(Ld16Src::Imm(val.clone()))
        }
        LirItem::Inst(LirInst::Ld16Mem { dst, addr }) if *dst == expected_dst => {
            Some(Ld16Src::Mem(addr.clone()))
        }
        _ => None,
    }
}

pub(super) fn ld16_from_src(dst: Reg16, src: Ld16Src) -> LirLine {
    match src {
        Ld16Src::Imm(val) => LirLine::from(LirInst::Ld16Imm { dst, val }),
        Ld16Src::Mem(addr) => LirLine::from(LirInst::Ld16Mem { dst, addr }),
    }
}

pub(super) fn is_or_a(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Or | AluOp8::And,
            src: Op8::Reg(Reg8::A)
        })
    )
}

pub(super) fn is_xor_a(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Alu8 {
            op: AluOp8::Xor,
            src: Op8::Reg(Reg8::A)
        })
    )
}

pub(super) fn is_sbc_hl_de(line: &LirLine) -> bool {
    matches!(line.item, LirItem::Inst(LirInst::SbcHl { src: Reg16::DE }))
}

pub(super) fn is_add_hl_de(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::DE
        })
    )
}

pub(super) fn is_add_hl_hl(line: &LirLine) -> bool {
    matches!(
        line.item,
        LirItem::Inst(LirInst::Add16 {
            dst: Reg16::HL,
            src: Reg16::HL
        })
    )
}

pub(super) fn build_label_map(lines: &[LirLine]) -> HashMap<String, usize> {
    let mut map = HashMap::new();
    for (i, line) in lines.iter().enumerate() {
        if let Some(lbl) = label_of(line) {
            map.insert(lbl.to_string(), i);
        }
    }
    map
}

/// Asks `query` about `start` with the liveness inputs of the function that contains it.
fn ask_in_enclosing_fn(
    lines: &[LirLine],
    start: usize,
    query: impl FnOnce(&[RuleKind], usize, &HashMap<&str, usize>) -> bool,
) -> bool {
    if start >= lines.len() {
        return false;
    }
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let (fn_s, fn_e) = liveness::collect_fn_spans(lines, &kinds)
        .into_iter()
        .find(|&(s, e)| start >= s && start < e)
        .unwrap_or((0, lines.len()));
    let label_pos = liveness::build_label_pos(&kinds, fn_s, fn_e);
    query(&kinds, fn_e, &label_pos)
}

pub(super) fn reg_dead_after(
    lines: &[LirLine],
    start: usize,
    regs: RegSet,
    flags: FlagSet,
) -> bool {
    ask_in_enclosing_fn(lines, start, |kinds, fn_e, label_pos| {
        liveness::is_dead_at(lines, kinds, fn_e, label_pos, start, regs, flags)
    })
}

/// [`reg_dead_after`] under the rules for removing a `BC` write (see
/// [`liveness::is_dead_at_for_bc_removal`]).
pub(super) fn reg_dead_after_abi(lines: &[LirLine], start: usize, regs: RegSet) -> bool {
    ask_in_enclosing_fn(lines, start, |kinds, fn_e, label_pos| {
        liveness::is_dead_at_for_bc_removal(
            lines,
            kinds,
            fn_e,
            label_pos,
            start,
            regs,
            FlagSet::NONE,
        )
    })
}

pub(super) fn inst_reads_hl(line: &LirLine) -> bool {
    match &line.item {
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || matches!(
                    eff.flow,
                    ControlFlow::Call { .. } | ControlFlow::Unknown | ControlFlow::Indirect { .. }
                )
                || eff.reads.intersects(RegSet::r16(Reg16::HL))
        }
        _ => false,
    }
}

pub(super) fn inst_writes_hl(line: &LirLine) -> bool {
    match &line.item {
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || eff.flow != ControlFlow::Next
                || eff.writes.intersects(RegSet::r16(Reg16::HL))
        }
        _ => false,
    }
}

pub(super) fn inst_touches_reg8(line: &LirLine, reg: Reg8) -> bool {
    match &line.item {
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || eff.flow != ControlFlow::Next
                || (eff.reads | eff.writes).intersects(RegSet::r8(reg))
        }
        _ => false,
    }
}

pub(super) fn retain_non_deleted(lines: &mut Vec<LirLine>, deleted: &[bool]) {
    let mut idx = 0usize;
    lines.retain(|_| {
        let keep = !deleted[idx];
        idx += 1;
        keep
    });
}

/// `inst_touches_reg8`, except that jumps do not count and a `ret` reads its annotated live registers.
pub(super) fn touches_reg8_or_calls(line: &LirLine, r: Reg8) -> bool {
    match &line.item {
        LirItem::Inst(LirInst::Ret(_) | LirInst::Reti | LirInst::Retn) => line
            .annotations
            .live
            .as_ref()
            .is_none_or(|regs| regs.contains(&r)),
        LirItem::Inst(inst) => {
            let eff = inst.effects();
            eff.is_reg_opaque()
                || matches!(inst, LirInst::Djnz(_))
                || matches!(
                    eff.flow,
                    ControlFlow::Call { .. } | ControlFlow::Unknown | ControlFlow::Indirect { .. }
                )
                || (eff.reads | eff.writes).intersects(RegSet::r8(r))
        }
        _ => false,
    }
}
