//! Entry parameter spills that an early return can skip (#627, #561).

use crate::lir::{
    ControlFlow, FlagSet, LirInst, LirLine, MemoryAddress, MemoryKind, Op8, Reg8, RegSet, SymExpr,
};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::index_copy::is_dead_at;
use crate::peephole::opt_wave::{inst_of, is_barrier_comment, next_inst_idx, partition_fn_spans};
use crate::peephole::{RuleKind, detect_uchiguri_base, rule_view};
use std::collections::{HashMap, HashSet};

/// #627 / #561: Sink leading function-entry `ld a, r; ld (priv_slot), a` parameter spills
/// (`r` in `{B, C, D, E}`) past an immediate early-return guard (`ld a, ...; cmp/test; ret cc`,
/// plus up to 3 post-guard straight-line instructions until `A` and flags are dead) when the
/// guard does not touch any spilled register or private slot.
pub(super) fn sink_entry_param_spills_past_early_return(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> (LineBuffer, bool) {
    if fn_private_ranges.is_empty() {
        return (LineBuffer::from(lines.to_vec()), false);
    }
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = partition_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut changed = false;

    for (fn_s, fn_e) in fn_spans {
        let fn_name = match &kinds[fn_s] {
            RuleKind::Label(lbl) => Some(lbl.strip_suffix("__ix").unwrap_or(lbl.as_str())),
            _ => None,
        };
        let Some(priv_ranges) = fn_name.and_then(|f| fn_private_ranges.get(f).map(Vec::as_slice))
        else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };
        let Some(first_i) = next_inst_idx(lines, &kinds, fn_s + 1, fn_e) else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };

        // Collect leading `ld a, r; ld (priv_slot), a` pairs for `r` in `{B, C, D, E}`.
        let mut spills: Vec<(usize, usize, Reg8, u16)> = Vec::new();
        let mut spill_regs = RegSet::NONE;
        let mut spill_addrs: HashSet<u16> = HashSet::new();
        let mut cur = first_i;
        while let Some(ld_idx) = next_inst_idx(lines, &kinds, cur, fn_e) {
            let Some(&LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            }) = inst_of(&lines[ld_idx])
            else {
                break;
            };
            if !matches!(r, Reg8::B | Reg8::C | Reg8::D | Reg8::E) {
                break;
            }
            let Some(st_idx) = next_inst_idx(lines, &kinds, ld_idx + 1, fn_e) else {
                break;
            };
            let Some(LirInst::StMem8 { addr, src: Reg8::A }) = inst_of(&lines[st_idx]) else {
                break;
            };
            let abs = match (addr, uchiguri_base) {
                (SymExpr::Addr(a), _) => Some(*a),
                (SymExpr::Sym(s), Some(b)) if s == "__aun_ram" => Some(b),
                (SymExpr::SymOffset(s, o), Some(b)) if s == "__aun_ram" && *o >= 0 => {
                    Some(b.wrapping_add(*o as u16))
                }
                (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
                (SymExpr::SymOffset(s, o), None) if s == "__aun_ram" && *o >= 0 => Some(*o as u16),
                _ => None,
            };
            let Some(abs) = abs else {
                break;
            };
            if !priv_ranges.iter().any(|&(s, e)| abs >= s && abs < e) {
                break;
            }
            spills.push((ld_idx, st_idx, r, abs));
            spill_regs |= RegSet::r8(r);
            spill_addrs.insert(abs);
            cur = st_idx + 1;
        }

        if spills.is_empty() {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        }
        let spills_start = spills[0].0;
        let spills_end = spills.last().unwrap().1 + 1;

        let Some(guard_start) = next_inst_idx(lines, &kinds, spills_end, fn_e) else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };
        let first_guard_eff = inst_of(&lines[guard_start]).map(|i| i.effects());
        let first_overwrites_a = first_guard_eff.is_some_and(|e| {
            e.writes.intersects(RegSet::r8(Reg8::A)) && !e.reads.intersects(RegSet::r8(Reg8::A))
        });
        if !first_overwrites_a {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        }

        let mut ret_idx: Option<usize> = None;
        let mut scan = guard_start;
        let mut steps = 0usize;
        let mut guard_ok = true;
        while scan < fn_e && steps < 4 {
            if is_barrier_comment(&lines[scan]) {
                guard_ok = false;
                break;
            }
            match &kinds[scan] {
                RuleKind::EmptyOrComment => {
                    scan += 1;
                    continue;
                }
                RuleKind::Label(_) | RuleKind::Directive => {
                    guard_ok = false;
                    break;
                }
                RuleKind::Inst { .. } => {}
            }
            let Some(inst) = inst_of(&lines[scan]) else {
                guard_ok = false;
                break;
            };
            steps += 1;
            if matches!(inst, LirInst::Ret(Some(_))) {
                ret_idx = Some(scan);
                break;
            }
            let eff = inst.effects();
            if eff.flow != ControlFlow::Next
                || eff.is_reg_opaque()
                || eff.io
                || eff.changes_interrupts
                || eff.writes.intersects(spill_regs)
            {
                guard_ok = false;
                break;
            }
            for mem in eff.memory.iter().flatten() {
                if matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite) {
                    guard_ok = false;
                    break;
                }
                if let MemoryAddress::Fixed(sym) = mem.address {
                    let m_abs = match (sym, uchiguri_base) {
                        (SymExpr::Addr(a), _) => Some(*a),
                        (SymExpr::Sym(s), Some(b)) if s == "__aun_ram" => Some(b),
                        (SymExpr::SymOffset(s, o), Some(b)) if s == "__aun_ram" && *o >= 0 => {
                            Some(b.wrapping_add(*o as u16))
                        }
                        (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
                        (SymExpr::SymOffset(s, o), None) if s == "__aun_ram" && *o >= 0 => {
                            Some(*o as u16)
                        }
                        _ => None,
                    };
                    if m_abs.is_some_and(|a| spill_addrs.contains(&a)) {
                        guard_ok = false;
                        break;
                    }
                }
            }
            if !guard_ok {
                break;
            }
            scan += 1;
        }
        let Some(ret_idx) = (if guard_ok { ret_idx } else { None }) else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(fn_e).skip(fn_s) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut insert_at: Option<usize> = None;
        let mut post = ret_idx + 1;
        let mut post_steps = 0usize;
        while post <= fn_e && post_steps <= 3 {
            if is_dead_at(
                lines,
                &kinds,
                fn_e,
                &label_pos,
                post,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            ) {
                insert_at = Some(post);
                break;
            }
            if post >= fn_e || is_barrier_comment(&lines[post]) {
                break;
            }
            match &kinds[post] {
                RuleKind::EmptyOrComment => {
                    post += 1;
                    continue;
                }
                RuleKind::Label(_) | RuleKind::Directive => break,
                RuleKind::Inst { .. } => {}
            }
            let Some(inst) = inst_of(&lines[post]) else {
                break;
            };
            let eff = inst.effects();
            if eff.flow != ControlFlow::Next
                || eff.is_reg_opaque()
                || eff.io
                || eff.changes_interrupts
                || eff.writes.intersects(spill_regs)
            {
                break;
            }
            let mut touches_slot = false;
            for mem in eff.memory.iter().flatten() {
                if let MemoryAddress::Fixed(sym) = mem.address {
                    let m_abs = match (sym, uchiguri_base) {
                        (SymExpr::Addr(a), _) => Some(*a),
                        (SymExpr::Sym(s), Some(b)) if s == "__aun_ram" => Some(b),
                        (SymExpr::SymOffset(s, o), Some(b)) if s == "__aun_ram" && *o >= 0 => {
                            Some(b.wrapping_add(*o as u16))
                        }
                        (SymExpr::Sym(s), None) if s == "__aun_ram" => Some(0),
                        (SymExpr::SymOffset(s, o), None) if s == "__aun_ram" && *o >= 0 => {
                            Some(*o as u16)
                        }
                        _ => None,
                    };
                    if m_abs.is_some_and(|a| spill_addrs.contains(&a)) {
                        touches_slot = true;
                        break;
                    }
                }
            }
            if touches_slot {
                break;
            }
            post_steps += 1;
            post += 1;
        }

        let Some(insert_at) = insert_at else {
            out.extend_from_slice(&lines[fn_s..fn_e]);
            continue;
        };

        changed = true;
        out.extend_from_slice(&lines[fn_s..spills_start]);
        out.extend_from_slice(&lines[spills_end..insert_at]);
        out.extend_from_slice(&lines[spills_start..spills_end]);
        out.extend_from_slice(&lines[insert_at..fn_e]);
    }
    (out, changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn issue627_sinks_entry_param_spills_past_early_return_guard_soundly() {
        let asm = "\
__aun_ram = 0xC000
guarded_fn:
    ld a, b
    ld (__aun_ram + 10), a
    ld a, d
    ld (__aun_ram + 11), a
    ld a, (ix + 0)
    cp 0x0A
    ret nc ; @live=-
    inc a
    ld (ix + 0), a
    call side_effect ; @uses=-
    ld a, (__aun_ram + 10)
    ld b, a
    ld a, (__aun_ram + 11)
    add a, b
    ret ; @live=a
";
        let mut priv_r = HashMap::new();
        priv_r.insert("guarded_fn".to_string(), vec![(0xC00A, 0xC00C)]);
        let lines =
            LirLine::parse_legacy_lines(&asm.lines().map(str::to_string).collect::<Vec<_>>());
        let (out, changed) = sink_entry_param_spills_past_early_return(&lines, &priv_r);
        assert!(changed);
        let got = out
            .iter()
            .map(LirLine::render_zilog)
            .collect::<Vec<_>>()
            .join("\n");
        let fn_pos = got.find("guarded_fn:").unwrap();
        let ret_pos = got.find("ret nc").unwrap();
        assert!(
            !got[fn_pos..ret_pos].contains("__aun_ram"),
            "issue #627: entry spills must be sunk past early-return guard:\n{got}"
        );
        assert!(
            got.contains("ld (ix + 0), a\n    ld a, b\n    ld (__aun_ram + 10), a"),
            "issue #627: expected spills placed once A is dead after guard:\n{got}"
        );

        // Soundness: if guard modifies a spilled reg (`ld b, 0` before `ret nc`), MUST NOT sink.
        let clob_b = asm.replace("    cp 0x0A", "    ld b, 0x00\n    cp 0x0A");
        let lines_cb =
            LirLine::parse_legacy_lines(&clob_b.lines().map(str::to_string).collect::<Vec<_>>());
        let (_, changed_cb) = sink_entry_param_spills_past_early_return(&lines_cb, &priv_r);
        assert!(!changed_cb);
    }
}
