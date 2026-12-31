//! Loop-invariant private-RAM bytes read inside a loop with calls.

use super::callee_facts::CalleeFacts;
use crate::lir::{
    ControlFlow, FlagSet, LirInst, LirItem, LirLine, MemoryAddress, MemoryKind, Op8, Reg8, Reg16,
    RegSet, SymExpr,
};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::context::all_gpr_mask;
use crate::peephole::index_copy::{collect_fn_spans, known_runtime_call_abi};
use crate::peephole::{RuleKind, detect_uchiguri_base, is_private_ram_span, rule_view};
use std::collections::{HashMap, HashSet};

/// #742 A3: Hoist loop-invariant private-RAM byte loads (`>= 2×` `ld a, (M)` in a single-entry,
/// single-block loop whose callees perform no memory writes) into a free 8-bit register preserved
/// by the loop's callees and dead on loop exit.
pub(super) fn hoist_invariant_ram_byte_in_call_loop(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
    facts: &CalleeFacts<'_>,
) -> LineBuffer {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let all_regs = all_gpr_mask();
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
        let fn_name = match &kinds[start] {
            RuleKind::Label(lbl) => Some(lbl.as_str()),
            _ => None,
        };
        let priv_ranges: &[(u16, u16)] = fn_name
            .and_then(|lbl| fn_private_ranges.get(lbl))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let forbid_bc = fn_name.is_some_and(|lbl| no_bc_fns.contains(lbl));
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        let mut target_refs: HashMap<&str, Vec<usize>> = HashMap::new();
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            match &line.item {
                LirItem::Label(lbl) => {
                    label_pos.insert(lbl.as_str(), idx);
                }
                LirItem::Inst(
                    LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
                ) => {
                    target_refs.entry(target.as_str()).or_default().push(idx);
                }
                _ => {}
            }
        }

        let mut match_info: Option<(usize, usize, SymExpr, Reg8)> = None;
        for (idx, line) in lines.iter().enumerate().take(end).skip(start + 1) {
            let LirItem::Label(lbl) = &line.item else {
                continue;
            };
            let Some(refs) = target_refs.get(lbl.as_str()) else {
                continue;
            };
            if refs.len() != 1 || refs[0] <= idx {
                continue;
            }
            let loop_end = refs[0];
            let mut body_ok = true;
            let mut used_regs = RegSet::NONE;
            let mut load_counts: HashMap<SymExpr, usize> = HashMap::new();
            let mut written_addrs: Vec<SymExpr> = Vec::new();
            for lk in lines.iter().take(loop_end).skip(idx + 1) {
                if lk.annotations.region.is_some() {
                    body_ok = false;
                    break;
                }
                match &lk.item {
                    LirItem::Blank | LirItem::Comment(_) => {}
                    LirItem::Inst(LirInst::Call { target, .. }) => {
                        if let Some((_, c)) = known_runtime_call_abi(target) {
                            used_regs |= c;
                        } else if facts.fn_no_mem_write.contains(target.as_str())
                            && let Some(&c) = facts.fn_clobbers.get(target.as_str())
                        {
                            used_regs |= c;
                        } else {
                            used_regs = all_regs;
                            body_ok = false;
                            break;
                        }
                    }
                    LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr })
                        if is_private_ram_span(addr, 1, uchiguri_base, priv_ranges, None) =>
                    {
                        *load_counts.entry(addr.clone()).or_insert(0) += 1;
                        used_regs |= RegSet::r8(Reg8::A);
                    }
                    LirItem::Inst(inst) => {
                        let eff = inst.effects();
                        if eff.is_reg_opaque()
                            || eff.flow != ControlFlow::Next
                            || matches!(inst, LirInst::Exx | LirInst::ExAf)
                        {
                            body_ok = false;
                            break;
                        }
                        used_regs |= eff.reads | eff.writes;
                        for mem in eff.memory.into_iter().flatten() {
                            let is_write =
                                matches!(mem.kind, MemoryKind::Write | MemoryKind::ReadWrite);
                            let is_stack = matches!(
                                mem.address,
                                MemoryAddress::Indirect {
                                    base: Reg16::SP,
                                    ..
                                }
                            );
                            if is_write && !is_stack {
                                match mem.address {
                                    MemoryAddress::Fixed(a) => written_addrs.push(a.clone()),
                                    _ => {
                                        body_ok = false;
                                        break;
                                    }
                                }
                            }
                        }
                        if !body_ok {
                            break;
                        }
                    }
                    _ => {
                        body_ok = false;
                        break;
                    }
                }
            }
            if !body_ok {
                continue;
            }
            if let LirItem::Inst(back_inst) = &lines[loop_end].item {
                let eff = back_inst.effects();
                used_regs |= eff.reads | eff.writes;
            }
            let Some((slot, _)) = load_counts
                .into_iter()
                .filter(|(a, cnt)| *cnt >= 2 && !written_addrs.contains(a))
                .max_by_key(|(_, cnt)| *cnt)
            else {
                continue;
            };
            if !facts.is_dead(
                lines,
                &kinds,
                end,
                &label_pos,
                idx,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
                false,
            ) {
                continue;
            }
            let free_reg = [Reg8::L, Reg8::H, Reg8::E, Reg8::D, Reg8::C, Reg8::B]
                .into_iter()
                .filter(|&r| !forbid_bc || !matches!(r, Reg8::B | Reg8::C))
                .find(|&r| {
                    !used_regs.intersects(RegSet::r8(r))
                        && facts.is_reg_dead(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            loop_end + 1,
                            RegSet::r8(r),
                        )
                });
            if let Some(reg) = free_reg {
                match_info = Some((idx, loop_end, slot, reg));
                break;
            }
        }

        let Some((loop_lbl, loop_end, slot, reg)) = match_info else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        let mut idx = start;
        while idx < end {
            if idx == loop_lbl {
                out.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: slot.clone(),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: reg,
                    src: Op8::Reg(Reg8::A),
                }));
                out.push(lines[idx].clone());
                idx += 1;
                continue;
            }
            if idx > loop_lbl
                && idx < loop_end
                && matches!(
                    &lines[idx].item,
                    LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) if *addr == slot
                )
            {
                let mut next_i = idx + 1;
                while next_i < loop_end
                    && matches!(lines[next_i].item, LirItem::Blank | LirItem::Comment(_))
                {
                    next_i += 1;
                }
                if next_i < loop_end
                    && let LirItem::Inst(LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(Reg8::A),
                    }) = lines[next_i].item
                    && dst != Reg8::A
                    && facts.is_dead(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        next_i + 1,
                        RegSet::r8(Reg8::A),
                        FlagSet::NONE,
                        false,
                    )
                {
                    out.push(LirLine::from(LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(reg),
                    }));
                    idx = next_i + 1;
                    continue;
                }
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(reg),
                }));
                idx += 1;
                continue;
            }
            out.push(lines[idx].clone());
            idx += 1;
        }
    }

    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}
