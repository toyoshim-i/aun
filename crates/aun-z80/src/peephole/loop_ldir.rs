//! Keeps the stepped row cursor of a single-block `djnz` + `ldir` row loop in `HL` across
//! iterations via `push hl / pop de / push hl ... pop hl`, eliminating per-row `__aun_ram`
//! spills for both the cursor and the `ldir` destination, and hoisting invariant `u8` row-width
//! loads into `C` (preserved by `push bc / pop bc`) (#689).

use super::buffer::LineBuffer;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet,
    SymExpr,
};
use std::collections::HashMap;

pub(super) fn keep_ldir_row_cursor_in_hl(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);
    let c_mask = RegSet::r8(Reg8::C);
    let is_private_sym = |sym: &SymExpr| matches!(sym, SymExpr::SymOffset(s, _) | SymExpr::Sym(s) if s == "__aun_ram");
    let overlaps_word_slot = |line: &LirLine, sym: &SymExpr| -> bool {
        let LirItem::Inst(inst) = &line.item else {
            return false;
        };
        let exact = sym.format_zilog();
        if line.contains(&exact) {
            return true;
        }
        if let SymExpr::SymOffset(s, off) = sym {
            let plus1 = SymExpr::SymOffset(s.clone(), off + 1).format_zilog();
            if line.contains(&plus1) {
                return true;
            }
            if *off > 0 && matches!(inst, LirInst::Ld16Mem { .. } | LirInst::St16Mem { .. }) {
                let minus1 = SymExpr::SymOffset(s.clone(), off - 1).format_zilog();
                if line.contains(&minus1) {
                    return true;
                }
            }
        }
        false
    };

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut applied = false;

        for (be_abs, kind) in kinds.iter().enumerate().take(end).skip(start) {
            let (target, latch_start_abs) = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(target),
                    ..
                } => (target.as_str(), be_abs),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target,
                        },
                    ..
                } => {
                    // Check immediately preceding non-comment instruction is `dec b`.
                    let mut q = be_abs;
                    let mut dec_b = None;
                    while q > start {
                        q -= 1;
                        if matches!(kinds[q], RuleKind::EmptyOrComment) {
                            continue;
                        }
                        if matches!(
                            kinds[q],
                            RuleKind::Inst {
                                inst: LirInst::Dec8(Op8::Reg(Reg8::B)),
                                ..
                            }
                        ) {
                            dec_b = Some(q);
                        }
                        break;
                    }
                    let Some(db) = dec_b else {
                        continue;
                    };
                    (target.as_str(), db)
                }
                _ => continue,
            };
            let Some(&hdr_abs) = label_pos.get(target) else {
                continue;
            };
            if hdr_abs >= be_abs || applied {
                continue;
            }
            // Reject any external jump into `(hdr_abs..=be_abs)`.
            let ext_entry = kinds
                .iter()
                .enumerate()
                .take(end)
                .skip(start)
                .any(|(idx, k)| {
                    if idx >= hdr_abs && idx <= be_abs {
                        return false;
                    }
                    let RuleKind::Inst { inst, .. } = k else {
                        return false;
                    };
                    let tgt = match inst {
                        LirInst::Djnz(t)
                        | LirInst::Jr { target: t, .. }
                        | LirInst::Jp { target: t, .. } => Some(t.as_str()),
                        _ => None,
                    };
                    tgt.and_then(|t| label_pos.get(t))
                        .is_some_and(|&tp| tp >= hdr_abs && tp <= be_abs)
                });
            if ext_entry {
                continue;
            }
            // Must have `ld (M_dp), hl` immediately before `hdr_abs`.
            let mut pre_store_abs = None;
            let mut p = hdr_abs;
            while p > start {
                p -= 1;
                if matches!(kinds[p], RuleKind::EmptyOrComment) {
                    continue;
                }
                if let RuleKind::Inst {
                    inst:
                        LirInst::St16Mem {
                            addr,
                            src: Reg16::HL,
                        },
                    ..
                } = &kinds[p]
                    && is_private_sym(addr)
                {
                    pre_store_abs = Some((p, addr.clone()));
                }
                break;
            }
            let Some((pre_store_abs, m_dp)) = pre_store_abs else {
                continue;
            };
            // `HL` must be dead on exit after `djnz`.
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be_abs + 1,
                hl_mask,
                FlagSet::NONE,
            ) {
                continue;
            }

            // Collect non-comment indices inside `(hdr_abs + 1)..latch_start_abs`.
            let body_idxs: Vec<usize> = ((hdr_abs + 1)..latch_start_abs)
                .filter(|&i| !matches!(lines[i].item, LirItem::Comment(_) | LirItem::Blank))
                .collect();
            if body_idxs.len() < 8 {
                continue;
            }
            // Match prefix:
            //   0: ld hl, (M_dp)
            //   1: ld (M_tmp), hl
            //   2: ld de, stride
            //   3: add hl, de
            //   4: ld (M_dp), hl
            let Ok((m_tmp, stride)) = (|| -> Result<(SymExpr, SymExpr), ()> {
                if !matches!(
                    &lines[body_idxs[0]].item,
                    LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr }) if *addr == m_dp
                ) {
                    return Err(());
                }
                let LirItem::Inst(LirInst::St16Mem {
                    addr: m_tmp,
                    src: Reg16::HL,
                }) = &lines[body_idxs[1]].item
                else {
                    return Err(());
                };
                if !is_private_sym(m_tmp) || *m_tmp == m_dp {
                    return Err(());
                }
                let LirItem::Inst(LirInst::Ld16Imm {
                    dst: Reg16::DE,
                    val: stride,
                }) = &lines[body_idxs[2]].item
                else {
                    return Err(());
                };
                if !matches!(
                    &lines[body_idxs[3]].item,
                    LirItem::Inst(LirInst::Add16 {
                        dst: Reg16::HL,
                        src: Reg16::DE,
                    })
                ) {
                    return Err(());
                }
                if !matches!(
                    &lines[body_idxs[4]].item,
                    LirItem::Inst(LirInst::St16Mem { addr, src: Reg16::HL }) if *addr == m_dp
                ) {
                    return Err(());
                }
                Ok((m_tmp.clone(), stride.clone()))
            })() else {
                continue;
            };

            // Skip optional dead `xor a` before `push bc`.
            let mut pos = 5usize;
            if pos < body_idxs.len()
                && matches!(
                    &lines[body_idxs[pos]].item,
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Xor,
                        src: Op8::Reg(Reg8::A)
                    })
                )
            {
                pos += 1;
            }
            if pos + 3 >= body_idxs.len() {
                continue;
            }
            if !matches!(
                &lines[body_idxs[pos]].item,
                LirItem::Inst(LirInst::Push(Reg16::BC))
            ) {
                continue;
            }
            pos += 1;
            let de_load_abs = body_idxs[pos];
            if !matches!(
                &lines[de_load_abs].item,
                LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::DE, addr }) if *addr == m_tmp
            ) {
                continue;
            }
            pos += 1;

            // Optional hoistable `ld a, (M_w); ld c, a` (when `C` is dead on exit).
            let mut hoisted_w: Option<SymExpr> = None;
            let mut bc_setup_lines: Vec<LirLine> = Vec::new();
            if pos + 2 < body_idxs.len()
                && let LirItem::Inst(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: m_w,
                }) = &lines[body_idxs[pos]].item
                && matches!(
                    &lines[body_idxs[pos + 1]].item,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A),
                    })
                )
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be_abs + 1,
                    c_mask,
                    FlagSet::NONE,
                )
            {
                hoisted_w = Some(m_w.clone());
                pos += 2;
            }
            // Collect remaining BC setup (e.g. `ld b, 0x00` or `ld bc, (M_w)`) up to `ldir`
            // (which may be wrapped in `Region(AsmBegin)` / `Region(AsmEnd)` markers).
            let mut ldir_lines: Vec<LirLine> = Vec::new();
            let mut after_ldir_pos = None;
            while pos < body_idxs.len() {
                let line = &lines[body_idxs[pos]];
                if matches!(line.item, LirItem::Region(_))
                    && pos + 2 < body_idxs.len()
                    && matches!(lines[body_idxs[pos + 1]].item, LirItem::Inst(LirInst::Ldir))
                    && matches!(lines[body_idxs[pos + 2]].item, LirItem::Region(_))
                {
                    ldir_lines.push(lines[body_idxs[pos]].clone());
                    ldir_lines.push(lines[body_idxs[pos + 1]].clone());
                    ldir_lines.push(lines[body_idxs[pos + 2]].clone());
                    after_ldir_pos = Some(pos + 3);
                    break;
                }
                if matches!(line.item, LirItem::Inst(LirInst::Ldir)) {
                    ldir_lines.push(line.clone());
                    after_ldir_pos = Some(pos + 1);
                    break;
                }
                let LirItem::Inst(inst) = &line.item else {
                    break;
                };
                let eff = inst.effects();
                if eff.unknown
                    || eff.flow != ControlFlow::Next
                    || eff.reads.intersects(hl_mask | RegSet::r16(Reg16::DE))
                    || eff.writes.intersects(hl_mask | RegSet::r16(Reg16::DE))
                {
                    break;
                }
                bc_setup_lines.push(line.clone());
                pos += 1;
            }
            let Some(pop_pos) = after_ldir_pos else {
                continue;
            };
            if pop_pos != body_idxs.len() - 1
                || !matches!(
                    &lines[body_idxs[pop_pos]].item,
                    LirItem::Inst(LirInst::Pop(Reg16::BC))
                )
            {
                continue;
            }

            // Verify `M_dp` and `M_tmp` are not touched anywhere else (accounting for byte overlap).
            let dp_other = (start..end).any(|k| {
                k != pre_store_abs
                    && k != body_idxs[0]
                    && k != body_idxs[4]
                    && overlaps_word_slot(&lines[k], &m_dp)
            });
            let tmp_other = (start..end).any(|k| {
                k != body_idxs[1] && k != de_load_abs && overlaps_word_slot(&lines[k], &m_tmp)
            });
            if dp_other || tmp_other {
                continue;
            }

            // Rebuild `fn_lines` with the zero-spill `HL` cursor loop!
            let rel_pre = pre_store_abs - start;
            let rel_hdr = hdr_abs - start;
            let rel_latch = latch_start_abs - start;
            let mut new_fn = Vec::with_capacity(fn_lines.len());
            new_fn.extend_from_slice(&fn_lines[..rel_pre]);
            if let Some(m_w) = hoisted_w {
                new_fn.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: m_w,
                }));
                new_fn.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::A),
                }));
            }
            new_fn.extend_from_slice(&fn_lines[(rel_pre + 1)..=rel_hdr]);
            new_fn.push(LirLine::from(LirInst::Push(Reg16::HL)));
            new_fn.push(LirLine::from(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: stride,
            }));
            new_fn.push(LirLine::from(LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE,
            }));
            new_fn.push(LirLine::from(LirInst::Pop(Reg16::DE)));
            new_fn.push(LirLine::from(LirInst::Push(Reg16::HL)));
            new_fn.push(LirLine::from(LirInst::Push(Reg16::BC)));
            new_fn.extend(bc_setup_lines);
            new_fn.extend(ldir_lines);
            new_fn.push(LirLine::from(LirInst::Pop(Reg16::BC)));
            new_fn.push(LirLine::from(LirInst::Pop(Reg16::HL)));
            if latch_start_abs != be_abs
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be_abs + 1,
                    RegSet::NONE,
                    FlagSet::ALL,
                )
            {
                new_fn.push(LirLine::from(LirInst::Djnz(target.to_string())));
                new_fn.extend_from_slice(&fn_lines[(be_abs - start + 1)..]);
            } else {
                new_fn.extend_from_slice(&fn_lines[rel_latch..]);
            }
            fn_lines = new_fn;
            applied = true;
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    out
}
