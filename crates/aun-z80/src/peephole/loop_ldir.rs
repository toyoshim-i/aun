//! Keeps the stepped row cursor of a single-block `djnz` + `ldir` row loop in `HL` across
//! iterations via `push hl / pop de / push hl ... pop hl`, eliminating per-row `__aun_ram`
//! spills for both the cursor and the `ldir` destination, and hoisting invariant `u8` row-width
//! loads into `C` (preserved by `push bc / pop bc`) (#689).

use super::buffer::LineBuffer;
use super::hal_cleanups_ext::{
    emit_ldir_const_adj_inline, emit_ldir_hoisted_const_adj_preheader,
    emit_ldir_hoisted_u8_adj_preheader, is_ldir_stride_slot_eq_u8_w, u8_adj_fits_in_byte,
};
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::loop_djnz::{
    PostLdirSink, find_a_u8_mem_before_ldir, find_pushed_dst_before_ldir,
    is_de_and_flags_dead_after_ldir, match_shared_post_ldir_sinks,
};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16,
    RegSet, SymExpr,
};
use std::collections::{HashMap, HashSet};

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
            //   2: ld de, stride   (either immediate #stride or invariant memory (M_stride))
            //   3: add hl, de
            //   [optional dead `ld (M_dead), hl` (#787)]
            //   4|5: ld (M_dp), hl
            enum StrideLoad {
                Imm(SymExpr),
                Mem(SymExpr),
            }
            let Ok((m_tmp, stride, dp_store_pos, m_dead)) =
                (|| -> Result<(SymExpr, StrideLoad, usize, Option<SymExpr>), ()> {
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
                    let stride = match &lines[body_idxs[2]].item {
                        LirItem::Inst(LirInst::Ld16Imm {
                            dst: Reg16::DE,
                            val,
                        }) => StrideLoad::Imm(val.clone()),
                        LirItem::Inst(LirInst::Ld16Mem {
                            dst: Reg16::DE,
                            addr,
                        }) if *addr != m_dp && *addr != *m_tmp => StrideLoad::Mem(addr.clone()),
                        _ => return Err(()),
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
                    if matches!(
                        &lines[body_idxs[4]].item,
                        LirItem::Inst(LirInst::St16Mem { addr, src: Reg16::HL }) if *addr == m_dp
                    ) {
                        Ok((m_tmp.clone(), stride, 4, None))
                    } else if body_idxs.len() > 5
                        && let LirItem::Inst(LirInst::St16Mem {
                            addr: dead_addr,
                            src: Reg16::HL,
                        }) = &lines[body_idxs[4]].item
                        && is_private_sym(dead_addr)
                        && *dead_addr != m_dp
                        && *dead_addr != *m_tmp
                        && matches!(
                            &lines[body_idxs[5]].item,
                            LirItem::Inst(LirInst::St16Mem { addr, src: Reg16::HL }) if *addr == m_dp
                        )
                    {
                        Ok((m_tmp.clone(), stride, 5, Some(dead_addr.clone())))
                    } else {
                        Err(())
                    }
                })()
            else {
                continue;
            };

            // Skip optional dead `xor a` before `push bc`.
            let mut pos = dp_store_pos + 1;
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
            // or an unrolled / computed-entry `ldi` run (wrapped in `AsmBegin`/`AsmEnd`).
            let is_ldi_run_item = |item: &LirItem| -> bool {
                match item {
                    LirItem::Inst(LirInst::Ldir | LirInst::JpInd(Reg16::IY)) => true,
                    LirItem::Inst(LirInst::Raw(s)) => s.trim() == "ldi",
                    LirItem::Label(l) => l.starts_with("__aun_ldi_run_"),
                    _ => false,
                }
            };
            let mut ldir_lines: Vec<LirLine> = Vec::new();
            let mut after_ldir_pos = None;
            while pos < body_idxs.len() {
                let line = &lines[body_idxs[pos]];
                if matches!(line.item, LirItem::Region(_))
                    && let Some(end_rel) = body_idxs[pos + 1..]
                        .iter()
                        .position(|&bi| matches!(lines[bi].item, LirItem::Region(_)))
                    && end_rel >= 1
                    && body_idxs[pos + 1..pos + 1 + end_rel]
                        .iter()
                        .all(|&bi| is_ldi_run_item(&lines[bi].item))
                {
                    let end_p = pos + 1 + end_rel;
                    for &bi in &body_idxs[pos..=end_p] {
                        ldir_lines.push(lines[bi].clone());
                    }
                    after_ldir_pos = Some(end_p + 1);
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

            // Allow a single post-exit `ld hl, (M_dp)` immediately after `djnz` (no intervening
            // label/branch) because `HL` already holds the final `M_dp` value on loop exit (#712).
            let mut exit_hl_load_abs: Option<usize> = None;
            for (k, line) in lines.iter().enumerate().take(end).skip(be_abs + 1) {
                match &line.item {
                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => continue,
                    LirItem::Inst(LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    }) if *addr == m_dp => {
                        exit_hl_load_abs = Some(k);
                        break;
                    }
                    _ => break,
                }
            }
            // Verify `M_dp` is not touched after `pre_store_abs` (except inside the loop and
            // `exit_hl_load_abs`), and that no jump from after `pre_store_abs` branches back before
            // `pre_store_abs` (so earlier Uchiguri slot reuse before `pre_store_abs` is safe, #712).
            let dp_other = ((pre_store_abs + 1)..end).any(|k| {
                k != body_idxs[0]
                    && k != body_idxs[dp_store_pos]
                    && Some(k) != exit_hl_load_abs
                    && overlaps_word_slot(&lines[k], &m_dp)
            }) || ((pre_store_abs + 1)..end).any(|k| {
                if let LirItem::Inst(
                    LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
                ) = &lines[k].item
                {
                    label_pos
                        .get(target.as_str())
                        .is_none_or(|&tpos| tpos <= pre_store_abs)
                } else {
                    false
                }
            });
            let tmp_other = (start..end).any(|k| {
                k != body_idxs[1] && k != de_load_abs && overlaps_word_slot(&lines[k], &m_tmp)
            });
            let dead_other = m_dead.as_ref().is_some_and(|md| {
                (start..end).any(|k| k != body_idxs[4] && overlaps_word_slot(&lines[k], md))
            });
            if dp_other || tmp_other || dead_other {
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
            let is_bounded_ldi_run = bc_setup_lines.is_empty()
                && !ldir_lines
                    .iter()
                    .any(|l| matches!(l.item, LirItem::Inst(LirInst::Ldir)))
                && ldir_lines.len() <= 20
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be_abs + 1,
                    c_mask,
                    FlagSet::NONE,
                );
            // #787: For a bounded `ldi` run (<=16 bytes), keep `DE = dst`, `HL = src`,
            // `BC = stride` (which `ldi` x w naturally decrements to `stride - w`!), and
            // row counter in `A`. After `ldi` x w, advance both cursors in registers via
            // `add hl, bc; ex de, hl; add hl, bc; ex de, hl` (0 stack traffic, ~64-74T/row).
            let a_dead_or_or_a_for_sbc = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be_abs + 1,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) || {
                // `or a; sbc hl, de` only clears CY and does not depend on A's value.
                let mut k = be_abs + 1;
                let mut ok = false;
                while k < end {
                    if Some(k) == exit_hl_load_abs {
                        k += 1;
                        continue;
                    }
                    match &lines[k].item {
                        LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_) => k += 1,
                        LirItem::Inst(LirInst::Ld16Imm { dst: Reg16::DE, .. }) => k += 1,
                        LirItem::Inst(LirInst::Alu8 {
                            op: AluOp8::Or,
                            src: Op8::Reg(Reg8::A),
                        }) => {
                            if let Some(next_k) = ((k + 1)..end).find(|&m| {
                                !matches!(
                                    lines[m].item,
                                    LirItem::Blank | LirItem::Comment(_) | LirItem::Region(_)
                                )
                            }) && matches!(
                                lines[next_k].item,
                                LirItem::Inst(LirInst::SbcHl { .. })
                            ) && is_dead_at(
                                lines,
                                &kinds,
                                end,
                                &label_pos,
                                next_k + 1,
                                RegSet::r8(Reg8::A),
                                FlagSet::NONE,
                            ) {
                                ok = true;
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                ok
            };
            let use_reg_stride_ldi = is_bounded_ldi_run
                && a_dead_or_or_a_for_sbc
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be_abs + 1,
                    RegSet::r16(Reg16::DE) | RegSet::r16(Reg16::BC),
                    FlagSet::ALL,
                );
            let tail_start = if use_reg_stride_ldi {
                new_fn.extend_from_slice(&fn_lines[(rel_pre + 1)..rel_hdr]);
                new_fn.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::B),
                }));
                new_fn.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::Reg(Reg8::H),
                }));
                new_fn.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::Reg(Reg8::L),
                }));
                let load_bc_stride = |s: &StrideLoad| -> LirLine {
                    LirLine::from(match s {
                        StrideLoad::Imm(val) => LirInst::Ld16Imm {
                            dst: Reg16::BC,
                            val: val.clone(),
                        },
                        StrideLoad::Mem(addr) => LirInst::Ld16Mem {
                            dst: Reg16::BC,
                            addr: addr.clone(),
                        },
                    })
                };
                new_fn.push(load_bc_stride(&stride));
                new_fn.push(LirLine::from(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::BC,
                }));
                new_fn.push(fn_lines[rel_hdr].clone());
                new_fn.extend(ldir_lines);
                new_fn.push(LirLine::from(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::BC,
                }));
                new_fn.push(LirLine::from(LirInst::ExDeHl));
                new_fn.push(LirLine::from(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::BC,
                }));
                new_fn.push(LirLine::from(LirInst::ExDeHl));
                new_fn.push(load_bc_stride(&stride));
                new_fn.push(LirLine::from(LirInst::Dec8(Op8::Reg(Reg8::A))));
                new_fn.push(LirLine::from(LirInst::Jr {
                    cond: Some(crate::lir::Cond::NZ),
                    target: target.to_string(),
                }));
                new_fn.push(LirLine::from(LirInst::ExDeHl));
                be_abs - start + 1
            } else {
                new_fn.extend_from_slice(&fn_lines[(rel_pre + 1)..=rel_hdr]);
                new_fn.push(LirLine::from(LirInst::Push(Reg16::HL)));
                new_fn.push(LirLine::from(match stride {
                    StrideLoad::Imm(val) => LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val,
                    },
                    StrideLoad::Mem(addr) => LirInst::Ld16Mem {
                        dst: Reg16::DE,
                        addr,
                    },
                }));
                new_fn.push(LirLine::from(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE,
                }));
                new_fn.push(LirLine::from(LirInst::Pop(Reg16::DE)));
                new_fn.push(LirLine::from(LirInst::Push(Reg16::HL)));
                if is_bounded_ldi_run {
                    // #771: For a <=16-byte `ldi` run, setting `C = 0xFF` (7T) prevents `ldi`
                    // from borrowing out of row-counter `B`, saving 14T/row over `push bc / pop bc`.
                    new_fn.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Imm(0xFF),
                    }));
                    new_fn.extend(ldir_lines);
                } else {
                    new_fn.push(LirLine::from(LirInst::Push(Reg16::BC)));
                    new_fn.extend(bc_setup_lines);
                    new_fn.extend(ldir_lines);
                    new_fn.push(LirLine::from(LirInst::Pop(Reg16::BC)));
                }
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
                    be_abs - start + 1
                } else {
                    rel_latch
                }
            };
            for (rel_idx, line) in fn_lines.iter().enumerate().skip(tail_start) {
                if Some(start + rel_idx) == exit_hl_load_abs {
                    continue;
                }
                new_fn.push(line.clone());
            }
            fn_lines = new_fn;
            applied = true;
        }

        // #742/#733: Fold `ld de, X; or a; sbc hl, de; L: ld de, X; add hl, de`
        // (post-loop unbias immediately followed by a join label that re-adds the same base)
        // into `jr L_biased; L: ld de, X; add hl, de; L_biased:`.
        if applied {
            fn_lines = skip_redundant_unbias_before_rebias_label(fn_lines);
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    out
}

fn skip_redundant_unbias_before_rebias_label(fn_lines: Vec<LirLine>) -> Vec<LirLine> {
    let fn_kinds: Vec<RuleKind> = fn_lines.iter().map(rule_view).collect();
    let mut fn_label_pos: HashMap<&str, usize> = HashMap::new();
    for (idx, kind) in fn_kinds.iter().enumerate() {
        if let RuleKind::Label(lbl) = kind {
            fn_label_pos.insert(lbl.as_str(), idx);
        }
    }
    let next_non_empty = |mut i: usize| -> Option<usize> {
        while i < fn_lines.len() {
            match &fn_lines[i].item {
                LirItem::Blank | LirItem::Comment(_) => i += 1,
                _ => return Some(i),
            }
        }
        None
    };

    let mut out = Vec::with_capacity(fn_lines.len() + 2);
    let mut i = 0usize;
    while i < fn_lines.len() {
        if let LirItem::Inst(LirInst::Ld16Imm {
            dst: Reg16::DE,
            val: sym1,
        }) = &fn_lines[i].item
            && let Some(i1) = next_non_empty(i + 1)
            && matches!(
                &fn_lines[i1].item,
                LirItem::Inst(LirInst::Alu8 {
                    op: crate::lir::AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                })
            )
            && let Some(i2) = next_non_empty(i1 + 1)
            && matches!(
                &fn_lines[i2].item,
                LirItem::Inst(LirInst::SbcHl { src: Reg16::DE })
            )
            && let Some(i3) = next_non_empty(i2 + 1)
            && let LirItem::Label(lbl) = &fn_lines[i3].item
            && let Some(i4) = next_non_empty(i3 + 1)
            && let LirItem::Inst(LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: sym2,
            }) = &fn_lines[i4].item
            && sym1 == sym2
            && let Some(i5) = next_non_empty(i4 + 1)
            && matches!(
                &fn_lines[i5].item,
                LirItem::Inst(LirInst::Add16 {
                    dst: Reg16::HL,
                    src: Reg16::DE
                })
            )
            && is_dead_at(
                &fn_lines,
                &fn_kinds,
                fn_lines.len(),
                &fn_label_pos,
                i5 + 1,
                RegSet::r16(Reg16::DE),
                FlagSet::ALL,
            )
        {
            let biased_lbl = format!("{lbl}_biased");
            out.push(LirLine::from(LirInst::Jr {
                cond: None,
                target: biased_lbl.clone(),
            }));
            for line in &fn_lines[i3..=i5] {
                out.push(line.clone());
            }
            out.push(LirLine::from_cached_spelling(
                format!("{biased_lbl}:"),
                false,
            ));
            i = i5 + 1;
            continue;
        }
        out.push(fn_lines[i].clone());
        i += 1;
    }
    out
}

/// Keeps a contiguous row pointer in `HL` across sequential constant-count `djnz` loops inside an
/// outer loop when each inner loop advances `HL` by `count * inc_hl_per_iter`, every intermediate
/// `ld hl, (M) [+ off]` reloads the exact address `HL` already holds, and the outer step
/// `ld hl, (M); ld de, stride; add hl, de; ld (M), hl` matches the total advance (#690, #691).
pub(super) fn continue_hl_across_djnz_loops(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);
    let is_private_sym = |sym: &SymExpr| matches!(sym, SymExpr::SymOffset(s, _) | SymExpr::Sym(s) if s == "__aun_ram");
    let overlaps_word_slot = |line: &LirLine, sym: &SymExpr| -> bool {
        let LirItem::Inst(inst) = &line.item else {
            return false;
        };
        if line.contains(&sym.format_zilog()) {
            return true;
        }
        if let SymExpr::SymOffset(s, off) = sym {
            if line.contains(&SymExpr::SymOffset(s.clone(), off + 1).format_zilog()) {
                return true;
            }
            if *off > 0
                && matches!(inst, LirInst::Ld16Mem { .. } | LirInst::St16Mem { .. })
                && line.contains(&SymExpr::SymOffset(s.clone(), off - 1).format_zilog())
            {
                return true;
            }
        }
        false
    };
    let add_sym_bias = |base: &SymExpr, delta: u16| -> Option<SymExpr> {
        if delta == 0 {
            return Some(base.clone());
        }
        match base {
            SymExpr::Addr(a) => Some(SymExpr::Addr(a.wrapping_add(delta))),
            SymExpr::Sym(s) => i16::try_from(delta)
                .ok()
                .map(|d| SymExpr::SymOffset(s.clone(), d)),
            SymExpr::SymOffset(s, o) => i16::try_from(delta)
                .ok()
                .and_then(|d| o.checked_add(d))
                .map(|sum| SymExpr::SymOffset(s.clone(), sum)),
        }
    };

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut delete_idxs: HashSet<usize> = HashSet::new();
        let mut replace_line: HashMap<usize, LirLine> = HashMap::new();

        for (be_abs, kind) in kinds.iter().enumerate().take(end).skip(start) {
            // Match outer loop backedge: `djnz outer_hdr` or `dec r; jr/jp nz, outer_hdr`.
            let (outer_target, latch_start) = match kind {
                RuleKind::Inst {
                    inst: LirInst::Djnz(t),
                    ..
                } => (t.as_str(), be_abs),
                RuleKind::Inst {
                    inst:
                        LirInst::Jr {
                            cond: Some(Cond::NZ),
                            target: t,
                        }
                        | LirInst::Jp {
                            cond: Some(Cond::NZ),
                            target: t,
                        },
                    ..
                } => {
                    let mut q = be_abs;
                    let mut dec_idx = None;
                    while q > start {
                        q -= 1;
                        if matches!(kinds[q], RuleKind::EmptyOrComment) {
                            continue;
                        }
                        if matches!(
                            kinds[q],
                            RuleKind::Inst {
                                inst: LirInst::Dec8(Op8::Reg(r)),
                                ..
                            } if !matches!(r, Reg8::H | Reg8::L)
                        ) {
                            dec_idx = Some(q);
                        }
                        break;
                    }
                    let Some(di) = dec_idx else {
                        continue;
                    };
                    (t.as_str(), di)
                }
                _ => continue,
            };
            let Some(&hdr_abs) = label_pos.get(outer_target) else {
                continue;
            };
            if hdr_abs >= be_abs {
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
            // `HL` must be dead on outer loop exit.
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

            // Walk backward in the preheader (same block before `hdr_abs`) to find
            // `ld hl, INIT_EXPR; ld (M), hl` with no intervening `HL` touch.
            let mut pre_init: Option<(usize, usize, SymExpr, SymExpr)> = None;
            let mut p = hdr_abs;
            while p > start {
                p -= 1;
                if matches!(kinds[p], RuleKind::EmptyOrComment) {
                    continue;
                }
                if lines[p].is_barrier() || lines[p].inline_asm {
                    break;
                }
                match &kinds[p] {
                    RuleKind::Label(_) | RuleKind::Directive => break,
                    RuleKind::Inst {
                        inst:
                            LirInst::St16Mem {
                                addr: m_sym,
                                src: Reg16::HL,
                            },
                        ..
                    } if is_private_sym(m_sym) => {
                        let mut q = p;
                        while q > start {
                            q -= 1;
                            if matches!(kinds[q], RuleKind::EmptyOrComment) {
                                continue;
                            }
                            if let RuleKind::Inst {
                                inst:
                                    LirInst::Ld16Imm {
                                        dst: Reg16::HL,
                                        val,
                                    },
                                ..
                            } = &kinds[q]
                            {
                                pre_init = Some((q, p, val.clone(), m_sym.clone()));
                            }
                            break;
                        }
                        break;
                    }
                    RuleKind::Inst { inst, .. } => {
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.reads.intersects(hl_mask)
                            || eff.writes.intersects(hl_mask)
                        {
                            break;
                        }
                    }
                    RuleKind::EmptyOrComment => {}
                }
            }
            let Some((init_imm_idx, init_st_idx, init_expr, m_slot)) = pre_init else {
                continue;
            };
            if delete_idxs.contains(&init_st_idx) || replace_line.contains_key(&init_imm_idx) {
                continue;
            }

            // Collect non-comment indices in `(hdr_abs + 1)..latch_start`.
            let body_idxs: Vec<usize> = ((hdr_abs + 1)..latch_start)
                .filter(|&i| !matches!(lines[i].item, LirItem::Comment(_) | LirItem::Blank))
                .collect();
            if body_idxs.is_empty() {
                continue;
            }

            // Helper: match `ld hl, (m_slot)` + optional `ld de, K; add hl, de` at `body_idxs[pos..]`.
            // Returns `(next_pos, K, matched_abs_indices)`.
            let match_m_reload = |pos: usize| -> Option<(usize, u16, Vec<usize>)> {
                if pos >= body_idxs.len() {
                    return None;
                }
                if !matches!(
                    &lines[body_idxs[pos]].item,
                    LirItem::Inst(LirInst::Ld16Mem { dst: Reg16::HL, addr }) if *addr == m_slot
                ) {
                    return None;
                }
                if pos + 2 < body_idxs.len()
                    && let LirItem::Inst(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: SymExpr::Addr(k),
                    }) = &lines[body_idxs[pos + 1]].item
                    && matches!(
                        &lines[body_idxs[pos + 2]].item,
                        LirItem::Inst(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::DE,
                        })
                    )
                {
                    return Some((
                        pos + 3,
                        *k,
                        vec![body_idxs[pos], body_idxs[pos + 1], body_idxs[pos + 2]],
                    ));
                }
                Some((pos + 1, 0, vec![body_idxs[pos]]))
            };

            let Some((mut pos, base_bias, first_del)) = match_m_reload(0) else {
                continue;
            };
            let Some(biased_init) = add_sym_bias(&init_expr, base_bias) else {
                continue;
            };
            let mut to_delete: Vec<usize> = vec![init_st_idx];
            to_delete.extend(first_del);
            let mut m_touched: HashSet<usize> = [init_st_idx, body_idxs[0]].into_iter().collect();

            let mut cur_off: u16 = 0;
            let mut saw_step = false;
            let mut ok = true;

            while pos < body_idxs.len() {
                // Case 1: `ld hl, (m_slot) [+ off]` (either field restart or final outer step).
                if let Some((next_p, off, del_list)) = match_m_reload(pos) {
                    m_touched.insert(body_idxs[pos]);
                    if next_p < body_idxs.len()
                        && matches!(
                            &lines[body_idxs[next_p]].item,
                            LirItem::Inst(LirInst::St16Mem { addr, src: Reg16::HL }) if *addr == m_slot
                        )
                    {
                        // Outer loop cursor step: `M = M + stride`.
                        if off != cur_off || cur_off == 0 || next_p + 1 != body_idxs.len() {
                            ok = false;
                            break;
                        }
                        m_touched.insert(body_idxs[next_p]);
                        to_delete.extend(del_list);
                        to_delete.push(body_idxs[next_p]);
                        saw_step = true;
                        pos = next_p + 1;
                        continue;
                    }
                    // Intermediate field-loop restart: must match `base_bias + cur_off`.
                    if off != base_bias.wrapping_add(cur_off) {
                        ok = false;
                        break;
                    }
                    to_delete.extend(del_list);
                    pos = next_p;
                    continue;
                }

                // Case 2: constant-count inner `djnz` loop `ld b, N; L:; <body with K x inc hl>; djnz L`.
                if pos + 2 < body_idxs.len()
                    && let LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Imm(cnt),
                    }) = &lines[body_idxs[pos]].item
                    && *cnt > 0
                    && let LirItem::Label(inner_lbl) = &lines[body_idxs[pos + 1]].item
                {
                    let mut k = pos + 2;
                    let mut inc_count: u16 = 0;
                    let mut inner_ok = false;
                    while k < body_idxs.len() {
                        let line = &lines[body_idxs[k]];
                        if matches!(
                            &line.item,
                            LirItem::Region(LirRegion::VolatileBegin | LirRegion::VolatileEnd)
                        ) {
                            k += 1;
                            continue;
                        }
                        if line.is_barrier() || line.inline_asm {
                            break;
                        }
                        if let LirItem::Inst(LirInst::Djnz(t)) = &line.item
                            && t == inner_lbl
                        {
                            inner_ok = inc_count > 0;
                            k += 1;
                            break;
                        }
                        if matches!(&line.item, LirItem::Inst(LirInst::Dec8(Op8::Reg(Reg8::B))))
                            && k + 1 < body_idxs.len()
                            && matches!(
                                &lines[body_idxs[k + 1]].item,
                                LirItem::Inst(
                                    LirInst::Jr { cond: Some(Cond::NZ), target: t }
                                    | LirInst::Jp { cond: Some(Cond::NZ), target: t }
                                ) if t == inner_lbl
                            )
                        {
                            inner_ok = inc_count > 0;
                            k += 2;
                            break;
                        }
                        if matches!(&line.item, LirItem::Inst(LirInst::Inc16(Reg16::HL))) {
                            inc_count += 1;
                            k += 1;
                            continue;
                        }
                        let LirItem::Inst(inst) = &line.item else {
                            break;
                        };
                        let eff = inst.effects();
                        if eff.unknown
                            || eff.flow != ControlFlow::Next
                            || eff.writes.intersects(hl_mask)
                        {
                            break;
                        }
                        k += 1;
                    }
                    if inner_ok
                        && let Some(adv) = u16::from(*cnt).checked_mul(inc_count)
                        && let Some(next_off) = cur_off.checked_add(adv)
                    {
                        cur_off = next_off;
                        pos = k;
                        continue;
                    }
                    ok = false;
                    break;
                }

                // Case 3: dead `xor a` (e.g. leftover zeroing before a field loop, #691).
                if matches!(
                    &lines[body_idxs[pos]].item,
                    LirItem::Inst(LirInst::Alu8 {
                        op: AluOp8::Xor,
                        src: Op8::Reg(Reg8::A),
                    })
                ) && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    body_idxs[pos] + 1,
                    RegSet::r8(Reg8::A),
                    FlagSet::ALL,
                ) {
                    to_delete.push(body_idxs[pos]);
                    pos += 1;
                    continue;
                }

                ok = false;
                break;
            }

            if !ok || !saw_step {
                continue;
            }
            // Verify `m_slot` is not touched anywhere else in the function.
            let m_other = (start..end)
                .any(|k| !m_touched.contains(&k) && overlaps_word_slot(&lines[k], &m_slot));
            if m_other {
                continue;
            }

            replace_line.insert(
                init_imm_idx,
                LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::HL,
                    val: biased_init,
                }),
            );
            for d in to_delete {
                delete_idxs.insert(d);
            }
        }

        for (i, line) in lines.iter().enumerate().take(end).skip(start) {
            if delete_idxs.contains(&i) {
                continue;
            }
            if let Some(rep) = replace_line.get(&i) {
                out.push(rep.clone());
            } else {
                out.push(line.clone());
            }
        }
    }

    out
}

#[derive(Clone, PartialEq, Eq)]
enum LdirLenSpec {
    Const(u16),
    U8Mem(SymExpr),
    U16Mem(SymExpr),
}

#[derive(Clone, PartialEq, Eq)]
enum Stride2D {
    Slot(SymExpr),
    EqualsWidth,
    Const(u16),
}

fn is_private_aun_ram(sym: &SymExpr) -> bool {
    matches!(sym, SymExpr::SymOffset(s, _) | SymExpr::Sym(s) if s == "__aun_ram")
}

fn sym_overlaps_word(line: &LirLine, sym: &SymExpr) -> bool {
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
}

/// Scans backward from `ldir_pos` within the same basic block to identify the `src` (`HL`),
/// `dst` (`DE`), and `len` (`BC`) loaded for `ldir`, plus whether `A` still holds `(M_cnt)`
/// on entry to `ldir` and the earliest instruction index belonging to the setup.
fn analyze_ldir_setup(
    lines: &[LirLine],
    kinds: &[RuleKind],
    start: usize,
    ldir_pos: usize,
) -> (
    Option<SymExpr>,
    Option<SymExpr>,
    Option<LdirLenSpec>,
    bool,
    Option<usize>,
) {
    let mut src_mem: Option<SymExpr> = None;
    let mut dst_mem: Option<SymExpr> = None;
    let mut hl_done = false;
    let mut de_done = false;
    let mut dst_via_ex_hl = false;
    let mut b_val: Option<u8> = None;
    let mut c_from_a = false;
    let mut c_const: Option<u8> = None;
    let mut bc_done = false;
    let mut len_spec: Option<LdirLenSpec> = None;
    let mut a_written_since_c = false;
    let mut a_holds_cnt = false;
    let mut a_loaded_from_hl = false;
    let mut setup_first: Option<usize> = None;
    let mut writes_since_ldir: Vec<usize> = Vec::new();
    let mut has_indirect_write_since_ldir = false;

    let mut i = ldir_pos;
    while i > start {
        i -= 1;
        match &kinds[i] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Label(_) | RuleKind::Directive => break,
            RuleKind::Inst { inst, .. } => {
                let eff = inst.effects();
                if eff.flow != ControlFlow::Next || eff.unknown {
                    break;
                }
                match inst {
                    LirInst::Push(Reg16::BC) if !dst_via_ex_hl => {
                        setup_first = Some(i);
                        break;
                    }
                    LirInst::Push(Reg16::BC) => {}
                    LirInst::St16Mem {
                        addr,
                        src: Reg16::HL,
                    } if dst_via_ex_hl => {
                        let clobbered = has_indirect_write_since_ldir
                            || writes_since_ldir
                                .iter()
                                .any(|&w| sym_overlaps_word(&lines[w], addr));
                        if !clobbered {
                            dst_mem = Some(addr.clone());
                        }
                        break;
                    }
                    LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr,
                    } if !hl_done || dst_via_ex_hl => {
                        let clobbered = has_indirect_write_since_ldir
                            || writes_since_ldir
                                .iter()
                                .any(|&w| sym_overlaps_word(&lines[w], addr));
                        if !hl_done {
                            if !clobbered {
                                src_mem = Some(addr.clone());
                            }
                            hl_done = true;
                        } else {
                            if !clobbered {
                                dst_mem = Some(addr.clone());
                            }
                            dst_via_ex_hl = false;
                        }
                        setup_first = Some(i);
                    }
                    LirInst::ExDeHl if !de_done => {
                        de_done = true;
                        dst_via_ex_hl = true;
                        setup_first = Some(i);
                    }
                    LirInst::Ld16Mem {
                        dst: Reg16::DE,
                        addr,
                    } if !de_done => {
                        let clobbered = has_indirect_write_since_ldir
                            || writes_since_ldir
                                .iter()
                                .any(|&w| sym_overlaps_word(&lines[w], addr));
                        if !clobbered {
                            dst_mem = Some(addr.clone());
                        }
                        de_done = true;
                        setup_first = Some(i);
                    }
                    LirInst::Ld16Imm {
                        dst: Reg16::BC,
                        val: SymExpr::Addr(k),
                    } if !bc_done && b_val.is_none() && !c_from_a && c_const.is_none() => {
                        len_spec = Some(LdirLenSpec::Const(*k));
                        bc_done = true;
                        setup_first = Some(i);
                    }
                    LirInst::Ld16Mem {
                        dst: Reg16::BC,
                        addr,
                    } if !bc_done && b_val.is_none() && !c_from_a && c_const.is_none() => {
                        len_spec = Some(LdirLenSpec::U16Mem(addr.clone()));
                        bc_done = true;
                        setup_first = Some(i);
                    }
                    LirInst::Ld8 {
                        dst: Reg8::B,
                        src: Op8::Imm(val),
                    } if !bc_done && b_val.is_none() => {
                        b_val = Some(*val);
                        if let Some(c) = c_const {
                            len_spec = Some(LdirLenSpec::Const(u16::from_le_bytes([c, *val])));
                            bc_done = true;
                        }
                        setup_first = Some(i);
                    }
                    LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Imm(val),
                    } if !bc_done && !c_from_a && c_const.is_none() => {
                        c_const = Some(*val);
                        if let Some(b) = b_val {
                            len_spec = Some(LdirLenSpec::Const(u16::from_le_bytes([*val, b])));
                            bc_done = true;
                        }
                        setup_first = Some(i);
                    }
                    LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A),
                    } if !bc_done && !c_from_a && c_const.is_none() => {
                        c_from_a = true;
                        setup_first = Some(i);
                    }
                    LirInst::LdMem8 { dst: Reg8::A, addr }
                        if c_from_a && !bc_done && b_val == Some(0) =>
                    {
                        len_spec = Some(LdirLenSpec::U8Mem(addr.clone()));
                        a_holds_cnt = !a_written_since_c;
                        bc_done = true;
                        setup_first = Some(i);
                    }
                    LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::HlInd,
                    } if c_from_a && !bc_done && b_val == Some(0) && !a_loaded_from_hl => {
                        a_loaded_from_hl = true;
                        setup_first = Some(i);
                    }
                    LirInst::Ld16Imm {
                        dst: Reg16::HL,
                        val,
                    } if a_loaded_from_hl && !bc_done => {
                        len_spec = Some(LdirLenSpec::U8Mem(val.clone()));
                        a_holds_cnt = !a_written_since_c;
                        bc_done = true;
                        setup_first = Some(i);
                    }
                    _ => {
                        if eff.writes.intersects(RegSet::r16(Reg16::HL)) {
                            hl_done = true;
                            dst_via_ex_hl = false;
                        }
                        if eff.writes.intersects(RegSet::r16(Reg16::DE)) {
                            de_done = true;
                        }
                        if eff.writes.intersects(RegSet::r16(Reg16::BC)) {
                            bc_done = true;
                        }
                        if eff.writes.intersects(RegSet::r8(Reg8::A)) {
                            if !c_from_a {
                                a_written_since_c = true;
                            } else if !bc_done {
                                bc_done = true;
                            }
                        }
                        // Record memory writes occurring *between* the load and `ldir` so we
                        // reject aliases overwritten after the load without falsely invalidating
                        // `src_mem`/`dst_mem` on stores that *produced* the loaded value (#869).
                        match inst {
                            LirInst::StMem8 { .. } | LirInst::St16Mem { .. } => {
                                writes_since_ldir.push(i);
                            }
                            LirInst::StHlInd8 { .. }
                            | LirInst::LdInd8 { .. }
                            | LirInst::StInd16A(_) => {
                                has_indirect_write_since_ldir = true;
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
    }

    let need_u8 = len_spec.is_none() && c_from_a && b_val == Some(0) && !bc_done;
    if need_u8 && let Some(addr) = find_a_u8_mem_before_ldir(kinds, start, ldir_pos) {
        len_spec = Some(LdirLenSpec::U8Mem(addr));
        a_holds_cnt = !a_written_since_c;
    }

    (src_mem, dst_mem, len_spec, a_holds_cnt, setup_first)
}

/// Matches a single pointer-stride update `(M_ptr) = (M_ptr) + stride` starting at `start_pos`:
///   `ld hl, (M_ptr); <load stride into DE>; add hl, de; ld (M_ptr), hl`
/// or:
///   `<load stride into DE>; ld hl, (M_ptr); add hl, de; ld (M_ptr), hl`
/// Returns `(next_pos, M_ptr, stride, touches_a, new_a_holds_w)`.
fn match_ptr_add_update(
    kinds: &[RuleKind],
    end: usize,
    start_pos: usize,
    len_spec: Option<&LdirLenSpec>,
    a_holds_w: bool,
) -> Option<(usize, SymExpr, Stride2D, bool, bool)> {
    let mut pos = start_pos;
    let next_code = |p: usize| -> Option<usize> {
        let mut q = p;
        while q < end {
            match &kinds[q] {
                RuleKind::EmptyOrComment => q += 1,
                RuleKind::Inst { .. } => return Some(q),
                _ => return None,
            }
        }
        None
    };

    let mut ptr_sym: Option<SymExpr> = None;
    let mut stride: Option<Stride2D> = None;
    let mut touches_a = false;
    let mut cur_a_holds_w = a_holds_w;
    let mut saw_d_zero = false;
    let mut saw_e_from_a = false;
    let mut saw_hl_w_sym = false;

    for _ in 0..8 {
        let idx = next_code(pos)?;
        let RuleKind::Inst { inst, .. } = &kinds[idx] else {
            return None;
        };
        match inst {
            LirInst::Ld16Mem {
                dst: Reg16::HL,
                addr,
            } if ptr_sym.is_none() => {
                ptr_sym = Some(addr.clone());
                saw_hl_w_sym = false;
                pos = idx + 1;
            }
            LirInst::Ld16Mem {
                dst: Reg16::DE,
                addr,
            } if stride.is_none() && !saw_d_zero && !saw_e_from_a => {
                if matches!(len_spec, Some(LdirLenSpec::U16Mem(w)) if w == addr) {
                    stride = Some(Stride2D::EqualsWidth);
                } else {
                    stride = Some(Stride2D::Slot(addr.clone()));
                }
                pos = idx + 1;
            }
            LirInst::Ld16Imm {
                dst: Reg16::DE,
                val: SymExpr::Addr(val),
            } if stride.is_none() && !saw_d_zero && !saw_e_from_a => {
                if matches!(len_spec, Some(LdirLenSpec::Const(w)) if w == val) {
                    stride = Some(Stride2D::EqualsWidth);
                } else {
                    stride = Some(Stride2D::Const(*val));
                }
                pos = idx + 1;
            }
            LirInst::LdMem8 { dst: Reg8::A, addr }
                if stride.is_none()
                    && matches!(len_spec, Some(LdirLenSpec::U8Mem(w)) if w == addr) =>
            {
                touches_a = true;
                cur_a_holds_w = true;
                pos = idx + 1;
            }
            LirInst::Ld16Imm {
                dst: Reg16::HL,
                val,
            } if stride.is_none()
                && ptr_sym.is_none()
                && matches!(len_spec, Some(LdirLenSpec::U8Mem(w)) if w == val) =>
            {
                saw_hl_w_sym = true;
                pos = idx + 1;
            }
            LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::HlInd,
            } if saw_hl_w_sym && stride.is_none() => {
                touches_a = true;
                cur_a_holds_w = true;
                pos = idx + 1;
            }
            LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::HlInd,
            } if saw_hl_w_sym && stride.is_none() && !saw_e_from_a => {
                saw_e_from_a = true;
                if saw_d_zero {
                    stride = Some(Stride2D::EqualsWidth);
                }
                pos = idx + 1;
            }
            LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Imm(0),
            } if stride.is_none() && !saw_d_zero => {
                saw_d_zero = true;
                if saw_e_from_a {
                    stride = Some(Stride2D::EqualsWidth);
                }
                pos = idx + 1;
            }
            LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::A),
            } if stride.is_none() && !saw_e_from_a && cur_a_holds_w => {
                saw_e_from_a = true;
                if saw_d_zero {
                    stride = Some(Stride2D::EqualsWidth);
                }
                pos = idx + 1;
            }
            LirInst::Add16 {
                dst: Reg16::HL,
                src: Reg16::DE,
            } if ptr_sym.is_some() && stride.is_some() => {
                let st_idx = next_code(idx + 1)?;
                let RuleKind::Inst {
                    inst:
                        LirInst::St16Mem {
                            addr,
                            src: Reg16::HL,
                        },
                    ..
                } = &kinds[st_idx]
                else {
                    return None;
                };
                if ptr_sym.as_ref() != Some(addr) {
                    return None;
                }
                return Some((
                    st_idx + 1,
                    addr.clone(),
                    stride.unwrap(),
                    touches_a,
                    cur_a_holds_w,
                ));
            }
            _ => return None,
        }
    }
    None
}

/// Reuses post-`ldir` `HL` (`src + len`) and `DE` (`dst + len`) when straight-line code
/// immediately following `ldir` advances `src` and/or `dst` by `len` (#836).
pub(super) fn reuse_post_ldir_ptrs(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let mut i = start;
        while i < end {
            if !matches!(
                &kinds[i],
                RuleKind::Inst {
                    inst: LirInst::Ldir,
                    ..
                }
            ) {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            let (src_mem, dst_mem, len_spec, a_holds_cnt, _) =
                analyze_ldir_setup(lines, &kinds, start, i);
            let dst_push_hl = find_pushed_dst_before_ldir(&kinds, start, i);
            if (src_mem.is_none() && dst_mem.is_none() && dst_push_hl.is_none())
                || len_spec.is_none()
            {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }
            if src_mem.is_some() && src_mem == dst_mem {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            // Copy `ldir`, trailing `AsmEnd`/comments, and optional `pop bc` (which preserves HL/DE).
            let mut after = i + 1;
            let mut de_intact = true;
            let mut popped_after_ldir = false;
            while after < end && matches!(&kinds[after], RuleKind::EmptyOrComment) {
                after += 1;
            }
            if after < end
                && matches!(
                    &kinds[after],
                    RuleKind::Inst {
                        inst: LirInst::Pop(Reg16::BC),
                        ..
                    }
                )
            {
                popped_after_ldir = true;
                after += 1;
            } else if after < end
                && matches!(
                    &kinds[after],
                    RuleKind::Inst {
                        inst: LirInst::Pop(Reg16::DE),
                        ..
                    }
                )
            {
                de_intact = false;
                popped_after_ldir = true;
                after += 1;
            }

            // Match 1 or 2 consecutive `ptr += len` updates.
            let mut matched: Vec<(bool, SymExpr)> = Vec::new(); // (is_src, sym)
            let mut cur = after;
            let mut cur_a = a_holds_cnt;
            let mut any_touches_a = false;
            for _ in 0..2 {
                let Some((next_pos, sym, stride, touches_a, new_a)) =
                    match_ptr_add_update(&kinds, end, cur, len_spec.as_ref(), cur_a)
                else {
                    break;
                };
                if stride != Stride2D::EqualsWidth {
                    break;
                }
                let is_src = if src_mem.as_ref() == Some(&sym) && !matched.iter().any(|(s, _)| *s) {
                    true
                } else if de_intact
                    && dst_mem.as_ref() == Some(&sym)
                    && !matched.iter().any(|(s, _)| !*s)
                {
                    false
                } else {
                    break;
                };
                matched.push((is_src, sym));
                any_touches_a |= touches_a;
                cur_a = new_a;
                cur = next_pos;
            }

            if matched.len() < 2 {
                let can_use_dst_push = de_intact && !popped_after_ldir && dst_push_hl.is_some();
                if let Some(LdirLenSpec::U8Mem(m_w)) = &len_spec
                    && let Some((end_pos, sinks, touches_a, used_dst_push)) =
                        match_shared_post_ldir_sinks(
                            &kinds,
                            end,
                            after,
                            m_w,
                            src_mem.as_ref(),
                            if de_intact { dst_mem.as_ref() } else { None },
                            can_use_dst_push,
                            a_holds_cnt,
                        )
                    && sinks.len() > matched.len()
                    && (!used_dst_push
                        || dst_push_hl.is_some_and(|p| {
                            out.len() >= i - p
                                && matches!(
                                    out[out.len() - (i - p)].item,
                                    LirItem::Inst(LirInst::Push(Reg16::HL))
                                )
                        }))
                    && is_de_and_flags_dead_after_ldir(lines, &kinds, end, &label_pos, end_pos)
                    && (!touches_a
                        || a_holds_cnt
                        || is_dead_at(
                            lines,
                            &kinds,
                            end,
                            &label_pos,
                            end_pos,
                            RegSet::r8(Reg8::A),
                            FlagSet::NONE,
                        ))
                {
                    if used_dst_push && let Some(p) = dst_push_hl {
                        let push_out_idx = out.len() - (i - p);
                        out.remove(push_out_idx);
                    }
                    let hl_live = !is_dead_at(
                        lines,
                        &kinds,
                        end,
                        &label_pos,
                        end_pos,
                        RegSet::r16(Reg16::HL),
                        FlagSet::NONE,
                    );
                    for line in lines.iter().take(after).skip(i) {
                        out.push(line.clone());
                    }
                    for &(is_src, ref sink) in &sinks {
                        if is_src {
                            match sink {
                                PostLdirSink::Mem(sym) => {
                                    out.push(LirLine::from(LirInst::St16Mem {
                                        addr: sym.clone(),
                                        src: Reg16::HL,
                                    }))
                                }
                                PostLdirSink::Bc => {
                                    out.push(LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::B,
                                        src: Op8::Reg(Reg8::H),
                                    }));
                                    out.push(LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::C,
                                        src: Op8::Reg(Reg8::L),
                                    }));
                                }
                            }
                        }
                    }
                    let last_is_dst = !sinks.last().unwrap().0;
                    for &(is_src, ref sink) in &sinks {
                        if !is_src {
                            match sink {
                                PostLdirSink::Mem(sym) => {
                                    if last_is_dst && hl_live {
                                        out.push(LirLine::from(LirInst::ExDeHl));
                                        out.push(LirLine::from(LirInst::St16Mem {
                                            addr: sym.clone(),
                                            src: Reg16::HL,
                                        }));
                                    } else {
                                        out.push(LirLine::from(LirInst::St16Mem {
                                            addr: sym.clone(),
                                            src: Reg16::DE,
                                        }));
                                    }
                                }
                                PostLdirSink::Bc => {
                                    out.push(LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::B,
                                        src: Op8::Reg(Reg8::D),
                                    }));
                                    out.push(LirLine::from(LirInst::Ld8 {
                                        dst: Reg8::C,
                                        src: Op8::Reg(Reg8::E),
                                    }));
                                }
                            }
                        }
                    }
                    i = end_pos;
                    continue;
                }
                if matched.is_empty() {
                    out.push(lines[i].clone());
                    i += 1;
                    continue;
                }
            }

            // Verify flags and DE (and A if modified without already holding cnt) are dead after `cur`.
            let flags_dead = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                cur,
                RegSet::NONE,
                FlagSet::ALL,
            );
            let de_dead = is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                cur,
                RegSet::r16(Reg16::DE),
                FlagSet::NONE,
            );
            let a_ok = !any_touches_a
                || a_holds_cnt
                || is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    cur,
                    RegSet::r8(Reg8::A),
                    FlagSet::NONE,
                );
            if !flags_dead || !de_dead || !a_ok {
                out.push(lines[i].clone());
                i += 1;
                continue;
            }

            let hl_live_after = !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                cur,
                RegSet::r16(Reg16::HL),
                FlagSet::NONE,
            );

            // Emit `ldir` .. `after` verbatim.
            for line in lines.iter().take(after).skip(i) {
                out.push(line.clone());
            }

            // Emit direct stores from post-`ldir` HL / DE (store HL before any `ex de, hl`).
            let last_is_dst = !matched.last().unwrap().0;
            for &(is_src, ref sym) in &matched {
                if is_src {
                    out.push(LirLine::from(LirInst::St16Mem {
                        addr: sym.clone(),
                        src: Reg16::HL,
                    }));
                }
            }
            for &(is_src, ref sym) in &matched {
                if !is_src {
                    if last_is_dst && hl_live_after {
                        out.push(LirLine::from(LirInst::ExDeHl));
                        out.push(LirLine::from(LirInst::St16Mem {
                            addr: sym.clone(),
                            src: Reg16::HL,
                        }));
                    } else {
                        out.push(LirLine::from(LirInst::St16Mem {
                            addr: sym.clone(),
                            src: Reg16::DE,
                        }));
                    }
                }
            }
            i = cur;
        }
    }

    out
}

/// Keeps both `src` (`HL`) and `dst` (`DE`) pointers (and `u8` row width `C`) live across a
/// single-block 2D rectangular `djnz` + `ldir` loop, adding only `stride - width` after `ldir`
/// while `BC` is free between `ldir` and `pop bc` (#836).
pub(super) fn keep_2d_ldir_ptrs_in_hl_de(lines: &[LirLine]) -> LineBuffer {
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());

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
            if applied {
                break;
            }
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
            if hdr_abs >= be_abs {
                continue;
            }

            // Reject any external jump into `[hdr_abs..=be_abs]` (so `hdr_abs` is entered from
            // outside strictly via fallthrough from `hdr_abs - 1`), and reject any outer loop
            // wrapping `hdr_abs..=be_abs`.
            let bad_cfg = kinds
                .iter()
                .enumerate()
                .take(end)
                .skip(start)
                .any(|(idx, k)| {
                    if idx >= hdr_abs && idx <= be_abs {
                        // Reject internal branches/calls inside the loop body.
                        if idx != be_abs
                            && matches!(
                                k,
                                RuleKind::Inst {
                                    inst: LirInst::Call { .. }
                                        | LirInst::Jp { .. }
                                        | LirInst::Jr { .. }
                                        | LirInst::Djnz(_)
                                        | LirInst::Ret(_),
                                    ..
                                }
                            )
                        {
                            return true;
                        }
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
                    let Some(&tp) = tgt.and_then(|t| label_pos.get(t)) else {
                        return false;
                    };
                    // External jump into loop OR backward jump from after loop to before/at loop.
                    (tp >= hdr_abs && tp <= be_abs) || (idx > be_abs && tp <= hdr_abs)
                });
            if bad_cfg {
                continue;
            }

            // Locate `push bc`, `ldir`, and `pop bc` inside `hdr_abs..be_abs`.
            let mut ldir_pos = None;
            for (idx, k) in kinds.iter().enumerate().take(be_abs).skip(hdr_abs + 1) {
                if matches!(
                    k,
                    RuleKind::Inst {
                        inst: LirInst::Ldir,
                        ..
                    }
                ) {
                    if ldir_pos.is_some() {
                        ldir_pos = None;
                        break;
                    }
                    ldir_pos = Some(idx);
                }
            }
            let Some(ldir_pos) = ldir_pos else {
                continue;
            };

            let (Some(m_src), Some(m_dst), Some(len_spec), a_holds_cnt, Some(setup_first)) =
                analyze_ldir_setup(lines, &kinds, hdr_abs + 1, ldir_pos)
            else {
                continue;
            };
            if m_src == m_dst || !is_private_aun_ram(&m_src) || !is_private_aun_ram(&m_dst) {
                continue;
            }
            // Require `setup_first` to be `push bc`, and any instructions between `hdr_abs` and
            // `setup_first` to be dead pre-ldir residue (e.g. `xor a`, `ld hl, sym`, `ld a, (hl)`
            // whose writes to A/HL/flags are overwritten before read in `setup_first..=ldir_pos`).
            if !matches!(
                &kinds[setup_first],
                RuleKind::Inst {
                    inst: LirInst::Push(Reg16::BC),
                    ..
                }
            ) {
                continue;
            }
            let mut pre_dead_ok = true;
            for k in kinds.iter().take(setup_first).skip(hdr_abs + 1) {
                let RuleKind::Inst { inst, .. } = k else {
                    continue;
                };
                match inst {
                    LirInst::Alu8 {
                        op: AluOp8::Xor,
                        src: Op8::Reg(Reg8::A),
                    }
                    | LirInst::Ld16Imm { dst: Reg16::HL, .. }
                    | LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::HlInd,
                    }
                    | LirInst::LdMem8 { dst: Reg8::A, .. } => {}
                    _ => {
                        pre_dead_ok = false;
                        break;
                    }
                }
            }
            if !pre_dead_ok {
                continue;
            }

            // Require `pop bc` immediately after `ldir` (skipping regions/comments).
            let mut pos = ldir_pos + 1;
            while pos < be_abs && matches!(&kinds[pos], RuleKind::EmptyOrComment) {
                pos += 1;
            }
            if !matches!(
                &kinds[pos],
                RuleKind::Inst {
                    inst: LirInst::Pop(Reg16::BC),
                    ..
                }
            ) {
                continue;
            }
            pos += 1;

            // Match the two pointer stride updates (`M_src` and `M_dst`, in either order).
            let Some((pos2, sym1, st1, _, a1)) =
                match_ptr_add_update(&kinds, latch_start_abs, pos, Some(&len_spec), a_holds_cnt)
            else {
                continue;
            };
            let Some((pos3, sym2, st2, _, _)) =
                match_ptr_add_update(&kinds, latch_start_abs, pos2, Some(&len_spec), a1)
            else {
                continue;
            };
            // Verify no other instructions remain before the loop latch (`djnz` / `dec b; jr nz`).
            if (pos3..latch_start_abs).any(|k| matches!(kinds[k], RuleKind::Inst { .. })) {
                continue;
            }

            let (mut src_stride, mut dst_stride) = if sym1 == m_src && sym2 == m_dst {
                (st1, st2)
            } else if sym1 == m_dst && sym2 == m_src {
                (st2, st1)
            } else {
                continue;
            };

            // Validate width & stride slots.
            let u8_w_mem = match &len_spec {
                LdirLenSpec::U8Mem(m_w) if is_private_aun_ram(m_w) => Some(m_w.clone()),
                _ => None,
            };
            let const_w = match &len_spec {
                LdirLenSpec::Const(k) if *k >= 1 => Some(*k),
                _ => None,
            };
            if u8_w_mem.is_none() && const_w.is_none() {
                continue;
            }

            // #859: Detect `Stride2D::Slot(m_s)` initialized in the prologue/preheader to
            // zero-extended `u8` width `m_w` (e.g. `let ss: u16 = w as u16;` after
            // `#[specialize(is_restore)]`), upgrading it to `Stride2D::EqualsWidth` so the
            // zero post-LDIR delta (`w - w == 0`) is eliminated completely.
            let mut freed_eq_w_slot: Option<SymExpr> = None;
            if let Some(ref m_w) = u8_w_mem {
                if let Stride2D::Slot(ref m_s) = src_stride
                    && is_ldir_stride_slot_eq_u8_w(
                        &kinds, start, end, hdr_abs, be_abs, m_s, m_w, &m_src, &m_dst,
                    )
                {
                    if !((be_abs + 1)..end).any(|k| sym_overlaps_word(&lines[k], m_s)) {
                        freed_eq_w_slot = Some(m_s.clone());
                    }
                    src_stride = Stride2D::EqualsWidth;
                }
                if let Stride2D::Slot(ref m_s) = dst_stride
                    && is_ldir_stride_slot_eq_u8_w(
                        &kinds, start, end, hdr_abs, be_abs, m_s, m_w, &m_src, &m_dst,
                    )
                {
                    if freed_eq_w_slot.is_none()
                        && !((be_abs + 1)..end).any(|k| sym_overlaps_word(&lines[k], m_s))
                    {
                        freed_eq_w_slot = Some(m_s.clone());
                    }
                    dst_stride = Stride2D::EqualsWidth;
                }
            }

            // Any `Stride2D::Slot(m_s)` must be a private `__aun_ram` word slot distinct from
            // `m_src`/`m_dst`/`m_w`, and never read after `be_abs` (so we can subtract `w` in-place
            // in the preheader).
            let stride_slot_ok = |st: &Stride2D| -> bool {
                let Stride2D::Slot(m_s) = st else {
                    return true;
                };
                if !is_private_aun_ram(m_s) || *m_s == m_src || *m_s == m_dst {
                    return false;
                }
                if let Some(m_w) = &u8_w_mem
                    && sym_overlaps_word(
                        &LirLine::from(LirInst::LdMem8 {
                            dst: Reg8::A,
                            addr: m_w.clone(),
                        }),
                        m_s,
                    )
                {
                    return false;
                }
                // Ensure `m_s` is never referenced after `be_abs`.
                !((be_abs + 1)..end).any(|k| sym_overlaps_word(&lines[k], m_s))
            };
            if !stride_slot_ok(&src_stride) || !stride_slot_ok(&dst_stride) {
                continue;
            }

            // Exit liveness: `DE`, `A`, flags must be dead after `djnz`. `HL` may be live after
            // `djnz` (originally held `sym2`, the last updated pointer); we restore `HL = sym2` on
            // exit if live. Only hoist `u8` width into `C` across `djnz` when `C` is dead on exit.
            let exit_dead_regs = RegSet::r16(Reg16::DE) | RegSet::r8(Reg8::A);
            if !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be_abs + 1,
                exit_dead_regs,
                FlagSet::ALL,
            ) {
                continue;
            }
            let hoist_c_u8 = u8_w_mem.is_some()
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    be_abs + 1,
                    RegSet::r8(Reg8::C),
                    FlagSet::NONE,
                );
            let hl_live_after = !is_dead_at(
                lines,
                &kinds,
                end,
                &label_pos,
                be_abs + 1,
                RegSet::r16(Reg16::HL),
                FlagSet::NONE,
            );

            let src_live_after = ((be_abs + 1)..end).any(|k| sym_overlaps_word(&lines[k], &m_src));
            let dst_live_after = ((be_abs + 1)..end).any(|k| sym_overlaps_word(&lines[k], &m_dst));

            // Build preheader setup (inserted immediately before `hdr_abs:`).
            let mut pre: Vec<LirLine> = Vec::new();
            let mut adjusted_slots: Vec<SymExpr> = Vec::new();

            if let Some(m_w) = &u8_w_mem {
                let need_de_w = matches!(src_stride, Stride2D::Slot(_))
                    || matches!(dst_stride, Stride2D::Slot(_));
                if hoist_c_u8 || need_de_w {
                    pre.push(LirLine::from(LirInst::LdMem8 {
                        dst: Reg8::A,
                        addr: m_w.clone(),
                    }));
                }
                if hoist_c_u8 {
                    pre.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::C,
                        src: Op8::Reg(Reg8::A),
                    }));
                }
                if need_de_w {
                    pre.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::D,
                        src: Op8::Imm(0),
                    }));
                    pre.push(LirLine::from(LirInst::Ld8 {
                        dst: Reg8::E,
                        src: Op8::Reg(Reg8::A),
                    }));
                }
                for st in [&src_stride, &dst_stride] {
                    if let Stride2D::Slot(m_s) = st
                        && !adjusted_slots.contains(m_s)
                    {
                        pre.push(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr: m_s.clone(),
                        }));
                        pre.push(LirLine::from(LirInst::Alu8 {
                            op: AluOp8::Or,
                            src: Op8::Reg(Reg8::A),
                        }));
                        pre.push(LirLine::from(LirInst::SbcHl { src: Reg16::DE }));
                        pre.push(LirLine::from(LirInst::St16Mem {
                            addr: m_s.clone(),
                            src: Reg16::HL,
                        }));
                        adjusted_slots.push(m_s.clone());
                    }
                }
            } else if let Some(w_const) = const_w {
                let need_de_w = matches!(src_stride, Stride2D::Slot(_))
                    || matches!(dst_stride, Stride2D::Slot(_));
                if need_de_w {
                    pre.push(LirLine::from(LirInst::Ld16Imm {
                        dst: Reg16::DE,
                        val: SymExpr::Addr(w_const),
                    }));
                }
                for st in [&src_stride, &dst_stride] {
                    if let Stride2D::Slot(m_s) = st
                        && !adjusted_slots.contains(m_s)
                    {
                        pre.push(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::HL,
                            addr: m_s.clone(),
                        }));
                        pre.push(LirLine::from(LirInst::Alu8 {
                            op: AluOp8::Or,
                            src: Op8::Reg(Reg8::A),
                        }));
                        pre.push(LirLine::from(LirInst::SbcHl { src: Reg16::DE }));
                        pre.push(LirLine::from(LirInst::St16Mem {
                            addr: m_s.clone(),
                            src: Reg16::HL,
                        }));
                        adjusted_slots.push(m_s.clone());
                    }
                }
            }

            // #859: When one stride is `Stride2D::Const(k)` and width is `U8Mem(m_w)`, hoist
            // `k - (m_w)` out of the inner loop into a free private word slot (`freed_eq_w_slot`,
            // or `m_src` if non-overlapping with `m_w`), replacing 10 inner-loop instructions
            // with `ld bc, (adj_slot); add hl, bc`.
            let hoisted_const_adj_slot: Option<(u16, SymExpr, bool)> =
                if let Some(ref m_w) = u8_w_mem {
                    let const_k = match (&src_stride, &dst_stride) {
                        (Stride2D::Const(k), Stride2D::EqualsWidth)
                        | (Stride2D::EqualsWidth, Stride2D::Const(k)) => Some(*k),
                        (Stride2D::Const(k1), Stride2D::Const(k2)) if k1 == k2 => Some(*k1),
                        _ => None,
                    };
                    const_k.and_then(|k| {
                        if let Some(ref free_s) = freed_eq_w_slot {
                            Some((k, free_s.clone(), false))
                        } else if !sym_overlaps_word(
                            &LirLine::from(LirInst::LdMem8 {
                                dst: Reg8::A,
                                addr: m_w.clone(),
                            }),
                            &m_src,
                        ) {
                            Some((k, m_src.clone(), true))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

            let u8_adj_in_a: Option<u16> = if hoist_c_u8
                && let Some(ref m_w) = u8_w_mem
                && let Some((k, _, _)) = hoisted_const_adj_slot
                && u8_adj_fits_in_byte(&fn_lines[..(hdr_abs - start)], m_w, k)
            {
                Some(k)
            } else {
                None
            };
            if let Some(k) = u8_adj_in_a {
                emit_ldir_hoisted_u8_adj_preheader(&mut pre, k, &m_src, &m_dst);
            } else if let Some((k, ref adj_slot, save_m_src)) = hoisted_const_adj_slot
                && let Some(ref m_w) = u8_w_mem
            {
                emit_ldir_hoisted_const_adj_preheader(
                    &mut pre, k, adj_slot, m_w, &m_src, &m_dst, save_m_src,
                );
            } else {
                pre.push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr: m_src.clone(),
                }));
                pre.push(LirLine::from(LirInst::Ld16Mem {
                    dst: Reg16::DE,
                    addr: m_dst.clone(),
                }));
            }

            // Build new tight loop body!
            let emit_add_adj =
                |buf: &mut Vec<LirLine>, st: &Stride2D, len: &LdirLenSpec| match (st, len) {
                    (Stride2D::EqualsWidth, _) => {}
                    (Stride2D::Slot(m_s), _) => {
                        buf.push(LirLine::from(LirInst::Ld16Mem {
                            dst: Reg16::BC,
                            addr: m_s.clone(),
                        }));
                        buf.push(LirLine::from(LirInst::Add16 {
                            dst: Reg16::HL,
                            src: Reg16::BC,
                        }));
                    }
                    (Stride2D::Const(k), LdirLenSpec::Const(w)) => {
                        let adj = k.wrapping_sub(*w);
                        if adj != 0 {
                            buf.push(LirLine::from(LirInst::Ld16Imm {
                                dst: Reg16::BC,
                                val: SymExpr::Addr(adj),
                            }));
                            buf.push(LirLine::from(LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::BC,
                            }));
                        }
                    }
                    (Stride2D::Const(k), LdirLenSpec::U8Mem(m_w)) => {
                        if u8_adj_in_a == Some(*k) {
                            buf.push(LirLine::from(LirInst::Ld8 {
                                dst: Reg8::C,
                                src: Op8::Reg(Reg8::A),
                            }));
                            buf.push(LirLine::from(LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::BC,
                            }));
                            return;
                        }
                        if let Some((hk, ref adj_slot, _)) = hoisted_const_adj_slot
                            && hk == *k
                        {
                            buf.push(LirLine::from(LirInst::Ld16Mem {
                                dst: Reg16::BC,
                                addr: adj_slot.clone(),
                            }));
                            buf.push(LirLine::from(LirInst::Add16 {
                                dst: Reg16::HL,
                                src: Reg16::BC,
                            }));
                            return;
                        }
                        emit_ldir_const_adj_inline(buf, *k, m_w);
                    }
                    _ => unreachable!(),
                };

            let mut body: Vec<LirLine> = Vec::new();
            body.push(lines[hdr_abs].clone()); // label
            body.push(LirLine::from(LirInst::Push(Reg16::BC)));
            if hoist_c_u8 {
                body.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Imm(0),
                }));
            } else if let Some(m_w) = &u8_w_mem {
                body.push(LirLine::from(LirInst::LdMem8 {
                    dst: Reg8::A,
                    addr: m_w.clone(),
                }));
                body.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::C,
                    src: Op8::Reg(Reg8::A),
                }));
                body.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::B,
                    src: Op8::Imm(0),
                }));
            } else if let Some(w_const) = const_w {
                body.push(LirLine::from(LirInst::Ld16Imm {
                    dst: Reg16::BC,
                    val: SymExpr::Addr(w_const),
                }));
            }
            body.push(LirLine::from(LirInst::Ldir));
            emit_add_adj(&mut body, &src_stride, &len_spec);
            let need_dst_adj = match (&dst_stride, &len_spec) {
                (Stride2D::EqualsWidth, _) => false,
                (Stride2D::Const(k), LdirLenSpec::Const(w)) => k.wrapping_sub(*w) != 0,
                _ => true,
            };
            if need_dst_adj {
                body.push(LirLine::from(LirInst::ExDeHl));
                emit_add_adj(&mut body, &dst_stride, &len_spec);
                body.push(LirLine::from(LirInst::ExDeHl));
            }
            body.push(LirLine::from(LirInst::Pop(Reg16::BC)));
            for line in lines.iter().take(be_abs + 1).skip(latch_start_abs) {
                body.push(line.clone());
            }

            let mut post: Vec<LirLine> = Vec::new();
            if src_live_after {
                post.push(LirLine::from(LirInst::St16Mem {
                    addr: m_src.clone(),
                    src: Reg16::HL,
                }));
            }
            if dst_live_after {
                post.push(LirLine::from(LirInst::St16Mem {
                    addr: m_dst.clone(),
                    src: Reg16::DE,
                }));
            }
            if hl_live_after && sym2 == m_dst {
                post.push(LirLine::from(LirInst::ExDeHl));
            }

            let hdr_rel = hdr_abs - start;
            let be_rel = be_abs - start;
            let mut new_fn = Vec::with_capacity(fn_lines.len() + pre.len() + post.len());
            new_fn.extend_from_slice(&fn_lines[..hdr_rel]);
            new_fn.extend(pre);
            new_fn.extend(body);
            new_fn.extend(post);
            new_fn.extend_from_slice(&fn_lines[(be_rel + 1)..]);
            fn_lines = new_fn;
            applied = true;
        }

        for line in fn_lines {
            out.push(line);
        }
    }

    out
}
