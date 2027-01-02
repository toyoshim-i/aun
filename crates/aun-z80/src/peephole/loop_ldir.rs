//! Keeps the stepped row cursor of a single-block `djnz` + `ldir` row loop in `HL` across
//! iterations via `push hl / pop de / push hl ... pop hl`, eliminating per-row `__aun_ram`
//! spills for both the cursor and the `ldir` destination, and hoisting invariant `u8` row-width
//! loads into `C` (preserved by `push bc / pop bc`) (#689).

use super::buffer::LineBuffer;
use super::context::sym_overlaps_word;
use super::index_copy::{collect_fn_spans, is_dead_at};
use super::{RuleKind, rule_view};
use crate::lir::{
    AluOp8, Cond, ControlFlow, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet,
    SymExpr,
};
use std::collections::HashMap;

pub(super) fn keep_ldir_row_cursor_in_hl(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let uchiguri_base = super::detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let mut out = LineBuffer::with_capacity(lines.len());
    let hl_mask = RegSet::r16(Reg16::HL);
    let c_mask = RegSet::r8(Reg8::C);
    for (start, end) in fn_spans {
        let priv_ranges: &[(u16, u16)] = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[]),
            _ => &[],
        };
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
                    && super::is_private_ram_span(addr, 2, uchiguri_base, priv_ranges)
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
                    if !super::is_private_ram_span(m_tmp, 2, uchiguri_base, priv_ranges)
                        || *m_tmp == m_dp
                    {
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
                        && super::is_private_ram_span(dead_addr, 2, uchiguri_base, priv_ranges)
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
                    LirItem::Inst(LirInst::Ldi | LirInst::Ldir | LirInst::JpInd(Reg16::IY)) => true,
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
                if eff.is_reg_opaque()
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
                    && sym_overlaps_word(&lines[k], &m_dp)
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
                k != body_idxs[1] && k != de_load_abs && sym_overlaps_word(&lines[k], &m_tmp)
            });
            let dead_other = m_dead.as_ref().is_some_and(|md| {
                (start..end).any(|k| k != body_idxs[4] && sym_overlaps_word(&lines[k], md))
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
            out.push(LirLine::label(biased_lbl));
            i = i5 + 1;
            continue;
        }
        out.push(fn_lines[i].clone());
        i += 1;
    }
    out
}
