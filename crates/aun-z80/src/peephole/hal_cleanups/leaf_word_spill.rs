//! Private-RAM word spills in call-free leaf functions.

use crate::lir::{FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet, SymExpr};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::index_copy::{collect_fn_spans, is_dead_at};
use crate::peephole::{
    RuleKind, detect_uchiguri_base, is_private_ram_span, line_overlaps_ram_span, rule_view,
};
use std::collections::{HashMap, HashSet};

/// #748: Eliminate unnecessary `__aun_ram` word spills in call-free leaf functions
/// (such as `fetch_u8` and `clamp_i16`):
/// 1. `promote_leaf_ram_word_spill_to_bc`: keep a private RAM word slot in `BC` when `BC` is
///    unused after the entry store (even if `BC` was read/pushed before the store), folding
///    `ld de, (M); add hl, de` into `add hl, bc`.
/// 2. `fold_leaf_ptr_rmw_inc_without_reload`: eliminate `ld (M), hl; ...; ld hl, (M)` around
///    an in-place 16-bit pointer read-modify-write (`ld e,(hl); inc hl; ld d,(hl); ex de,hl;
///    [push hl;] inc/dec hl; ex de,hl; ld hl,(M); ld (hl),e; inc hl; ld (hl),d`), writing
///    `ld (hl), d; dec hl; ld (hl), e` directly from `HL = M + 1`.
/// 3. `promote_leaf_bc_param_spill_to_stack_and_bc`: in a call-free leaf function that spills
///    entry `BC` to private RAM (`ld (M), bc; ld b, h; ld c, l`) and reloads `M` after copying
///    `BC -> DE` at a join label, keep `BC` on the stack (`push bc` / `pop bc`) and use `DE`
///    for the copied value instead of `__aun_ram`.
pub(super) fn eliminate_leaf_ram_word_spills(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let out = fold_leaf_ptr_rmw_inc_without_reload(lines, fn_private_ranges);
    promote_leaf_bc_param_spill_to_stack_and_bc(&out, fn_private_ranges, no_bc_fns)
}

fn line_touches_word_slot(line: &LirLine, slot: &SymExpr, uchiguri_base: Option<u16>) -> bool {
    line_overlaps_ram_span(line, slot, 2, uchiguri_base)
}

fn is_call_free_leaf(lines: &[LirLine], start: usize, end: usize) -> bool {
    for line in &lines[(start + 1)..end] {
        if line.annotations.region.is_some() || matches!(rule_view(line), RuleKind::Directive) {
            return false;
        }
        match &line.item {
            LirItem::Inst(
                LirInst::Call { .. } | LirInst::JpInd(_) | LirInst::Reti | LirInst::Retn,
            ) => return false,
            LirItem::Inst(inst) if inst.effects().is_reg_opaque() => return false,
            _ => {}
        }
    }
    true
}

fn fold_leaf_ptr_rmw_inc_without_reload(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let hl_mask = RegSet::r16(Reg16::HL);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
        let priv_ranges: &[(u16, u16)] = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[]),
            _ => &[],
        };
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }

        let next_inst = |mut i: usize| -> Option<usize> {
            while i < end {
                if lines[i].annotations.region.is_some() {
                    return None;
                }
                match &lines[i].item {
                    LirItem::Blank | LirItem::Comment(_) => i += 1,
                    LirItem::Inst(_) => return Some(i),
                    _ => return None,
                }
            }
            None
        };

        // Match `ld (M), hl; ld e, (hl); inc hl; ld d, (hl); ex de, hl; [push hl;] (inc|dec hl)+;
        //        ex de, hl; ld hl, (M); ld (hl), e; inc hl; ld (hl), d` (with HL dead after).
        let mut matched: Option<(usize, usize, usize, usize, usize)> = None;
        for i0 in (start + 1)..end {
            let LirItem::Inst(LirInst::St16Mem {
                addr: ref slot,
                src: Reg16::HL,
            }) = lines[i0].item
            else {
                continue;
            };
            if !is_private_ram_span(slot, 2, uchiguri_base, priv_ranges, None) {
                continue;
            }
            let Some(i1) = next_inst(i0 + 1) else {
                continue;
            };
            let Some(i2) = next_inst(i1 + 1) else {
                continue;
            };
            let Some(i3) = next_inst(i2 + 1) else {
                continue;
            };
            let Some(i4) = next_inst(i3 + 1) else {
                continue;
            };
            let is_load_de = matches!(
                lines[i1].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::E,
                    src: Op8::HlInd
                })
            ) && matches!(
                lines[i2].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL))
            ) && matches!(
                lines[i3].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::D,
                    src: Op8::HlInd
                })
            ) && matches!(lines[i4].item, LirItem::Inst(LirInst::ExDeHl));
            if !is_load_de {
                continue;
            }
            let Some(mut cur) = next_inst(i4 + 1) else {
                continue;
            };
            if matches!(lines[cur].item, LirItem::Inst(LirInst::Push(Reg16::HL))) {
                let Some(nx) = next_inst(cur + 1) else {
                    continue;
                };
                cur = nx;
            }
            let mut inc_count = 0usize;
            while matches!(
                lines[cur].item,
                LirItem::Inst(LirInst::Inc16(Reg16::HL) | LirInst::Dec16(Reg16::HL))
            ) {
                inc_count += 1;
                let Some(nx) = next_inst(cur + 1) else {
                    break;
                };
                cur = nx;
            }
            if inc_count == 0 || !matches!(lines[cur].item, LirItem::Inst(LirInst::ExDeHl)) {
                continue;
            }
            let Some(i_reload) = next_inst(cur + 1) else {
                continue;
            };
            let Some(i_st_e) = next_inst(i_reload + 1) else {
                continue;
            };
            let Some(i_inc) = next_inst(i_st_e + 1) else {
                continue;
            };
            let Some(i_st_d) = next_inst(i_inc + 1) else {
                continue;
            };
            let is_store_de =
                matches!(
                    &lines[i_reload].item,
                    LirItem::Inst(LirInst::Ld16Mem {
                        dst: Reg16::HL,
                        addr
                    }) if addr == slot
                ) && matches!(
                    lines[i_st_e].item,
                    LirItem::Inst(LirInst::StHlInd8 {
                        src: Op8::Reg(Reg8::E)
                    })
                ) && matches!(lines[i_inc].item, LirItem::Inst(LirInst::Inc16(Reg16::HL)))
                    && matches!(
                        lines[i_st_d].item,
                        LirItem::Inst(LirInst::StHlInd8 {
                            src: Op8::Reg(Reg8::D)
                        })
                    );
            if !is_store_de {
                continue;
            }
            // Verify `slot` is touched nowhere else in the function and `HL` is dead after `i_st_d`.
            let slot_only_here = ((start + 1)..end).all(|k| {
                k == i0 || k == i_reload || !line_touches_word_slot(&lines[k], slot, uchiguri_base)
            });
            if slot_only_here
                && is_dead_at(
                    lines,
                    &kinds,
                    end,
                    &label_pos,
                    i_st_d + 1,
                    hl_mask,
                    FlagSet::NONE,
                )
            {
                matched = Some((i0, i_reload, i_st_e, i_inc, i_st_d));
                break;
            }
        }

        let Some((i0, i_reload, i_st_e, i_inc, i_st_d)) = matched else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };

        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if idx == i0 || idx == i_reload {
                continue;
            } else if idx == i_st_e {
                out.push(LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::D),
                }));
            } else if idx == i_inc {
                out.push(LirLine::from(LirInst::Dec16(Reg16::HL)));
            } else if idx == i_st_d {
                out.push(LirLine::from(LirInst::StHlInd8 {
                    src: Op8::Reg(Reg8::E),
                }));
            } else {
                out.push(line.clone());
            }
        }
    }

    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}

fn promote_leaf_bc_param_spill_to_stack_and_bc(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
) -> LineBuffer {
    let uchiguri_base = detect_uchiguri_base(lines);
    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let bc_mask = RegSet::r16(Reg16::BC);
    let de_mask = RegSet::r16(Reg16::DE);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (start, end) in fn_spans {
        let priv_ranges: &[(u16, u16)] = match &kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[]),
            _ => &[],
        };
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let fn_name = match &lines[start].item {
            LirItem::Label(lbl) => lbl.as_str(),
            _ => "",
        };
        if no_bc_fns.contains(fn_name) || !is_call_free_leaf(lines, start, end) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        // Require zero existing Push/Pop in the function so stack depth is identically 0.
        let has_stack_op = ((start + 1)..end).any(|k| {
            matches!(
                lines[k].item,
                LirItem::Inst(LirInst::Push(_) | LirInst::Pop(_))
            )
        });
        if has_stack_op {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let next_inst = |mut i: usize| -> Option<usize> {
            while i < end {
                match &lines[i].item {
                    LirItem::Blank | LirItem::Comment(_) => i += 1,
                    LirItem::Inst(_) => return Some(i),
                    _ => return None,
                }
            }
            None
        };

        // Entry block must start with `ld (M), bc` where `M` is private RAM.
        let Some(entry_st) = next_inst(start + 1) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let LirItem::Inst(LirInst::St16Mem {
            addr: ref slot,
            src: Reg16::BC,
        }) = lines[entry_st].item
        else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        if !is_private_ram_span(slot, 2, uchiguri_base, priv_ranges, None) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Collect all other touches of `slot` — all must be `ld hl, (slot)`.
        let mut slot_reads: Vec<usize> = Vec::new();
        let mut bad_slot = false;
        for (k, lk) in lines.iter().enumerate().take(end).skip(start + 1) {
            if k == entry_st || !line_touches_word_slot(lk, slot, uchiguri_base) {
                continue;
            }
            if matches!(
                &lk.item,
                LirItem::Inst(LirInst::Ld16Mem {
                    dst: Reg16::HL,
                    addr
                }) if addr == slot
            ) {
                slot_reads.push(k);
            } else {
                bad_slot = true;
                break;
            }
        }
        if bad_slot || slot_reads.is_empty() {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Find the first `slot_read` (`join_ld`) immediately followed by `ld d, b; ld e, c`
        // (copying `BC` into `DE` so `BC` can be popped and restored to `M`).
        let join_ld = slot_reads[0];
        let Some(i_db) = next_inst(join_ld + 1) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let Some(i_ec) = next_inst(i_db + 1) else {
            out.extend_from_slice(&lines[start..end]);
            continue;
        };
        let is_copy_bc_to_de = matches!(
            lines[i_db].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::D,
                src: Op8::Reg(Reg8::B)
            })
        ) && matches!(
            lines[i_ec].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::E,
                src: Op8::Reg(Reg8::C)
            })
        );
        if !is_copy_bc_to_de {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // Build CFG reachability over basic-block start indices to classify `post_join`
        // (reachable from `i_ec`) vs `pre_join` (reachable from `entry_st` without passing `join_ld`).
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx);
            }
        }
        let mut reachable_pre: HashSet<usize> = HashSet::new();
        let mut work = vec![entry_st + 1];
        let mut cfg_ok = true;
        while let Some(mut cur) = work.pop() {
            while cur < end {
                if cur == join_ld || !reachable_pre.insert(cur) {
                    break;
                }
                if let LirItem::Inst(inst) = &lines[cur].item {
                    match inst {
                        LirInst::Ret(None) => break,
                        LirInst::Ret(Some(_)) => {
                            cfg_ok = false;
                            break;
                        }
                        LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work.push(tp);
                            break;
                        }
                        LirInst::Jp {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Jr {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Djnz(target) => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work.push(tp);
                        }
                        _ => {}
                    }
                }
                cur += 1;
            }
        }
        let mut reachable_post: HashSet<usize> = HashSet::new();
        let mut work_post = vec![i_ec + 1];
        while let Some(mut cur) = work_post.pop() {
            while cur < end {
                if !reachable_post.insert(cur) {
                    break;
                }
                if cur == join_ld || cur <= entry_st {
                    cfg_ok = false;
                    break;
                }
                if let LirItem::Inst(inst) = &lines[cur].item {
                    match inst {
                        LirInst::Ret(None) => break,
                        LirInst::Ret(Some(_)) => {
                            cfg_ok = false;
                            break;
                        }
                        LirInst::Jp { cond: None, target } | LirInst::Jr { cond: None, target } => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work_post.push(tp);
                            break;
                        }
                        LirInst::Jp {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Jr {
                            cond: Some(_),
                            target,
                        }
                        | LirInst::Djnz(target) => {
                            let Some(&tp) = label_pos.get(target.as_str()) else {
                                cfg_ok = false;
                                break;
                            };
                            work_post.push(tp);
                        }
                        _ => {}
                    }
                }
                cur += 1;
            }
        }

        // Pre-join and post-join must be disjoint (so stack depth is unambiguous at every PC).
        if !cfg_ok || reachable_pre.iter().any(|k| reachable_post.contains(k)) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }
        // Every other `slot_read` must be in `reachable_post`.
        if !slot_reads[1..].iter().all(|k| reachable_post.contains(k)) {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        // In `reachable_post`: `DE` must not be written, `BC` must not be written, and any read
        // of `BC` must be `ld h, b; ld l, c; ret` (rewritable to `ex de, hl; ret`).
        let mut post_sorted: Vec<usize> = reachable_post.iter().copied().collect();
        post_sorted.sort_unstable();
        let mut bc_ret_rewrites: HashMap<usize, usize> = HashMap::new();
        let mut post_ok = true;
        for k in post_sorted {
            if let LirItem::Inst(inst) = &lines[k].item {
                let eff = inst.effects();
                if eff.writes.intersects(de_mask | bc_mask) {
                    post_ok = false;
                    break;
                }
                if eff.reads.intersects(bc_mask) {
                    if matches!(
                        inst,
                        LirInst::Ld8 {
                            dst: Reg8::H,
                            src: Op8::Reg(Reg8::B)
                        }
                    ) && let Some(k1) = next_inst(k + 1)
                        && matches!(
                            lines[k1].item,
                            LirItem::Inst(LirInst::Ld8 {
                                dst: Reg8::L,
                                src: Op8::Reg(Reg8::C)
                            })
                        )
                        && let Some(k2) = next_inst(k1 + 1)
                        && matches!(lines[k2].item, LirItem::Inst(LirInst::Ret(None)))
                    {
                        bc_ret_rewrites.insert(k, k1);
                    } else if bc_ret_rewrites.values().any(|&v| v == k) {
                        // Second half (`ld l, c`) of a matched pair.
                    } else {
                        post_ok = false;
                        break;
                    }
                }
            }
        }
        if !post_ok {
            out.extend_from_slice(&lines[start..end]);
            continue;
        }

        let extra_reads: HashSet<usize> = slot_reads[1..].iter().copied().collect();
        let skip_lc: HashSet<usize> = bc_ret_rewrites.values().copied().collect();
        for (idx, line) in lines.iter().enumerate().take(end).skip(start) {
            if idx == entry_st {
                out.push(LirLine::from(LirInst::Push(Reg16::BC)));
            } else if idx == join_ld {
                // Defer `pop bc; ld h, b; ld l, c` until after `ld d, b; ld e, c`.
                continue;
            } else if idx == i_ec {
                out.push(line.clone());
                out.push(LirLine::from(LirInst::Pop(Reg16::BC)));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }));
            } else if extra_reads.contains(&idx) {
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::H,
                    src: Op8::Reg(Reg8::B),
                }));
                out.push(LirLine::from(LirInst::Ld8 {
                    dst: Reg8::L,
                    src: Op8::Reg(Reg8::C),
                }));
            } else if bc_ret_rewrites.contains_key(&idx) {
                out.push(LirLine::from(LirInst::ExDeHl));
            } else if skip_lc.contains(&idx) {
                continue;
            } else if reachable_pre.contains(&idx)
                && matches!(line.item, LirItem::Inst(LirInst::Ret(None)))
            {
                out.push(LirLine::from(LirInst::Pop(Reg16::BC)));
                out.push(line.clone());
            } else {
                out.push(line.clone());
            }
        }
    }

    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    out
}
