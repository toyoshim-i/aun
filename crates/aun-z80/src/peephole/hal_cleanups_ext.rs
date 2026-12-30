//! Extended HAL / I/O peephole cleanups (#714):
//! 1. `inc/dec r; ld a, r; or a; jr/jp z|nz, L` -> `inc/dec r; jr/jp z|nz, L`.
//! 2. `ld hi_dst, hi_src; ld lo_dst, lo_src; ld a, hi_dst` (dead `hi_dst`) -> `ld lo_dst, lo_src; ld a, hi_src`.
//! 3. Hoist `ld a, (addr); ld arg, a` before a pure `A`-computing chain to drop `ld tmp, a` / `ld a, tmp`.
//! 4. Strip redundant `ld a, r; push af; ...; pop af; ld r, a` saves when `r` is preserved across the BB span.
//! 5. Demote `push hl; pop iy` cursor (`ld 0(iy), r` / `ld r, 0(iy)` / `inc/dec iy`) to `HL` when
//!    `HL` is unused and preserved by all callees in the tail region, and drop unused `push/pop iy`.

use std::collections::{HashMap, HashSet};

use super::RuleKind;
use super::buffer::LineBuffer;
use super::context::{
    PeepholeFnContext, all_gpr_mask, compute_fn_kills_a_on_entry, compute_fn_no_hl_input,
    compute_fn_no_mem_write, compute_lir_fn_clobbers,
};
use super::hal_cleanups::rewrite_inst_unit_to_hl;
use super::index_copy::{is_dead_at, known_runtime_call_abi};
use crate::lir::{
    AluOp8, Cond, FlagSet, IndexReg, LirInst, LirItem, LirLine, LirRegion, Op8, Reg8, Reg16,
    RegSet, SymExpr,
};

/// Local CFG deadness check for #714 Sub-passes 1 & 2, aware that:
/// - Unconditional `call` ignores flags and kills `A` when the callee kills `A` on entry.
/// - `djnz` reads/writes only `B` (never flags or `A`).
/// - Unannotated `ret` in Aun Z80 ABI can return `A`/`DE`/`HL` (never `B`/`C` or flags).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_dead_714(
    lines: &[LirLine],
    kinds: &[RuleKind],
    end: usize,
    label_pos: &HashMap<&str, usize>,
    fn_kills_a: &HashSet<&str>,
    from_idx: usize,
    reg_mask: RegSet,
    flag_mask: FlagSet,
    deleting_write: bool,
) -> bool {
    super::liveness::is_dead_at_with_summary(
        lines,
        kinds,
        end,
        label_pos,
        from_idx,
        reg_mask,
        flag_mask,
        deleting_write,
        super::liveness::CalleeLiveness {
            fn_clobbers: None,
            fn_kills_a: Some(fn_kills_a),
            fn_no_hl_input: None,
            fn_entry_dead_mask: None,
        },
    )
}

pub(super) fn cleanup_hal_714_patterns(
    lines: &[LirLine],
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
    no_bc_fns: &HashSet<String>,
    size_mode: bool,
) -> LineBuffer {
    let ctx = PeepholeFnContext::build(lines);
    let uchiguri_base = ctx.uchiguri_base;
    let kinds = &ctx.kinds;
    let fn_spans = &ctx.fn_spans;
    let mut fn_clobbers = compute_lir_fn_clobbers(lines, kinds, fn_spans);
    let mut fn_kills_a = compute_fn_kills_a_on_entry(lines, fn_spans);
    let mut fn_no_hl_input = compute_fn_no_hl_input(lines, fn_spans);
    let mut fn_no_mem_write = compute_fn_no_mem_write(lines, kinds, fn_spans, fn_private_ranges);
    if let Some(ref ms) = ctx.module_summaries {
        for (k, &v) in &ms.fn_clobbers {
            fn_clobbers.entry(k.as_str()).or_insert(v);
        }
        for k in &ms.fn_kills_a {
            fn_kills_a.insert(k.as_str());
        }
        for k in &ms.fn_no_hl_input {
            fn_no_hl_input.insert(k.as_str());
        }
        for k in &ms.fn_no_mem_write {
            fn_no_mem_write.insert(k.as_str());
        }
    }
    let all_regs = all_gpr_mask();

    let mut external_targets: HashMap<&str, usize> = HashMap::new();
    for (fi, &(s, e)) in fn_spans.iter().enumerate() {
        for line in &lines[s..e] {
            if let LirItem::Inst(
                LirInst::Jp { target, .. } | LirInst::Jr { target, .. } | LirInst::Djnz(target),
            ) = &line.item
            {
                let entry = external_targets.entry(target.as_str()).or_insert(fi);
                if *entry != fi {
                    *entry = usize::MAX;
                }
            }
        }
    }

    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;

    for (fi, &(start, end)) in fn_spans.iter().enumerate() {
        while cursor < start {
            out.push(lines[cursor].clone());
            cursor += 1;
        }
        cursor = end;

        let label_pos = ctx.label_pos(start, end);

        let mut fn_lines: Vec<LirLine> = lines[start..end].to_vec();
        let mut delete: HashSet<usize> = HashSet::new();

        let next_in_bb = |mut idx: usize, del: &HashSet<usize>, fl: &[LirLine]| -> Option<usize> {
            while idx < end {
                if del.contains(&idx) {
                    idx += 1;
                    continue;
                }
                if fl[idx - start].annotations.region.is_some() {
                    return None;
                }
                match &fl[idx - start].item {
                    LirItem::Blank | LirItem::Comment(_) => idx += 1,
                    LirItem::Inst(_) => return Some(idx),
                    _ => return None,
                }
            }
            None
        };

        // Sub-pass 1: `inc/dec r; ld a, r; or a; jr/jp z|nz, L` -> `inc/dec r; jr/jp z|nz, L`.
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let r = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Inc8(Op8::Reg(r)) | LirInst::Dec8(Op8::Reg(r))) => *r,
                _ => continue,
            };
            let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i3) = next_in_bb(i2 + 1, &delete, &fn_lines) else {
                continue;
            };
            let is_ld_or = matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r2),
                }) if *r2 == r
            ) && matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::A),
                })
            );
            if !is_ld_or {
                continue;
            }
            let tgt = match &fn_lines[i3 - start].item {
                LirItem::Inst(
                    LirInst::Jr {
                        cond: Some(Cond::Z | Cond::NZ),
                        target,
                    }
                    | LirInst::Jp {
                        cond: Some(Cond::Z | Cond::NZ),
                        target,
                    },
                ) => target.as_str(),
                _ => continue,
            };
            let Some(&tgt_pos) = label_pos.get(tgt) else {
                continue;
            };
            if is_dead_714(
                lines,
                kinds,
                end,
                &label_pos,
                &fn_kills_a,
                i3,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
                false,
            ) && is_dead_714(
                lines,
                kinds,
                end,
                &label_pos,
                &fn_kills_a,
                i3 + 1,
                RegSet::NONE,
                FlagSet::ALL,
                false,
            ) && is_dead_714(
                lines,
                kinds,
                end,
                &label_pos,
                &fn_kills_a,
                tgt_pos,
                RegSet::NONE,
                FlagSet::ALL,
                false,
            ) {
                delete.insert(i1);
                delete.insert(i2);
            }
        }

        // Sub-pass 2: `ld hi_dst, hi_src; ld lo_dst, lo_src; ld a, hi_dst` (dead `hi_dst`).
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let (hi_dst, hi_src) = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(src),
                }) if *dst != Reg8::A && *dst != *src => (*dst, *src),
                _ => continue,
            };
            let Some(i1) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(i2) = next_in_bb(i1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let ok_mid = matches!(
                &fn_lines[i1 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: lo_dst,
                    src: Op8::Reg(lo_src),
                }) if *lo_dst != hi_src && *lo_dst != hi_dst && *lo_src != hi_dst
            );
            let ok_end = matches!(
                &fn_lines[i2 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r),
                }) if *r == hi_dst
            );
            if ok_mid
                && ok_end
                && is_dead_714(
                    lines,
                    kinds,
                    end,
                    &label_pos,
                    &fn_kills_a,
                    i2 + 1,
                    RegSet::r8(hi_dst),
                    FlagSet::NONE,
                    true,
                )
            {
                delete.insert(i);
                fn_lines[i2 - start] = LirLine::from(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(hi_src),
                });
            }
        }

        // Sub-pass 3: hoist `ld a, (addr); ld arg, a` before a pure `A`-computing chain.
        for k0 in start..end {
            if delete.contains(&k0) {
                continue;
            }
            let tmp = match &fn_lines[k0 - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(Reg8::A),
                }) if *dst != Reg8::A => *dst,
                _ => continue,
            };
            let Some(k1) = next_in_bb(k0 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(k2) = next_in_bb(k1 + 1, &delete, &fn_lines) else {
                continue;
            };
            let Some(k3) = next_in_bb(k2 + 1, &delete, &fn_lines) else {
                continue;
            };
            let LirItem::Inst(LirInst::LdMem8 {
                dst: Reg8::A,
                addr: ref mem_addr,
            }) = fn_lines[k1 - start].item
            else {
                continue;
            };
            let priv_ranges: &[(u16, u16)] = match &kinds[start] {
                RuleKind::Label(lbl) => {
                    fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[])
                }
                _ => &[],
            };
            if !super::is_private_ram_span(mem_addr, 1, uchiguri_base, priv_ranges, None) {
                continue;
            }
            let arg = match &fn_lines[k2 - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(Reg8::A),
                }) if *dst != Reg8::A && *dst != tmp => *dst,
                _ => continue,
            };
            if !matches!(
                &fn_lines[k3 - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(t),
                }) if *t == tmp
            ) || !is_dead_at(
                lines,
                kinds,
                end,
                &label_pos,
                k3 + 1,
                RegSet::r8(tmp),
                FlagSet::NONE,
            ) {
                continue;
            }
            let mut chain_indices: Vec<usize> = Vec::new();
            let mut scan = k0;
            let mut found_head = false;
            while scan > start {
                scan -= 1;
                if delete.contains(&scan) {
                    continue;
                }
                if fn_lines[scan - start].annotations.region.is_some() {
                    break;
                }
                match &fn_lines[scan - start].item {
                    LirItem::Blank | LirItem::Comment(_) => continue,
                    LirItem::Inst(inst) => match inst {
                        LirInst::Alu8 {
                            op: AluOp8::And | AluOp8::Or | AluOp8::Xor | AluOp8::Add | AluOp8::Sub,
                            src: Op8::Imm(_),
                        }
                        | LirInst::Alu8 {
                            op: AluOp8::Add,
                            src: Op8::Reg(Reg8::A),
                        }
                        | LirInst::Rrca
                        | LirInst::Rlca
                        | LirInst::Rra
                        | LirInst::Rla
                        | LirInst::Cpl => chain_indices.push(scan),
                        LirInst::Ld8 {
                            dst: Reg8::A,
                            src: src_op,
                        } => {
                            let src_ok = match src_op {
                                Op8::Reg(r) => *r != Reg8::A && *r != arg,
                                Op8::Indexed(_, _) => true,
                                Op8::HlInd => arg != Reg8::H && arg != Reg8::L,
                                _ => false,
                            };
                            if src_ok {
                                chain_indices.push(scan);
                                found_head = true;
                            }
                            break;
                        }
                        _ => break,
                    },
                    _ => break,
                }
            }
            if !found_head {
                continue;
            }
            chain_indices.reverse();
            let ld_mem_line = fn_lines[k1 - start].clone();
            let ld_arg_line = fn_lines[k2 - start].clone();
            let saved_chain: Vec<LirLine> = chain_indices
                .iter()
                .map(|&idx| fn_lines[idx - start].clone())
                .collect();
            let mut slots = chain_indices;
            slots.push(k0);
            slots.push(k1);
            fn_lines[slots[0] - start] = ld_mem_line;
            fn_lines[slots[1] - start] = ld_arg_line;
            for (slot, line) in slots[2..].iter().zip(saved_chain) {
                fn_lines[*slot - start] = line;
            }
            delete.insert(k2);
            delete.insert(k3);
        }

        // Sub-pass 4: strip redundant `ld a, r; push af; ...; pop af; ld r, a`.
        for i in start..end {
            if delete.contains(&i) {
                continue;
            }
            let saved_r = match &fn_lines[i - start].item {
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(r),
                }) if *r != Reg8::A => *r,
                _ => continue,
            };
            let Some(i_push) = next_in_bb(i + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i_push - start].item,
                LirItem::Inst(LirInst::Push(Reg16::AF))
            ) {
                continue;
            }
            let Some(after_push) = next_in_bb(i_push + 1, &delete, &fn_lines) else {
                continue;
            };
            if !is_dead_at(
                lines,
                kinds,
                end,
                &label_pos,
                after_push,
                RegSet::r8(Reg8::A),
                FlagSet::NONE,
            ) {
                continue;
            }
            let saved_mask = RegSet::r8(saved_r);
            let mut depth = 1i32;
            let mut cur = after_push;
            let mut matched_pop = None;
            let mut clobbered = false;
            while cur < end {
                if delete.contains(&cur) {
                    cur += 1;
                    continue;
                }
                if fn_lines[cur - start].annotations.region.is_some() {
                    clobbered = true;
                    break;
                }
                match &fn_lines[cur - start].item {
                    LirItem::Blank | LirItem::Comment(_) => {
                        cur += 1;
                        continue;
                    }
                    LirItem::Inst(inst) => match inst {
                        LirInst::Push(_) => depth += 1,
                        LirInst::Pop(rr) => {
                            depth -= 1;
                            if depth == 0 {
                                if *rr == Reg16::AF {
                                    matched_pop = Some(cur);
                                }
                                break;
                            }
                            if RegSet::r16(*rr).intersects(saved_mask) {
                                clobbered = true;
                                break;
                            }
                        }
                        LirInst::Call { target, .. } => {
                            let c = known_runtime_call_abi(target)
                                .map(|(_, cl)| cl)
                                .or_else(|| fn_clobbers.get(target.as_str()).copied())
                                .unwrap_or(all_regs);
                            if c.intersects(saved_mask) {
                                clobbered = true;
                                break;
                            }
                        }
                        LirInst::Jp { .. }
                        | LirInst::Jr { .. }
                        | LirInst::Djnz(_)
                        | LirInst::JpInd(_)
                        | LirInst::Ret(_)
                        | LirInst::Reti
                        | LirInst::Retn
                        | LirInst::ExAf
                        | LirInst::Exx => {
                            clobbered = true;
                            break;
                        }
                        _ => {
                            let eff = inst.effects();
                            if eff.is_reg_opaque() || eff.writes.intersects(saved_mask) {
                                clobbered = true;
                                break;
                            }
                        }
                    },
                    _ => {
                        clobbered = true;
                        break;
                    }
                }
                cur += 1;
            }
            let Some(i_pop) = (!clobbered).then_some(matched_pop).flatten() else {
                continue;
            };
            let Some(i_restore) = next_in_bb(i_pop + 1, &delete, &fn_lines) else {
                continue;
            };
            if !matches!(
                &fn_lines[i_restore - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst,
                    src: Op8::Reg(Reg8::A),
                }) if *dst == saved_r
            ) || !is_dead_at(
                lines,
                kinds,
                end,
                &label_pos,
                i_restore + 1,
                RegSet::r8(Reg8::A),
                FlagSet::ALL,
            ) {
                continue;
            }
            delete.insert(i);
            delete.insert(i_push);
            delete.insert(i_pop);
            delete.insert(i_restore);
            let mut prev_inst = None;
            let mut p = i_pop;
            while p > after_push {
                p -= 1;
                if !delete.contains(&p) && matches!(fn_lines[p - start].item, LirItem::Inst(_)) {
                    prev_inst = Some(p);
                    break;
                }
            }
            if let Some(i_pre) = prev_inst
                && let Some(i_post) = next_in_bb(i_restore + 1, &delete, &fn_lines)
                && let LirItem::Inst(LirInst::Ld8 {
                    dst: tmp_e,
                    src: Op8::Reg(Reg8::A),
                }) = fn_lines[i_pre - start].item
                && matches!(
                    fn_lines[i_post - start].item,
                    LirItem::Inst(LirInst::Ld8 {
                        dst: Reg8::A,
                        src: Op8::Reg(t2),
                    }) if t2 == tmp_e
                )
                && is_dead_at(
                    lines,
                    kinds,
                    end,
                    &label_pos,
                    i_post + 1,
                    RegSet::r8(tmp_e),
                    FlagSet::NONE,
                )
            {
                delete.insert(i_pre);
                delete.insert(i_post);
            }
        }

        // Sub-pass 5: demote `push hl; pop iy` cursor to `HL` when `HL` is unused and preserved.
        let hl_mask = RegSet::r16(Reg16::HL);
        let iy_mask = RegSet::r16(Reg16::IY);
        let mut init_pair: Option<(usize, usize)> = None;
        let mut multiple_iy_init = false;
        for idx in start..end {
            if delete.contains(&idx) {
                continue;
            }
            if matches!(
                fn_lines[idx - start].item,
                LirItem::Inst(LirInst::Push(Reg16::HL))
            ) && let Some(next_i) = next_in_bb(idx + 1, &delete, &fn_lines)
                && matches!(
                    fn_lines[next_i - start].item,
                    LirItem::Inst(LirInst::Pop(Reg16::IY))
                )
            {
                if init_pair.is_some() {
                    multiple_iy_init = true;
                } else {
                    init_pair = Some((idx, next_i));
                }
            }
        }
        if !multiple_iy_init && let Some((p_hl, p_iy)) = init_pair {
            let mut can_demote = true;
            let mut push_iy_positions: Vec<usize> = Vec::new();
            let mut pop_iy_positions: Vec<usize> = Vec::new();
            for idx in start..p_hl {
                if delete.contains(&idx) {
                    continue;
                }
                if fn_lines[idx - start].annotations.region.is_some() {
                    can_demote = false;
                    break;
                }
                if let LirItem::Inst(inst) = &fn_lines[idx - start].item {
                    if matches!(inst, LirInst::Push(Reg16::IY)) {
                        push_iy_positions.push(idx);
                    } else if inst.effects().reads.intersects(iy_mask)
                        || inst.effects().writes.intersects(iy_mask)
                    {
                        can_demote = false;
                        break;
                    }
                    if let LirInst::Jp { target, .. }
                    | LirInst::Jr { target, .. }
                    | LirInst::Djnz(target) = inst
                        && let Some(&tp) = label_pos.get(target.as_str())
                        && tp > p_hl
                    {
                        can_demote = false;
                        break;
                    }
                }
            }
            let mut rewrites: Vec<(usize, LirInst)> = Vec::new();
            let mut clobbering_calls: HashSet<usize> = HashSet::new();
            let mut has_call = false;
            if can_demote {
                for idx in (p_iy + 1)..end {
                    if delete.contains(&idx) {
                        continue;
                    }
                    if fn_lines[idx - start].annotations.region.is_some() {
                        can_demote = false;
                        break;
                    }
                    if let LirItem::Inst(inst) = &fn_lines[idx - start].item {
                        match inst {
                            LirInst::Pop(Reg16::IY) => pop_iy_positions.push(idx),
                            LirInst::Push(Reg16::IY) | LirInst::JpInd(_) => {
                                can_demote = false;
                                break;
                            }
                            LirInst::Call { cond, target } => {
                                has_call = true;
                                let c = known_runtime_call_abi(target)
                                    .map(|(_, cl)| cl)
                                    .or_else(|| fn_clobbers.get(target.as_str()).copied())
                                    .unwrap_or(all_regs);
                                if c.intersects(hl_mask) {
                                    // #742 C4: wrap HL-clobbering calls that do not take HL as
                                    // input with `push hl; call; pop hl` when strictly smaller.
                                    if cond.is_none() && fn_no_hl_input.contains(target.as_str()) {
                                        clobbering_calls.insert(idx);
                                    } else {
                                        can_demote = false;
                                        break;
                                    }
                                }
                            }
                            LirInst::Jp { target, .. }
                            | LirInst::Jr { target, .. }
                            | LirInst::Djnz(target) => {
                                if label_pos.get(target.as_str()).is_none_or(|&tp| tp <= p_iy) {
                                    can_demote = false;
                                    break;
                                }
                            }
                            _ => {
                                let eff = inst.effects();
                                if eff.reads.intersects(hl_mask) || eff.writes.intersects(hl_mask) {
                                    can_demote = false;
                                    break;
                                }
                                if eff.reads.intersects(iy_mask) || eff.writes.intersects(iy_mask) {
                                    if let Some(rw) = rewrite_inst_unit_to_hl(inst, IndexReg::IY) {
                                        rewrites.push((idx, rw));
                                    } else {
                                        can_demote = false;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            let has_external_label = (start..end).any(|idx| {
                matches!(&fn_lines[idx - start].item, LirItem::Label(lbl)
                    if idx > start
                        && external_targets
                            .get(lbl.as_str())
                            .is_some_and(|&owner| owner != fi))
            });
            let can_strip_iy_save =
                !has_external_label && push_iy_positions.len() == 1 && !pop_iy_positions.is_empty();
            let wrap_profitable = if clobbering_calls.is_empty() {
                true
            } else if !can_strip_iy_save {
                false
            } else {
                let rewrite_savings: usize = rewrites
                    .iter()
                    .map(|(_, rw)| match rw {
                        LirInst::Inc16(_) | LirInst::Dec16(_) => 1,
                        _ => 2,
                    })
                    .sum();
                let total_savings = 3 + 2 + 2 * pop_iy_positions.len() + rewrite_savings;
                total_savings > 2 * clobbering_calls.len()
            };
            let mut wrapped_calls: HashSet<usize> = HashSet::new();
            if can_demote && has_call && !rewrites.is_empty() && wrap_profitable {
                delete.insert(p_hl);
                delete.insert(p_iy);
                for (idx, rw) in rewrites {
                    fn_lines[idx - start] = LirLine::from(rw);
                }
                wrapped_calls = clobbering_calls;
                if can_strip_iy_save {
                    delete.insert(push_iy_positions[0]);
                    for p in pop_iy_positions {
                        delete.insert(p);
                    }
                }
            }

            for (offset, line) in fn_lines.into_iter().enumerate() {
                let abs = start + offset;
                if !delete.contains(&abs) {
                    if wrapped_calls.contains(&abs) {
                        out.push(LirLine::from(LirInst::Push(Reg16::HL)));
                        out.push(line);
                        out.push(LirLine::from(LirInst::Pop(Reg16::HL)));
                    } else {
                        out.push(line);
                    }
                }
            }
            continue;
        }

        for (offset, line) in fn_lines.into_iter().enumerate() {
            if !delete.contains(&(start + offset)) {
                out.push(line);
            }
        }
    }
    while cursor < lines.len() {
        out.push(lines[cursor].clone());
        cursor += 1;
    }
    let feat = super::context::ChunkFeatures::scan(&out);
    if feat.has_index_reg {
        out = super::hal_cleanups_742::demote_sequential_ix_reads_to_hl(
            &out,
            size_mode,
            &fn_clobbers,
            &fn_no_hl_input,
        );
    }
    if feat.has_backedge && !fn_private_ranges.is_empty() {
        out = super::hal_cleanups_742::hoist_invariant_ram_byte_in_call_loop(
            &out,
            fn_private_ranges,
            no_bc_fns,
            &fn_clobbers,
            &fn_kills_a,
            &fn_no_hl_input,
            &fn_no_mem_write,
        );
        if super::context::ChunkFeatures::scan(&out).has_index_reg {
            out = super::hal_cleanups_742::keep_outer_loop_idx_cursor_via_push_pop(
                &out,
                fn_private_ranges,
                &fn_clobbers,
                &fn_kills_a,
                &fn_no_hl_input,
                &fn_no_mem_write,
            );
        }
    }
    if !fn_private_ranges.is_empty() {
        out = super::hal_cleanups_742::eliminate_leaf_ram_word_spills(
            &out,
            fn_private_ranges,
            no_bc_fns,
        );
    }
    out
}

/// Issue #721: sinks a redundant `ld (M), hl` store after a zero-guarded `u16` decrement
/// (`ld hl, (M); ld a, h; or l; jr/jp z, L; <pure non-branching arm>; L: ld (M), hl`)
/// above `L:` so the saturated zero path skips the no-op store and `optimize_cfg` can fold
/// `jr z, L; ...; L: ret` into `ret z`.
pub(super) fn sink_sat16_store_above_zero_join(lines: &[LirLine]) -> (LineBuffer, bool) {
    if !lines.iter().any(|l| {
        matches!(
            l.item,
            LirItem::Inst(LirInst::St16Mem { src: Reg16::HL, .. })
        )
    }) {
        return (lines.to_vec().into(), false);
    }
    // Count all references to every label across the module so we only sink past a label
    // targeted exclusively by the zero-check branch.
    let mut label_refs: HashMap<&str, usize> = HashMap::new();
    for line in lines {
        if let LirItem::Inst(
            LirInst::Jp { target, .. }
            | LirInst::Jr { target, .. }
            | LirInst::Djnz(target)
            | LirInst::Call { target, .. },
        ) = &line.item
        {
            *label_refs.entry(target.as_str()).or_default() += 1;
        }
    }

    let n = lines.len();
    let mut out_lines: Vec<LirLine> = lines.to_vec();
    let mut changed = false;
    let mut in_guarded = false;

    let next_code = |mut idx: usize, buf: &[LirLine]| -> Option<usize> {
        while idx < n {
            if buf[idx].annotations.region.is_some() {
                return None;
            }
            match &buf[idx].item {
                LirItem::Blank | LirItem::Comment(_) => idx += 1,
                LirItem::Inst(_) => return Some(idx),
                _ => return None,
            }
        }
        None
    };

    let mut i = 0usize;
    while i < n {
        match out_lines[i].annotations.region {
            Some(LirRegion::VolatileBegin | LirRegion::AsmBegin) => {
                in_guarded = true;
                i += 1;
                continue;
            }
            Some(LirRegion::VolatileEnd | LirRegion::AsmEnd) => {
                in_guarded = false;
                i += 1;
                continue;
            }
            _ => {}
        }
        if in_guarded {
            i += 1;
            continue;
        }
        let LirItem::Inst(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: ref load_addr,
        }) = out_lines[i].item
        else {
            i += 1;
            continue;
        };
        let load_addr = load_addr.clone();
        let Some(i1) = next_code(i + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let Some(i2) = next_code(i1 + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let Some(i3) = next_code(i2 + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let is_hl_zero_test = matches!(
            (&out_lines[i1].item, &out_lines[i2].item),
            (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::H),
                }),
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::L),
                })
            ) | (
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(Reg8::L),
                }),
                LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Or,
                    src: Op8::Reg(Reg8::H),
                })
            )
        );
        if !is_hl_zero_test {
            i += 1;
            continue;
        }
        let target_lbl = match &out_lines[i3].item {
            LirItem::Inst(
                LirInst::Jr {
                    cond: Some(Cond::Z),
                    target,
                }
                | LirInst::Jp {
                    cond: Some(Cond::Z),
                    target,
                },
            ) => target.clone(),
            _ => {
                i += 1;
                continue;
            }
        };
        if label_refs.get(target_lbl.as_str()).copied() != Some(1) {
            i += 1;
            continue;
        }
        // Scan the non-zero arm until `target_lbl:`, ensuring no branches/calls/guarded regions.
        let mut scan = i3 + 1;
        let mut lbl_idx = None;
        while scan < n {
            if out_lines[scan].annotations.region.is_some() {
                break;
            }
            match &out_lines[scan].item {
                LirItem::Blank | LirItem::Comment(_) => {
                    scan += 1;
                }
                LirItem::Label(lbl) if *lbl == target_lbl => {
                    lbl_idx = Some(scan);
                    break;
                }
                LirItem::Inst(inst) => {
                    if matches!(
                        inst,
                        LirInst::Call { .. }
                            | LirInst::Jp { .. }
                            | LirInst::Jr { .. }
                            | LirInst::Djnz(_)
                            | LirInst::JpInd(_)
                            | LirInst::Ret(_)
                            | LirInst::Reti
                            | LirInst::Retn
                            | LirInst::Halt
                            | LirInst::Exx
                            | LirInst::ExAf
                    ) || inst.effects().is_reg_opaque()
                    {
                        break;
                    }
                    scan += 1;
                }
                _ => break,
            }
        }
        let Some(i_lbl) = lbl_idx else {
            i += 1;
            continue;
        };
        let Some(i_st) = next_code(i_lbl + 1, &out_lines) else {
            i += 1;
            continue;
        };
        let is_matching_store = matches!(
            &out_lines[i_st].item,
            LirItem::Inst(LirInst::St16Mem {
                addr,
                src: Reg16::HL,
            }) if *addr == load_addr
        );
        if !is_matching_store {
            i += 1;
            continue;
        }
        // Move `ld (M), hl` immediately before `target_lbl:`.
        let store_line = out_lines.remove(i_st);
        out_lines.insert(i_lbl, store_line);
        changed = true;
        i = i_st + 1;
    }

    (LineBuffer::from(out_lines), changed)
}

/// Returns `true` if `m_s` is a private `__aun_ram` word slot initialized once before `hdr_abs`
/// to the zero-extended value of `u8` slot `m_w` (e.g. `let ss: u16 = w as u16;` after
/// `#[specialize(is_restore)]`), and never modified inside/after the loop (#859).
#[allow(clippy::too_many_arguments)]
pub(super) fn is_ldir_stride_slot_eq_u8_w(
    kinds: &[RuleKind],
    start: usize,
    end: usize,
    hdr_abs: usize,
    be_abs: usize,
    m_s: &SymExpr,
    m_w: &SymExpr,
    m_src: &SymExpr,
    m_dst: &SymExpr,
    uchiguri_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
) -> bool {
    if !super::is_private_ram_span(m_s, 2, uchiguri_base, priv_ranges, None)
        || m_s == m_src
        || m_s == m_dst
    {
        return false;
    }
    let overlaps_word_addr = |addr: &SymExpr| -> bool {
        if addr == m_s {
            return true;
        }
        if let (SymExpr::SymOffset(s1, o1), SymExpr::SymOffset(s2, o2)) = (addr, m_s) {
            s1 == s2 && (*o1 == *o2 || *o1 == o2.wrapping_add(1))
        } else {
            false
        }
    };

    let mut store_pos: Option<usize> = None;
    for (idx, k) in kinds.iter().enumerate().take(end).skip(start) {
        if let RuleKind::Inst {
            inst: LirInst::St16Mem { addr, src },
            ..
        } = k
            && addr == m_s
        {
            if store_pos.is_some()
                || idx >= hdr_abs
                || !matches!(src, Reg16::HL | Reg16::DE | Reg16::BC)
            {
                return false;
            }
            store_pos = Some(idx);
        } else if idx >= hdr_abs
            && idx <= be_abs
            && let RuleKind::Inst {
                inst: LirInst::StMem8 { addr, .. },
                ..
            } = k
            && overlaps_word_addr(addr)
        {
            return false;
        }
    }
    let Some(st_idx) = store_pos else {
        return false;
    };
    let RuleKind::Inst {
        inst: LirInst::St16Mem { src: st_reg, .. },
        ..
    } = &kinds[st_idx]
    else {
        return false;
    };
    let (hi_r, lo_r) = match st_reg {
        Reg16::HL => (Reg8::H, Reg8::L),
        Reg16::DE => (Reg8::D, Reg8::E),
        Reg16::BC => (Reg8::B, Reg8::C),
        _ => return false,
    };

    // Helper: if `lbl` has a single incoming branch edge in `start..hdr_abs` and no fallthrough
    // from the immediately preceding instruction, return that branch instruction index.
    let single_branch_pred = |lbl_idx: usize, lbl: &str| -> Option<usize> {
        let mut p = lbl_idx;
        let mut has_fallthrough = true;
        while p > start {
            p -= 1;
            match &kinds[p] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Inst { inst, .. } => {
                    has_fallthrough = !matches!(
                        inst,
                        LirInst::Ret(None)
                            | LirInst::Jr { cond: None, .. }
                            | LirInst::Jp { cond: None, .. }
                    );
                    break;
                }
                _ => break,
            }
        }
        if has_fallthrough {
            return None;
        }
        let mut pred: Option<usize> = None;
        for (idx, k) in kinds.iter().enumerate().take(hdr_abs).skip(start) {
            if let RuleKind::Inst {
                inst:
                    LirInst::Jr { target, .. } | LirInst::Jp { target, .. } | LirInst::Djnz(target),
                ..
            } = k
                && target == lbl
            {
                if pred.is_some() {
                    return None;
                }
                pred = Some(idx);
            }
        }
        pred
    };

    // Scan backwards from `st_idx`, stepping across at most one single-predecessor branch label,
    // to verify `hi_r == 0` and `lo_r` came from `(m_w)` (either loaded from or stored to `m_w`).
    let mut hi_zero = false;
    let mut lo_from: Option<Reg8> = None;
    let mut q = st_idx;
    let mut steps = 0usize;
    while q > start && steps < 24 {
        q -= 1;
        steps += 1;
        match &kinds[q] {
            RuleKind::EmptyOrComment => continue,
            RuleKind::Directive => break,
            RuleKind::Label(lbl) => {
                if let Some(pred) = single_branch_pred(q, lbl) {
                    q = pred;
                    continue;
                }
                break;
            }
            RuleKind::Inst { inst, .. } => {
                if !hi_zero
                    && matches!(
                        inst,
                        LirInst::Ld8 {
                            dst,
                            src: Op8::Imm(0),
                        } if *dst == hi_r
                    )
                {
                    hi_zero = true;
                    continue;
                }
                if lo_from.is_none()
                    && let LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(r),
                    } = inst
                    && *dst == lo_r
                {
                    lo_from = Some(*r);
                    continue;
                }
                if let Some(lr) = lo_from {
                    if matches!(inst, LirInst::LdMem8 { dst, addr } if *dst == lr && addr == m_w)
                        || matches!(inst, LirInst::StMem8 { addr, src } if *src == lr && addr == m_w)
                    {
                        return hi_zero;
                    }
                    // `or a` / `and a` tests flags without changing `A`.
                    if lr == Reg8::A
                        && matches!(
                            inst,
                            LirInst::Alu8 {
                                op: AluOp8::Or | AluOp8::And,
                                src: Op8::Reg(Reg8::A),
                            }
                        )
                    {
                        continue;
                    }
                    if let LirInst::Ld8 {
                        dst,
                        src: Op8::Reg(r2),
                    } = inst
                        && *dst == lr
                    {
                        lo_from = Some(*r2);
                        continue;
                    }
                }
                if (!hi_zero && inst.effects().writes.contains(RegSet::r8(hi_r)))
                    || lo_from.is_some_and(|r| inst.effects().writes.contains(RegSet::r8(r)))
                {
                    break;
                }
            }
        }
    }
    false
}

/// Emits the preheader calculation of `k - (m_w)` into `adj_slot`, plus initial `HL = (m_src)`
/// and `DE = (m_dst)` loads for `keep_2d_ldir_ptrs_in_hl_de` (#859).
pub(super) fn emit_ldir_hoisted_const_adj_preheader(
    pre: &mut Vec<LirLine>,
    k: u16,
    adj_slot: &SymExpr,
    m_w: &SymExpr,
    m_src: &SymExpr,
    m_dst: &SymExpr,
    save_m_src: bool,
) {
    let k_lo = (k & 0xFF) as u8;
    let k_hi = (k >> 8) as u8;
    if save_m_src {
        pre.push(LirLine::from(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: m_src.clone(),
        }));
        pre.push(LirLine::from(LirInst::Push(Reg16::HL)));
    }
    pre.push(LirLine::from(LirInst::LdMem8 {
        dst: Reg8::A,
        addr: m_w.clone(),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(Reg8::A),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Imm(k_lo),
    }));
    pre.push(LirLine::from(LirInst::Alu8 {
        op: AluOp8::Sub,
        src: Op8::Reg(Reg8::L),
    }));
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::L,
        src: Op8::Reg(Reg8::A),
    }));
    if k_hi == 0 {
        pre.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Reg(Reg8::A),
        }));
    } else {
        pre.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(k_hi),
        }));
        pre.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Imm(0),
        }));
    }
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::H,
        src: Op8::Reg(Reg8::A),
    }));
    pre.push(LirLine::from(LirInst::St16Mem {
        addr: adj_slot.clone(),
        src: Reg16::HL,
    }));
    if save_m_src {
        pre.push(LirLine::from(LirInst::Pop(Reg16::HL)));
    } else {
        pre.push(LirLine::from(LirInst::Ld16Mem {
            dst: Reg16::HL,
            addr: m_src.clone(),
        }));
    }
    pre.push(LirLine::from(LirInst::Ld16Mem {
        dst: Reg16::DE,
        addr: m_dst.clone(),
    }));
}

/// #873: Returns `true` when `k - (m_w)` is guaranteed to fit in unsigned `0..=255`
/// (so `B = 0` after `ldir` and `ld c, a; add hl, bc` is exact without a 16-bit RAM load).
pub(super) fn u8_adj_fits_in_byte(pre_lines: &[LirLine], m_w: &SymExpr, k: u16) -> bool {
    if k == 255 || k == 256 {
        return true;
    }
    if k == 0 || k > 256 {
        return false;
    }
    let is_nc_exit = |item: &LirItem| {
        matches!(
            item,
            LirItem::Inst(
                LirInst::Ret(Some(Cond::NC))
                    | LirInst::Jp {
                        cond: Some(Cond::NC),
                        ..
                    }
                    | LirInst::Jr {
                        cond: Some(Cond::NC),
                        ..
                    },
            )
        )
    };
    let has_cp_nc_within = |start: usize| -> bool {
        // Allow up to 3 non-clobbering instructions (e.g. `or a; ret z`) before `cp <lim>; ret/jp/jr nc`.
        let lim_idx = (start + 4).min(pre_lines.len());
        for j in start..lim_idx {
            if j + 1 < pre_lines.len()
                && let LirItem::Inst(LirInst::Alu8 {
                    op: AluOp8::Cp,
                    src: Op8::Imm(lim),
                }) = pre_lines[j].item
                && u16::from(lim) <= k + 1
                && is_nc_exit(&pre_lines[j + 1].item)
            {
                return true;
            }
            if !matches!(
                pre_lines[j].item,
                LirItem::Inst(
                    LirInst::Alu8 {
                        op: AluOp8::Or,
                        src: Op8::Reg(Reg8::A),
                    } | LirInst::Ret(_)
                        | LirInst::Jp { .. }
                        | LirInst::Jr { .. }
                        | LirInst::StMem8 { .. }
                ) | LirItem::Label(_)
            ) {
                break;
            }
        }
        false
    };
    // Scan straight-line guards/masks on `m_w` in `pre_lines` and ensure `m_w` is not
    // overwritten afterwards. Also track a register `bounded_reg` proven `<= k` before
    // being stored to `m_w`.
    let mut proved = false;
    let mut bounded_regs: u8 = 0; // bitmask of Reg8 proven <= k
    let reg_bit = |r: Reg8| -> u8 {
        match r {
            Reg8::A => 1 << 0,
            Reg8::B => 1 << 1,
            Reg8::C => 1 << 2,
            Reg8::D => 1 << 3,
            Reg8::E => 1 << 4,
            Reg8::H => 1 << 5,
            Reg8::L => 1 << 6,
        }
    };
    for (i, line) in pre_lines.iter().enumerate() {
        match &line.item {
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(src_r),
            }) => {
                if has_cp_nc_within(i + 1) {
                    bounded_regs |= reg_bit(*src_r) | reg_bit(Reg8::A);
                } else if (bounded_regs & reg_bit(*src_r)) != 0 {
                    bounded_regs |= reg_bit(Reg8::A);
                } else {
                    bounded_regs &= !reg_bit(Reg8::A);
                }
            }
            LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::And,
                src: Op8::Imm(mask),
            }) => {
                if u16::from(*mask) <= k {
                    bounded_regs |= reg_bit(Reg8::A);
                } else {
                    bounded_regs &= !reg_bit(Reg8::A);
                }
            }
            LirItem::Inst(LirInst::StMem8 { addr, .. }) if addr == m_w => {
                proved = (bounded_regs & reg_bit(Reg8::A)) != 0 || has_cp_nc_within(i + 1);
            }
            LirItem::Inst(LirInst::LdMem8 { dst: Reg8::A, addr }) if addr == m_w => {
                if has_cp_nc_within(i + 1) {
                    proved = true;
                    bounded_regs |= reg_bit(Reg8::A);
                } else if proved {
                    bounded_regs |= reg_bit(Reg8::A);
                } else {
                    bounded_regs &= !reg_bit(Reg8::A);
                }
            }
            _ => {}
        }
    }
    proved
}

/// #873: Preheader setup when `k - (m_w)` fits in `u8` and `C` already holds `(m_w)`:
/// computes `A = (k & 0xFF) - C`, then loads `HL = (m_src)` and `DE = (m_dst)`.
pub(super) fn emit_ldir_hoisted_u8_adj_preheader(
    pre: &mut Vec<LirLine>,
    k: u16,
    m_src: &SymExpr,
    m_dst: &SymExpr,
) {
    pre.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Imm((k & 0xFF) as u8),
    }));
    pre.push(LirLine::from(LirInst::Alu8 {
        op: AluOp8::Sub,
        src: Op8::Reg(Reg8::C),
    }));
    pre.push(LirLine::from(LirInst::Ld16Mem {
        dst: Reg16::HL,
        addr: m_src.clone(),
    }));
    pre.push(LirLine::from(LirInst::Ld16Mem {
        dst: Reg16::DE,
        addr: m_dst.clone(),
    }));
}

/// Inline fallback for adding `k - (m_w)` to `HL` when no hoisted slot or `A` reg is used.
pub(super) fn emit_ldir_const_adj_inline(buf: &mut Vec<LirLine>, k: u16, m_w: &SymExpr) {
    let k_lo = (k & 0xFF) as u8;
    let k_hi = (k >> 8) as u8;
    buf.push(LirLine::from(LirInst::LdMem8 {
        dst: Reg8::A,
        addr: m_w.clone(),
    }));
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::C,
        src: Op8::Reg(Reg8::A),
    }));
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::A,
        src: Op8::Imm(k_lo),
    }));
    buf.push(LirLine::from(LirInst::Alu8 {
        op: AluOp8::Sub,
        src: Op8::Reg(Reg8::C),
    }));
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::C,
        src: Op8::Reg(Reg8::A),
    }));
    if k_hi == 0 {
        buf.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Reg(Reg8::A),
        }));
    } else {
        buf.push(LirLine::from(LirInst::Ld8 {
            dst: Reg8::A,
            src: Op8::Imm(k_hi),
        }));
        buf.push(LirLine::from(LirInst::Alu8 {
            op: AluOp8::Sbc,
            src: Op8::Imm(0),
        }));
    }
    buf.push(LirLine::from(LirInst::Ld8 {
        dst: Reg8::B,
        src: Op8::Reg(Reg8::A),
    }));
    buf.push(LirLine::from(LirInst::Add16 {
        dst: Reg16::HL,
        src: Reg16::BC,
    }));
}
