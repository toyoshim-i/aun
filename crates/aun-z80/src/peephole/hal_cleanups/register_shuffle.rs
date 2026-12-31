//! Copies, zero tests and saves of 8-bit registers that a neighboring value makes redundant.

use super::callee_facts::{CalleeFacts, cross_fn_label_owners};
use super::index_cursor::demote_iy_cursor_to_hl;
use crate::lir::{AluOp8, Cond, FlagSet, LirInst, LirItem, LirLine, Op8, Reg8, Reg16, RegSet};
use crate::peephole::buffer::LineBuffer;
use crate::peephole::context::PeepholeFnContext;
use crate::peephole::index_copy::is_dead_at;
use crate::peephole::{RuleKind, is_private_ram_span};
use std::collections::{HashMap, HashSet};

/// One function of the chunk while the rules below edit it. Indices are line numbers of the chunk.
pub(super) struct FnBody<'a> {
    /// The chunk as it was before the edits: the liveness queries read this one.
    pub(super) lines: &'a [LirLine],
    pub(super) kinds: &'a [RuleKind],
    pub(super) label_pos: HashMap<&'a str, usize>,
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) fn_lines: Vec<LirLine>,
    pub(super) delete: HashSet<usize>,
}

impl FnBody<'_> {
    /// Next remaining instruction at or after `idx` in the same block.
    pub(super) fn next_in_bb(&self, mut idx: usize) -> Option<usize> {
        while idx < self.end {
            if self.delete.contains(&idx) {
                idx += 1;
                continue;
            }
            let line = &self.fn_lines[idx - self.start];
            if line.annotations.region.is_some() {
                return None;
            }
            match &line.item {
                LirItem::Blank | LirItem::Comment(_) => idx += 1,
                LirItem::Inst(_) => return Some(idx),
                _ => return None,
            }
        }
        None
    }
}

/// Runs the rules of this module and the `IY` cursor demotion on every function.
pub(super) fn simplify_register_shuffles(
    ctx: &PeepholeFnContext<'_>,
    facts: &CalleeFacts<'_>,
    fn_private_ranges: &HashMap<String, Vec<(u16, u16)>>,
) -> LineBuffer {
    let lines = ctx.lines;
    let label_owners = cross_fn_label_owners(lines, &ctx.fn_spans);
    let mut out = LineBuffer::with_capacity(lines.len());
    let mut cursor = 0usize;
    for (fi, &(start, end)) in ctx.fn_spans.iter().enumerate() {
        out.extend_from_slice(&lines[cursor..start]);
        cursor = end;
        let mut body = FnBody {
            lines,
            kinds: &ctx.kinds,
            label_pos: ctx.label_pos(start, end),
            start,
            end,
            fn_lines: lines[start..end].to_vec(),
            delete: HashSet::new(),
        };
        let priv_ranges: &[(u16, u16)] = match &ctx.kinds[start] {
            RuleKind::Label(lbl) => fn_private_ranges.get(lbl).map(Vec::as_slice).unwrap_or(&[]),
            _ => &[],
        };
        drop_zero_test_after_inc_dec(&mut body, facts);
        read_pair_copy_source(&mut body, facts);
        hoist_arg_load_above_a_chain(&mut body, ctx.uchiguri_base, priv_ranges);
        drop_redundant_af_save(&mut body, facts);
        let saved_hl_calls = demote_iy_cursor_to_hl(&mut body, facts, &label_owners, fi);

        for (offset, line) in body.fn_lines.into_iter().enumerate() {
            let abs = start + offset;
            if body.delete.contains(&abs) {
                continue;
            }
            if saved_hl_calls.contains(&abs) {
                out.push(LirLine::from(LirInst::Push(Reg16::HL)));
                out.push(line);
                out.push(LirLine::from(LirInst::Pop(Reg16::HL)));
            } else {
                out.push(line);
            }
        }
    }
    out.extend_from_slice(&lines[cursor..]);
    out
}

/// `inc/dec r; ld a, r; or a; jr/jp z|nz, L` -> `inc/dec r; jr/jp z|nz, L` (#714).
fn drop_zero_test_after_inc_dec(body: &mut FnBody<'_>, facts: &CalleeFacts<'_>) {
    let (start, end) = (body.start, body.end);
    for i in start..end {
        if body.delete.contains(&i) {
            continue;
        }
        let r = match &body.fn_lines[i - start].item {
            LirItem::Inst(LirInst::Inc8(Op8::Reg(r)) | LirInst::Dec8(Op8::Reg(r))) => *r,
            _ => continue,
        };
        let Some(i1) = body.next_in_bb(i + 1) else {
            continue;
        };
        let Some(i2) = body.next_in_bb(i1 + 1) else {
            continue;
        };
        let Some(i3) = body.next_in_bb(i2 + 1) else {
            continue;
        };
        let is_ld_or = matches!(
            &body.fn_lines[i1 - start].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r2),
            }) if *r2 == r
        ) && matches!(
            &body.fn_lines[i2 - start].item,
            LirItem::Inst(LirInst::Alu8 {
                op: AluOp8::Or,
                src: Op8::Reg(Reg8::A),
            })
        );
        if !is_ld_or {
            continue;
        }
        let tgt = match &body.fn_lines[i3 - start].item {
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
        let Some(&tgt_pos) = body.label_pos.get(tgt) else {
            continue;
        };
        if facts.is_dead(
            body.lines,
            body.kinds,
            end,
            &body.label_pos,
            i3,
            RegSet::r8(Reg8::A),
            FlagSet::NONE,
            false,
        ) && facts.is_dead(
            body.lines,
            body.kinds,
            end,
            &body.label_pos,
            i3 + 1,
            RegSet::NONE,
            FlagSet::ALL,
            false,
        ) && facts.is_dead(
            body.lines,
            body.kinds,
            end,
            &body.label_pos,
            tgt_pos,
            RegSet::NONE,
            FlagSet::ALL,
            false,
        ) {
            body.delete.insert(i1);
            body.delete.insert(i2);
        }
    }
}

/// `ld hi_dst, hi_src; ld lo_dst, lo_src; ld a, hi_dst` -> `ld lo_dst, lo_src; ld a, hi_src` when
/// `hi_dst` is dead (#714).
fn read_pair_copy_source(body: &mut FnBody<'_>, facts: &CalleeFacts<'_>) {
    let (start, end) = (body.start, body.end);
    for i in start..end {
        if body.delete.contains(&i) {
            continue;
        }
        let (hi_dst, hi_src) = match &body.fn_lines[i - start].item {
            LirItem::Inst(LirInst::Ld8 {
                dst,
                src: Op8::Reg(src),
            }) if *dst != Reg8::A && *dst != *src => (*dst, *src),
            _ => continue,
        };
        let Some(i1) = body.next_in_bb(i + 1) else {
            continue;
        };
        let Some(i2) = body.next_in_bb(i1 + 1) else {
            continue;
        };
        let ok_mid = matches!(
            &body.fn_lines[i1 - start].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: lo_dst,
                src: Op8::Reg(lo_src),
            }) if *lo_dst != hi_src && *lo_dst != hi_dst && *lo_src != hi_dst
        );
        let ok_end = matches!(
            &body.fn_lines[i2 - start].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            }) if *r == hi_dst
        );
        if ok_mid
            && ok_end
            && facts.is_dead(
                body.lines,
                body.kinds,
                end,
                &body.label_pos,
                i2 + 1,
                RegSet::r8(hi_dst),
                FlagSet::NONE,
                true,
            )
        {
            body.delete.insert(i);
            body.fn_lines[i2 - start] = LirLine::from(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(hi_src),
            });
        }
    }
}

/// Hoists `ld a, (addr); ld arg, a` above a chain that only computes `A`, which drops the
/// `ld tmp, a` / `ld a, tmp` around it (#714).
fn hoist_arg_load_above_a_chain(
    body: &mut FnBody<'_>,
    uchiguri_base: Option<u16>,
    priv_ranges: &[(u16, u16)],
) {
    let (start, end) = (body.start, body.end);
    for k0 in start..end {
        if body.delete.contains(&k0) {
            continue;
        }
        let tmp = match &body.fn_lines[k0 - start].item {
            LirItem::Inst(LirInst::Ld8 {
                dst,
                src: Op8::Reg(Reg8::A),
            }) if *dst != Reg8::A => *dst,
            _ => continue,
        };
        let Some(k1) = body.next_in_bb(k0 + 1) else {
            continue;
        };
        let Some(k2) = body.next_in_bb(k1 + 1) else {
            continue;
        };
        let Some(k3) = body.next_in_bb(k2 + 1) else {
            continue;
        };
        let LirItem::Inst(LirInst::LdMem8 {
            dst: Reg8::A,
            addr: ref mem_addr,
        }) = body.fn_lines[k1 - start].item
        else {
            continue;
        };
        if !is_private_ram_span(mem_addr, 1, uchiguri_base, priv_ranges, None) {
            continue;
        }
        let arg = match &body.fn_lines[k2 - start].item {
            LirItem::Inst(LirInst::Ld8 {
                dst,
                src: Op8::Reg(Reg8::A),
            }) if *dst != Reg8::A && *dst != tmp => *dst,
            _ => continue,
        };
        if !matches!(
            &body.fn_lines[k3 - start].item,
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(t),
            }) if *t == tmp
        ) || !is_dead_at(
            body.lines,
            body.kinds,
            end,
            &body.label_pos,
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
            if body.delete.contains(&scan) {
                continue;
            }
            if body.fn_lines[scan - start].annotations.region.is_some() {
                break;
            }
            match &body.fn_lines[scan - start].item {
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
        let ld_mem_line = body.fn_lines[k1 - start].clone();
        let ld_arg_line = body.fn_lines[k2 - start].clone();
        let saved_chain: Vec<LirLine> = chain_indices
            .iter()
            .map(|&idx| body.fn_lines[idx - start].clone())
            .collect();
        let mut slots = chain_indices;
        slots.push(k0);
        slots.push(k1);
        body.fn_lines[slots[0] - start] = ld_mem_line;
        body.fn_lines[slots[1] - start] = ld_arg_line;
        for (slot, line) in slots[2..].iter().zip(saved_chain) {
            body.fn_lines[*slot - start] = line;
        }
        body.delete.insert(k2);
        body.delete.insert(k3);
    }
}

/// Drops the save in `ld a, r; push af; ...; pop af; ld r, a` when `r` keeps its value (#714).
fn drop_redundant_af_save(body: &mut FnBody<'_>, facts: &CalleeFacts<'_>) {
    let (start, end) = (body.start, body.end);
    for i in start..end {
        if body.delete.contains(&i) {
            continue;
        }
        let saved_r = match &body.fn_lines[i - start].item {
            LirItem::Inst(LirInst::Ld8 {
                dst: Reg8::A,
                src: Op8::Reg(r),
            }) if *r != Reg8::A => *r,
            _ => continue,
        };
        let Some(i_push) = body.next_in_bb(i + 1) else {
            continue;
        };
        if !matches!(
            &body.fn_lines[i_push - start].item,
            LirItem::Inst(LirInst::Push(Reg16::AF))
        ) {
            continue;
        }
        let Some(after_push) = body.next_in_bb(i_push + 1) else {
            continue;
        };
        if !is_dead_at(
            body.lines,
            body.kinds,
            end,
            &body.label_pos,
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
            if body.delete.contains(&cur) {
                cur += 1;
                continue;
            }
            if body.fn_lines[cur - start].annotations.region.is_some() {
                clobbered = true;
                break;
            }
            match &body.fn_lines[cur - start].item {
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
                        let c = facts.clobbers_of(target);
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
        let Some(i_restore) = body.next_in_bb(i_pop + 1) else {
            continue;
        };
        if !matches!(
            &body.fn_lines[i_restore - start].item,
            LirItem::Inst(LirInst::Ld8 {
                dst,
                src: Op8::Reg(Reg8::A),
            }) if *dst == saved_r
        ) || !is_dead_at(
            body.lines,
            body.kinds,
            end,
            &body.label_pos,
            i_restore + 1,
            RegSet::r8(Reg8::A),
            FlagSet::ALL,
        ) {
            continue;
        }
        body.delete.insert(i);
        body.delete.insert(i_push);
        body.delete.insert(i_pop);
        body.delete.insert(i_restore);
        let mut prev_inst = None;
        let mut p = i_pop;
        while p > after_push {
            p -= 1;
            if !body.delete.contains(&p)
                && matches!(body.fn_lines[p - start].item, LirItem::Inst(_))
            {
                prev_inst = Some(p);
                break;
            }
        }
        if let Some(i_pre) = prev_inst
            && let Some(i_post) = body.next_in_bb(i_restore + 1)
            && let LirItem::Inst(LirInst::Ld8 {
                dst: tmp_e,
                src: Op8::Reg(Reg8::A),
            }) = body.fn_lines[i_pre - start].item
            && matches!(
                body.fn_lines[i_post - start].item,
                LirItem::Inst(LirInst::Ld8 {
                    dst: Reg8::A,
                    src: Op8::Reg(t2),
                }) if t2 == tmp_e
            )
            && is_dead_at(
                body.lines,
                body.kinds,
                end,
                &body.label_pos,
                i_post + 1,
                RegSet::r8(tmp_e),
                FlagSet::NONE,
            )
        {
            body.delete.insert(i_pre);
            body.delete.insert(i_post);
        }
    }
}
