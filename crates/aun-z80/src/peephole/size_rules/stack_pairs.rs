//! Adjacent `push`/`pop` pairs.

use crate::lir::{
    ControlFlow, FlagSet, InstEffects, LirInst, LirItem, LirLine, Reg16, RegSet, StackEffect,
};
use crate::peephole::buffer::LineBuffer;

/// #560: coalesces consecutive `pop rr; <middle>; push rr` save/restore boundaries
/// across back-to-back calls in the same basic block.
///
/// Removing both `pop rr` and `push rr` keeps the previously pushed value of `rr` on top of the
/// stack across `<middle>` without restoring it into `rr` yet. This is sound when:
/// 1. `<middle>` never reads or writes `rr`, never transfers control, never observes `SP` directly,
///    and keeps `SP` balanced (`sp_depth >= 0` throughout and `0` at `push rr`); and
/// 2. Every sub-register of `rr` is dead immediately after `push rr` (overwritten before any read,
///    with `call` instructions checked against their `@uses=` annotation).
pub(in crate::peephole) fn coalesce_pop_push_pairs(buf: &LineBuffer) -> (LineBuffer, bool) {
    let mut lines: Vec<LirLine> = buf.to_vec();
    let mut any_changed = false;

    for _ in 0..8 {
        let n = lines.len();
        let mut deleted = vec![false; n];
        let mut pass_changed = false;
        let mut i = 0usize;
        while i < n {
            if deleted[i] || lines[i].inline_asm || lines[i].annotations.barrier {
                i += 1;
                continue;
            }
            // Eliminate adjacent no-op `push rr; pop rr` pairs (e.g. `push af; pop af` left behind
            // after dead-store elimination removes an intervening instruction, #597).
            if lines[i].annotations.region.is_none()
                && let LirItem::Inst(LirInst::Push(r_push)) = lines[i].item
            {
                let mut j = i + 1;
                while j < n {
                    if deleted[j] {
                        j += 1;
                        continue;
                    }
                    if lines[j].inline_asm
                        || lines[j].annotations.barrier
                        || lines[j].annotations.region.is_some()
                    {
                        break;
                    }
                    match lines[j].item {
                        LirItem::Comment(_) | LirItem::Blank => {
                            j += 1;
                        }
                        LirItem::Inst(LirInst::Pop(r_pop)) if r_pop == r_push => {
                            deleted[i] = true;
                            deleted[j] = true;
                            pass_changed = true;
                            any_changed = true;
                            break;
                        }
                        _ => break,
                    }
                }
                if deleted[i] {
                    i += 1;
                    continue;
                }
            }
            let reg = match lines[i].item {
                LirItem::Inst(LirInst::Pop(
                    r @ (Reg16::BC | Reg16::DE | Reg16::HL | Reg16::AF),
                )) => r,
                _ => {
                    i += 1;
                    continue;
                }
            };
            if let Some(push) = restored_twice(&lines, &deleted, i, reg) {
                deleted[push] = true;
                deleted[i] = true;
                pass_changed = true;
                any_changed = true;
                i += 1;
                continue;
            }
            let reg_bits = RegSet::r16(reg);
            let sp_bits = RegSet::r16(Reg16::SP);
            let reads_popped_flags =
                |eff: &InstEffects| reg == Reg16::AF && eff.flags_read != FlagSet::NONE;

            let mut sp_depth: i32 = 0;
            let mut matched_push: Option<usize> = None;
            for (k, line) in lines.iter().enumerate().skip(i + 1) {
                if deleted[k] {
                    continue;
                }
                if line.inline_asm || line.annotations.barrier || line.annotations.region.is_some()
                {
                    break;
                }
                match &line.item {
                    LirItem::Comment(_) | LirItem::Blank => continue,
                    LirItem::Inst(inst) => {
                        if matches!(inst, LirInst::Push(r2) if *r2 == reg) && sp_depth == 0 {
                            matched_push = Some(k);
                            break;
                        }
                        let eff = inst.effects();
                        if eff.is_reg_opaque() || eff.flow != ControlFlow::Next {
                            break;
                        }
                        if eff.reads.intersects(reg_bits)
                            || eff.writes.intersects(reg_bits)
                            || reads_popped_flags(&eff)
                        {
                            break;
                        }
                        if matches!(inst, LirInst::ExSpHl | LirInst::ExSpIndex(_)) {
                            break;
                        }
                        match inst {
                            LirInst::Push(_) => {
                                sp_depth += 2;
                            }
                            LirInst::Pop(_) => {
                                if sp_depth < 2 {
                                    break;
                                }
                                sp_depth -= 2;
                            }
                            _ => {
                                if eff.stack != StackEffect::Adjust(0)
                                    || eff.reads.intersects(sp_bits)
                                    || eff.writes.intersects(sp_bits)
                                {
                                    break;
                                }
                            }
                        }
                    }
                    _ => break,
                }
            }

            if let Some(push_idx) = matched_push {
                // Verify every sub-register of `reg` is overwritten before being read after `push_idx`.
                let mut need = reg_bits;
                let mut dead = false;
                for (m, line) in lines.iter().enumerate().skip(push_idx + 1) {
                    if deleted[m] {
                        continue;
                    }
                    if line.inline_asm
                        || line.annotations.barrier
                        || line.annotations.region.is_some()
                    {
                        break;
                    }
                    match &line.item {
                        LirItem::Comment(_) | LirItem::Blank => continue,
                        LirItem::Inst(LirInst::Call { target, cond: None }) => {
                            if line.annotations.stack_args
                                || crate::peephole::liveness::is_stack_arg_runtime_helper(target)
                            {
                                break;
                            }
                            let Some(uses) = &line.annotations.uses else {
                                break;
                            };
                            let mut call_reads = RegSet::NONE;
                            for &r8 in uses {
                                call_reads |= RegSet::r8(r8);
                            }
                            if call_reads.intersects(need) {
                                break;
                            }
                        }
                        LirItem::Inst(inst) => {
                            let eff = inst.effects();
                            if eff.is_reg_opaque() || eff.flow != ControlFlow::Next {
                                break;
                            }
                            if eff.reads.intersects(need) || reads_popped_flags(&eff) {
                                break;
                            }
                            need = need.without(eff.writes);
                            if need == RegSet::NONE {
                                dead = true;
                                break;
                            }
                        }
                        _ => break,
                    }
                }
                if dead {
                    deleted[i] = true;
                    deleted[push_idx] = true;
                    pass_changed = true;
                    i = push_idx + 1;
                    continue;
                }
            }
            i += 1;
        }

        if !pass_changed {
            break;
        }
        any_changed = true;
        lines = lines
            .into_iter()
            .enumerate()
            .filter_map(|(idx, line)| (!deleted[idx]).then_some(line))
            .collect();
    }

    (LineBuffer::from(lines), any_changed)
}

/// For `push rr; <call>; pop rr; ..; pop rr`, the push that belongs to the first `pop rr` at `pop`.
/// When nothing reads `rr` before the second one, neither instruction does anything.
fn restored_twice(lines: &[LirLine], deleted: &[bool], pop: usize, reg: Reg16) -> Option<usize> {
    let plain =
        |l: &LirLine| !l.inline_asm && !l.annotations.barrier && l.annotations.region.is_none();
    let reg_bits = RegSet::r16(reg);
    let overwritten = (pop + 1..lines.len())
        .filter(|&k| !deleted[k])
        .find_map(|k| match &lines[k].item {
            LirItem::Comment(_) | LirItem::Blank => None,
            LirItem::Inst(LirInst::Pop(r)) if plain(&lines[k]) && *r == reg => Some(true),
            LirItem::Inst(inst) if plain(&lines[k]) => {
                let eff = inst.effects();
                let reads = eff.is_reg_opaque()
                    || eff.flow != ControlFlow::Next
                    || eff.reads.intersects(reg_bits)
                    || (reg == Reg16::AF && eff.flags_read != FlagSet::NONE);
                reads.then_some(false)
            }
            _ => Some(false),
        });
    if overwritten != Some(true) {
        return None;
    }
    let sp_bits = RegSet::r16(Reg16::SP);
    let mut depth = 0usize;
    for k in (0..pop).rev().filter(|&k| !deleted[k]) {
        if !plain(&lines[k]) {
            return None;
        }
        match &lines[k].item {
            LirItem::Comment(_) | LirItem::Blank => {}
            LirItem::Inst(LirInst::Pop(_)) => depth += 1,
            LirItem::Inst(LirInst::Push(r)) if depth == 0 => return (*r == reg).then_some(k),
            LirItem::Inst(LirInst::Push(_)) => depth -= 1,
            LirItem::Inst(LirInst::Call { target, cond: None })
                if !lines[k].annotations.stack_args
                    && !crate::peephole::liveness::is_stack_arg_runtime_helper(target) => {}
            LirItem::Inst(inst) => {
                let eff = inst.effects();
                if eff.is_reg_opaque()
                    || eff.flow != ControlFlow::Next
                    || eff.stack != StackEffect::Adjust(0)
                    || eff.reads.intersects(sp_bits)
                    || eff.writes.intersects(sp_bits)
                {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}
