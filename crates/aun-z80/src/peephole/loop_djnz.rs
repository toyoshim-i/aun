//! Shared post-`ldir` helpers, whole-function `IX -> HL` demotion, and `out (c)` port-reload folding.

use std::collections::HashMap;

use super::buffer::LineBuffer;
use super::index_copy::collect_fn_spans;
use super::{RuleKind, rule_view};
use crate::lir::{ControlFlow, LirInst, LirLine, Reg8, Reg16, RegSet};

/// #863: Whole-function demotion of displacement-0 `IX` cursors to `HL`.
///
/// When every in-function `IX` access is `(ix + 0)` / `inc ix` / `dec ix` / `add ix, r16`
/// initialized via `push hl; pop ix`, `ld ix, imm`, or `ld ix, (addr)`, and `HL` never
/// interferes with `IX`'s live ranges (nor is a live `HL` clobbered by any `IX` update),
/// demotes all `IX` operations in the function to `HL` and strips the unused `push ix`/`pop ix`
/// prologue/epilogue. Handles multi-loop functions (e.g. `fill` followed by `trail` sharing a
/// cursor) that single-loop demotion cannot transform one loop at a time.
pub(super) fn demote_whole_fn_disp0_ix_to_hl(lines: &[LirLine]) -> LineBuffer {
    use super::context::is_non_volatile_barrier;
    use super::hal_cleanups::strip_unused_index_save_restore;
    use super::loop_hl::rewrite_ix_loop_inst;

    let kinds: Vec<RuleKind> = lines.iter().map(rule_view).collect();
    let fn_spans = collect_fn_spans(lines, &kinds);
    let hl_mask = RegSet::r16(Reg16::HL);
    let ix_mask = RegSet::r16(Reg16::IX);
    let mut out = LineBuffer::with_capacity(lines.len());

    for (start, end) in fn_spans {
        let len = end - start;
        let mut label_pos: HashMap<&str, usize> = HashMap::new();
        for (idx, kind) in kinds.iter().enumerate().take(end).skip(start) {
            if let RuleKind::Label(lbl) = kind {
                label_pos.insert(lbl.as_str(), idx - start);
            }
        }

        // Classify every line in `start..end` for IX usage.
        #[derive(Clone)]
        enum IxAction {
            ProloguePush,
            EpiloguePop,
            PushHlOfInit,
            PopIxOfInit,
            Rewrite { new_inst: LirInst, writes_ix: bool },
        }

        let mut actions: Vec<Option<IxAction>> = vec![None; len];
        let mut saw_disp0 = false;
        let mut saw_init = false;
        let mut fn_ok = true;

        // Helper: find previous non-empty index within `start..end` (relative to `start`).
        let prev_code = |from: usize| -> Option<usize> {
            let mut q = from;
            while q > 0 {
                q -= 1;
                if matches!(kinds[start + q], RuleKind::EmptyOrComment) {
                    if is_non_volatile_barrier(&lines[start + q]) {
                        return None;
                    }
                    continue;
                }
                if is_non_volatile_barrier(&lines[start + q]) || lines[start + q].inline_asm {
                    return None;
                }
                return matches!(kinds[start + q], RuleKind::Inst { .. }).then_some(q);
            }
            None
        };
        let next_code = |from: usize| -> Option<usize> {
            let mut q = from + 1;
            while q < len {
                if matches!(kinds[start + q], RuleKind::EmptyOrComment) {
                    if is_non_volatile_barrier(&lines[start + q]) {
                        return None;
                    }
                    q += 1;
                    continue;
                }
                if is_non_volatile_barrier(&lines[start + q]) || lines[start + q].inline_asm {
                    return None;
                }
                return matches!(kinds[start + q], RuleKind::Inst { .. }).then_some(q);
            }
            None
        };

        // Mark prologue `push ix` (must appear right after the function entry label, before
        // any non-push instruction or internal branch target label).
        let mut seen_entry_label = matches!(kinds[start], RuleKind::Label(_));
        let mut seen_non_prologue = false;
        for rel in 1..len {
            let idx = start + rel;
            if is_non_volatile_barrier(&lines[idx]) || lines[idx].inline_asm {
                seen_non_prologue = true;
                continue;
            }
            match &kinds[idx] {
                RuleKind::EmptyOrComment => continue,
                RuleKind::Label(_) => {
                    if !seen_entry_label {
                        seen_entry_label = true;
                    } else {
                        seen_non_prologue = true;
                    }
                    continue;
                }
                RuleKind::Directive => {
                    if seen_entry_label {
                        seen_non_prologue = true;
                    }
                    continue;
                }
                RuleKind::Inst { inst, .. } => {
                    let eff = inst.effects();
                    if !seen_non_prologue && matches!(inst, LirInst::Push(Reg16::IX)) {
                        actions[rel] = Some(IxAction::ProloguePush);
                        continue;
                    }
                    if !matches!(inst, LirInst::Push(Reg16::IY)) {
                        seen_non_prologue = true;
                    }
                    if !eff.reads.intersects(ix_mask) && !eff.writes.intersects(ix_mask) {
                        continue;
                    }
                    if matches!(inst, LirInst::Pop(Reg16::IX)) {
                        // Case 1: `push hl; pop ix` init.
                        if let Some(prev_r) = prev_code(rel)
                            && actions[prev_r].is_none()
                            && matches!(
                                kinds[start + prev_r],
                                RuleKind::Inst {
                                    inst: LirInst::Push(Reg16::HL),
                                    ..
                                }
                            )
                        {
                            actions[prev_r] = Some(IxAction::PushHlOfInit);
                            actions[rel] = Some(IxAction::PopIxOfInit);
                            saw_init = true;
                            continue;
                        }
                        // Case 2: epilogue `pop ix; [pop iy]; [ei]; ret` or
                        // `pop ix; [pop iy]; jp <tail>` (e.g. `jp __aun_bank_exit_*`, #870).
                        let mut nxt = next_code(rel);
                        if let Some(nr) = nxt
                            && matches!(
                                kinds[start + nr],
                                RuleKind::Inst {
                                    inst: LirInst::Pop(Reg16::IY),
                                    ..
                                }
                            )
                        {
                            nxt = next_code(nr);
                        }
                        if let Some(nr) = nxt
                            && matches!(
                                kinds[start + nr],
                                RuleKind::Inst {
                                    inst: LirInst::Ei,
                                    ..
                                }
                            )
                        {
                            nxt = next_code(nr);
                        }
                        if let Some(nr) = nxt
                            && matches!(
                                kinds[start + nr],
                                RuleKind::Inst {
                                    inst: LirInst::Ret(None) | LirInst::Jp { cond: None, .. },
                                    ..
                                }
                            )
                        {
                            actions[rel] = Some(IxAction::EpiloguePop);
                            continue;
                        }
                        fn_ok = false;
                        break;
                    }
                    if let LirInst::Ld16Imm {
                        dst: Reg16::IX,
                        val,
                    } = inst
                    {
                        actions[rel] = Some(IxAction::Rewrite {
                            new_inst: LirInst::Ld16Imm {
                                dst: Reg16::HL,
                                val: val.clone(),
                            },
                            writes_ix: true,
                        });
                        saw_init = true;
                        continue;
                    }
                    if let LirInst::Ld16Mem {
                        dst: Reg16::IX,
                        addr,
                    } = inst
                    {
                        actions[rel] = Some(IxAction::Rewrite {
                            new_inst: LirInst::Ld16Mem {
                                dst: Reg16::HL,
                                addr: addr.clone(),
                            },
                            writes_ix: true,
                        });
                        saw_init = true;
                        continue;
                    }
                    if let Some((new_inst, disp_opt)) = rewrite_ix_loop_inst(inst)
                        && matches!(disp_opt, None | Some(0))
                    {
                        if disp_opt == Some(0) {
                            saw_disp0 = true;
                        }
                        actions[rel] = Some(IxAction::Rewrite {
                            new_inst,
                            writes_ix: eff.writes.intersects(ix_mask),
                        });
                        continue;
                    }
                    fn_ok = false;
                    break;
                }
            }
        }

        if !fn_ok || !saw_disp0 || !saw_init {
            for line in &lines[start..end] {
                out.push(line.clone());
            }
            continue;
        }

        // Backward liveness fixpoint for `ix_live` and `hl_live`.
        let mut ix_in = vec![false; len + 1];
        let mut ix_out = vec![false; len];
        let mut hl_in = vec![false; len + 1];
        let mut hl_out = vec![false; len];

        let mut changed = true;
        while changed {
            changed = false;
            for rel in (0..len).rev() {
                let idx = start + rel;
                let (i_out, h_out) =
                    match &kinds[idx] {
                        RuleKind::Inst { inst, .. } => match inst {
                            LirInst::Ret(None) => (
                                false,
                                lines[idx].annotations.live.as_ref().is_none_or(|l| {
                                    l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                }),
                            ),
                            LirInst::Ret(Some(_)) => {
                                let ret_hl = lines[idx].annotations.live.as_ref().is_none_or(|l| {
                                    l.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                });
                                (ix_in[rel + 1], hl_in[rel + 1] || ret_hl)
                            }
                            LirInst::Jp { cond: None, target }
                            | LirInst::Jr { cond: None, target } => {
                                if let Some(&tp) = label_pos.get(target.as_str()) {
                                    (ix_in[tp], hl_in[tp])
                                } else {
                                    // External tail jump: conservatively assume IX dead (callee-saved)
                                    // unless unknown, and check `@uses` for HL.
                                    (
                                        false,
                                        lines[idx].annotations.uses.as_ref().is_none_or(|u| {
                                            u.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                        }),
                                    )
                                }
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
                                if let Some(&tp) = label_pos.get(target.as_str()) {
                                    (ix_in[rel + 1] || ix_in[tp], hl_in[rel + 1] || hl_in[tp])
                                } else {
                                    (true, true)
                                }
                            }
                            _ => {
                                let eff = inst.effects();
                                if matches!(
                                    eff.flow,
                                    ControlFlow::Unknown | ControlFlow::Indirect { .. }
                                ) {
                                    (true, true)
                                } else {
                                    (ix_in[rel + 1], hl_in[rel + 1])
                                }
                            }
                        },
                        _ => (ix_in[rel + 1], hl_in[rel + 1]),
                    };

                let (i_in, h_in) = match &actions[rel] {
                    Some(IxAction::ProloguePush) => (i_out, h_out),
                    Some(IxAction::EpiloguePop) => (false, h_out),
                    Some(IxAction::PushHlOfInit) => (i_out, h_out),
                    Some(IxAction::PopIxOfInit) => (false, h_out),
                    Some(IxAction::Rewrite { .. }) => {
                        let is_pure_def = matches!(
                            kinds[idx],
                            RuleKind::Inst {
                                inst: LirInst::Ld16Imm { .. } | LirInst::Ld16Mem { .. },
                                ..
                            }
                        );
                        let new_i = !is_pure_def;
                        (new_i, h_out)
                    }
                    None => {
                        if is_non_volatile_barrier(&lines[idx])
                            || lines[idx].inline_asm
                            || matches!(kinds[idx], RuleKind::Directive)
                        {
                            (true, true)
                        } else if let RuleKind::Inst { inst, .. } = &kinds[idx] {
                            match inst {
                                LirInst::Call { .. } => {
                                    let uses_hl =
                                        lines[idx].annotations.uses.as_ref().is_none_or(|u| {
                                            u.iter().any(|r| matches!(r, Reg8::H | Reg8::L))
                                        });
                                    (i_out, h_out || uses_hl)
                                }
                                _ => {
                                    let eff = inst.effects();
                                    let reads_hl = eff.reads.intersects(hl_mask);
                                    let writes_full_hl = eff.writes.contains(hl_mask);
                                    (i_out, (h_out && !writes_full_hl) || reads_hl)
                                }
                            }
                        } else {
                            (i_out, h_out)
                        }
                    }
                };

                if i_out != ix_out[rel]
                    || h_out != hl_out[rel]
                    || i_in != ix_in[rel]
                    || h_in != hl_in[rel]
                {
                    ix_out[rel] = i_out;
                    hl_out[rel] = h_out;
                    ix_in[rel] = i_in;
                    hl_in[rel] = h_in;
                    changed = true;
                }
            }
        }

        // Verify soundness:
        // 1. IX must not be live at function entry (rejects `__ix` ABI params).
        let mut safe = !ix_in[0];
        if safe {
            for rel in 1..len {
                let idx = start + rel;
                // 2. While IX is live, no non-rewritten instruction may clobber HL or be a barrier/call.
                if ix_out[rel] && actions[rel].is_none() {
                    if is_non_volatile_barrier(&lines[idx])
                        || lines[idx].inline_asm
                        || matches!(kinds[idx], RuleKind::Directive)
                    {
                        safe = false;
                        break;
                    }
                    if let RuleKind::Inst { inst, .. } = &kinds[idx] {
                        let eff = inst.effects();
                        if matches!(inst, LirInst::Call { .. })
                            || eff.is_reg_opaque()
                            || !matches!(eff.flow, ControlFlow::Next | ControlFlow::Branch { .. })
                            || eff.writes.intersects(hl_mask)
                        {
                            safe = false;
                            break;
                        }
                    }
                }
                // 3. Rewritten IX-writing instructions must not clobber a live HL.
                if let Some(IxAction::Rewrite {
                    writes_ix: true, ..
                }) = &actions[rel]
                    && hl_out[rel]
                {
                    safe = false;
                    break;
                }
            }
        }

        if !safe {
            for line in &lines[start..end] {
                out.push(line.clone());
            }
            continue;
        }

        let mut fn_lines: Vec<LirLine> = Vec::with_capacity(len);
        for (rel, act) in actions.into_iter().enumerate() {
            match act {
                Some(IxAction::PushHlOfInit | IxAction::PopIxOfInit) => {}
                Some(IxAction::Rewrite { new_inst, .. }) => {
                    fn_lines.push(LirLine::from(new_inst));
                }
                _ => fn_lines.push(lines[start + rel].clone()),
            }
        }
        strip_unused_index_save_restore(&mut fn_lines, Reg16::IX, &|t, _| {
            t.starts_with("__aun_bank_")
        });
        for line in fn_lines {
            out.push(line);
        }
    }

    out
}

#[cfg(test)]
mod tests {}
