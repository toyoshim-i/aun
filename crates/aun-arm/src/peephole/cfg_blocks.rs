//! Typed LIR basic-block merging, count-up loop rotation, and branch trampoline threading
//! (#299, #300, #318, #339).

use std::collections::HashMap;

use aun_ir::lir_opt::LabelIndex;

use crate::lir::{
    ArmCond, ArmInst, ArmReg, DpOp, DpRhs, Mov16Imm, MovSrc, parse_stream, render_stream,
};
use crate::lir_cfg::{
    as_cmp_imm, as_mov_rr, branch_target, collect_label_refs, compute_in_asm_mask, is_non_code,
    is_uncond_term,
};

use super::dsp::is_reg_dead_after_lir;

/// Counts branch/TBB references to every label in `insts`.
fn count_label_refs(insts: &[ArmInst]) -> HashMap<String, usize> {
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for inst in insts {
        if let Some((_, tgt)) = branch_target(inst) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        } else if let ArmInst::Tbb { targets, .. } = inst {
            for tgt in targets {
                *ref_counts.entry(tgt.clone()).or_insert(0) += 1;
            }
        }
    }
    ref_counts
}

/// Merges single-predecessor basic blocks reached exclusively via an unconditional `b L`
/// (such as `ssat r5, #31, r5; b __bb9` after out-of-order clamp collapse, #299).
pub(crate) fn merge_single_pred_blocks_lir(insts: &mut Vec<ArmInst>) {
    for _ in 0..8 {
        let n = insts.len();
        let in_asm = compute_in_asm_mask(insts);
        let ref_counts = count_label_refs(insts);
        let labels = LabelIndex::build(insts, ArmInst::label_name);

        let mut splice: Option<(usize, usize, usize)> = None;
        for (i, inst) in insts.iter().enumerate() {
            if in_asm[i] {
                continue;
            }
            let ArmInst::B {
                cond: None,
                ref target,
            } = *inst
            else {
                continue;
            };
            if !target.contains("__bb") {
                continue;
            }
            if ref_counts.get(target.as_str()).copied().unwrap_or(0) != 1 {
                continue;
            }
            let Some(lpos) = labels.get(target.as_str()) else {
                continue;
            };
            if lpos == i + 1 || in_asm[lpos] {
                continue;
            }
            // Verify no fallthrough into `lpos`: previous non-trivia item must be an uncond term.
            let mut prev = lpos;
            let mut no_fallthrough = false;
            while prev > 0 {
                prev -= 1;
                if matches!(insts[prev], ArmInst::Blank | ArmInst::Comment(_)) {
                    continue;
                }
                no_fallthrough = !in_asm[prev] && is_uncond_term(&insts[prev], false);
                break;
            }
            if !no_fallthrough {
                continue;
            }
            // Find end of `L:`'s basic block (up to next label / fn header / `.align`) and require
            // it to end with an unconditional terminator so moving it does not break fallthrough.
            let mut end = lpos + 1;
            let mut last_idx: Option<usize> = None;
            while end < n {
                match &insts[end] {
                    ArmInst::Label(_) | ArmInst::FnHeader(_) => break,
                    ArmInst::Directive(d) if d.trim().starts_with(".align") => break,
                    ArmInst::Blank | ArmInst::Comment(_) => {}
                    _ => last_idx = Some(end),
                }
                end += 1;
            }
            let ends_uncond =
                last_idx.is_some_and(|li| !in_asm[li] && is_uncond_term(&insts[li], false));
            if !ends_uncond || (i >= lpos && i < end) || in_asm[lpos..end].contains(&true) {
                continue;
            }
            splice = Some((i, lpos, end));
            break;
        }
        drop(labels);

        let Some((br_idx, blk_start, blk_end)) = splice else {
            break;
        };
        let body: Vec<ArmInst> = insts[blk_start + 1..blk_end].to_vec();
        let mut next = Vec::with_capacity(n);
        for (idx, inst) in insts.drain(..).enumerate() {
            if idx >= blk_start && idx < blk_end {
                continue;
            }
            if idx == br_idx {
                next.extend(body.iter().cloned());
                continue;
            }
            next.push(inst);
        }
        *insts = next;
    }
}

/// Rotates constant-trip count-up loops whose counter `rX` is unused in the loop body
/// (`movs rX, #0; L_hdr: cmp rX, #N; bhs/bge L_exit; L_body: ...; add rX, rX, #1; b L_hdr; L_exit:`)
/// into bottom-tested countdown loops (`movs rX, #N; L_body: ...; subs rX, rX, #1; bne L_body; L_exit:`) (#299).
pub(crate) fn rotate_countup_loops_arm_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    let in_asm = compute_in_asm_mask(insts);
    let ref_counts = count_label_refs(insts);

    let as_mov_zero = |inst: &ArmInst| -> Option<ArmReg> {
        match *inst {
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val: 0, .. },
                set_flags: true,
                cond: None,
            }
            | ArmInst::Movw {
                dst,
                imm: Mov16Imm::Imm { val: 0, .. },
                cond: None,
            } if dst.is_gp() => Some(dst),
            _ => None,
        }
    };

    let as_add1 = |inst: &ArmInst| -> Option<(ArmReg, ArmReg)> {
        match *inst {
            ArmInst::Dp {
                op: DpOp::Add,
                dst,
                lhs,
                rhs: DpRhs::Imm { val: 1, .. },
                set_flags: false,
                cond: None,
            } if dst.is_gp() && lhs.is_gp() => Some((dst, lhs)),
            _ => None,
        }
    };

    let inst_mentions = |inst: &ArmInst, r: ArmReg| -> bool {
        let (u, d) = inst.unpredicated_use_def_masks();
        ((u | d) & r.mask()) != 0
    };

    let mut out: Vec<ArmInst> = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if !in_asm[i]
            && let ArmInst::Label(ref hdr_lbl) = insts[i]
            && ref_counts.get(hdr_lbl.as_str()).copied().unwrap_or(0) == 1
        {
            // Skip up to 4 leading `mov` phi copies at the top of `L_hdr:`.
            let mut cmp_i = i + 1;
            while cmp_i < n && cmp_i < i + 5 && !in_asm[cmp_i] && as_mov_rr(&insts[cmp_i]).is_some()
            {
                cmp_i += 1;
            }
            if cmp_i + 2 < n
                && !in_asm[cmp_i]
                && !in_asm[cmp_i + 1]
                && !in_asm[cmp_i + 2]
                && let Some((rx, trip)) = as_cmp_imm(&insts[cmp_i])
                && (1..=65535).contains(&trip)
                && let ArmInst::B {
                    cond: Some(ArmCond::Hs | ArmCond::Ge),
                    target: ref exit_lbl,
                } = insts[cmp_i + 1]
                && let ArmInst::Label(ref body_lbl) = insts[cmp_i + 2]
                && !insts[i + 1..cmp_i].iter().any(|l| inst_mentions(l, rx))
            {
                // Look back in `out` (current preheader BB) for `movs/movw rx, #0`.
                let mut init_out_idx = None;
                let mut bscan = out.len();
                while bscan > 0 && out.len() - bscan <= 8 {
                    bscan -= 1;
                    if matches!(
                        out[bscan],
                        ArmInst::Label(_)
                            | ArmInst::B { .. }
                            | ArmInst::Bl(_)
                            | ArmInst::Blx(_)
                            | ArmInst::Bx(_)
                            | ArmInst::Cbz { .. }
                            | ArmInst::Tbb { .. }
                            | ArmInst::Pop(_)
                            | ArmInst::InlineAsmBegin(_)
                            | ArmInst::InlineAsmEnd(_)
                    ) {
                        break;
                    }
                    if as_mov_zero(&out[bscan]) == Some(rx) {
                        init_out_idx = Some(bscan);
                        break;
                    }
                    if inst_mentions(&out[bscan], rx) {
                        break;
                    }
                }
                if let Some(init_idx) = init_out_idx {
                    let body_start = cmp_i + 3;
                    let mut back_idx = None;
                    let mut scan = body_start;
                    while scan < n {
                        if in_asm[scan] {
                            break;
                        }
                        if let ArmInst::B {
                            cond: None,
                            ref target,
                        } = insts[scan]
                            && target == hdr_lbl
                        {
                            if scan + 1 < n
                                && let ArmInst::Label(ref nxt_lbl) = insts[scan + 1]
                                && nxt_lbl == exit_lbl
                            {
                                back_idx = Some(scan);
                            }
                            break;
                        }
                        if let ArmInst::Label(ref lbl) = insts[scan]
                            && lbl == exit_lbl
                        {
                            break;
                        }
                        scan += 1;
                    }
                    if let Some(b_idx) = back_idx {
                        let mut k = b_idx;
                        while k > body_start && as_mov_rr(&insts[k - 1]).is_some() {
                            k -= 1;
                        }
                        if k > body_start
                            && let Some((add_d, add_n)) = as_add1(&insts[k - 1])
                            && add_n == rx
                        {
                            let body_uses_rx = insts[body_start..k - 1]
                                .iter()
                                .any(|l| inst_mentions(l, rx));
                            let mut saw_rx_copy = add_d == rx;
                            let mut other_movs: Vec<ArmInst> = Vec::new();
                            let mut ok = !body_uses_rx;
                            if ok {
                                for ml in &insts[k..b_idx] {
                                    if let Some((md, ms)) = as_mov_rr(ml) {
                                        if md == rx && ms == add_d && !saw_rx_copy {
                                            saw_rx_copy = true;
                                            continue;
                                        }
                                        if md == rx
                                            || ms == rx
                                            || (add_d != rx && (md == add_d || ms == add_d))
                                        {
                                            ok = false;
                                            break;
                                        }
                                        other_movs.push(ml.clone());
                                    } else {
                                        ok = false;
                                        break;
                                    }
                                }
                            }
                            if ok
                                && saw_rx_copy
                                && is_reg_dead_after_lir(insts, b_idx + 1, rx, None)
                            {
                                out[init_idx] = if trip <= 255 && rx.is_low() {
                                    ArmInst::Mov {
                                        dst: rx,
                                        src: MovSrc::Imm {
                                            val: trip as i64,
                                            hex: false,
                                        },
                                        set_flags: true,
                                        cond: None,
                                    }
                                } else {
                                    ArmInst::Movw {
                                        dst: rx,
                                        imm: Mov16Imm::Imm {
                                            val: trip,
                                            hex: false,
                                        },
                                        cond: None,
                                    }
                                };
                                out.push(insts[cmp_i + 2].clone()); // body_lbl:
                                out.extend(insts[i + 1..cmp_i].iter().cloned());
                                out.extend(insts[body_start..k - 1].iter().cloned());
                                out.extend(other_movs);
                                out.push(ArmInst::Dp {
                                    op: DpOp::Sub,
                                    dst: rx,
                                    lhs: rx,
                                    rhs: DpRhs::Imm { val: 1, hex: false },
                                    set_flags: true,
                                    cond: None,
                                });
                                out.push(ArmInst::B {
                                    cond: Some(ArmCond::Ne),
                                    target: body_lbl.clone(),
                                });
                                i = b_idx + 1;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        out.push(insts[i].clone());
        i += 1;
    }

    *insts = out;
}

/// Threads jumps past empty `L1: b L2` trampoline blocks, drops redundant `b L` before `L:`,
/// and inverts `b<cc> L1; b L2; L1:` into `b<!cc> L2; L1:` so the hot continuation falls
/// through with zero taken branches (#318, #339).
pub(crate) fn thread_trampolines_and_invert_fallthrough_lir(insts: &mut Vec<ArmInst>) {
    let can_invert = |c: ArmCond| {
        matches!(
            c,
            ArmCond::Eq
                | ArmCond::Ne
                | ArmCond::Lt
                | ArmCond::Ge
                | ArmCond::Le
                | ArmCond::Gt
                | ArmCond::Lo
                | ArmCond::Cc
                | ArmCond::Hs
                | ArmCond::Cs
                | ArmCond::Ls
                | ArmCond::Hi
        )
    };
    let next_sig = |start: usize, items: &[ArmInst]| -> Option<usize> {
        let mut k = start;
        while k < items.len() {
            if !matches!(items[k], ArmInst::Blank | ArmInst::Comment(_)) {
                return Some(k);
            }
            k += 1;
        }
        None
    };

    for _ in 0..4 {
        let mut changed = false;
        let in_asm = compute_in_asm_mask(insts);
        let n = insts.len();

        // 1. Collect empty jump-only trampolines: `L1:` immediately followed by `b L2`.
        let mut tramp: HashMap<String, String> = HashMap::new();
        for i in 0..n {
            if in_asm[i] {
                continue;
            }
            let ArmInst::Label(ref lbl) = insts[i] else {
                continue;
            };
            if !lbl.contains("__bb") {
                continue;
            }
            if let Some(j) = next_sig(i + 1, insts)
                && !in_asm[j]
                && let ArmInst::B {
                    cond: None,
                    ref target,
                } = insts[j]
                && target != lbl
            {
                tramp.insert(lbl.clone(), target.clone());
            }
        }
        if !tramp.is_empty() {
            let keys: Vec<String> = tramp.keys().cloned().collect();
            for k in keys {
                let mut cur = tramp[&k].clone();
                for _ in 0..16 {
                    if let Some(next) = tramp.get(&cur)
                        && next != &k
                    {
                        cur = next.clone();
                    } else {
                        break;
                    }
                }
                tramp.insert(k, cur);
            }
            for (idx, inst) in insts.iter_mut().enumerate() {
                if in_asm[idx] {
                    continue;
                }
                if let ArmInst::B { target, .. } = inst
                    && let Some(final_tgt) = tramp.get(target.as_str())
                {
                    *target = final_tgt.clone();
                    changed = true;
                }
            }
        }

        // 2. Drop fallthrough `b L; L:`, invert `b<cc> L1; b L2; L1:` -> `b<!cc> L2`,
        //    and invert self-loop `L_self: ...; b<cc> L_exit; b L_self` -> `b<!cc> L_self; b L_exit` (#339).
        let in_asm = compute_in_asm_mask(insts);
        let mut next_insts: Vec<ArmInst> = Vec::with_capacity(insts.len());
        let mut cur_bb_lbl: Option<String> = None;
        let mut i = 0usize;
        while i < insts.len() {
            if !in_asm[i]
                && let ArmInst::Label(ref lbl) = insts[i]
            {
                cur_bb_lbl = Some(lbl.clone());
            }
            if !in_asm[i]
                && let ArmInst::B { cond, ref target } = insts[i]
            {
                match cond {
                    None => {
                        if let Some(ni) = next_sig(i + 1, insts)
                            && !in_asm[ni]
                            && let ArmInst::Label(ref lbl) = insts[ni]
                            && lbl == target
                        {
                            changed = true;
                            i += 1;
                            continue;
                        }
                    }
                    Some(cc) if can_invert(cc) => {
                        let inv_cc = match cc {
                            ArmCond::Cc => ArmCond::Hs,
                            ArmCond::Cs => ArmCond::Lo,
                            other => other.invert(),
                        };
                        if let Some(ni) = next_sig(i + 1, insts)
                            && !in_asm[ni]
                            && let ArmInst::B {
                                cond: None,
                                target: ref else_tgt,
                            } = insts[ni]
                        {
                            if let Some(li) = next_sig(ni + 1, insts)
                                && !in_asm[li]
                                && let ArmInst::Label(ref lbl) = insts[li]
                                && lbl == target
                            {
                                next_insts.push(ArmInst::B {
                                    cond: Some(inv_cc),
                                    target: else_tgt.clone(),
                                });
                                changed = true;
                                i = ni + 1;
                                continue;
                            }
                            if cur_bb_lbl.as_deref() == Some(else_tgt.as_str())
                                && target != else_tgt
                            {
                                next_insts.push(ArmInst::B {
                                    cond: Some(inv_cc),
                                    target: else_tgt.clone(),
                                });
                                next_insts.push(ArmInst::B {
                                    cond: None,
                                    target: target.clone(),
                                });
                                changed = true;
                                i = ni + 1;
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
            }
            next_insts.push(insts[i].clone());
            i += 1;
        }
        *insts = next_insts;

        // 3. Remove unreferenced dead trampoline blocks `L1:\n b L2` preceded by an uncond term.
        let in_asm = compute_in_asm_mask(insts);
        let referenced = collect_label_refs(insts);
        let mut pruned: Vec<ArmInst> = Vec::with_capacity(insts.len());
        let mut i = 0usize;
        let mut prev_uncond = false;
        while i < insts.len() {
            if prev_uncond
                && !in_asm[i]
                && i + 1 < insts.len()
                && !in_asm[i + 1]
                && let ArmInst::Label(ref lbl) = insts[i]
                && lbl.contains("__bb")
                && !referenced.contains(lbl.as_str())
                && matches!(insts[i + 1], ArmInst::B { cond: None, .. })
            {
                changed = true;
                i += 2;
                continue;
            }
            if !is_non_code(&insts[i]) {
                prev_uncond = !in_asm[i] && is_uncond_term(&insts[i], false);
            }
            pruned.push(insts[i].clone());
            i += 1;
        }
        *insts = pruned;

        if !changed {
            break;
        }
    }
}

/// Text bridge until Phase 4.3.2g unifies `peephole_arm` onto a single typed LIR pipeline.
pub(crate) fn merge_single_pred_blocks(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    merge_single_pred_blocks_lir(&mut insts);
    render_stream(&insts, asm.ends_with('\n'))
}

/// Text bridge until Phase 4.3.2g unifies `peephole_arm` onto a single typed LIR pipeline.
pub(crate) fn rotate_countup_loops_arm(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    rotate_countup_loops_arm_lir(&mut insts);
    render_stream(&insts, asm.ends_with('\n'))
}

/// Text bridge until Phase 4.3.2g unifies `peephole_arm` onto a single typed LIR pipeline.
pub(crate) fn thread_trampolines_and_invert_fallthrough(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    thread_trampolines_and_invert_fallthrough_lir(&mut insts);
    render_stream(&insts, asm.ends_with('\n'))
}
