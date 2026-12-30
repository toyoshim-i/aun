//! Typed LIR loop temporary demotion, `[r9]` bound loop rotation, and invariant `[r9]` load
//! hoisting (#387, #389, #391, #392, #503, #652, #716, #757).
//!
//! Replaces the loop-level passes of legacy `peephole_cfg.rs` with pure `Vec<ArmInst>` passes
//! backed by [`ArmFnCfg`].

use std::collections::{BTreeMap, HashMap};

use crate::lir::{
    ArmAddr, ArmCond, ArmInst, ArmMemOp, ArmReg, CmpOp, DpOp, DpRhs, MovSrc, Mul3Op, Mul4Op,
    WideMulOp,
};
use crate::lir_cfg::{
    ArmFnCfg, as_mov_rr, as_r9_mem, branch_target, format_reg_list, is_bb_barrier, is_non_code,
    is_uncond_term, parse_reg_list_regs, rename_reg,
};

use super::cfg_liveness::as_r9_word_mem;

/// Builds `(label_off, branch_srcs)` maps for single-backedge loop discovery.
fn collect_loop_labels_and_branches(
    insts: &[ArmInst],
    in_asm: &[bool],
) -> (BTreeMap<String, usize>, HashMap<String, Vec<usize>>) {
    let mut label_off: BTreeMap<String, usize> = BTreeMap::new();
    let mut branch_srcs: HashMap<String, Vec<usize>> = HashMap::new();
    for (off, inst) in insts.iter().enumerate() {
        if in_asm[off] {
            continue;
        }
        if let ArmInst::Label(lbl) = inst {
            label_off.insert(lbl.clone(), off);
        } else if let Some((_, tgt)) = branch_target(inst) {
            branch_srcs.entry(tgt.to_string()).or_default().push(off);
        } else if let ArmInst::Tbb { targets, .. } = inst {
            for tgt in targets {
                branch_srcs.entry(tgt.clone()).or_default().push(off);
            }
        }
    }
    (label_off, branch_srcs)
}

/// Demotes short-lived callee-saved temporaries inside a loop (#391) into a dead scratch
/// register so the callee-saved register becomes unused in the loop for `hoist_loop_r9_loads_lir`.
pub(crate) fn demote_short_loop_cs_temps_lir(insts: &mut [ArmInst]) {
    let len = insts.len();
    if len < 6 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let (label_off, branch_srcs) = collect_loop_labels_and_branches(insts, &cfg.in_asm);

    for (hdr_lbl, &h_off) in &label_off {
        if h_off == 0 {
            continue;
        }
        let Some(srcs) = branch_srcs.get(hdr_lbl) else {
            continue;
        };
        let back_edges: Vec<usize> = srcs.iter().copied().filter(|&s| s > h_off).collect();
        if back_edges.len() != 1 || srcs.iter().any(|&s| s < h_off) {
            continue;
        }
        let latch_off = back_edges[0];
        let mut used_scr_in_loop = 0u16;
        let has_smlawb = insts[h_off..=latch_off].iter().any(|i| {
            matches!(
                i,
                ArmInst::Mul4 {
                    op: Mul4Op::Smlawb,
                    ..
                }
            )
        });
        let scratch = if has_smlawb {
            [ArmReg(3), ArmReg(2), ArmReg(0), ArmReg(1), ArmReg::R12]
        } else {
            [ArmReg(3), ArmReg(2), ArmReg(1), ArmReg(0), ArmReg::R12]
        };

        for &rc in &[
            ArmReg(4),
            ArmReg(5),
            ArmReg(6),
            ArmReg(7),
            ArmReg(8),
            ArmReg(10),
            ArmReg(11),
        ] {
            let rc_m = rc.mask();
            if (cfg.live_before[h_off] & rc_m) != 0 {
                continue;
            }
            let mut first_o: Option<usize> = None;
            let mut last_o: usize = 0;
            for (o, inst_o) in insts.iter().enumerate().take(latch_off + 1).skip(h_off) {
                let (u, d) = inst_o.use_def_masks(cfg.it_mask[o]);
                if ((u | d) & rc_m) != 0 {
                    if first_o.is_none() {
                        first_o = Some(o);
                    }
                    last_o = o;
                }
            }
            let Some(def_o) = first_o else {
                continue;
            };
            if last_o <= def_o || last_o - def_o > 8 || (cfg.live_after[last_o] & rc_m) != 0 {
                continue;
            }
            let (u_def, d_def) = insts[def_o].use_def_masks(cfg.it_mask[def_o]);
            if (d_def & rc_m) == 0 || (u_def & rc_m) != 0 {
                continue;
            }
            // Span must be straight-line (no branches, calls, IT blocks, asm, or referenced labels).
            let mut span_ok = true;
            let mut span_touched_before_last = used_scr_in_loop;
            for (o, inst_o) in insts.iter().enumerate().take(last_o + 1).skip(def_o) {
                if cfg.in_asm[o] || cfg.it_mask[o] {
                    span_ok = false;
                    break;
                }
                if o > def_o
                    && let ArmInst::Label(lbl) = inst_o
                    && branch_srcs.contains_key(lbl)
                {
                    span_ok = false;
                    break;
                }
                if !matches!(inst_o, ArmInst::Label(_)) && is_bb_barrier(inst_o) {
                    span_ok = false;
                    break;
                }
                if matches!(inst_o, ArmInst::Raw(_)) {
                    span_ok = false;
                    break;
                }
                if o < last_o {
                    let (u, d) = inst_o.use_def_masks(false);
                    span_touched_before_last |= u | d;
                }
            }
            if !span_ok {
                continue;
            }
            let (u_last, d_last) = insts[last_o].use_def_masks(false);
            let cand = scratch.into_iter().find(|&rscr| {
                let m = rscr.mask();
                (cfg.live_before[def_o] & m) == 0
                    && (span_touched_before_last & m) == 0
                    && (u_last & m) == 0
                    && ((d_last & m) != 0 || (cfg.live_after[last_o] & m) == 0)
            });
            if let Some(rscr) = cand {
                used_scr_in_loop |= rscr.mask();
                for inst in &mut insts[def_o..=last_o] {
                    let _ = rename_reg(inst, rc, rscr);
                }
            }
        }
    }
}

/// Inverts the standard ARM comparison condition codes used by loop guards.
fn invert_loop_cond(c: ArmCond) -> Option<ArmCond> {
    match c {
        ArmCond::Hs
        | ArmCond::Lo
        | ArmCond::Hi
        | ArmCond::Ls
        | ArmCond::Ge
        | ArmCond::Lt
        | ArmCond::Gt
        | ArmCond::Le
        | ArmCond::Eq
        | ArmCond::Ne => Some(c.invert()),
        _ => None,
    }
}

/// Rotates top-tested loops whose header is `[ldr rTmp, [r9, #off] | mov rTmp, rBound]; cmp rA, rB;
/// b<cc> L_exit` into entry-guarded bottom-tested loops (`[ldr]; cmp; b<!cc> hdr`) (#392, #503).
pub(crate) fn rotate_r9_bound_loops_lir(insts: &mut Vec<ArmInst>) {
    let len = insts.len();
    if len < 6 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let (label_off, branch_srcs) = collect_loop_labels_and_branches(insts, &cfg.in_asm);

    let mut insert_before: HashMap<usize, Vec<ArmInst>> = HashMap::new();
    let mut delete = vec![false; len];
    let mut replace_latch: HashMap<usize, Vec<ArmInst>> = HashMap::new();

    for (hdr_lbl, &h_off) in &label_off {
        if h_off == 0 || h_off + 4 >= len {
            continue;
        }
        if cfg.in_asm[h_off] || is_uncond_term(&insts[h_off - 1], cfg.it_mask[h_off - 1]) {
            continue;
        }
        let Some(srcs) = branch_srcs.get(hdr_lbl) else {
            continue;
        };
        if srcs.len() != 1 || srcs[0] <= h_off + 3 {
            continue;
        }
        let latch_off = srcs[0];
        if cfg.in_asm[latch_off]
            || !matches!(
                &insts[latch_off],
                ArmInst::B {
                    cond: None,
                    target,
                } if target == hdr_lbl
            )
        {
            continue;
        }

        // Check 3-insn header: `(ldr rTmp, [r9, #off] | mov rTmp, rBound); cmp rA, rB; b<cc> L_exit`,
        // or 2-insn header: `cmp rA, rB; b<cc> L_exit` (#503).
        let matched = if let Some((ArmMemOp::Ldr, rtmp, _)) = as_r9_word_mem(&insts[h_off + 1])
            && let ArmInst::Cmp {
                op: CmpOp::Cmp,
                lhs: c0,
                rhs: DpRhs::Reg(c1, None),
                cond: None,
            } = insts[h_off + 2]
            && (c0 == rtmp || c1 == rtmp)
            && (cfg.live_before[h_off + 4] & rtmp.mask()) == 0
            && let ArmInst::B {
                cond: Some(br_cc),
                target: ref ex,
            } = insts[h_off + 3]
            && let Some(inv_cc) = invert_loop_cond(br_cc)
        {
            Some((
                3usize,
                Some(insts[h_off + 1].clone()),
                insts[h_off + 2].clone(),
                insts[h_off + 3].clone(),
                ex.clone(),
                inv_cc,
            ))
        } else if let Some((rtmp, rbound)) = as_mov_rr(&insts[h_off + 1])
            && let ArmInst::Cmp {
                op: CmpOp::Cmp,
                lhs: c0,
                rhs: DpRhs::Reg(c1, None),
                cond: None,
            } = insts[h_off + 2]
            && (c0 == rtmp || c1 == rtmp)
            && (cfg.live_before[h_off + 4] & rtmp.mask()) == 0
            && let ArmInst::B {
                cond: Some(br_cc),
                target: ref ex,
            } = insts[h_off + 3]
            && let Some(inv_cc) = invert_loop_cond(br_cc)
        {
            if (cfg.live_after[h_off + 3] & rtmp.mask()) == 0 {
                let nc0 = if c0 == rtmp { rbound } else { c0 };
                let nc1 = if c1 == rtmp { rbound } else { c1 };
                Some((
                    3usize,
                    None,
                    ArmInst::Cmp {
                        op: CmpOp::Cmp,
                        lhs: nc0,
                        rhs: DpRhs::Reg(nc1, None),
                        cond: None,
                    },
                    insts[h_off + 3].clone(),
                    ex.clone(),
                    inv_cc,
                ))
            } else {
                Some((
                    3usize,
                    Some(insts[h_off + 1].clone()),
                    insts[h_off + 2].clone(),
                    insts[h_off + 3].clone(),
                    ex.clone(),
                    inv_cc,
                ))
            }
        } else if matches!(
            insts[h_off + 1],
            ArmInst::Cmp {
                op: CmpOp::Cmp,
                cond: None,
                ..
            }
        ) && let ArmInst::B {
            cond: Some(br_cc),
            target: ref ex,
        } = insts[h_off + 2]
            && let Some(inv_cc) = invert_loop_cond(br_cc)
        {
            Some((
                2usize,
                None,
                insts[h_off + 1].clone(),
                insts[h_off + 2].clone(),
                ex.clone(),
                inv_cc,
            ))
        } else {
            None
        };

        let Some((hdr_len, l_ldr_opt, l_cmp, l_br, exit_lbl, inv_cc)) = matched else {
            continue;
        };

        let mut guard = Vec::with_capacity(3);
        if let Some(ref ld) = l_ldr_opt {
            guard.push(ld.clone());
        }
        guard.push(l_cmp.clone());
        guard.push(l_br);
        insert_before.insert(h_off, guard);
        for k in 1..=hdr_len {
            delete[h_off + k] = true;
        }

        let exit_falls_through = latch_off + 1 < len
            && matches!(&insts[latch_off + 1], ArmInst::Label(l) if l == &exit_lbl);
        let mut latch_seq = Vec::with_capacity(3);
        if let Some(ld) = l_ldr_opt {
            latch_seq.push(ld);
        }
        latch_seq.push(l_cmp);
        latch_seq.push(ArmInst::B {
            cond: Some(inv_cc),
            target: hdr_lbl.clone(),
        });
        if !exit_falls_through {
            latch_seq.push(ArmInst::B {
                cond: None,
                target: exit_lbl,
            });
        }
        replace_latch.insert(latch_off, latch_seq);
    }

    if insert_before.is_empty() {
        return;
    }
    let mut rebuilt = Vec::with_capacity(len + 16);
    for (idx, inst) in insts.drain(..).enumerate() {
        if let Some(mut guard) = insert_before.remove(&idx) {
            rebuilt.append(&mut guard);
        }
        if delete[idx] {
            continue;
        }
        if let Some(mut latch_seq) = replace_latch.remove(&idx) {
            rebuilt.append(&mut latch_seq);
        } else {
            rebuilt.push(inst);
        }
    }
    *insts = rebuilt;
}

/// Substitutes source register `from` -> `to` on a whitelisted single dead consumer instruction
/// when hoisting a loop-invariant `[r9, #off]` load into `to` (#652).
fn substitute_hoisted_consumer(inst: &mut ArmInst, from: ArmReg, to: ArmReg) -> bool {
    let mut hit = false;
    let repl = |r: &mut ArmReg, hit: &mut bool| {
        if *r == from {
            *r = to;
            *hit = true;
        }
    };
    match inst {
        ArmInst::Cmp {
            op: CmpOp::Cmp,
            lhs,
            rhs,
            cond: None,
        } => {
            repl(lhs, &mut hit);
            if let DpRhs::Reg(r, _) = rhs {
                repl(r, &mut hit);
            }
        }
        ArmInst::Mul4 {
            op: Mul4Op::Smlawb,
            dst,
            rn,
            rm,
            ra,
            cond: None,
        } if *dst != from => {
            repl(rn, &mut hit);
            repl(rm, &mut hit);
            repl(ra, &mut hit);
        }
        ArmInst::Mul3 {
            op: Mul3Op::Mul,
            dst,
            lhs,
            rhs,
            cond: None,
            ..
        } if *dst != from => {
            repl(lhs, &mut hit);
            repl(rhs, &mut hit);
        }
        ArmInst::Dp {
            op: DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Orr | DpOp::Eor | DpOp::Bic,
            dst,
            lhs,
            rhs,
            cond: None,
            ..
        } if *dst != from => {
            repl(lhs, &mut hit);
            if let DpRhs::Reg(r, _) = rhs {
                repl(r, &mut hit);
            }
        }
        ArmInst::Mem {
            op,
            reg,
            addr,
            cond: None,
        } if *reg != from => {
            let _ = op;
            match addr {
                ArmAddr::BaseImm { base, .. }
                | ArmAddr::PreIdx { base, .. }
                | ArmAddr::PostIdx { base, .. } => repl(base, &mut hit),
                ArmAddr::BaseReg { base, idx, .. } => {
                    repl(base, &mut hit);
                    repl(idx, &mut hit);
                }
            }
        }
        _ => return false,
    }
    hit
}

/// Hoists read-only `[r9, #off]` word loads out of call-free fallthrough-entered loops into
/// already-pushed callee-saved registers (or, for single-BB DSP/rotated loops, free scratch,
/// widened leaf callee-saved, or saved `r14`) (#387, #389, #652, #716, #757).
pub(crate) fn hoist_loop_r9_loads_lir(insts: &mut Vec<ArmInst>, rotated: bool) {
    let len = insts.len();
    if len < 4 {
        return;
    }
    const CS_REGS: [ArmReg; 7] = [
        ArmReg(4),
        ArmReg(5),
        ArmReg(6),
        ArmReg(7),
        ArmReg(8),
        ArmReg(10),
        ArmReg(11),
    ];

    let mut pushed_cs: Vec<ArmReg> = Vec::new();
    let mut entry_push_off: Option<usize> = None;
    let mut entry_push_has_lr = false;
    for (off, inst) in insts.iter().enumerate() {
        if let ArmInst::Push(list) = inst {
            entry_push_off = Some(off);
            if let Some(regs) = parse_reg_list_regs(list) {
                entry_push_has_lr = regs.contains(&ArmReg::LR);
                for &cand in &CS_REGS {
                    if regs.contains(&cand) {
                        pushed_cs.push(cand);
                    }
                }
            }
            break;
        }
    }

    // Unused callee-saved regs can be added to a leaf function's `push {..., lr}` / `pop {..., pc}`
    // when `sp` is never referenced directly (#716).
    let unpushed_cs: Vec<ArmReg> = {
        let can_widen = entry_push_off.is_some()
            && entry_push_has_lr
            && insts
                .iter()
                .any(|i| matches!(i, ArmInst::Pop(list) if list.contains("pc")))
            && insts.iter().enumerate().all(|(idx, i)| match i {
                ArmInst::Push(_) => Some(idx) == entry_push_off,
                ArmInst::Pop(list) => list.contains("pc"),
                ArmInst::Bl(_) | ArmInst::Blx(_) | ArmInst::Bx(_) => false,
                ArmInst::InlineAsmBegin(_) | ArmInst::InlineAsmEnd(_) => false,
                _ => {
                    let (u, d) = i.unpredicated_use_def_masks();
                    ((u | d) & ArmReg::SP.mask()) == 0
                }
            });
        if can_widen {
            let fn_mask = insts.iter().fold(0u16, |acc, i| {
                let (u, d) = i.unpredicated_use_def_masks();
                acc | u | d
            });
            CS_REGS
                .into_iter()
                .filter(|r| !pushed_cs.contains(r) && (fn_mask & r.mask()) == 0)
                .collect()
        } else {
            Vec::new()
        }
    };
    if pushed_cs.is_empty() && unpushed_cs.is_empty() {
        return;
    }

    // Skip functions with `r9` address escape (non-frame uses of `r9`).
    let has_r9_escape = insts.iter().any(|i| {
        if is_non_code(i) || as_r9_mem(i).is_some() {
            return false;
        }
        if matches!(
            i,
            ArmInst::Movw {
                dst: ArmReg::R9,
                ..
            } | ArmInst::Movt {
                dst: ArmReg::R9,
                ..
            }
        ) {
            return false;
        }
        let (u, d) = i.unpredicated_use_def_masks();
        ((u | d) & ArmReg::R9.mask()) != 0
    });
    if has_r9_escape {
        return;
    }

    let cfg = ArmFnCfg::build(insts);
    let (label_off, branch_srcs) = collect_loop_labels_and_branches(insts, &cfg.in_asm);
    let fn_r14_ok = ArmFnCfg::can_reuse_saved_r14(insts);

    let mut newly_pushed: Vec<ArmReg> = Vec::new();
    let mut hoisted_any = vec![false; len];
    let mut r14_loops: Vec<(usize, usize)> = Vec::new();
    let mut insert_before: HashMap<usize, Vec<ArmInst>> = HashMap::new();
    let mut delete = vec![false; len];

    let mut headers: Vec<(&String, usize)> = label_off.iter().map(|(k, &v)| (k, v)).collect();
    headers.sort_unstable_by_key(|&(_, off)| off);

    for (hdr_lbl, h_off) in headers {
        if h_off == 0 || hoisted_any[h_off] || cfg.in_asm[h_off] {
            continue;
        }
        if is_uncond_term(&insts[h_off - 1], cfg.it_mask[h_off - 1]) {
            continue;
        }
        let Some(srcs) = branch_srcs.get(hdr_lbl) else {
            continue;
        };
        let back_edges: Vec<usize> = srcs.iter().copied().filter(|&s| s > h_off).collect();
        if back_edges.len() != 1 || srcs.iter().any(|&s| s < h_off) {
            continue;
        }
        let latch_off = back_edges[0];

        // Verify natural call-free loop and tally touched regs & `[r9, #off]` loads/stores.
        let mut bad = false;
        let mut loop_touched = 0u16;
        let mut load_counts: HashMap<u32, usize> = HashMap::new();
        let mut stored_offs: Vec<u32> = Vec::new();
        for (o, inst_o) in insts.iter().enumerate().take(latch_off + 1).skip(h_off) {
            if cfg.in_asm[o] {
                bad = true;
                break;
            }
            if o > h_off
                && let ArmInst::Label(lbl) = inst_o
                && branch_srcs
                    .get(lbl)
                    .is_some_and(|ss| ss.iter().any(|&s| s < h_off || s > latch_off))
            {
                bad = true;
                break;
            }
            if matches!(inst_o, ArmInst::Bl(_) | ArmInst::Blx(_)) {
                bad = true;
                break;
            }
            if cfg.it_mask[o] {
                let (u, d) = inst_o.use_def_masks(true);
                loop_touched |= u | d;
                if let Some((_, _, r9off)) = as_r9_word_mem(inst_o) {
                    stored_offs.push(r9off);
                }
                continue;
            }
            let (u, d) = inst_o.use_def_masks(false);
            loop_touched |= u | d;
            if let Some((op, _, r9off)) = as_r9_word_mem(inst_o) {
                if op == ArmMemOp::Str {
                    stored_offs.push(r9off);
                } else {
                    *load_counts.entry(r9off).or_insert(0) += 1;
                }
            }
        }
        if bad {
            continue;
        }

        let mut free_cs: Vec<ArmReg> = pushed_cs
            .iter()
            .copied()
            .filter(|r| ((loop_touched | cfg.live_before[h_off]) & r.mask()) == 0)
            .collect();

        let body = &insts[h_off..=latch_off];
        let single_bb = body[..body.len() - 1].iter().all(|i| {
            !matches!(
                i,
                ArmInst::B { .. }
                    | ArmInst::Cbz { .. }
                    | ArmInst::Tbb { .. }
                    | ArmInst::Bx(_)
                    | ArmInst::Pop(_)
                    | ArmInst::Push(_)
            )
        });
        let dsp = single_bb
            && body.iter().any(|i| {
                matches!(
                    i,
                    ArmInst::Mul4 {
                        op: Mul4Op::Smlawb,
                        ..
                    } | ArmInst::WideMul {
                        op: WideMulOp::Smull | WideMulOp::Smlal,
                        ..
                    }
                )
            });
        let allow_extra = single_bb && (dsp || rotated);
        if rotated && !single_bb {
            continue;
        }
        if dsp
            && body
                .iter()
                .any(|i| as_r9_mem(i).is_some_and(|(op, _, _)| !op.is_load()))
        {
            continue;
        }
        if allow_extra {
            for r in [ArmReg(1), ArmReg(0), ArmReg(2), ArmReg(3), ArmReg::R12] {
                if ((loop_touched | cfg.live_before[h_off]) & r.mask()) == 0 {
                    free_cs.push(r);
                }
            }
            for &r in &unpushed_cs {
                if ((loop_touched | cfg.live_before[h_off]) & r.mask()) == 0
                    && !free_cs.contains(&r)
                {
                    free_cs.push(r);
                }
            }
            if fn_r14_ok
                && ((loop_touched | cfg.live_before[h_off]) & ArmReg::LR.mask()) == 0
                && r14_loops.iter().all(|&(a, b)| latch_off < a || h_off > b)
            {
                free_cs.push(ArmReg::LR);
            }
        }
        if free_cs.is_empty() && !allow_extra {
            continue;
        }

        let mut ro_loads: Vec<(u32, usize)> = load_counts
            .into_iter()
            .filter(|(off, _)| !stored_offs.contains(off))
            .collect();
        ro_loads.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if ro_loads.is_empty() {
            continue;
        }

        let mut prefix: Vec<ArmInst> = Vec::new();
        let mut free = free_cs.into_iter();
        for (r9off, count) in ro_loads {
            // A scratch destination with just one definition in the loop can carry the invariant.
            if allow_extra
                && count == 1
                && let Some((_, dst, _)) = insts[h_off..=latch_off]
                    .iter()
                    .filter_map(as_r9_word_mem)
                    .find(|&(op, _, off)| op == ArmMemOp::Ldr && off == r9off)
                && (dst.mask() & cfg.live_before[h_off]) == 0
                && insts[h_off..=latch_off]
                    .iter()
                    .filter(|i| (i.written_mask() & dst.mask()) != 0)
                    .count()
                    == 1
            {
                prefix.push(ArmInst::Mem {
                    op: ArmMemOp::Ldr,
                    reg: dst,
                    addr: ArmAddr::BaseImm {
                        base: ArmReg::R9,
                        off: r9off as i32,
                        explicit_zero: r9off == 0,
                    },
                    cond: None,
                });
                for o in h_off..=latch_off {
                    if as_r9_word_mem(&insts[o]) == Some((ArmMemOp::Ldr, dst, r9off)) {
                        delete[o] = true;
                    }
                }
                continue;
            }

            let Some(rfree) = free.next() else {
                continue;
            };
            if unpushed_cs.contains(&rfree) && !newly_pushed.contains(&rfree) {
                newly_pushed.push(rfree);
            }
            if rfree == ArmReg::LR {
                r14_loops.push((h_off, latch_off));
            }
            prefix.push(ArmInst::Mem {
                op: ArmMemOp::Ldr,
                reg: rfree,
                addr: ArmAddr::BaseImm {
                    base: ArmReg::R9,
                    off: r9off as i32,
                    explicit_zero: r9off == 0,
                },
                cond: None,
            });

            for o in h_off..=latch_off {
                if delete[o] {
                    continue;
                }
                if let Some((ArmMemOp::Ldr, rdst, loff)) = as_r9_word_mem(&insts[o])
                    && loff == r9off
                {
                    let rdst_m = rdst.mask();
                    let mut folded = false;
                    if allow_extra {
                        for k in (o + 1)..=(o + 4).min(latch_off) {
                            if delete[k] {
                                continue;
                            }
                            if cfg.in_asm[k] {
                                break;
                            }
                            if cfg.it_mask[k] {
                                // A predicated read of `rdst` still needs the reload.
                                if (insts[k].use_def_masks(true).0 & rdst_m) != 0 {
                                    break;
                                }
                                continue;
                            }
                            if is_bb_barrier(&insts[k]) && !matches!(insts[k], ArmInst::It { .. }) {
                                break;
                            }
                            let (cu, cd) = insts[k].use_def_masks(false);
                            if (cu & rdst_m) == 0 {
                                if (cd & rdst_m) != 0 {
                                    break;
                                }
                                continue;
                            }
                            if let ArmInst::WideMul {
                                op,
                                rd_lo,
                                rd_hi,
                                rn,
                                rm,
                                cond: None,
                            } = &mut insts[k]
                            {
                                let is_acc = op.is_acc();
                                let dst_kills_old = !is_acc && (*rd_lo == rdst || *rd_hi == rdst);
                                if (*rn == rdst || *rm == rdst)
                                    && (!is_acc || (*rd_lo != rdst && *rd_hi != rdst))
                                    && (dst_kills_old || (cfg.live_after[k] & rdst_m) == 0)
                                {
                                    if *rn == rdst {
                                        *rn = rfree;
                                    }
                                    if *rm == rdst {
                                        *rm = rfree;
                                    }
                                    delete[o] = true;
                                    folded = true;
                                }
                            } else if (cfg.live_after[k] & rdst_m) == 0
                                && substitute_hoisted_consumer(&mut insts[k], rdst, rfree)
                            {
                                delete[o] = true;
                                folded = true;
                            }
                            break;
                        }
                    }
                    if !folded {
                        insts[o] = ArmInst::Mov {
                            dst: rdst,
                            src: MovSrc::Reg(rfree),
                            set_flags: false,
                            cond: None,
                        };
                    }
                }
            }
        }

        if !prefix.is_empty() {
            insert_before.insert(h_off, prefix);
            hoisted_any[h_off] = true;
        }
    }

    if !newly_pushed.is_empty()
        && let Some(poff) = entry_push_off
    {
        let mut all_cs = pushed_cs;
        all_cs.extend(newly_pushed);
        let mut push_regs = all_cs.clone();
        push_regs.push(ArmReg::LR);
        let mut pop_regs = all_cs;
        pop_regs.push(ArmReg::PC);
        insts[poff] = ArmInst::Push(format_reg_list(&push_regs));
        let pop_list = format_reg_list(&pop_regs);
        for inst in insts.iter_mut() {
            if let ArmInst::Pop(list) = inst
                && list.contains("pc")
            {
                *list = pop_list.clone();
            }
        }
    }

    if insert_before.is_empty() && !delete.iter().any(|&d| d) {
        return;
    }
    let mut rebuilt = Vec::with_capacity(len + 16);
    for (idx, inst) in insts.drain(..).enumerate() {
        if let Some(mut pref) = insert_before.remove(&idx) {
            rebuilt.append(&mut pref);
        }
        if !delete[idx] {
            rebuilt.push(inst);
        }
    }
    *insts = rebuilt;
}
