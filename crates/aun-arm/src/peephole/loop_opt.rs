//! Typed LIR ARM Cortex-M33 post-schedule loop and IT-clamp peepholes (#292, #629, #755, #759, #772, #774).
//!
//! Replaces the string-based passes in legacy `peephole_loop.rs` with typed `Vec<ArmInst>` passes
//! backed by [`ArmFnCfg`].

use std::collections::{HashMap, HashSet};

use aun_ir::lir_opt::LabelIndex;

use crate::lir::{
    ArmCond, ArmInst, ArmReg, DpOp, DpRhs, ExtOp, Mov16Imm, MovSrc, ShiftAmt, ShiftOp, ShiftSpec,
    parse_stream, render_stream, split_fn_units,
};
use crate::lir_cfg::{
    ArmFnCfg, are_flags_dead_after_in_bb, as_cmp_imm, as_mov_rr, branch_target, is_bb_barrier,
    is_non_code, is_uncond_term,
};

use super::cfg_cleanup::retain_not_deleted;

/// Runs all post-schedule loop peepholes on a single typed function chunk (`#755`, `#759`, `#774`).
pub(crate) fn optimize_arm_loops_lir(insts: &mut Vec<ArmInst>) {
    fold_mov_before_adc_sbc_lir(insts);
    fold_sub_shr_shl_to_uxt_lir(insts);
    hoist_loop_const_index_bias_lir(insts);
    eliminate_redundant_mov_imm_lir(insts);
}

/// Text wrapper for `peephole/mod.rs` and unit tests.
pub(crate) fn optimize_arm_loops(asm: &str) -> String {
    let units = split_fn_units(parse_stream(asm));
    let mut out = Vec::new();
    for unit in units {
        let mut body = unit.items;
        optimize_arm_loops_lir(&mut body);
        out.extend(body);
    }
    render_stream(&out, asm.ends_with('\n'))
}

/// Folds `mov ra, rb; [0..=3 independent insts]; adc|sbc dst, srcs(ra)` -> `adc|sbc dst, srcs(rb)`
/// when `ra` is dead after the `adc`/`sbc` instruction (#755).
fn fold_mov_before_adc_sbc_lir(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut i = 0usize;

    while i < insts.len() {
        if !cfg.in_asm[i]
            && !cfg.it_mask[i]
            && let Some((ra, rb)) = as_mov_rr(&insts[i])
            && ra != rb
            && ra != ArmReg::R9
        {
            let ra_m = ra.mask();
            let rb_m = rb.mask();
            let mut forwarded = false;
            let max_k = (i + 5).min(insts.len());
            for (k, inst_k) in insts.iter_mut().enumerate().take(max_k).skip(i + 1) {
                if cfg.in_asm[k] || cfg.it_mask[k] {
                    break;
                }
                if is_non_code(inst_k) {
                    break;
                }
                if is_bb_barrier(inst_k) {
                    break;
                }
                if let ArmInst::Dp {
                    op: DpOp::Adc | DpOp::Sbc,
                    dst,
                    lhs,
                    rhs,
                    set_flags: false,
                    cond: None,
                } = inst_k
                {
                    let srcs_m = lhs.mask() | rhs.uses_mask();
                    if (srcs_m & ra_m) != 0 && (*dst == ra || (cfg.live_after[k] & ra_m) == 0) {
                        if *lhs == ra {
                            *lhs = rb;
                        }
                        if let DpRhs::Reg(r, _) = rhs
                            && *r == ra
                        {
                            *r = rb;
                        }
                        delete[i] = true;
                        i = k + 1;
                        forwarded = true;
                        break;
                    }
                }
                let (ku, kd) = inst_k.use_def_masks(false);
                if ((ku | kd) & ra_m) != 0 || (kd & rb_m) != 0 {
                    break;
                }
            }
            if forwarded {
                continue;
            }
        }
        i += 1;
    }
    retain_not_deleted(insts, &delete);
}

/// Folds `lsr|lsrs|asr|asrs rQ, rU, #16|#8; [0..=3 independent insts]; sub rDst, rU, rQ, lsl #16|#8`
/// into `uxth rDst, rU` / `uxtb rDst, rU` (#759).
fn fold_sub_shr_shl_to_uxt_lir(insts: &mut [ArmInst]) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    for i in 0..insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            continue;
        }
        let ArmInst::Shift {
            op: ShiftOp::Lsr | ShiftOp::Asr,
            dst: rq,
            lhs: ru,
            amt: ShiftAmt::Imm(sh @ (8 | 16)),
            cond: None,
            ..
        } = insts[i]
        else {
            continue;
        };
        if !rq.is_gp() || !ru.is_gp() || rq == ru {
            continue;
        }
        let ext_op = if sh == 16 { ExtOp::Uxth } else { ExtOp::Uxtb };
        let rq_m = rq.mask();
        let ru_m = ru.mask();
        let max_k = (i + 5).min(insts.len());
        for (k, inst_k) in insts.iter_mut().enumerate().take(max_k).skip(i + 1) {
            if cfg.in_asm[k] || cfg.it_mask[k] {
                break;
            }
            if is_non_code(inst_k) || is_bb_barrier(inst_k) {
                break;
            }
            if let ArmInst::Dp {
                op: DpOp::Sub,
                dst,
                lhs,
                rhs:
                    DpRhs::Reg(
                        rm,
                        Some(ShiftSpec {
                            op: ShiftOp::Lsl,
                            amt: Some(sh2),
                        }),
                    ),
                set_flags: false,
                cond: None,
            } = *inst_k
                && dst.is_gp()
                && lhs == ru
                && rm == rq
                && sh2 == sh
            {
                *inst_k = ArmInst::Ext {
                    op: ext_op,
                    dst,
                    src: ru,
                    cond: None,
                };
                break;
            }
            let (_, kd) = inst_k.use_def_masks(false);
            if (kd & (rq_m | ru_m)) != 0 {
                break;
            }
        }
    }
}

/// Hoists loop-invariant constant index bias `(idx -/+ c) << sh` into the loop preheader's
/// base pointer register (`sub/add rBase, rBase, #(c << sh)`) when `rBase` is exclusively used
/// with that exact bias inside the loop and unread after the loop (#755, #772).
fn hoist_loop_const_index_bias_lir(insts: &mut Vec<ArmInst>) {
    loop {
        if insts.len() < 4 {
            return;
        }
        let cfg = ArmFnCfg::build(insts);
        let labels = LabelIndex::build(insts, ArmInst::label_name);
        let fn_start = insts
            .iter()
            .position(
                |i| matches!(i, ArmInst::Label(l) if !l.starts_with('.') && !l.contains("__bb")),
            )
            .unwrap_or(0);
        let fn_end = insts.len();

        struct BiasRewrite {
            ins_pos: usize,
            pre_inst: ArmInst,
            delete_indices: HashSet<usize>,
            replacements: Vec<(usize, ArmInst)>,
        }
        let mut rewrite: Option<BiasRewrite> = None;

        for back in fn_start..fn_end {
            if cfg.in_asm[back] {
                continue;
            }
            let Some((_, target)) = branch_target(&insts[back]) else {
                continue;
            };
            let Some(hdr) = labels.get(target) else {
                continue;
            };
            if hdr >= back || hdr <= fn_start {
                continue;
            }
            // No inline asm or calls inside the loop.
            if (hdr..=back)
                .any(|k| cfg.in_asm[k] || matches!(insts[k], ArmInst::Bl(_) | ArmInst::Blx(_)))
            {
                continue;
            }
            // No branch outside `hdr..=back` jumps to `target`.
            let has_external_jump = (fn_start..fn_end).any(|k| {
                !(hdr..=back).contains(&k)
                    && branch_target(&insts[k]).is_some_and(|(_, t)| t == target)
            });
            if has_external_jump {
                continue;
            }
            // Find preheader insertion point (just before any `.balign` preceding `hdr`).
            let mut ins_pos = hdr;
            while ins_pos > fn_start {
                match &insts[ins_pos - 1] {
                    ArmInst::Blank => ins_pos -= 1,
                    ArmInst::Directive(d) if d.trim().starts_with(".balign") => ins_pos -= 1,
                    _ => break,
                }
            }
            if ins_pos <= fn_start || is_uncond_term(&insts[ins_pos - 1], cfg.it_mask[ins_pos - 1])
            {
                continue;
            }

            struct MatchPair {
                sub_idx: usize,
                add_idx: usize,
                is_sub: bool,
                byte_off: u32,
                dst: ArmReg,
                base: ArmReg,
                idx: ArmReg,
                sh: u8,
            }
            let mut by_base: HashMap<ArmReg, Vec<MatchPair>> = HashMap::new();

            for j in (hdr + 1)..back.saturating_sub(1) {
                if cfg.in_asm[j] || cfg.it_mask[j] {
                    continue;
                }
                let ArmInst::Dp {
                    op: op @ (DpOp::Sub | DpOp::Add),
                    dst: r_tmp,
                    lhs: r_idx,
                    rhs: DpRhs::Imm { val: imm_i, .. },
                    set_flags: sets_flags,
                    cond: None,
                } = insts[j]
                else {
                    continue;
                };
                if !r_tmp.is_sched_gp()
                    || !r_idx.is_sched_gp()
                    || r_tmp == r_idx
                    || !(1..=255).contains(&imm_i)
                {
                    continue;
                }
                let is_sub = op == DpOp::Sub;
                let imm = imm_i as u32;

                let mut found_add: Option<(usize, ArmReg, ArmReg, u8)> = None;
                let max_k = (j + 6).min(back);
                for (k, inst_k) in insts.iter().enumerate().take(max_k).skip(j + 1) {
                    if cfg.in_asm[k] || cfg.it_mask[k] {
                        break;
                    }
                    if is_non_code(inst_k) {
                        continue;
                    }
                    if matches!(inst_k, ArmInst::Label(_) | ArmInst::Directive(_)) {
                        break;
                    }
                    if let ArmInst::Dp {
                        op: DpOp::Add,
                        dst: r_dst,
                        lhs: r_base,
                        rhs:
                            DpRhs::Reg(
                                r_tmp2,
                                Some(ShiftSpec {
                                    op: ShiftOp::Lsl,
                                    amt: Some(sh),
                                }),
                            ),
                        set_flags: false,
                        cond: None,
                    } = *inst_k
                        && r_dst.is_sched_gp()
                        && r_base.is_sched_gp()
                        && r_tmp2 == r_tmp
                        && sh <= 3
                    {
                        found_add = Some((k, r_dst, r_base, sh));
                        break;
                    }
                    if is_bb_barrier(inst_k) {
                        break;
                    }
                    let (ku, kd) = inst_k.use_def_masks(false);
                    if ((ku | kd) & r_tmp.mask()) != 0 || (kd & r_idx.mask()) != 0 {
                        break;
                    }
                }
                let Some((add_k, r_dst, r_base, sh)) = found_add else {
                    continue;
                };
                if r_base == ArmReg::R9 || r_base == r_tmp || r_base == r_idx || r_dst == r_base {
                    continue;
                }
                if ((j + 1)..add_k).any(|m| (insts[m].use_def_masks(false).1 & r_base.mask()) != 0)
                {
                    continue;
                }
                let Some(byte_off) = imm.checked_shl(u32::from(sh)) else {
                    continue;
                };
                if byte_off == 0 || byte_off > 4095 {
                    continue;
                }
                if sets_flags && !are_flags_dead_after_in_bb(insts, &cfg, j + 1, back + 1) {
                    continue;
                }
                if r_dst != r_tmp && (cfg.live_after[add_k] & r_tmp.mask()) != 0 {
                    continue;
                }
                by_base.entry(r_base).or_default().push(MatchPair {
                    sub_idx: j,
                    add_idx: add_k,
                    is_sub,
                    byte_off,
                    dst: r_dst,
                    base: r_base,
                    idx: r_idx,
                    sh,
                });
            }

            let mut sorted_bases: Vec<(ArmReg, Vec<MatchPair>)> = by_base.into_iter().collect();
            sorted_bases.sort_unstable_by_key(|&(b, _)| b.0);
            for (base, pairs) in sorted_bases {
                if pairs.is_empty() {
                    continue;
                }
                let (is_sub, byte_off) = (pairs[0].is_sub, pairs[0].byte_off);
                if !pairs
                    .iter()
                    .all(|p| p.is_sub == is_sub && p.byte_off == byte_off)
                {
                    continue;
                }
                let base_m = base.mask();
                // Every mention of `base` in `(hdr + 1)..=back` must be one of `pairs`'s `add_idx`.
                let all_uses_matched = ((hdr + 1)..=back).all(|k| {
                    if is_non_code(&insts[k]) {
                        return true;
                    }
                    let (u, d) = insts[k].use_def_masks(cfg.it_mask[k]);
                    ((u | d) & base_m) == 0 || pairs.iter().any(|p| p.add_idx == k)
                });
                if !all_uses_matched {
                    continue;
                }
                // Verify `base` is unread after the loop in this function.
                let unread_after = ((back + 1)..fn_end).all(|k| {
                    if is_non_code(&insts[k])
                        || matches!(insts[k], ArmInst::Label(_) | ArmInst::Directive(_))
                    {
                        return true;
                    }
                    if matches!(insts[k], ArmInst::Pop(_)) {
                        return true;
                    }
                    let (u, d) = insts[k].use_def_masks(cfg.it_mask[k]);
                    ((u | d) & base_m) == 0
                });
                if !unread_after {
                    continue;
                }

                let pre_inst = ArmInst::Dp {
                    op: if is_sub { DpOp::Sub } else { DpOp::Add },
                    dst: base,
                    lhs: base,
                    rhs: DpRhs::Imm {
                        val: i64::from(byte_off),
                        hex: false,
                    },
                    set_flags: false,
                    cond: None,
                };
                let mut delete_indices = HashSet::new();
                let mut replacements = Vec::new();
                for p in &pairs {
                    delete_indices.insert(p.sub_idx);
                    replacements.push((
                        p.add_idx,
                        ArmInst::Dp {
                            op: DpOp::Add,
                            dst: p.dst,
                            lhs: p.base,
                            rhs: DpRhs::Reg(
                                p.idx,
                                Some(ShiftSpec {
                                    op: ShiftOp::Lsl,
                                    amt: Some(p.sh),
                                }),
                            ),
                            set_flags: false,
                            cond: None,
                        },
                    ));
                }
                rewrite = Some(BiasRewrite {
                    ins_pos,
                    pre_inst,
                    delete_indices,
                    replacements,
                });
                break;
            }
            if rewrite.is_some() {
                break;
            }
        }

        drop(labels);
        let Some(BiasRewrite {
            ins_pos,
            pre_inst,
            delete_indices,
            replacements,
        }) = rewrite
        else {
            break;
        };
        for (idx, repl) in replacements {
            insts[idx] = repl;
        }
        let mut rebuilt = Vec::with_capacity(insts.len() + 1);
        for (idx, inst) in std::mem::take(insts).into_iter().enumerate() {
            if idx == ins_pos {
                rebuilt.push(pre_inst.clone());
            }
            if !delete_indices.contains(&idx) {
                rebuilt.push(inst);
            }
        }
        *insts = rebuilt;
    }
}

/// Eliminates redundant `mov`/`movs`/`movw rD, #imm` within a basic block when `rD` already
/// holds `#imm` (and, for `movs`, NZCV flags are dead before being overwritten) (#774).
fn eliminate_redundant_mov_imm_lir(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut known_imm: [Option<u32>; 15] = [None; 15];

    for (i, inst) in insts.iter().enumerate() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            known_imm = [None; 15];
            continue;
        }
        if is_non_code(inst) {
            continue;
        }
        if matches!(inst, ArmInst::Label(_) | ArmInst::Directive(_)) {
            known_imm = [None; 15];
            continue;
        }
        match inst {
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                set_flags,
                cond: None,
            } if dst.is_sched_gp() && *val >= 0 => {
                let v = *val as u32;
                let idx = dst.0 as usize;
                if known_imm[idx] == Some(v)
                    && (!*set_flags || are_flags_dead_after_in_bb(insts, &cfg, i + 1, insts.len()))
                {
                    delete[i] = true;
                    continue;
                }
                known_imm[idx] = Some(v);
                continue;
            }
            ArmInst::Movw {
                dst,
                imm: Mov16Imm::Imm { val, .. },
                cond: None,
            } if dst.is_sched_gp() => {
                let idx = dst.0 as usize;
                if known_imm[idx] == Some(*val) {
                    delete[i] = true;
                    continue;
                }
                known_imm[idx] = Some(*val);
                continue;
            }
            ArmInst::Movt {
                dst,
                imm: Mov16Imm::Imm { val: hi, .. },
                cond: None,
            } if dst.is_sched_gp() => {
                let idx = dst.0 as usize;
                if let Some(cur) = known_imm[idx].as_mut() {
                    *cur = (*cur & 0xFFFF) | ((*hi & 0xFFFF) << 16);
                }
                continue;
            }
            ArmInst::Push(_) => continue,
            _ if is_bb_barrier(inst) => {
                known_imm = [None; 15];
                continue;
            }
            ArmInst::Raw(s) => {
                let mn = s.split_whitespace().next().unwrap_or("");
                if mn.starts_with("ldm") || mn.starts_with("stm") || mn == "ldrd" {
                    known_imm = [None; 15];
                } else {
                    let (u, d) = inst.use_def_masks(false);
                    let m = u | d;
                    for (r, slot) in known_imm.iter_mut().enumerate() {
                        if (m & (1u16 << r)) != 0 {
                            *slot = None;
                        }
                    }
                }
                continue;
            }
            _ => {
                let (_, d) = inst.use_def_masks(false);
                for (r, slot) in known_imm.iter_mut().enumerate() {
                    if (d & (1u16 << r)) != 0 {
                        *slot = None;
                    }
                }
            }
        }
    }
    retain_not_deleted(insts, &delete);
}

fn usat_bits_for_max(hi: u32) -> Option<u8> {
    let span = hi.checked_add(1)?;
    if span.is_power_of_two() && (1..=31).contains(&span.trailing_zeros()) {
        Some(span.trailing_zeros() as u8)
    } else {
        None
    }
}

/// Collapses already-IT-converted `[0, 2^k - 1]` clamps (including VRP-unsigned `hi`/`ls`
/// upper-bound sequences emitted after #793) into single-cycle `usat rD, #k, rX`
/// (#292, #629, #631, #632).
pub(crate) fn collapse_it_sat_clamps_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    if n < 6 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;

    let cond_mov_imm = |inst: &ArmInst, want: ArmCond| -> Option<(ArmReg, u32)> {
        match *inst {
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                set_flags: false,
                cond: Some(c),
            } if c == want && dst.is_gp() && val >= 0 => Some((dst, val as u32)),
            _ => None,
        }
    };
    let cond_mov_reg = |inst: &ArmInst, want: ArmCond| -> Option<(ArmReg, ArmReg)> {
        match *inst {
            ArmInst::Mov {
                dst,
                src: MovSrc::Reg(src),
                set_flags: false,
                cond: Some(c),
            } if c == want && dst.is_gp() && src.is_gp() => Some((dst, src)),
            _ => None,
        }
    };

    while i < n {
        // Pattern 1 (6 insns):
        //   cmp rX, #0; it lt; movlt rX, #0; cmp rX, #hi; it gt|hi; movgt|movhi rX, #hi
        if i + 5 < n
            && !cfg.in_asm[i]
            && let Some((rx, 0)) = as_cmp_imm(&insts[i])
            && matches!(&insts[i + 1], ArmInst::It { mask, cond: ArmCond::Lt } if mask.is_empty())
            && cond_mov_imm(&insts[i + 2], ArmCond::Lt) == Some((rx, 0))
            && let Some((rx2, hi)) = as_cmp_imm(&insts[i + 3])
            && rx2 == rx
            && let ArmInst::It {
                mask,
                cond: hi_cond @ (ArmCond::Gt | ArmCond::Hi),
            } = &insts[i + 4]
            && mask.is_empty()
            && cond_mov_imm(&insts[i + 5], *hi_cond) == Some((rx, hi))
            && let Some(k) = usat_bits_for_max(hi)
        {
            out.push(ArmInst::Sat {
                signed: false,
                dst: rx,
                bits: k,
                src: rx,
                shift: None,
                cond: None,
            });
            i += 6;
            continue;
        }

        // Pattern 2 (7 insns) & Pattern 3 (8 insns):
        //   cmp rX, #hi; ite hi|gt; movhi|movgt rT, #hi; movls|movle rT, rX; cmp rX, #0; ...
        if i + 6 < n
            && !cfg.in_asm[i]
            && let Some((rx, hi)) = as_cmp_imm(&insts[i])
            && let Some(k) = usat_bits_for_max(hi)
            && let ArmInst::It { mask, cond } = &insts[i + 1]
            && mask == "e"
            && let Some((c_hi, c_ls)) = match cond {
                ArmCond::Hi => Some((ArmCond::Hi, ArmCond::Ls)),
                ArmCond::Gt => Some((ArmCond::Gt, ArmCond::Le)),
                _ => None,
            }
            && let Some((rt, v_hi)) = cond_mov_imm(&insts[i + 2], c_hi)
            && v_hi == hi
            && cond_mov_reg(&insts[i + 3], c_ls) == Some((rt, rx))
            && as_cmp_imm(&insts[i + 4]) == Some((rx, 0))
        {
            if matches!(&insts[i + 5], ArmInst::It { mask, cond: ArmCond::Lt } if mask.is_empty())
                && cond_mov_imm(&insts[i + 6], ArmCond::Lt) == Some((rt, 0))
            {
                out.push(ArmInst::Sat {
                    signed: false,
                    dst: rt,
                    bits: k,
                    src: rx,
                    shift: None,
                    cond: None,
                });
                i += 7;
                continue;
            }
            if i + 7 < n
                && matches!(&insts[i + 5], ArmInst::It { mask, cond: ArmCond::Lt } if mask == "e")
                && let Some((rd, 0)) = cond_mov_imm(&insts[i + 6], ArmCond::Lt)
                && cond_mov_reg(&insts[i + 7], ArmCond::Ge) == Some((rd, rt))
                && (rt == rd || (cfg.live_after[i + 7] & rt.mask()) == 0)
            {
                out.push(ArmInst::Sat {
                    signed: false,
                    dst: rd,
                    bits: k,
                    src: rx,
                    shift: None,
                    cond: None,
                });
                i += 8;
                continue;
            }
        }

        out.push(insts[i].clone());
        i += 1;
    }
    *insts = out;
}

/// Text wrapper for `peephole/mod.rs` until Phase 4.3.2f runs on a single typed stream.
pub(crate) fn collapse_it_sat_clamps(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    collapse_it_sat_clamps_lir(&mut insts);
    render_stream(&insts, true)
}
