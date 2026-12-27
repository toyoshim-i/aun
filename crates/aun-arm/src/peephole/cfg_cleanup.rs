//! Typed LIR CFG-liveness-backed post-DSP cleanup passes (#628, #629, #630, #652, #667, #719).
//!
//! Operates directly on `Vec<ArmInst>` with a single shared [`ArmFnCfg`], retiring the legacy
//! 2,490-line string-based `peephole_cfg_ext.rs`.

use std::collections::{HashMap, HashSet};

use crate::lir::{
    ArmAddr, ArmInst, ArmReg, DpOp, DpRhs, MovSrc, ShiftSpec, parse_stream, render_stream,
};
use crate::lir_cfg::{
    ArmFnCfg, addr_base_reg, as_mov_rr, as_sat_foldable_shift, as_zero_offset_mem, branch_target,
    is_bb_barrier, next_insn_in_bb, nonflags_single_dst_reg, prev_insn_in_bb,
    set_nonflags_single_dst_reg,
};

/// #628: Fold `asr`/`lsl rT, rN, #k` into a following `ssat`/`usat rD, #bits, rT`
/// (`-> ssat/usat rD, #bits, rN, asr/lsl #k`) using exact CFG liveness so shifts right before
/// a loop backedge or branch fold whenever `rT` dies (or `rD == rT`).
/// Also folds across an intervening dead `mov rM, rT`.
pub(crate) fn fold_shift_into_sat(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut i = 0usize;
    while i < insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        let Some((sh_op, rt, rn, k)) = as_sat_foldable_shift(&insts[i]) else {
            i += 1;
            continue;
        };
        let Some(n1) = next_insn_in_bb(insts, i + 1) else {
            i += 1;
            continue;
        };
        if cfg.in_asm[n1] || cfg.it_mask[n1] {
            i += 1;
            continue;
        }
        // Form A: `asr/lsl rT, rN, #k; ssat/usat rD, #bits, rT`
        if let ArmInst::Sat {
            dst: rd,
            src,
            shift: None,
            cond: None,
            ..
        } = insts[n1]
            && src == rt
            && (rd == rt || (cfg.live_after[n1] & rt.mask()) == 0)
        {
            if let ArmInst::Sat { src, shift, .. } = &mut insts[n1] {
                *src = rn;
                *shift = Some(ShiftSpec {
                    op: sh_op,
                    amt: Some(k),
                });
            }
            delete[i] = true;
            i = n1 + 1;
            continue;
        }
        // Form B: `asr/lsl rT, rN, #k; mov rM, rT; ssat/usat rD, #bits, rM`
        if let Some((rm, mov_src)) = as_mov_rr(&insts[n1])
            && mov_src == rt
            && let Some(n2) = next_insn_in_bb(insts, n1 + 1)
            && !cfg.in_asm[n2]
            && !cfg.it_mask[n2]
            && let ArmInst::Sat {
                dst: rd,
                src,
                shift: None,
                cond: None,
                ..
            } = insts[n2]
            && src == rm
            && (rd == rt || (cfg.live_after[n2] & rt.mask()) == 0)
            && (rd == rm || (cfg.live_after[n2] & rm.mask()) == 0)
        {
            if let ArmInst::Sat { src, shift, .. } = &mut insts[n2] {
                *src = rn;
                *shift = Some(ShiftSpec {
                    op: sh_op,
                    amt: Some(k),
                });
            }
            delete[i] = true;
            delete[n1] = true;
            i = n2 + 1;
            continue;
        }
        i += 1;
    }
    retain_not_deleted(insts, &delete);
}

/// #719: Collapses adjacent intra-BB `mov rA, rB; mov rC, rA` copy chains when `rA` dies:
/// - Ping-pong `mov r0, r3; mov r3, r0` -> both deleted.
/// - Two-hop `mov r3, r4; mov r12, r3` -> `mov r12, r4`.
pub(crate) fn coalesce_mov_chains(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut i = 0usize;
    while i < insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        if let Some((ra, rb)) = as_mov_rr(&insts[i])
            && ra != rb
            && let Some(n1) = next_insn_in_bb(insts, i + 1)
            && !cfg.in_asm[n1]
            && !cfg.it_mask[n1]
            && let Some((rc, ra2)) = as_mov_rr(&insts[n1])
            && ra2 == ra
            && (cfg.live_after[n1] & ra.mask()) == 0
        {
            if rc == rb {
                delete[i] = true;
                delete[n1] = true;
            } else {
                insts[i] = ArmInst::Mov {
                    dst: rc,
                    src: MovSrc::Reg(rb),
                    set_flags: false,
                    cond: None,
                };
                delete[n1] = true;
            }
            i = n1 + 1;
            continue;
        }
        i += 1;
    }
    retain_not_deleted(insts, &delete);
}

/// #629 / #667: Forward `mov rT, rS` into a following `str`/`strh`/`strb rT, [rBase...]`
/// across up to 4 unrelated instructions using exact CFG liveness when `rT` dies after the store,
/// does not appear in the addressing operand, and forwarding `rS` cannot cause ARM UNPREDICTABLE
/// writeback (`Rt == Rn`).
pub(crate) fn forward_mov_into_store(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut i = 0usize;
    while i < insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        if let Some((rt, rs)) = as_mov_rr(&insts[i])
            && rt != rs
        {
            let rt_m = rt.mask();
            let rs_m = rs.mask();
            let mut cur = i + 1;
            let mut steps = 0usize;
            let mut folded_at: Option<usize> = None;
            while steps <= 4 {
                let Some(k) = next_insn_in_bb(insts, cur) else {
                    break;
                };
                if cfg.in_asm[k] || cfg.it_mask[k] || is_bb_barrier(&insts[k]) {
                    break;
                }
                if let ArmInst::Mem {
                    op,
                    reg: sval,
                    addr,
                    cond: None,
                } = &insts[k]
                    && !op.is_load()
                    && *sval == rt
                    && (addr.addr_regs_mask() & rt_m) == 0
                    && !(addr.writeback_mask() != 0 && addr_base_reg(addr) == rs)
                    && (cfg.live_after[k] & rt_m) == 0
                {
                    if let ArmInst::Mem { reg, .. } = &mut insts[k] {
                        *reg = rs;
                    }
                    delete[i] = true;
                    folded_at = Some(k);
                    break;
                }
                let (ku, kd) = insts[k].use_def_masks(false);
                if (ku & rt_m) != 0 || (kd & (rt_m | rs_m)) != 0 {
                    break;
                }
                cur = k + 1;
                steps += 1;
            }
            if let Some(k) = folded_at {
                i = k + 1;
                continue;
            }
        }
        i += 1;
    }
    retain_not_deleted(insts, &delete);
}

/// #630: Retarget a non-flag-setting single-destination ALU or non-writeback load `mn rT, <rhs>`
/// directly to `rD` when a later `mov rD, rT` in the same BB copies it across up to 16 independent
/// instructions and `rT` is dead on all outgoing CFG edges after the `mov`.
pub(crate) fn coalesce_alu_mov_across_independent(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    for _ in 0..4 {
        let cfg = ArmFnCfg::build(insts);
        let mut changed = false;
        let mut i = 0usize;
        while i < insts.len() {
            if cfg.in_asm[i] || cfg.it_mask[i] {
                i += 1;
                continue;
            }
            let Some(rt) = nonflags_single_dst_reg(&insts[i]) else {
                i += 1;
                continue;
            };
            let mask_rt = rt.mask();
            let mut touched = 0u16;
            let mut steps = 0usize;
            let mut j = i + 1;
            let mut matched: Option<(usize, ArmReg)> = None;
            while j < insts.len() && steps < 16 {
                if cfg.in_asm[j] || cfg.it_mask[j] {
                    break;
                }
                if matches!(
                    insts[j],
                    ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_)
                ) {
                    j += 1;
                    continue;
                }
                if is_bb_barrier(&insts[j]) {
                    break;
                }
                if let Some((rd, rs)) = as_mov_rr(&insts[j])
                    && rs == rt
                    && rd != rt
                {
                    if (touched & rd.mask()) == 0 && (cfg.live_after[j] & mask_rt) == 0 {
                        matched = Some((j, rd));
                    }
                    break;
                }
                let (u, d) = insts[j].use_def_masks(false);
                if ((u | d) & mask_rt) != 0 {
                    break;
                }
                touched |= u | d;
                steps += 1;
                j += 1;
            }
            if let Some((mov_idx, rd)) = matched {
                set_nonflags_single_dst_reg(&mut insts[i], rd);
                insts.remove(mov_idx);
                changed = true;
                // Recompute CFG liveness so `live_after` reflects the widened live range of `rd`.
                break;
            }
            i += 1;
        }
        if !changed {
            break;
        }
    }
}

/// #652: Folds `add rT, rBase, #imm; <0..=3 unrelated insns>; str|ldr rVal, [rT, #0]` into
/// `str|ldr rVal, [rBase, #imm]` when `rT` dies at the memory op and `0 <= imm <= 4095`.
pub(crate) fn fold_add_imm_zero_mem(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    for i in 0..insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            continue;
        }
        let ArmInst::Dp {
            op: DpOp::Add,
            dst: rt,
            lhs: rbase,
            rhs: DpRhs::Imm { val: imm, .. },
            set_flags: false,
            cond: None,
        } = insts[i]
        else {
            continue;
        };
        if !rt.is_gp() || !rbase.is_gp() || rt == rbase || !(0..=4095).contains(&imm) {
            continue;
        }
        let rt_m = rt.mask();
        let rb_m = rbase.mask();
        let mut cur = i + 1;
        let mut steps = 0usize;
        while steps < 4 {
            let Some(k) = next_insn_in_bb(insts, cur) else {
                break;
            };
            if cfg.in_asm[k] || cfg.it_mask[k] || is_bb_barrier(&insts[k]) {
                break;
            }
            let (ku, kd) = insts[k].use_def_masks(false);
            if (ku & rt_m) != 0 {
                if let Some((op, rval, base)) = as_zero_offset_mem(&insts[k])
                    && base == rt
                    && (cfg.live_after[k] & rt_m) == 0
                    && (op.is_load() || rval != rt)
                {
                    if let ArmInst::Mem { addr, .. } = &mut insts[k] {
                        *addr = ArmAddr::BaseImm {
                            base: rbase,
                            off: imm as i32,
                            explicit_zero: imm == 0,
                        };
                    }
                    delete[i] = true;
                }
                break;
            }
            if (kd & (rt_m | rb_m)) != 0 {
                break;
            }
            cur = k + 1;
            steps += 1;
        }
    }
    retain_not_deleted(insts, &delete);
}

/// #719: Hoists a phi-join `mov rDst, rPhi` out of a join label `join:` onto its incoming edges
/// when `join:` is entered by fallthrough from `mov rPhi, rSrc` plus one or more unconditional
/// `b join` cold branches, and `rPhi` dies immediately after `mov rDst, rPhi`.
pub(crate) fn hoist_phi_join_mov(insts: &mut Vec<ArmInst>) {
    if insts.len() < 4 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    if cfg.in_asm.iter().any(|&x| x)
        || insts.iter().any(|i| {
            matches!(i, ArmInst::Tbb { .. })
                || matches!(i, ArmInst::Raw(s) if s.trim().starts_with("tbh "))
        })
    {
        return;
    }

    let mut uncond_b_srcs: HashMap<String, Vec<usize>> = HashMap::new();
    let mut has_other_ref: HashSet<String> = HashSet::new();
    for (o, inst) in insts.iter().enumerate() {
        if let Some((cond, tgt)) = branch_target(inst) {
            if cond.is_none() && !cfg.it_mask[o] {
                uncond_b_srcs.entry(tgt.to_string()).or_default().push(o);
            } else {
                has_other_ref.insert(tgt.to_string());
            }
        }
    }

    let mut delete = vec![false; insts.len()];
    let mut prepend: HashMap<usize, Vec<ArmInst>> = HashMap::new();

    for l_off in 1..insts.len() {
        let ArmInst::Label(lbl) = &insts[l_off] else {
            continue;
        };
        if has_other_ref.contains(lbl) {
            continue;
        }
        let Some(br_srcs) = uncond_b_srcs.get(lbl) else {
            continue;
        };
        if br_srcs.is_empty() {
            continue;
        }
        let Some(prev_off) = prev_insn_in_bb(insts, l_off) else {
            continue;
        };
        if cfg.it_mask[prev_off] || delete[prev_off] {
            continue;
        }
        let Some(mov_off) = next_insn_in_bb(insts, l_off + 1) else {
            continue;
        };
        if cfg.it_mask[mov_off] || delete[mov_off] {
            continue;
        }
        let Some((rdst, rphi)) = as_mov_rr(&insts[mov_off]) else {
            continue;
        };
        if rdst == rphi || (cfg.live_after[mov_off] & rphi.mask()) != 0 {
            continue;
        }
        let Some((p_dst, p_src)) = as_mov_rr(&insts[prev_off]) else {
            continue;
        };
        if p_dst != rphi || p_src == rphi {
            continue;
        }

        // Rewrite fallthrough `mov rPhi, p_src` -> `mov rDst, p_src` (or delete if `rDst == p_src`).
        if rdst == p_src {
            delete[prev_off] = true;
        } else {
            insts[prev_off] = ArmInst::Mov {
                dst: rdst,
                src: MovSrc::Reg(p_src),
                set_flags: false,
                cond: None,
            };
        }
        // Update each cold `b lbl` edge to deliver the value in `rDst`.
        for &br_off in br_srcs {
            if let Some(bp) = prev_insn_in_bb(insts, br_off)
                && !cfg.it_mask[bp]
                && !delete[bp]
                && let Some((bd, bs)) = as_mov_rr(&insts[bp])
                && bd == rphi
            {
                if rdst == bs {
                    delete[bp] = true;
                } else {
                    insts[bp] = ArmInst::Mov {
                        dst: rdst,
                        src: MovSrc::Reg(bs),
                        set_flags: false,
                        cond: None,
                    };
                }
            } else {
                prepend.entry(br_off).or_default().push(ArmInst::Mov {
                    dst: rdst,
                    src: MovSrc::Reg(rphi),
                    set_flags: false,
                    cond: None,
                });
            }
        }
        delete[mov_off] = true;
    }

    if delete.iter().any(|&d| d) || !prepend.is_empty() {
        let mut rebuilt = Vec::with_capacity(insts.len() + prepend.len());
        for (idx, inst) in std::mem::take(insts).into_iter().enumerate() {
            if let Some(mut extra) = prepend.remove(&idx) {
                rebuilt.append(&mut extra);
            }
            if !delete[idx] {
                rebuilt.push(inst);
            }
        }
        *insts = rebuilt;
    }
}

/// Runs all typed LIR CFG-cleanup, constant-CSE/hoist, and TBB jump-table passes in sequence
/// (replaces legacy `peephole_cfg_ext::run_cfg_ext_opts` + `peephole_loop`'s unguarded TBB).
pub(crate) fn run_cfg_cleanup_lir(insts: &mut Vec<ArmInst>) {
    fold_shift_into_sat(insts);
    coalesce_mov_chains(insts);
    forward_mov_into_store(insts);
    coalesce_alu_mov_across_independent(insts);
    fold_add_imm_zero_mem(insts);
    super::const_cse::cse_movw_movt_after_cfg(insts);
    super::const_cse::hoist_loop_movw_movt(insts);
    super::tbb::lower_match_chains_to_tbb(insts);
    hoist_phi_join_mov(insts);
}

/// Transitional line-slice bridge used by `peephole_cfg::run_cfg_post_opts` until Phase 4.3.2d
/// runs the entire ARM peephole pipeline on a single typed `Vec<ArmInst>` stream.
pub(crate) fn run_cfg_cleanup_lines(lines: Vec<String>) -> Vec<String> {
    let text = lines.join("\n");
    let mut insts = parse_stream(&text);
    run_cfg_cleanup_lir(&mut insts);
    let rendered = render_stream(&insts, false);
    rendered
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect()
}

pub(crate) fn retain_not_deleted(insts: &mut Vec<ArmInst>, delete: &[bool]) {
    if !delete.iter().any(|&d| d) {
        return;
    }
    let mut idx = 0usize;
    insts.retain(|_| {
        let keep = !delete[idx];
        idx += 1;
        keep
    });
}
