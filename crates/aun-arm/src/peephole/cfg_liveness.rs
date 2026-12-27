//! Typed LIR CFG-liveness-backed post-DSP optimizations (#386, #387, #388, #389, #398, #399,
//! #502, #612, #613, #615, #635).
//!
//! Replaces the non-loop passes and top-level driver of legacy `peephole_cfg.rs` with pure
//! `Vec<ArmInst>` passes backed by [`ArmFnCfg`].

use std::collections::HashMap;

use aun_ir::lir_opt::LabelIndex;

use crate::lir::{
    ArmAddr, ArmCond, ArmInst, ArmMemOp, ArmReg, CmpOp, DpOp, DpRhs, ExtOp, MovSrc, Mul3Op, Mul4Op,
    ShiftAmt, ShiftOp, ShiftSpec, WideMulOp,
};
use crate::lir_cfg::{
    ArmFnCfg, as_mov_rr, as_r9_mem, is_bb_barrier, is_non_code, parse_reg_list_regs,
};

use super::cfg_cleanup::retain_not_deleted;

/// Returns `true` if `inst` is an unpredicated word `[r9, #off]` load/store on a GP register.
#[inline]
pub(crate) fn as_r9_word_mem(inst: &ArmInst) -> Option<(ArmMemOp, ArmReg, u32)> {
    let (op, reg, off) = as_r9_mem(inst)?;
    (matches!(op, ArmMemOp::Ldr | ArmMemOp::Str) && reg.is_gp()).then_some((op, reg, off))
}

/// Returns `true` if `insts` contains any `[r9, #off]` memory access.
fn has_r9_mem(insts: &[ArmInst]) -> bool {
    insts.iter().any(|i| as_r9_mem(i).is_some())
}

/// Runs all CFG-liveness-backed post-DSP optimizations (#386..#399, #502..#719, #939, #940)
/// directly on a single function's typed `Vec<ArmInst>`.
pub(crate) fn run_cfg_post_opts_lir(insts: &mut Vec<ArmInst>) {
    collapse_it_add_with_carry_lir(insts);
    super::loop_frame::forward_entry_invariant_reg_frame_spills_lir(insts);
    retarget_clobbering_spill_def_lir(insts);
    super::loop_hoist::demote_short_loop_cs_temps_lir(insts);
    super::loop_frame::fold_in_place_sat_temp_lir(insts);
    super::loop_hoist::hoist_loop_r9_loads_lir(insts, false);

    optimize_fn_chunk_lir(insts);
    super::loop_hoist::rotate_r9_bound_loops_lir(insts);

    let has_smlawb = insts.iter().any(|i| {
        matches!(
            i,
            ArmInst::Mul4 {
                op: Mul4Op::Smlawb,
                ..
            }
        )
    });
    if has_smlawb {
        super::loop_hoist::demote_short_loop_cs_temps_lir(insts);
    }
    if has_smlawb || has_r9_mem(insts) {
        super::loop_frame::fold_in_place_sat_temp_lir(insts);
        super::loop_hoist::hoist_loop_r9_loads_lir(insts, true);
    }
    super::cfg_cleanup::run_cfg_cleanup_lir(insts);
    if has_r9_mem(insts) {
        super::loop_hoist::hoist_loop_r9_loads_lir(insts, true);
        if super::loop_frame::retarget_multi_r9_reload_reg_lir(insts) {
            super::loop_hoist::hoist_loop_r9_loads_lir(insts, true);
        }
    }
}

/// Returns `true` for unpredicated instructions that never read or write CPSR flags.
fn is_flag_neutral_inst(inst: &ArmInst) -> bool {
    matches!(
        *inst,
        ArmInst::Mem { cond: None, .. }
            | ArmInst::Movw { cond: None, .. }
            | ArmInst::Movt { cond: None, .. }
            | ArmInst::WideMul { cond: None, .. }
            | ArmInst::Sat { cond: None, .. }
            | ArmInst::Mov {
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Dp {
                op: DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Orr | DpOp::Eor,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Shift {
                op: ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Mul3 {
                op: Mul3Op::Mul | Mul3Op::Smulwb,
                cond: None,
                ..
            }
            | ArmInst::Mul4 {
                op: Mul4Op::Smlawb | Mul4Op::Smmla,
                cond: None,
                ..
            }
            | ArmInst::Ext {
                op: ExtOp::Sxth | ExtOp::Uxth | ExtOp::Sxtb | ExtOp::Uxtb,
                cond: None,
                ..
            }
    )
}

/// Collapses the IT-block form of a 64-bit add-with-carry (#502, #612):
/// `add rSum, rA, rB; ...; cmp rSum, rA|rB; ite lo|hs; movcc rC, #1|#0; mov!cc rC, #0|#1;
///  ...; add rT, rX, rY[, sh]; add rD, rT, rC` -> `adds rSum, rA, rB; ...; adc rD, rX, rY[, sh]`.
fn collapse_it_add_with_carry_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    if n < 7 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let labels = LabelIndex::build(insts, ArmInst::label_name);
    let mut delete = vec![false; n];
    let mut replacements: Vec<(usize, ArmInst)> = Vec::new();

    let as_add_3reg = |inst: &ArmInst| -> Option<(ArmReg, ArmReg, ArmReg)> {
        match *inst {
            ArmInst::Dp {
                op: DpOp::Add,
                dst,
                lhs,
                rhs: DpRhs::Reg(rhs, None),
                set_flags: false,
                cond: None,
            } if dst.is_gp() && lhs.is_gp() && rhs.is_gp() => Some((dst, lhs, rhs)),
            _ => None,
        }
    };
    let as_add_opt_shift = |inst: &ArmInst| -> Option<(ArmReg, ArmReg, ArmReg, Option<ShiftSpec>)> {
        match *inst {
            ArmInst::Dp {
                op: DpOp::Add,
                dst,
                lhs,
                rhs: DpRhs::Reg(rhs, sh),
                set_flags: false,
                cond: None,
            } if dst.is_gp()
                && lhs.is_gp()
                && rhs.is_gp()
                && sh.is_none_or(|s| {
                    matches!(s.op, ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr) && s.amt.is_some()
                }) =>
            {
                Some((dst, lhs, rhs, sh))
            }
            _ => None,
        }
    };
    let as_mov_cc_imm = |inst: &ArmInst| -> Option<(ArmCond, ArmReg, i64)> {
        match *inst {
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                set_flags: false,
                cond: Some(cc),
            } if dst.is_gp() => Some((cc, dst, val)),
            _ => None,
        }
    };

    let mut i = 0usize;
    while i + 6 < n {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        let Some((rsum, ra, rb)) = as_add_3reg(&insts[i]) else {
            i += 1;
            continue;
        };
        let rsum_mask = rsum.mask();
        let mut mid_defs = 0u16;
        let mut cmp_i = i + 1;
        while cmp_i + 5 < n {
            if cfg.in_asm[cmp_i] {
                break;
            }
            if is_non_code(&insts[cmp_i]) {
                cmp_i += 1;
                continue;
            }
            if matches!(
                insts[cmp_i],
                ArmInst::Cmp {
                    op: CmpOp::Cmp,
                    cond: None,
                    ..
                }
            ) {
                break;
            }
            if !is_flag_neutral_inst(&insts[cmp_i]) {
                break;
            }
            let (_, d) = insts[cmp_i].use_def_masks(false);
            if (d & rsum_mask) != 0 {
                break;
            }
            mid_defs |= d;
            cmp_i += 1;
        }
        if cmp_i + 5 >= n || cfg.in_asm[cmp_i..=cmp_i + 3].contains(&true) {
            i += 1;
            continue;
        }
        let ArmInst::Cmp {
            op: CmpOp::Cmp,
            lhs: c0,
            rhs: DpRhs::Reg(c1, None),
            cond: None,
        } = insts[cmp_i]
        else {
            i += 1;
            continue;
        };
        let (rev_cmp, cmp_addend) = if c0 == rsum && (c1 == ra || c1 == rb) && rsum != c1 {
            (false, c1)
        } else if c1 == rsum && (c0 == ra || c0 == rb) && rsum != c0 {
            (true, c0)
        } else {
            i += 1;
            continue;
        };
        if (mid_defs & cmp_addend.mask()) != 0 {
            i += 1;
            continue;
        }
        let ArmInst::It {
            ref mask,
            cond: ite_cc,
        } = insts[cmp_i + 1]
        else {
            i += 1;
            continue;
        };
        if mask != "e" {
            i += 1;
            continue;
        }
        let (Some((cc1, rc, v1)), Some((cc2, rc2, v2))) = (
            as_mov_cc_imm(&insts[cmp_i + 2]),
            as_mov_cc_imm(&insts[cmp_i + 3]),
        ) else {
            i += 1;
            continue;
        };
        let ok_cc = if !rev_cmp {
            match (ite_cc, cc1, cc2) {
                (ArmCond::Lo, ArmCond::Lo, ArmCond::Hs) => v1 == 1 && v2 == 0,
                (ArmCond::Hs, ArmCond::Hs, ArmCond::Lo) => v1 == 0 && v2 == 1,
                _ => false,
            }
        } else {
            match (ite_cc, cc1, cc2) {
                (ArmCond::Hi, ArmCond::Hi, ArmCond::Ls) => v1 == 1 && v2 == 0,
                (ArmCond::Ls, ArmCond::Ls, ArmCond::Hi) => v1 == 0 && v2 == 1,
                _ => false,
            }
        };
        if !ok_cc || rc != rc2 || rc == rsum {
            i += 1;
            continue;
        }
        let rc_mask = rc.mask();
        let mut j = cmp_i + 4;
        while j + 1 < n
            && !cfg.in_asm[j]
            && is_flag_neutral_inst(&insts[j])
            && {
                let (u, d) = insts[j].use_def_masks(false);
                ((u | d) & rc_mask) == 0
            }
            && !as_add_3reg(&insts[j + 1]).is_some_and(|(_, x, y)| x == rc || y == rc)
        {
            j += 1;
        }
        if j + 1 >= n || cfg.in_asm[j] || cfg.in_asm[j + 1] {
            i += 1;
            continue;
        }
        let (Some((rt, x, y, sh_suffix)), Some((rd, p, q))) =
            (as_add_opt_shift(&insts[j]), as_add_3reg(&insts[j + 1]))
        else {
            i += 1;
            continue;
        };
        let (adc_a, adc_b, adc_sh) = if x != rc && y != rc && (p == rt) != (q == rt) {
            let other = if p == rt { q } else { p };
            if other != rc {
                i += 1;
                continue;
            }
            (x, y, sh_suffix)
        } else if sh_suffix.is_none() && (x == rc) != (y == rc) && (p == rt) != (q == rt) {
            let other = if p == rt { q } else { p };
            if other == rc {
                i += 1;
                continue;
            }
            (if x == rc { y } else { x }, other, None)
        } else {
            i += 1;
            continue;
        };
        let dead_after = |r: ArmReg| (cfg.live_after[j + 1] & r.mask()) == 0;
        if (rc != rd && !dead_after(rc)) || (rt != rd && !dead_after(rt)) {
            i += 1;
            continue;
        }

        // Verify CPSR flags are overwritten before being read after `j + 1`.
        let mut k = j + 2;
        let mut flags_safe = false;
        let mut budget = 64usize;
        while k < n && budget > 0 {
            budget -= 1;
            if cfg.in_asm[k] {
                break;
            }
            match &insts[k] {
                ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) | ArmInst::Label(_) => {
                    k += 1;
                    continue;
                }
                ArmInst::B { cond: None, target } => match labels.get(target.as_str()) {
                    Some(x) => {
                        k = x + 1;
                        continue;
                    }
                    None => break,
                },
                ArmInst::Cmp { cond: None, .. }
                | ArmInst::Dp {
                    op: DpOp::Add | DpOp::Sub | DpOp::Rsb,
                    set_flags: true,
                    cond: None,
                    ..
                } => {
                    flags_safe = true;
                    break;
                }
                other if is_flag_neutral_inst(other) => {
                    k += 1;
                }
                _ => break,
            }
        }
        if !flags_safe {
            i += 1;
            continue;
        }

        replacements.push((
            i,
            ArmInst::Dp {
                op: DpOp::Add,
                dst: rsum,
                lhs: ra,
                rhs: DpRhs::Reg(rb, None),
                set_flags: true,
                cond: None,
            },
        ));
        for d in &mut delete[cmp_i..=cmp_i + 3] {
            *d = true;
        }
        delete[j] = true;

        // #612: Fold immediately preceding `lsl|lsr|asr rS, rSrc, #imm` into `adc`.
        let mut final_adc = ArmInst::Dp {
            op: DpOp::Adc,
            dst: rd,
            lhs: adc_a,
            rhs: DpRhs::Reg(adc_b, adc_sh),
            set_flags: false,
            cond: None,
        };
        if adc_sh.is_none()
            && j > cmp_i + 4
            && !cfg.in_asm[j - 1]
            && let ArmInst::Shift {
                op: sh_op @ (ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr),
                dst: s_dst,
                lhs: s_src,
                amt: ShiftAmt::Imm(sh_imm),
                set_flags: false,
                cond: None,
            } = insts[j - 1]
            && s_dst.is_gp()
            && s_src.is_gp()
            && (1..=31).contains(&sh_imm)
            && (s_dst == rd || dead_after(s_dst))
        {
            let other_opt = if s_dst == adc_b && s_dst != adc_a {
                Some(adc_a)
            } else if s_dst == adc_a && s_dst != adc_b {
                Some(adc_b)
            } else {
                None
            };
            if let Some(other) = other_opt {
                delete[j - 1] = true;
                final_adc = ArmInst::Dp {
                    op: DpOp::Adc,
                    dst: rd,
                    lhs: other,
                    rhs: DpRhs::Reg(
                        s_src,
                        Some(ShiftSpec {
                            op: sh_op,
                            amt: Some(sh_imm),
                        }),
                    ),
                    set_flags: false,
                    cond: None,
                };
            }
        }
        replacements.push((j + 1, final_adc));
        i = j + 2;
    }

    drop(labels);
    for (idx, inst) in replacements {
        insts[idx] = inst;
    }
    retain_not_deleted(insts, &delete);
}

/// Retargets a BB-local `op rDst, ...; str rDst, [r9, #store_off]` pair to a free dead register
/// when `rDst` currently holds a cached `[r9, #cached_off]` slot that is reloaded later in the
/// same BB (#613).
fn retarget_clobbering_spill_def_lir(insts: &mut [ArmInst]) {
    let n = insts.len();
    if n <= 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut cand_regs: Vec<ArmReg> = vec![ArmReg(2), ArmReg(0), ArmReg(1), ArmReg(3), ArmReg::R12];
    for inst in insts.iter() {
        if let ArmInst::Push(list) = inst {
            if let Some(regs) = parse_reg_list_regs(list) {
                for r in regs {
                    if matches!(r.0, 4 | 5 | 6 | 7 | 8 | 10 | 11) && !cand_regs.contains(&r) {
                        cand_regs.push(r);
                    }
                }
            }
            break;
        }
    }

    let retarget_op_dst = |inst: &ArmInst| -> Option<ArmReg> {
        let dst = match *inst {
            ArmInst::Dp {
                op: DpOp::Orr | DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Eor,
                dst,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Shift {
                op: ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr,
                dst,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Mul3 {
                op: Mul3Op::Mul | Mul3Op::Smulwb | Mul3Op::Smmul,
                dst,
                cond: None,
                ..
            }
            | ArmInst::Mul4 {
                op: Mul4Op::Mla | Mul4Op::Mls | Mul4Op::Smlawb | Mul4Op::Smmla,
                dst,
                cond: None,
                ..
            }
            | ArmInst::Sat {
                dst, cond: None, ..
            } => dst,
            _ => return None,
        };
        dst.is_gp().then_some(dst)
    };

    let mut slot_in_reg: [Option<u32>; 13] = [None; 13];
    let mut i = 0usize;
    while i < n {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            slot_in_reg = [None; 13];
            i += 1;
            continue;
        }
        if is_non_code(&insts[i]) {
            i += 1;
            continue;
        }
        if is_bb_barrier(&insts[i]) {
            slot_in_reg = [None; 13];
            i += 1;
            continue;
        }
        if let Some((op, reg, off)) = as_r9_word_mem(&insts[i]) {
            if op == ArmMemOp::Str {
                for e in &mut slot_in_reg {
                    if *e == Some(off) {
                        *e = None;
                    }
                }
            }
            slot_in_reg[reg.0 as usize] = Some(off);
            i += 1;
            continue;
        }
        if let Some((rd, rs)) = as_mov_rr(&insts[i]) {
            slot_in_reg[rd.0 as usize] = slot_in_reg[rs.0 as usize];
            i += 1;
            continue;
        }

        if i + 1 < n
            && !cfg.in_asm[i + 1]
            && !cfg.it_mask[i + 1]
            && let Some(rd) = retarget_op_dst(&insts[i])
            && let Some(cached_off) = slot_in_reg[rd.0 as usize]
            && let Some((ArmMemOp::Str, st_reg, store_off)) = as_r9_word_mem(&insts[i + 1])
            && st_reg == rd
            && store_off != cached_off
        {
            let (u_op, _) = insts[i].use_def_masks(false);
            let rd_m = rd.mask();
            if (u_op & rd_m) == 0 && (cfg.live_after[i + 1] & rd_m) == 0 {
                let mut reloaded_later = false;
                for (k, inst_k) in insts.iter().enumerate().take(n).skip(i + 2) {
                    if cfg.in_asm[k] || cfg.it_mask[k] {
                        break;
                    }
                    if is_non_code(inst_k) {
                        continue;
                    }
                    if is_bb_barrier(inst_k) {
                        break;
                    }
                    if let Some((mop, _, loff)) = as_r9_word_mem(inst_k)
                        && loff == cached_off
                    {
                        if mop == ArmMemOp::Ldr {
                            reloaded_later = true;
                        }
                        break;
                    }
                }
                if reloaded_later
                    && let Some(&alt) = cand_regs.iter().find(|&&cand| {
                        let cm = cand.mask();
                        cand != rd
                            && (u_op & cm) == 0
                            && (cfg.live_before[i] & cm) == 0
                            && (cfg.live_after[i + 1] & cm) == 0
                            && slot_in_reg[cand.0 as usize].is_none()
                    })
                {
                    match &mut insts[i] {
                        ArmInst::Dp { dst, .. }
                        | ArmInst::Shift { dst, .. }
                        | ArmInst::Mul3 { dst, .. }
                        | ArmInst::Mul4 { dst, .. }
                        | ArmInst::Sat { dst, .. } => *dst = alt,
                        _ => {}
                    }
                    if let ArmInst::Mem { reg, .. } = &mut insts[i + 1] {
                        *reg = alt;
                    }
                    for e in &mut slot_in_reg {
                        if *e == Some(store_off) {
                            *e = None;
                        }
                    }
                    slot_in_reg[alt.0 as usize] = Some(store_off);
                    i += 2;
                    continue;
                }
            }
        }

        let (_, defs) = insts[i].use_def_masks(false);
        for (b, slot) in slot_in_reg.iter_mut().enumerate() {
            if (defs & (1u16 << b)) != 0 {
                *slot = None;
            }
        }
        i += 1;
    }
}

/// Replaces source-register occurrences of `from` with `to` in `inst` (for Pass 1b `#398`
/// copy-chain elimination: on stores & compares all operands are sources; on other ops only
/// source operands are replaced while the destination register stays intact).
fn replace_src_operands_only(inst: &mut ArmInst, from: ArmReg, to: ArmReg) {
    let r = |reg: &mut ArmReg| {
        if *reg == from {
            *reg = to;
        }
    };
    match inst {
        ArmInst::Mov {
            src: MovSrc::Reg(s),
            ..
        } => r(s),
        ArmInst::Mvn {
            src: DpRhs::Reg(s, _),
            ..
        } => r(s),
        ArmInst::Dp { lhs, rhs, .. } => {
            r(lhs);
            if let DpRhs::Reg(s, _) = rhs {
                r(s);
            }
        }
        ArmInst::Shift { lhs, amt, .. } => {
            r(lhs);
            if let ShiftAmt::Reg(s) = amt {
                r(s);
            }
        }
        ArmInst::Ext { src, .. } | ArmInst::BitField { src, .. } | ArmInst::Sat { src, .. } => {
            r(src)
        }
        ArmInst::Mul3 { lhs, rhs, .. } => {
            r(lhs);
            r(rhs);
        }
        ArmInst::Mul4 { rn, rm, ra, .. } => {
            r(rn);
            r(rm);
            r(ra);
        }
        ArmInst::Cmp { lhs, rhs, .. } => {
            r(lhs);
            if let DpRhs::Reg(s, _) = rhs {
                r(s);
            }
        }
        ArmInst::Mem { op, reg, addr, .. } => {
            if !op.is_load() {
                r(reg);
            }
            match addr {
                ArmAddr::BaseImm { base, .. }
                | ArmAddr::PreIdx { base, .. }
                | ArmAddr::PostIdx { base, .. } => r(base),
                ArmAddr::BaseReg { base, idx, .. } => {
                    r(base);
                    r(idx);
                }
            }
        }
        _ => {}
    }
}

/// Runs Passes 1, 1b, 2, and 3 of CFG-liveness-backed peephole optimizations on one function.
fn optimize_fn_chunk_lir(insts: &mut Vec<ArmInst>) {
    if insts.is_empty() {
        return;
    }

    // Pass 1: CFG-backed peepholes (#386, #387, #388, #398, #399, #503).
    {
        let cfg = ArmFnCfg::build(insts);
        let n = insts.len();
        let mut delete = vec![false; n];
        let mut off = 0usize;
        while off < n {
            if delete[off] || cfg.in_asm[off] || cfg.it_mask[off] {
                off += 1;
                continue;
            }
            if matches!(insts[off], ArmInst::It { .. }) {
                off += 1;
                continue;
            }

            // #388 item 1: DCE dead `add rD, rN, #imm` (`rD != rN`) when `rD` is dead across CFG.
            if let ArmInst::Dp {
                op: DpOp::Add,
                dst,
                lhs,
                rhs: DpRhs::Imm { .. },
                set_flags: false,
                cond: None,
            } = insts[off]
                && dst.is_gp()
                && dst != lhs
                && (cfg.live_after[off] & dst.mask()) == 0
            {
                delete[off] = true;
                off += 1;
                continue;
            }

            // #386 item 1 (+ #399): `adds rSum, rLo, rInc; [ldr rTmp, ...]; adc rHi, rHi, rIncHi; mov rLo, rSum`
            //   -> `adds rLo, rLo, rInc; [ldr rTmp, ...]; adc rHi, rHi, rIncHi`.
            if off + 2 < n
                && let ArmInst::Dp {
                    op: DpOp::Add,
                    dst: a_dst,
                    lhs: a_lhs,
                    rhs: DpRhs::Reg(a_rhs, None),
                    set_flags: true,
                    cond: None,
                } = insts[off]
                && a_dst.is_gp()
                && a_lhs.is_gp()
                && a_rhs.is_gp()
            {
                let (adc_step, mov_step) = if off + 3 < n
                    && !cfg.in_asm[off + 1]
                    && !cfg.in_asm[off + 2]
                    && !cfg.in_asm[off + 3]
                    && matches!(
                        insts[off + 1],
                        ArmInst::Mem {
                            op: ArmMemOp::Ldr,
                            cond: None,
                            ..
                        }
                    )
                    && matches!(
                        insts[off + 2],
                        ArmInst::Dp {
                            op: DpOp::Adc,
                            set_flags: false,
                            cond: None,
                            ..
                        }
                    )
                    && as_mov_rr(&insts[off + 3]).is_some()
                {
                    (2usize, 3usize)
                } else if !cfg.in_asm[off + 1]
                    && !cfg.in_asm[off + 2]
                    && matches!(
                        insts[off + 1],
                        ArmInst::Dp {
                            op: DpOp::Adc,
                            set_flags: false,
                            cond: None,
                            ..
                        }
                    )
                    && as_mov_rr(&insts[off + 2]).is_some()
                {
                    (1usize, 2usize)
                } else {
                    (0usize, 0usize)
                };
                if adc_step > 0
                    && let ArmInst::Dp {
                        op: DpOp::Adc,
                        lhs: c_lhs,
                        rhs: DpRhs::Reg(c_rhs, None),
                        ..
                    } = insts[off + adc_step]
                    && let Some((md, ms)) = as_mov_rr(&insts[off + mov_step])
                {
                    let mid_ok = adc_step == 1 || {
                        let (u, d) = insts[off + 1].use_def_masks(false);
                        ((u | d) & (md.mask() | ms.mask())) == 0
                    };
                    if mid_ok
                        && a_dst == ms
                        && (a_lhs == md || a_rhs == md)
                        && md != c_lhs
                        && md != c_rhs
                        && (cfg.live_after[off + mov_step] & ms.mask()) == 0
                    {
                        insts[off] = ArmInst::Dp {
                            op: DpOp::Add,
                            dst: md,
                            lhs: a_lhs,
                            rhs: DpRhs::Reg(a_rhs, None),
                            set_flags: true,
                            cond: None,
                        };
                        delete[off + mov_step] = true;
                        off += mov_step + 1;
                        continue;
                    }
                }
            }

            // #386 item 2: `strh|str|strb rVal, [rBase, #0]; <0..=4 non-rBase insns>; add rBase, rBase, #imm`
            //   -> `strh|str|strb rVal, [rBase], #imm`.
            if let ArmInst::Mem {
                op,
                reg: val_r,
                addr:
                    ArmAddr::BaseImm {
                        base: base_r,
                        off: 0,
                        explicit_zero: true,
                    },
                cond: None,
            } = insts[off]
                && !op.is_load()
                && base_r.is_gp()
                && val_r != base_r
            {
                let bmask = base_r.mask();
                let mut found_add: Option<(usize, i32)> = None;
                for step in 1..=5usize {
                    if off + step >= n || cfg.in_asm[off + step] || cfg.it_mask[off + step] {
                        break;
                    }
                    if delete[off + step] || is_non_code(&insts[off + step]) {
                        continue;
                    }
                    if let ArmInst::Dp {
                        op: DpOp::Add,
                        dst,
                        lhs,
                        rhs: DpRhs::Imm { val, .. },
                        set_flags: false,
                        cond: None,
                    } = insts[off + step]
                        && dst == base_r
                        && lhs == base_r
                        && (1..=255).contains(&val)
                    {
                        found_add = Some((off + step, val as i32));
                        break;
                    }
                    if is_bb_barrier(&insts[off + step]) {
                        break;
                    }
                    let (u, d) = insts[off + step].unpredicated_use_def_masks();
                    if ((u | d) & bmask) != 0 {
                        break;
                    }
                }
                if let Some((add_idx, imm)) = found_add {
                    insts[off] = ArmInst::Mem {
                        op,
                        reg: val_r,
                        addr: ArmAddr::PostIdx {
                            base: base_r,
                            off: imm,
                        },
                        cond: None,
                    };
                    delete[add_idx] = true;
                    off += 1;
                    continue;
                }
            }

            // #386 item 3: `lsl rT, rN, #k; add rD, rM, rT` -> `add rD, rM, rN, lsl #k`.
            if off + 1 < n
                && !delete[off + 1]
                && !cfg.in_asm[off + 1]
                && !cfg.it_mask[off + 1]
                && let ArmInst::Shift {
                    op: ShiftOp::Lsl,
                    dst: rt,
                    lhs: rn,
                    amt: ShiftAmt::Imm(k),
                    set_flags: false,
                    cond: None,
                } = insts[off]
                && rt.is_gp()
                && rn.is_gp()
                && (1..=31).contains(&k)
                && let ArmInst::Dp {
                    op: DpOp::Add,
                    dst: rd,
                    lhs: a1,
                    rhs: DpRhs::Reg(a2, None),
                    set_flags: false,
                    cond: None,
                } = insts[off + 1]
                && rd.is_gp()
                && a1.is_gp()
                && a2.is_gp()
                && (rd == rt || (cfg.live_after[off + 1] & rt.mask()) == 0)
                && (a2 == rt || a1 == rt)
                && a1 != a2
            {
                let rm = if a2 == rt { a1 } else { a2 };
                delete[off] = true;
                insts[off + 1] = ArmInst::Dp {
                    op: DpOp::Add,
                    dst: rd,
                    lhs: rm,
                    rhs: DpRhs::Reg(
                        rn,
                        Some(ShiftSpec {
                            op: ShiftOp::Lsl,
                            amt: Some(k),
                        }),
                    ),
                    set_flags: false,
                    cond: None,
                };
                off += 2;
                continue;
            }

            // #387 item 2 & #398 & #503: `mov rT, rS; <0..=4 indep>; consumer` -> forward `rS`.
            if let Some((rt, rs)) = as_mov_rr(&insts[off])
                && matches!(rt.0, 0 | 1 | 2 | 3 | 12)
                && rt != rs
            {
                let rt_m = rt.mask();
                let rs_m = rs.mask();
                for step in 1..=5usize {
                    if off + step >= n || cfg.in_asm[off + step] || cfg.it_mask[off + step] {
                        break;
                    }
                    if delete[off + step] || is_non_code(&insts[off + step]) {
                        continue;
                    }
                    let idx = off + step;
                    let dead_rt = (cfg.live_after[idx] & rt_m) == 0;
                    match &mut insts[idx] {
                        ArmInst::WideMul {
                            op: WideMulOp::Smull | WideMulOp::Umull,
                            rd_lo,
                            rd_hi,
                            rn,
                            rm,
                            cond: None,
                        } => {
                            if (*rn == rt || *rm == rt) && (*rd_lo == rt || *rd_hi == rt || dead_rt)
                            {
                                if *rn == rt {
                                    *rn = rs;
                                }
                                if *rm == rt {
                                    *rm = rs;
                                }
                                delete[off] = true;
                            }
                            break;
                        }
                        ArmInst::Mul3 {
                            op:
                                Mul3Op::Smulwb
                                | Mul3Op::Smulbb
                                | Mul3Op::Smulbt
                                | Mul3Op::Smultb
                                | Mul3Op::Smultt
                                | Mul3Op::Mul,
                            dst,
                            lhs,
                            rhs,
                            shift: None,
                            cond: None,
                        } => {
                            if (*lhs == rt || *rhs == rt) && (*dst == rt || dead_rt) {
                                if *lhs == rt {
                                    *lhs = rs;
                                }
                                if *rhs == rt {
                                    *rhs = rs;
                                }
                                delete[off] = true;
                            }
                            break;
                        }
                        ArmInst::Mul4 {
                            op:
                                Mul4Op::Smlawb
                                | Mul4Op::Smlabb
                                | Mul4Op::Smlabt
                                | Mul4Op::Smlatb
                                | Mul4Op::Smlatt
                                | Mul4Op::Smmla
                                | Mul4Op::Mla
                                | Mul4Op::Mls,
                            dst,
                            rn,
                            rm,
                            ra,
                            cond: None,
                        } => {
                            if (*rn == rt || *rm == rt || *ra == rt) && (*dst == rt || dead_rt) {
                                if *rn == rt {
                                    *rn = rs;
                                }
                                if *rm == rt {
                                    *rm = rs;
                                }
                                if *ra == rt {
                                    *ra = rs;
                                }
                                delete[off] = true;
                            }
                            break;
                        }
                        ArmInst::Dp {
                            op:
                                DpOp::Add
                                | DpOp::Sub
                                | DpOp::Rsb
                                | DpOp::And
                                | DpOp::Orr
                                | DpOp::Eor
                                | DpOp::Bic,
                            dst,
                            lhs,
                            rhs,
                            set_flags: false,
                            cond: None,
                        } if *lhs == rt || matches!(*rhs, DpRhs::Reg(r, _) if r == rt) => {
                            if *dst == rt || dead_rt {
                                if *lhs == rt {
                                    *lhs = rs;
                                }
                                if let DpRhs::Reg(r, _) = rhs
                                    && *r == rt
                                {
                                    *r = rs;
                                }
                                delete[off] = true;
                            }
                            break;
                        }
                        ArmInst::Cmp {
                            op: CmpOp::Cmp | CmpOp::Cmn | CmpOp::Tst,
                            lhs,
                            rhs,
                            cond: None,
                        } => {
                            let rhs_is_rt = matches!(*rhs, DpRhs::Reg(r, None) if r == rt);
                            if (*lhs == rt || rhs_is_rt) && dead_rt {
                                if *lhs == rt {
                                    *lhs = rs;
                                }
                                if let DpRhs::Reg(r, None) = rhs
                                    && *r == rt
                                {
                                    *r = rs;
                                }
                                delete[off] = true;
                            }
                            break;
                        }
                        ArmInst::Mem {
                            op,
                            reg,
                            addr: addr @ (ArmAddr::BaseImm { .. } | ArmAddr::BaseReg { .. }),
                            cond: None,
                        } if (addr.addr_regs_mask() & rt_m) != 0 => {
                            let is_load = op.is_load();
                            if (is_load && *reg == rt) || (*reg != rt && dead_rt) {
                                match addr {
                                    ArmAddr::BaseImm { base, .. } => {
                                        if *base == rt {
                                            *base = rs;
                                        }
                                    }
                                    ArmAddr::BaseReg { base, idx, .. } => {
                                        if *base == rt {
                                            *base = rs;
                                        }
                                        if *idx == rt {
                                            *idx = rs;
                                        }
                                    }
                                    _ => {}
                                }
                                delete[off] = true;
                            }
                            break;
                        }
                        _ => {}
                    }
                    if is_bb_barrier(&insts[idx]) {
                        break;
                    }
                    let (u, d) = insts[idx].use_def_masks(false);
                    if (u & rt_m) != 0 || (d & (rt_m | rs_m)) != 0 {
                        break;
                    }
                }
            }

            off += 1;
        }
        retain_not_deleted(insts, &delete);
    }

    // Pass 1b (#398): Eliminate redundant 2-hop `mov rA, rSrc; ...; mov rB, rA` copy chains.
    {
        let cfg = ArmFnCfg::build(insts);
        let n = insts.len();
        let mut delete = vec![false; n];
        let mut off1b = 0usize;
        while off1b + 1 < n {
            if delete[off1b] || cfg.in_asm[off1b] || cfg.it_mask[off1b] {
                off1b += 1;
                continue;
            }
            if let Some((ra, rsrc)) = as_mov_rr(&insts[off1b])
                && matches!(ra.0, 0 | 1 | 2 | 3 | 12)
                && ra != rsrc
            {
                let ra_m = ra.mask();
                let mut mov2_off: Option<(usize, ArmReg)> = None;
                let mut span1_touched = 0u16;
                for step in 1..=6usize {
                    let cur = off1b + step;
                    if cur >= n || cfg.in_asm[cur] || cfg.it_mask[cur] {
                        break;
                    }
                    if is_non_code(&insts[cur]) {
                        continue;
                    }
                    if let Some((rb, rs2)) = as_mov_rr(&insts[cur])
                        && rs2 == ra
                        && rb != ra
                        && matches!(rb.0, 0 | 1 | 2 | 3 | 12)
                        && (cfg.live_after[cur] & ra_m) == 0
                    {
                        mov2_off = Some((cur, rb));
                        break;
                    }
                    if is_bb_barrier(&insts[cur]) {
                        break;
                    }
                    let (u, d) = insts[cur].use_def_masks(false);
                    if ((u | d) & ra_m) != 0 {
                        break;
                    }
                    span1_touched |= u | d;
                }
                if let Some((m2_off, rb)) = mov2_off {
                    let rb_m = rb.mask();
                    let mut end_off: Option<usize> = None;
                    let mut span2_touched = 0u16;
                    for (cur, inst_cur) in insts.iter().enumerate().take(n).skip(m2_off + 1) {
                        if cfg.in_asm[cur] || cfg.it_mask[cur] {
                            break;
                        }
                        if is_non_code(inst_cur) {
                            continue;
                        }
                        if is_bb_barrier(inst_cur)
                            || matches!(inst_cur, ArmInst::WideMul { .. } | ArmInst::Raw(_))
                            || matches!(
                                inst_cur,
                                ArmInst::Mem { addr, .. } if addr.writeback_mask() != 0
                            )
                        {
                            break;
                        }
                        let (u, d) = inst_cur.use_def_masks(false);
                        span2_touched |= u | d;
                        if (d & rb_m) != 0 || (cfg.live_after[cur] & rb_m) == 0 {
                            end_off = Some(cur);
                            break;
                        }
                    }
                    if let Some(e_off) = end_off {
                        let total_touched = span1_touched | span2_touched;
                        let free_reg = [ArmReg(0), ArmReg::R12, ArmReg(1), ArmReg(2), ArmReg(3)]
                            .into_iter()
                            .find(|&cand| {
                                let cm = cand.mask();
                                cand != rsrc
                                    && (total_touched & cm) == 0
                                    && (cfg.live_before[off1b] & cm) == 0
                                    && (cfg.live_after[e_off] & cm) == 0
                            });
                        if let Some(rfree) = free_reg {
                            insts[off1b] = ArmInst::Mov {
                                dst: rfree,
                                src: MovSrc::Reg(rsrc),
                                set_flags: false,
                                cond: None,
                            };
                            delete[m2_off] = true;
                            for inst_cur in &mut insts[m2_off + 1..=e_off] {
                                replace_src_operands_only(inst_cur, rb, rfree);
                            }
                            off1b = e_off + 1;
                            continue;
                        }
                    }
                }
            }
            off1b += 1;
        }
        retain_not_deleted(insts, &delete);
    }

    // Pass 2 (#388 item 2, #399, #502, #615, #635): rematerialize pure 1-insn ALU spills
    // or promote BB-local private `[r9, #off]` spill+reload pairs into a free scratch register.
    {
        let mut cfg = ArmFnCfg::build(insts);
        let n = insts.len();
        if let Some((v_lo, v_hi)) = cfg.meta.as_ref().and_then(|m| m.r9_vals)
            && v_lo < v_hi
        {
            let mut slot_refs: HashMap<u32, usize> = HashMap::new();
            for inst in insts.iter() {
                if let Some((_, _, slot_off)) = as_r9_word_mem(inst)
                    && slot_off >= v_lo
                    && slot_off < v_hi
                {
                    *slot_refs.entry(slot_off).or_insert(0) += 1;
                }
            }
            let mut pairs: Vec<(usize, usize, ArmReg, ArmReg, u32)> = Vec::new();
            let mut matched_refs: HashMap<u32, usize> = HashMap::new();
            for i in 0..n {
                if !cfg.in_asm[i]
                    && !cfg.it_mask[i]
                    && let Some((ArmMemOp::Str, rsrc, soff)) = as_r9_word_mem(&insts[i])
                    && soff >= v_lo
                    && soff < v_hi
                {
                    let mut load_hit: Option<(usize, ArmReg)> = None;
                    for (j, inst_j) in insts.iter().enumerate().take(n).skip(i + 1) {
                        if cfg.in_asm[j] || cfg.it_mask[j] {
                            break;
                        }
                        if is_non_code(inst_j) {
                            continue;
                        }
                        if is_bb_barrier(inst_j) {
                            break;
                        }
                        if let Some((mop, rdst, loff)) = as_r9_word_mem(inst_j)
                            && loff == soff
                        {
                            if mop == ArmMemOp::Ldr {
                                load_hit = Some((j, rdst));
                            }
                            break;
                        }
                    }
                    if let Some((li, rdst)) = load_hit {
                        *matched_refs.entry(soff).or_insert(0) += 2;
                        pairs.push((i, li, rsrc, rdst, soff));
                    }
                }
            }
            let mut delete = vec![false; n];
            for (si, li, rsrc, rdst, soff) in pairs {
                if matched_refs.get(&soff) != slot_refs.get(&soff) || delete[si] || delete[li] {
                    continue;
                }
                let rsrc_m = rsrc.mask();
                let mut remat_done = false;
                if (cfg.live_after[si] & rsrc_m) == 0 {
                    let mut di = si;
                    while di > 0 {
                        di -= 1;
                        if cfg.in_asm[di] || cfg.it_mask[di] {
                            break;
                        }
                        if delete[di] || is_non_code(&insts[di]) {
                            continue;
                        }
                        if is_bb_barrier(&insts[di]) {
                            break;
                        }
                        let (du, dd) = insts[di].use_def_masks(false);
                        if (dd & rsrc_m) != 0 {
                            let remat_cand = match insts[di] {
                                ArmInst::Shift {
                                    op: op @ (ShiftOp::Lsr | ShiftOp::Lsl | ShiftOp::Asr),
                                    dst,
                                    lhs,
                                    amt: amt @ ShiftAmt::Imm(_),
                                    set_flags: false,
                                    cond: None,
                                } if dst == rsrc && lhs != rsrc && lhs.is_gp() => Some((
                                    lhs,
                                    ArmInst::Shift {
                                        op,
                                        dst: rdst,
                                        lhs,
                                        amt,
                                        set_flags: false,
                                        cond: None,
                                    },
                                )),
                                ArmInst::Dp {
                                    op:
                                        op @ (DpOp::Add
                                        | DpOp::Sub
                                        | DpOp::Rsb
                                        | DpOp::And
                                        | DpOp::Orr
                                        | DpOp::Eor
                                        | DpOp::Bic),
                                    dst,
                                    lhs,
                                    rhs: rhs @ DpRhs::Imm { .. },
                                    set_flags: false,
                                    cond: None,
                                } if dst == rsrc && lhs != rsrc && lhs.is_gp() => Some((
                                    lhs,
                                    ArmInst::Dp {
                                        op,
                                        dst: rdst,
                                        lhs,
                                        rhs,
                                        set_flags: false,
                                        cond: None,
                                    },
                                )),
                                _ => None,
                            };
                            if let Some((src_reg, new_insn)) = remat_cand {
                                let src_m = src_reg.mask();
                                let src_clobbered = insts[di + 1..li]
                                    .iter()
                                    .any(|l| (l.use_def_masks(false).1 & src_m) != 0);
                                if !src_clobbered {
                                    // Clear via `Blank` so indices stay stable while `ArmFnCfg`
                                    // recomputes exact liveness for subsequent pairs (#635).
                                    insts[di] = ArmInst::Blank;
                                    insts[si] = ArmInst::Blank;
                                    delete[di] = true;
                                    delete[si] = true;
                                    insts[li] = new_insn;
                                    remat_done = true;
                                }
                            }
                            break;
                        }
                        if (du & rsrc_m) != 0 {
                            break;
                        }
                    }
                }
                if remat_done {
                    cfg = ArmFnCfg::build(insts);
                    continue;
                }

                let mut mid_touched = 0u16;
                for inst_m in &insts[si + 1..li] {
                    let (u, d) = inst_m.use_def_masks(false);
                    mid_touched |= u | d;
                }
                let free_cand = [ArmReg(1), ArmReg::R12, ArmReg(2), ArmReg(3), ArmReg(0)]
                    .into_iter()
                    .find(|&r| {
                        let m = r.mask();
                        (mid_touched & m) == 0
                            && (cfg.live_before[si] & m) == 0
                            && (r == rdst || (cfg.live_after[li] & m) == 0)
                    });
                if let Some(rfree) = free_cand {
                    insts[si] = ArmInst::Mov {
                        dst: rfree,
                        src: MovSrc::Reg(rsrc),
                        set_flags: false,
                        cond: None,
                    };
                    if rfree == rdst {
                        insts[li] = ArmInst::Blank;
                        delete[li] = true;
                    } else {
                        // #615: Forward `rfree` directly into an immediately following ALU/MAC op.
                        let mut forwarded = false;
                        if li + 1 < n && !cfg.in_asm[li + 1] && !cfg.it_mask[li + 1] {
                            let rdst_m = rdst.mask();
                            let dead_after_next = (cfg.live_after[li + 1] & rdst_m) == 0;
                            let can_fwd = match &mut insts[li + 1] {
                                ArmInst::Mul4 {
                                    op:
                                        Mul4Op::Smlawb
                                        | Mul4Op::Smlawt
                                        | Mul4Op::Smmla
                                        | Mul4Op::Mla
                                        | Mul4Op::Mls,
                                    dst,
                                    rn,
                                    rm,
                                    ra,
                                    cond: None,
                                } if (*rn == rdst || *rm == rdst || *ra == rdst)
                                    && (*dst == rdst || dead_after_next) =>
                                {
                                    if *rn == rdst {
                                        *rn = rfree;
                                    }
                                    if *rm == rdst {
                                        *rm = rfree;
                                    }
                                    if *ra == rdst {
                                        *ra = rfree;
                                    }
                                    true
                                }
                                ArmInst::Mul3 {
                                    op:
                                        Mul3Op::Smulwb | Mul3Op::Smulwt | Mul3Op::Smmul | Mul3Op::Mul,
                                    dst,
                                    lhs,
                                    rhs,
                                    shift: None,
                                    cond: None,
                                } if (*lhs == rdst || *rhs == rdst)
                                    && (*dst == rdst || dead_after_next) =>
                                {
                                    if *lhs == rdst {
                                        *lhs = rfree;
                                    }
                                    if *rhs == rdst {
                                        *rhs = rfree;
                                    }
                                    true
                                }
                                ArmInst::Dp {
                                    op:
                                        DpOp::Add
                                        | DpOp::Sub
                                        | DpOp::Rsb
                                        | DpOp::And
                                        | DpOp::Orr
                                        | DpOp::Eor
                                        | DpOp::Bic,
                                    dst,
                                    lhs,
                                    rhs,
                                    set_flags: false,
                                    cond: None,
                                } if (*lhs == rdst
                                    || matches!(*rhs, DpRhs::Reg(r, _) if r == rdst))
                                    && (*dst == rdst || dead_after_next) =>
                                {
                                    if *lhs == rdst {
                                        *lhs = rfree;
                                    }
                                    if let DpRhs::Reg(r, _) = rhs
                                        && *r == rdst
                                    {
                                        *r = rfree;
                                    }
                                    true
                                }
                                _ => false,
                            };
                            if can_fwd {
                                insts[li] = ArmInst::Blank;
                                delete[li] = true;
                                forwarded = true;
                            }
                        }
                        if !forwarded {
                            insts[li] = ArmInst::Mov {
                                dst: rdst,
                                src: MovSrc::Reg(rfree),
                                set_flags: false,
                                cond: None,
                            };
                        }
                    }
                    cfg = ArmFnCfg::build(insts);
                }
            }
            retain_not_deleted(insts, &delete);
        }
    }

    // Pass 3 (#389): BB-local repeated `[r9, #off]` load caching into a free scratch/CS register.
    {
        let cfg = ArmFnCfg::build(insts);
        let n = insts.len();
        let mut pushed_cs: Vec<ArmReg> = Vec::new();
        for inst in insts.iter() {
            if let ArmInst::Push(list) = inst {
                if let Some(regs) = parse_reg_list_regs(list) {
                    for r in regs {
                        if matches!(r.0, 4 | 5 | 6 | 7 | 8 | 10 | 11) {
                            pushed_cs.push(r);
                        }
                    }
                }
                break;
            }
        }
        let mut expand_at: HashMap<usize, Vec<ArmInst>> = HashMap::new();
        let mut b_off = 0usize;
        while b_off < n {
            let mut b_end = b_off + 1;
            while b_end < n {
                if cfg.in_asm[b_end] || cfg.it_mask[b_end] || is_bb_barrier(&insts[b_end]) {
                    break;
                }
                b_end += 1;
            }
            let mut loads_by_off: HashMap<u32, Vec<(usize, ArmReg)>> = HashMap::new();
            let mut stored_offs: Vec<u32> = Vec::new();
            for (o, inst_o) in insts.iter().enumerate().take(b_end).skip(b_off) {
                if !cfg.in_asm[o]
                    && !cfg.it_mask[o]
                    && let Some((op, reg, r9off)) = as_r9_word_mem(inst_o)
                {
                    if op == ArmMemOp::Str {
                        stored_offs.push(r9off);
                    } else {
                        loads_by_off.entry(r9off).or_default().push((o, reg));
                    }
                }
            }
            let mut used_cache_regs = 0u16;
            let mut sorted_offs: Vec<(u32, Vec<(usize, ArmReg)>)> =
                loads_by_off.into_iter().collect();
            sorted_offs.sort_unstable_by_key(|(off, _)| *off);
            for (r9off, sites) in sorted_offs {
                if sites.len() < 2 || stored_offs.contains(&r9off) {
                    continue;
                }
                let first_o = sites[0].0;
                let last_o = sites.last().unwrap().0;
                let mut span_touched = used_cache_regs;
                for inst_o in &insts[first_o..=last_o] {
                    let (u, d) = inst_o.use_def_masks(false);
                    span_touched |= u | d;
                }
                let cand = pushed_cs
                    .iter()
                    .copied()
                    .chain([ArmReg::R12, ArmReg(1), ArmReg(2), ArmReg(3)])
                    .find(|&r| {
                        let m = r.mask();
                        (span_touched & m) == 0
                            && (cfg.live_before[first_o] & m) == 0
                            && (cfg.live_after[last_o] & m) == 0
                    });
                if let Some(rcache) = cand {
                    used_cache_regs |= rcache.mask();
                    let first_reg = sites[0].1;
                    expand_at.insert(
                        first_o,
                        vec![
                            ArmInst::Mem {
                                op: ArmMemOp::Ldr,
                                reg: rcache,
                                addr: ArmAddr::BaseImm {
                                    base: ArmReg::R9,
                                    off: r9off as i32,
                                    explicit_zero: r9off == 0,
                                },
                                cond: None,
                            },
                            ArmInst::Mov {
                                dst: first_reg,
                                src: MovSrc::Reg(rcache),
                                set_flags: false,
                                cond: None,
                            },
                        ],
                    );
                    for &(so, sreg) in &sites[1..] {
                        insts[so] = ArmInst::Mov {
                            dst: sreg,
                            src: MovSrc::Reg(rcache),
                            set_flags: false,
                            cond: None,
                        };
                    }
                }
            }
            b_off = b_end;
        }
        if !expand_at.is_empty() {
            let mut rebuilt = Vec::with_capacity(n + expand_at.len());
            for (idx, inst) in insts.drain(..).enumerate() {
                if let Some(mut seq) = expand_at.remove(&idx) {
                    rebuilt.append(&mut seq);
                } else {
                    rebuilt.push(inst);
                }
            }
            *insts = rebuilt;
        }
    }
}

/// Test-only text driver mirroring legacy `peephole_cfg::run_cfg_post_opts`.
#[cfg(test)]
pub(crate) fn run_cfg_post_opts(asm: &str) -> String {
    let units = crate::lir::split_fn_units(crate::lir::parse_stream(asm));
    let mut out = Vec::new();
    for mut unit in units {
        run_cfg_post_opts_lir(&mut unit.items);
        out.extend(unit.items);
    }
    crate::lir::render_stream(&out, true)
}
