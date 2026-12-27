//! Typed LIR post-SAT / post-DSP ARM Thumb-2 cleanup passes (#370–#380, #390, #723, #727, #735).
//!
//! Replaces the legacy 2,250-line string-based `peephole_post.rs` with typed passes operating
//! directly on `Vec<ArmInst>` + [`ArmFnCfg`].

use std::collections::{HashMap, HashSet};

use aun_ir::lir_opt::LabelIndex;

use crate::lir::{
    ArmAddr, ArmCond, ArmInst, ArmMemOp, ArmReg, CmpOp, DpOp, DpRhs, ExtOp, Mov16Imm, MovSrc,
    Mul3Op, Mul4Op, ShiftAmt, ShiftOp, parse_stream, render_stream, split_fn_units,
};
use crate::lir_cfg::{
    ArmFnCfg, addr_base_reg, as_mov_rr, as_zero_offset_mem, branch_target, is_bb_barrier,
    is_non_code, next_insn_in_bb, reg_list_mask_from_push,
};

use super::cfg_cleanup::retain_not_deleted;

/// Folds `mov` before stores (`#370`, `#629`), right after flag-free ALU ops (`#371`), and
/// right before `ssat`/`usat` (`#374`) using exact CFG liveness and 4-slot IT protection.
pub(crate) fn fold_mov_before_store_and_alu_lir(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut i = 0usize;
    while i + 1 < insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        let Some(n1) = next_insn_in_bb(insts, i + 1) else {
            i += 1;
            continue;
        };
        if cfg.in_asm[n1] || cfg.it_mask[n1] {
            i += 1;
            continue;
        }

        // Pattern 1 (#370, #629): `mov rT, rS; str/strh/strb rT, [base, ...]` -> `str* rS, ...`
        if let Some((rt, rs)) = as_mov_rr(&insts[i])
            && rt != rs
            && let ArmInst::Mem {
                op,
                reg: sval,
                addr,
                cond: None,
            } = &insts[n1]
            && !op.is_load()
            && *sval == rt
            && (addr.addr_regs_mask() & rt.mask()) == 0
            && !(addr.writeback_mask() != 0 && addr_base_reg(addr) == rs)
            && (cfg.live_after[n1] & rt.mask()) == 0
        {
            if let ArmInst::Mem { reg, .. } = &mut insts[n1] {
                *reg = rs;
            }
            delete[i] = true;
            i = n1 + 1;
            continue;
        }

        // Pattern 2 (#371): `<alu> rT, <rhs>; mov rD, rT` -> `<alu> rD, <rhs>`
        let alu_rt = match insts[i] {
            ArmInst::Dp {
                op:
                    DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Orr | DpOp::Eor | DpOp::Bic,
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
                op: Mul3Op::Mul | Mul3Op::Smulwb,
                dst,
                cond: None,
                ..
            }
            | ArmInst::Sat {
                dst, cond: None, ..
            } if dst.is_scratch() || dst == ArmReg::R12 => Some(dst),
            _ => None,
        };
        if let Some(rt) = alu_rt
            && let Some((rd, rs)) = as_mov_rr(&insts[n1])
            && rs == rt
            && rd != rt
            && (cfg.live_after[n1] & rt.mask()) == 0
        {
            match &mut insts[i] {
                ArmInst::Dp { dst, .. }
                | ArmInst::Shift { dst, .. }
                | ArmInst::Mul3 { dst, .. }
                | ArmInst::Sat { dst, .. } => *dst = rd,
                _ => {}
            }
            delete[n1] = true;
            i = n1 + 1;
            continue;
        }

        // Pattern 3 (#374): `mov rT, rS; ssat|usat rD, #imm, rT[, sh]` -> `ssat|usat rD, #imm, rS[, sh]`
        if let Some((rt, rs)) = as_mov_rr(&insts[i])
            && (rt.is_scratch() || rt == ArmReg::R12)
            && rt != rs
            && let ArmInst::Sat {
                dst: rd,
                src,
                cond: None,
                ..
            } = insts[n1]
            && src == rt
            && (rd == rt || (cfg.live_after[n1] & rt.mask()) == 0)
        {
            if let ArmInst::Sat { src, .. } = &mut insts[n1] {
                *src = rs;
            }
            delete[i] = true;
            i = n1 + 1;
            continue;
        }

        i += 1;
    }
    retain_not_deleted(insts, &delete);
}

pub(crate) fn fold_mov_before_store_and_alu(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    fold_mov_before_store_and_alu_lir(&mut insts);
    render_stream(&insts, true)
}

/// Parses `add rD, rA, rB` (non-flag, unpredicated, 3 GP regs).
fn as_add_rrr(inst: &ArmInst) -> Option<(ArmReg, ArmReg, ArmReg)> {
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
}

/// Parses `ldr|str rX, [r9, #off]` (`off >= 0`, GP reg).
fn as_r9_word_mem(inst: &ArmInst) -> Option<(bool, ArmReg, u32)> {
    match *inst {
        ArmInst::Mem {
            op: op @ (ArmMemOp::Ldr | ArmMemOp::Str),
            reg,
            addr:
                ArmAddr::BaseImm {
                    base: ArmReg::R9,
                    off,
                    ..
                },
            cond: None,
        } if reg.is_gp() && off >= 0 => Some((op == ArmMemOp::Ldr, reg, off as u32)),
        _ => None,
    }
}

/// Collapses 3-BB unsigned 32-bit add-with-carry diamonds (`lo1 = lo + inc_lo;
/// carry = if lo1 < lo { 1 } else { 0 }; hi = hi + inc_hi + carry`) into 2-cycle
/// Thumb-2 `adds` + `adc` (#380, #390).
pub(crate) fn collapse_add_with_carry_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    if n < 6 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let labels = LabelIndex::build(insts, ArmInst::label_name);
    let mut ref_counts: HashMap<&str, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((_, tgt)) = branch_target(inst) {
            *ref_counts.entry(tgt).or_insert(0) += 1;
        }
    }

    let parse_mov_imm01 = |slice: &[ArmInst]| -> Option<(ArmReg, u32, usize)> {
        let ArmInst::Mov {
            dst: rt,
            src: MovSrc::Imm { val, .. },
            cond: None,
            ..
        } = *slice.first()?
        else {
            return None;
        };
        if !rt.is_gp() || !(0..=1).contains(&val) {
            return None;
        }
        if slice.len() >= 2
            && let Some((rd, rs)) = as_mov_rr(&slice[1])
            && rs == rt
        {
            return Some((rd, val as u32, 2));
        }
        Some((rt, val as u32, 1))
    };

    let mut delete = vec![false; n];
    let mut replace_with: HashMap<usize, Vec<ArmInst>> = HashMap::new();
    let mut i = 0usize;
    while i + 5 < n {
        if delete[i] || cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        let Some((rsum, ra, rb)) = as_add_rrr(&insts[i]) else {
            i += 1;
            continue;
        };
        let ArmInst::Cmp {
            op: CmpOp::Cmp,
            lhs: c0,
            rhs: DpRhs::Reg(c1, None),
            cond: None,
        } = insts[i + 1]
        else {
            i += 1;
            continue;
        };
        if c0 != rsum || (c1 != ra && c1 != rb) {
            i += 1;
            continue;
        }
        let rlo = c1;
        let rinclo = if rlo == ra { rb } else { ra };
        let ArmInst::B {
            target: other_lbl,
            cond: Some(br_cond @ (ArmCond::Hs | ArmCond::Lo)),
        } = &insts[i + 2]
        else {
            i += 1;
            continue;
        };
        if ref_counts.get(other_lbl.as_str()).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        let Some(other_pos) = labels.get(other_lbl.as_str()) else {
            i += 1;
            continue;
        };
        if delete[other_pos] {
            i += 1;
            continue;
        }
        let (want_fall_val, want_other_val) = if *br_cond == ArmCond::Hs {
            (1u32, 0u32)
        } else {
            (0, 1)
        };

        // Fallthrough arm (optional unreferenced label): `movs rT, #1; [mov rC, rT]`.
        let mut a1 = i + 3;
        if a1 < n
            && let ArmInst::Label(lbl) = &insts[a1]
        {
            if ref_counts.get(lbl.as_str()).copied().unwrap_or(0) > 0 {
                i += 1;
                continue;
            }
            a1 += 1;
        }
        let Some((rc1, v1, na1)) = parse_mov_imm01(&insts[a1..n.min(a1 + 2)]) else {
            i += 1;
            continue;
        };
        if v1 != want_fall_val {
            i += 1;
            continue;
        }
        let join_pos = a1 + na1;
        if join_pos + 2 >= n {
            i += 1;
            continue;
        }
        let ArmInst::Label(join_lbl) = &insts[join_pos] else {
            i += 1;
            continue;
        };
        if ref_counts.get(join_lbl.as_str()).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }

        // Verify out-of-line `L_other`: `movs rT2, #0; [mov rC, rT2]; b L_join`.
        let o_body = other_pos + 1;
        let Some((rc2, v2, nao)) = parse_mov_imm01(&insts[o_body..n.min(o_body + 2)]) else {
            i += 1;
            continue;
        };
        let o_term = o_body + nao;
        if rc2 != rc1
            || v2 != want_other_val
            || o_term >= n
            || !matches!(
                &insts[o_term],
                ArmInst::B { target, cond: None } if target == join_lbl
            )
        {
            i += 1;
            continue;
        }

        // Inside `L_join`: optional `ldr rX, [r9, #off]` reload(s) (flag-neutral, #390),
        // followed by `add rHtmp, rHi, rIncHi; add rHiDst, rHtmp, rC`.
        let mut j0 = join_pos + 1;
        let mut opt_ldrs: Vec<ArmInst> = Vec::new();
        while opt_ldrs.len() < 2
            && j0 + 2 < n
            && let Some((true, rldr, _)) = as_r9_word_mem(&insts[j0])
            && rldr != rc1
            && rldr != rlo
            && rldr != rsum
        {
            opt_ldrs.push(insts[j0].clone());
            j0 += 1;
        }
        if j0 + 1 >= n {
            i += 1;
            continue;
        }
        let Some((rhtmp, rhi, rinchi)) = as_add_rrr(&insts[j0]) else {
            i += 1;
            continue;
        };
        let Some((rhidst, h_lhs, h_rhs)) = as_add_rrr(&insts[j0 + 1]) else {
            i += 1;
            continue;
        };
        let carry_add_ok = (h_lhs == rhtmp && h_rhs == rc1) || (h_lhs == rc1 && h_rhs == rhtmp);
        if !carry_add_ok
            || rhi == rc1
            || rinchi == rc1
            || rhtmp == rc1
            || (rhtmp != rhidst && (cfg.live_after[j0 + 1] & rhtmp.mask()) != 0)
        {
            i += 1;
            continue;
        }

        let trailing_mov = j0 + 2 < n && as_mov_rr(&insts[j0 + 2]) == Some((rlo, rsum));
        let rc_dead = rc1 == rhidst
            || (trailing_mov && rc1 == rlo)
            || (cfg.live_after[j0 + 1] & rc1.mask()) == 0;
        if !rc_dead {
            i += 1;
            continue;
        }

        let rsum_dead_after_mov = trailing_mov && (cfg.live_after[j0 + 2] & rsum.mask()) == 0;
        if rsum_dead_after_mov && rlo != rhi && rlo != rinchi {
            let mut seq = Vec::with_capacity(2 + opt_ldrs.len());
            seq.push(ArmInst::Dp {
                op: DpOp::Add,
                dst: rlo,
                lhs: rlo,
                rhs: DpRhs::Reg(rinclo, None),
                set_flags: true,
                cond: None,
            });
            seq.extend(opt_ldrs);
            seq.push(ArmInst::Dp {
                op: DpOp::Adc,
                dst: rhidst,
                lhs: rhi,
                rhs: DpRhs::Reg(rinchi, None),
                set_flags: false,
                cond: None,
            });
            replace_with.insert(i, seq);
            for d in &mut delete[i + 1..=j0 + 2] {
                *d = true;
            }
            for d in &mut delete[other_pos..=o_term] {
                *d = true;
            }
            i = j0 + 3;
            continue;
        } else if rsum != rhi && rsum != rinchi {
            let mut seq = Vec::with_capacity(2 + opt_ldrs.len());
            seq.push(ArmInst::Dp {
                op: DpOp::Add,
                dst: rsum,
                lhs: rlo,
                rhs: DpRhs::Reg(rinclo, None),
                set_flags: true,
                cond: None,
            });
            seq.extend(opt_ldrs);
            seq.push(ArmInst::Dp {
                op: DpOp::Adc,
                dst: rhidst,
                lhs: rhi,
                rhs: DpRhs::Reg(rinchi, None),
                set_flags: false,
                cond: None,
            });
            replace_with.insert(i, seq);
            for d in &mut delete[i + 1..=j0 + 1] {
                *d = true;
            }
            for d in &mut delete[other_pos..=o_term] {
                *d = true;
            }
            i = j0 + 2;
            continue;
        }
        i += 1;
    }

    if !replace_with.is_empty() {
        let mut rebuilt = Vec::with_capacity(n);
        for (idx, inst) in std::mem::take(insts).into_iter().enumerate() {
            if let Some(mut seq) = replace_with.remove(&idx) {
                rebuilt.append(&mut seq);
            } else if !delete[idx] {
                rebuilt.push(inst);
            }
        }
        *insts = rebuilt;
    }
}

/// Elides redundant `sxth` after 16-bit sign-extending ops (`#374`), folds
/// `lsl rD, rN, #k1; asr rD2, rD, #k2` -> `asr rD2, rN, #(k2 - k1)` (`#376`), and CSEs
/// identical intra-BB `lsl rD, rN, #k` shifts (`#376`).
pub(crate) fn elide_sxth_fold_shifts_and_cse_lsl_lir(insts: &mut Vec<ArmInst>) {
    if insts.is_empty() {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut sext16 = [false; 13];
    let mut last_lsl: [Option<(usize, u8)>; 13] = [None; 13];
    let mut i = 0usize;

    let invalidate_reg = |sext16: &mut [bool; 13],
                          last_lsl: &mut [Option<(usize, u8)>; 13],
                          r: usize,
                          sext: bool,
                          lsl_val: Option<(usize, u8)>| {
        sext16[r] = sext;
        last_lsl[r] = lsl_val;
        for (idx, entry) in last_lsl.iter_mut().enumerate() {
            if idx != r && entry.is_some_and(|(src, _)| src == r) {
                *entry = None;
            }
        }
    };

    while i < insts.len() {
        if cfg.in_asm[i] {
            last_lsl = [None; 13];
            i += 1;
            continue;
        }
        if is_non_code(&insts[i]) {
            i += 1;
            continue;
        }
        if cfg.it_mask[i] || is_bb_barrier(&insts[i]) {
            sext16 = [false; 13];
            last_lsl = [None; 13];
            i += 1;
            continue;
        }

        // #374: redundant `sxth rd, rm` when `rm` is already sign-extended 16-bit.
        if let ArmInst::Ext {
            op: ExtOp::Sxth,
            dst,
            src,
            cond: None,
        } = insts[i]
            && dst.is_gp()
            && src.is_gp()
            && sext16[src.0 as usize]
        {
            if dst == src {
                delete[i] = true;
            } else {
                insts[i] = ArmInst::Mov {
                    dst,
                    src: MovSrc::Reg(src),
                    set_flags: false,
                    cond: None,
                };
                invalidate_reg(&mut sext16, &mut last_lsl, dst.0 as usize, true, None);
            }
            i += 1;
            continue;
        }

        // #376: CSE `lsl rd, rn, #k1` and fold `lsl rd, rn, #k1; asr rd2, rd, #k2`.
        if let ArmInst::Shift {
            op: ShiftOp::Lsl,
            dst: rd,
            lhs: rn,
            amt: ShiftAmt::Imm(k1),
            set_flags: false,
            cond: None,
        } = insts[i]
            && rd.is_gp()
            && rn.is_gp()
        {
            let rdi = rd.0 as usize;
            let rni = rn.0 as usize;
            if last_lsl[rdi] == Some((rni, k1)) {
                delete[i] = true;
                i += 1;
                continue;
            }
            if sext16[rni]
                && (1..=15).contains(&k1)
                && let Some(n1) = next_insn_in_bb(insts, i + 1)
                && !cfg.in_asm[n1]
                && !cfg.it_mask[n1]
                && let ArmInst::Shift {
                    op: ShiftOp::Asr,
                    dst: rd2,
                    lhs: asr_lhs,
                    amt: ShiftAmt::Imm(k2),
                    set_flags: false,
                    cond: None,
                } = insts[n1]
                && asr_lhs == rd
                && rd2.is_gp()
                && k2 > k1
                && (rd2 == rd || (cfg.live_after[n1] & rd.mask()) == 0)
            {
                insts[i] = ArmInst::Shift {
                    op: ShiftOp::Asr,
                    dst: rd2,
                    lhs: rn,
                    amt: ShiftAmt::Imm(k2 - k1),
                    set_flags: false,
                    cond: None,
                };
                delete[n1] = true;
                invalidate_reg(&mut sext16, &mut last_lsl, rd2.0 as usize, true, None);
                i = n1 + 1;
                continue;
            }
            let tracked = (rd != rn).then_some((rni, k1));
            invalidate_reg(&mut sext16, &mut last_lsl, rdi, false, tracked);
            i += 1;
            continue;
        }

        // Update tracked `sext16` and `last_lsl` state on general instructions.
        match &insts[i] {
            ArmInst::Mem { op, reg, addr, .. } => {
                if op.is_load() && reg.is_gp() {
                    let is_s16 = matches!(op, ArmMemOp::Ldrsh | ArmMemOp::Ldrsb);
                    invalidate_reg(&mut sext16, &mut last_lsl, reg.0 as usize, is_s16, None);
                }
                let wb = addr.writeback_mask();
                for r in 0..13usize {
                    if (wb & (1u16 << r)) != 0 {
                        invalidate_reg(&mut sext16, &mut last_lsl, r, false, None);
                    }
                }
            }
            ArmInst::Ext {
                op: ExtOp::Sxth | ExtOp::Sxtb,
                dst,
                ..
            } if dst.is_gp() => {
                invalidate_reg(&mut sext16, &mut last_lsl, dst.0 as usize, true, None);
            }
            ArmInst::Sat {
                signed: true,
                dst,
                bits,
                ..
            } if dst.is_gp() => {
                invalidate_reg(
                    &mut sext16,
                    &mut last_lsl,
                    dst.0 as usize,
                    *bits <= 16,
                    None,
                );
            }
            ArmInst::Mov {
                dst,
                src,
                set_flags: false,
                cond: None,
            } if dst.is_gp() => {
                let s = match *src {
                    MovSrc::Reg(rs) if rs.is_gp() => sext16[rs.0 as usize],
                    _ => false,
                };
                invalidate_reg(&mut sext16, &mut last_lsl, dst.0 as usize, s, None);
            }
            ArmInst::Cmp { .. } => {}
            _ => {
                let (_, def_mask) = insts[i].use_def_masks(false);
                for r in 0..13usize {
                    if (def_mask & (1u16 << r)) != 0 {
                        invalidate_reg(&mut sext16, &mut last_lsl, r, false, None);
                    }
                }
            }
        }
        i += 1;
    }
    retain_not_deleted(insts, &delete);
}

/// Folds `add rA, rBase, #imm` (`0 < imm <= 4095`) into `[rBase, #imm]` for subsequent
/// `[rA, #0]` loads/stores in the same BB, deleting dead `add` definitions (#374, #378).
pub(crate) fn fold_add_imm_base_zero_mem_lir(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    // Pass A: rewrite all `[rA, #0]` -> `[rBase, #imm]` across the function first so multiple
    // BBs writing the same register (e.g. `r8` in `bb15` & `bb19`, #378) become dead together.
    let mut add_cands: Vec<(usize, ArmReg, bool, bool)> = Vec::new();
    for i in 0..insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            continue;
        }
        let ArmInst::Dp {
            op: DpOp::Add,
            dst: ra,
            lhs: rbase,
            rhs: DpRhs::Imm { val: imm, .. },
            set_flags: false,
            cond: None,
        } = insts[i]
        else {
            continue;
        };
        if !ra.is_gp() || !rbase.is_gp() || ra == rbase || !(1..=4095).contains(&imm) {
            continue;
        }
        let ra_m = ra.mask();
        let rb_m = rbase.mask();
        let mut rewritten: Vec<usize> = Vec::new();
        let mut ra_used_other = false;
        let mut ra_dead_in_bb = false;
        let mut j = i + 1;
        while j < insts.len() {
            if cfg.in_asm[j] || cfg.it_mask[j] {
                break;
            }
            if is_non_code(&insts[j]) {
                j += 1;
                continue;
            }
            if is_bb_barrier(&insts[j]) {
                break;
            }
            if let Some((_, rval, base)) = as_zero_offset_mem(&insts[j])
                && base == ra
                && rval != ra
                && rval != rbase
            {
                rewritten.push(j);
                j += 1;
                continue;
            }
            let (u, d) = insts[j].use_def_masks(false);
            if (d & ra_m) != 0 && (u & ra_m) == 0 {
                ra_dead_in_bb = true;
                break;
            }
            if ((u | d) & ra_m) != 0 {
                ra_used_other = true;
                break;
            }
            if (d & rb_m) != 0 {
                break;
            }
            j += 1;
        }
        if !rewritten.is_empty() {
            for &idx in &rewritten {
                if let ArmInst::Mem { addr, .. } = &mut insts[idx] {
                    *addr = ArmAddr::BaseImm {
                        base: rbase,
                        off: imm as i32,
                        explicit_zero: false,
                    };
                }
            }
            add_cands.push((i, ra, ra_dead_in_bb, ra_used_other));
        }
    }

    // Pass B (#378): delete rewritten `add rA, rBase, #imm` whose `rA` is dead.
    if !add_cands.is_empty() {
        let mut delete = vec![false; insts.len()];
        let any_reads = |insts: &[ArmInst], r: ArmReg| -> bool {
            let rm = r.mask();
            insts.iter().any(|inst| {
                if matches!(inst, ArmInst::Push(_) | ArmInst::Pop(_)) {
                    return false;
                }
                (inst.use_def_masks(false).0 & rm) != 0
            })
        };
        for (add_idx, ra, ra_dead_in_bb, ra_used_other) in add_cands {
            if ra_dead_in_bb || (!ra_used_other && !any_reads(insts, ra)) {
                delete[add_idx] = true;
            }
        }
        retain_not_deleted(insts, &delete);
    }
}

/// Promotes BB-local private `[r9, #off]` word spill+reload pairs into an already-pushed
/// callee-saved register that has zero reads/writes in the function body (#379).
pub(crate) fn promote_bb_local_frame_spills_lir(insts: &mut [ArmInst]) {
    let cfg = ArmFnCfg::build(insts);
    let Some((v_lo, v_hi)) = cfg.meta.as_ref().and_then(|m| m.r9_vals) else {
        return;
    };
    if v_lo >= v_hi {
        return;
    }
    let pushed_mask = insts.iter().find_map(reg_list_mask_from_push).unwrap_or(0);
    let body_used = cfg.fn_body_used_mask(insts);
    const CS_ORDER: [ArmReg; 7] = [
        ArmReg(4),
        ArmReg(5),
        ArmReg(6),
        ArmReg(7),
        ArmReg(8),
        ArmReg(10),
        ArmReg(11),
    ];
    let Some(&rfree) = CS_ORDER
        .iter()
        .find(|r| (pushed_mask & r.mask()) != 0 && (body_used & r.mask()) == 0)
    else {
        return;
    };

    let mut slot_refs: HashMap<u32, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((_, _, off)) = as_r9_word_mem(inst)
            && off >= v_lo
            && off < v_hi
        {
            *slot_refs.entry(off).or_insert(0) += 1;
        }
    }

    let mut pairs: Vec<(usize, usize, ArmReg, ArmReg, u32)> = Vec::new();
    let mut matched_refs: HashMap<u32, usize> = HashMap::new();
    let mut i = 0usize;
    while i < insts.len() {
        if !cfg.in_asm[i]
            && !cfg.it_mask[i]
            && let Some((false, rsrc, off)) = as_r9_word_mem(&insts[i])
            && off >= v_lo
            && off < v_hi
        {
            let mut load_idx: Option<(usize, ArmReg)> = None;
            let mut j = i + 1;
            while j < insts.len() {
                if cfg.in_asm[j] || cfg.it_mask[j] {
                    break;
                }
                if is_non_code(&insts[j]) {
                    j += 1;
                    continue;
                }
                if is_bb_barrier(&insts[j]) {
                    break;
                }
                if let Some((is_load, rdst, loff)) = as_r9_word_mem(&insts[j])
                    && loff == off
                {
                    if is_load {
                        load_idx = Some((j, rdst));
                    }
                    break;
                }
                j += 1;
            }
            if let Some((li, rdst)) = load_idx {
                *matched_refs.entry(off).or_insert(0) += 2;
                pairs.push((i, li, rsrc, rdst, off));
                i = li + 1;
                continue;
            }
        }
        i += 1;
    }

    let mut last_promoted_end = 0usize;
    for (si, li, rsrc, rdst, off) in pairs {
        if matched_refs.get(&off) == slot_refs.get(&off) && si >= last_promoted_end {
            insts[si] = ArmInst::Mov {
                dst: rfree,
                src: MovSrc::Reg(rsrc),
                set_flags: false,
                cond: None,
            };
            insts[li] = ArmInst::Mov {
                dst: rdst,
                src: MovSrc::Reg(rfree),
                set_flags: false,
                cond: None,
            };
            last_promoted_end = li + 1;
        }
    }
}

/// Fuses `smulwb`/`smulwt`/`smmul` + `add` into `smlawb`/`smlawt`/`smmla` even when up to 5
/// independent instructions are interleaved between them (#727, #735), using exact CFG liveness.
pub(crate) fn fuse_interleaved_smul_add_lir(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];

    for i in 0..insts.len() {
        if delete[i] || cfg.in_asm[i] || cfg.it_mask[i] {
            continue;
        }
        let ArmInst::Mul3 {
            op,
            dst: rt,
            lhs: rn,
            rhs: rm,
            shift: None,
            cond: None,
        } = insts[i]
        else {
            continue;
        };
        let fused_op = match op {
            Mul3Op::Smulwb => Mul4Op::Smlawb,
            Mul3Op::Smulwt => Mul4Op::Smlawt,
            Mul3Op::Smmul => Mul4Op::Smmla,
            _ => continue,
        };
        if !rt.is_gp() || !rn.is_gp() || !rm.is_gp() {
            continue;
        }
        let (rt_m, rn_m, rm_m) = (rt.mask(), rn.mask(), rm.mask());

        let mut mid_reads = 0u16;
        let mut mid_writes = 0u16;
        let mut mid_count = 0usize;
        for j in (i + 1)..insts.len() {
            if delete[j] {
                continue;
            }
            if cfg.in_asm[j] || cfg.it_mask[j] {
                break;
            }
            if is_non_code(&insts[j]) {
                continue;
            }
            if is_bb_barrier(&insts[j]) {
                break;
            }
            if let Some((rd, a0, a1)) = as_add_rrr(&insts[j]) {
                let ra_opt = if a1 == rt && a0 != rt {
                    Some(a0)
                } else if a0 == rt && a1 != rt {
                    Some(a1)
                } else {
                    None
                };
                if let Some(ra) = ra_opt {
                    let rt_dead = rt == rd || (cfg.live_after[j] & rt_m) == 0;
                    if rt_dead {
                        let fused = ArmInst::Mul4 {
                            op: fused_op,
                            dst: rd,
                            rn,
                            rm,
                            ra,
                            cond: None,
                        };
                        if (mid_writes & ra.mask()) == 0
                            && ((mid_reads | mid_writes) & rd.mask()) == 0
                        {
                            insts[i] = fused;
                            delete[j] = true;
                            break;
                        } else if (mid_writes & (rn_m | rm_m)) == 0 {
                            delete[i] = true;
                            insts[j] = fused;
                            break;
                        }
                    }
                }
            }
            if matches!(insts[j], ArmInst::Raw(_)) {
                break;
            }
            let (r, w) = insts[j].use_def_masks(false);
            if ((r | w) & rt_m) != 0 {
                break;
            }
            mid_reads |= r;
            mid_writes |= w;
            mid_count += 1;
            if mid_count >= 6 {
                break;
            }
        }
    }

    retain_not_deleted(insts, &delete);
}

pub(crate) fn fuse_interleaved_smul_add(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    fuse_interleaved_smul_add_lir(&mut insts);
    render_stream(&insts, true)
}

/// Collapses fallthrough-arm1 + out-of-line-arm2 power-of-2 signed/unsigned clamps (including
/// 32-bit `movw+movt` bounds like `[-0x40000000, +0x3FFFFFFF]` -> `ssat rD, #31, rX`) (#373).
pub(crate) fn collapse_fallthrough_out_of_line_sat_clamps_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    if n < 6 {
        return;
    }
    let labels = LabelIndex::build(insts, ArmInst::label_name);
    let mut ref_counts: HashMap<&str, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((_, tgt)) = branch_target(inst) {
            *ref_counts.entry(tgt).or_insert(0) += 1;
        }
    }

    let parse_const_ld = |slice: &[ArmInst]| -> Option<(ArmReg, u32, usize)> {
        match slice.first()? {
            ArmInst::Movw {
                dst,
                imm: Mov16Imm::Imm { val: lo, .. },
                cond: None,
            } if dst.is_gp() => {
                if slice.len() >= 2
                    && let ArmInst::Movt {
                        dst: d2,
                        imm: Mov16Imm::Imm { val: hi, .. },
                        cond: None,
                    } = slice[1]
                    && d2 == *dst
                {
                    return Some((*dst, (hi << 16) | (*lo & 0xFFFF), 2));
                }
                Some((*dst, *lo & 0xFFFF, 1))
            }
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                cond: None,
                ..
            } if dst.is_gp() => Some((*dst, *val as u32, 1)),
            _ => None,
        }
    };

    let parse_cmp_const = |slice: &[ArmInst]| -> Option<(ArmReg, i32, usize)> {
        if let Some(ArmInst::Cmp {
            op: CmpOp::Cmp,
            lhs: rx,
            rhs: DpRhs::Imm { val, .. },
            cond: None,
        }) = slice.first()
            && rx.is_gp()
        {
            return Some((*rx, *val as i32, 1));
        }
        if let Some((rt, v, nld)) = parse_const_ld(slice)
            && slice.len() > nld
            && let ArmInst::Cmp {
                op: CmpOp::Cmp,
                lhs: rx,
                rhs: DpRhs::Reg(rm, None),
                cond: None,
            } = slice[nld]
            && rm == rt
            && rx.is_gp()
            && rx != rt
        {
            return Some((rx, v as i32, nld + 1));
        }
        None
    };

    let parse_arm_assign = |slice: &[ArmInst]| -> Option<(ArmReg, i32, usize)> {
        let (ra, v, nld) = parse_const_ld(slice)?;
        if slice.len() > nld
            && let Some((rd, rs)) = as_mov_rr(&slice[nld])
            && rs == ra
        {
            return Some((rd, v as i32, nld + 1));
        }
        Some((ra, v as i32, nld))
    };

    let sat_bounds = |lo: i32, hi: i32| -> Option<(bool, u8)> {
        if lo == 0 && hi >= 0 {
            let span = (hi as u32).wrapping_add(1);
            if span.is_power_of_two() && span.trailing_zeros() <= 31 {
                return Some((false, span.trailing_zeros() as u8));
            }
        }
        if lo < 0 && hi > 0 && lo == -(hi + 1) {
            let half = (hi as u32).wrapping_add(1);
            if half.is_power_of_two() {
                let k = half.trailing_zeros() + 1;
                if (2..=31).contains(&k) {
                    return Some((true, k as u8));
                }
            }
        }
        None
    };

    let bound_eq =
        |v: i32, b: i32| v == b || (b == -32768 && v == 0x8000) || (b == -128 && v == 0x80);

    let mut delete = vec![false; n];
    let mut replacements: Vec<(usize, ArmInst)> = Vec::new();
    let mut i = 0usize;
    while i < n {
        if delete[i] {
            i += 1;
            continue;
        }
        let Some((rx, b1, n1)) = parse_cmp_const(&insts[i..n.min(i + 3)]) else {
            i += 1;
            continue;
        };
        if i + n1 >= n {
            i += 1;
            continue;
        }
        let ArmInst::B {
            target: arm2_lbl,
            cond: Some(br1_cond @ (ArmCond::Ge | ArmCond::Le)),
        } = &insts[i + n1]
        else {
            i += 1;
            continue;
        };
        if ref_counts.get(arm2_lbl.as_str()).copied().unwrap_or(0) != 1 {
            i += 1;
            continue;
        }
        let Some(arm2_pos) = labels.get(arm2_lbl.as_str()) else {
            i += 1;
            continue;
        };
        if delete[arm2_pos] {
            i += 1;
            continue;
        }

        let mut a1 = i + n1 + 1;
        if a1 < n
            && let ArmInst::Label(lbl) = &insts[a1]
        {
            if ref_counts.get(lbl.as_str()).copied().unwrap_or(0) > 0 {
                i += 1;
                continue;
            }
            a1 += 1;
        }
        let Some((rd1, v1, na1)) = parse_arm_assign(&insts[a1..n.min(a1 + 3)]) else {
            i += 1;
            continue;
        };
        if !bound_eq(v1, b1) {
            i += 1;
            continue;
        }
        let a1_term = a1 + na1;
        let (join_lbl, a1_end) = if a1_term < n {
            match &insts[a1_term] {
                ArmInst::B { target, cond: None } => (target.clone(), a1_term + 1),
                ArmInst::Label(jl) => (jl.clone(), a1_term),
                _ => {
                    i += 1;
                    continue;
                }
            }
        } else {
            i += 1;
            continue;
        };

        let a2 = arm2_pos + 1;
        let Some((rx2, b2, n2)) = parse_cmp_const(&insts[a2..n.min(a2 + 3)]) else {
            i += 1;
            continue;
        };
        let exp_br2 = if *br1_cond == ArmCond::Ge {
            ArmCond::Le
        } else {
            ArmCond::Ge
        };
        if rx2 != rx || a2 + n2 >= n {
            i += 1;
            continue;
        }
        let ArmInst::B {
            target: else_lbl,
            cond: Some(br2_cond),
        } = &insts[a2 + n2]
        else {
            i += 1;
            continue;
        };
        if *br2_cond != exp_br2
            && !(*br1_cond == ArmCond::Ge && b1 >= 0 && *br2_cond == ArmCond::Ls)
        {
            i += 1;
            continue;
        }
        let (lo, hi) = if *br1_cond == ArmCond::Ge {
            (b1, b2)
        } else {
            (b2, b1)
        };
        let Some((signed, sat_w)) = sat_bounds(lo, hi) else {
            i += 1;
            continue;
        };
        let mut a2b = a2 + n2 + 1;
        if a2b < n
            && let ArmInst::Label(lbl) = &insts[a2b]
            && ref_counts.get(lbl.as_str()).copied().unwrap_or(0) == 0
        {
            a2b += 1;
        }
        let Some((rd2, v2, na2)) = parse_arm_assign(&insts[a2b..n.min(a2b + 3)]) else {
            i += 1;
            continue;
        };
        if rd2 != rd1 || !bound_eq(v2, b2) {
            i += 1;
            continue;
        }
        let a2b_term = a2b + na2;
        if a2b_term >= n
            || !matches!(
                &insts[a2b_term],
                ArmInst::B { target, cond: None } if *target == join_lbl
            )
        {
            i += 1;
            continue;
        }
        let a2_dead_end = a2b_term + 1;

        let mut else_dead_range: Option<(usize, usize)> = None;
        let else_ok = if *else_lbl == join_lbl {
            rd1 == rx
        } else if ref_counts.get(else_lbl.as_str()).copied().unwrap_or(0) == 1
            && let Some(epos) = labels.get(else_lbl.as_str())
            && !delete[epos]
        {
            let eb = epos + 1;
            if rd1 == rx
                && eb < n
                && matches!(
                    &insts[eb],
                    ArmInst::B { target, cond: None } if *target == join_lbl
                )
            {
                else_dead_range = Some((epos, eb + 1));
                true
            } else if eb + 1 < n
                && as_mov_rr(&insts[eb]) == Some((rd1, rx))
                && matches!(
                    &insts[eb + 1],
                    ArmInst::B { target, cond: None } if *target == join_lbl
                )
            {
                else_dead_range = Some((epos, eb + 2));
                true
            } else {
                false
            }
        } else {
            false
        };
        if !else_ok {
            i += 1;
            continue;
        }

        replacements.push((
            i,
            ArmInst::Sat {
                signed,
                dst: rd1,
                bits: sat_w,
                src: rx,
                shift: None,
                cond: None,
            },
        ));
        for d in &mut delete[i + 1..a1_end] {
            *d = true;
        }
        for d in &mut delete[arm2_pos..a2_dead_end] {
            *d = true;
        }
        if let Some((es, ee)) = else_dead_range {
            for d in &mut delete[es..ee] {
                *d = true;
            }
        }
        i = a1_end;
    }

    drop(labels);
    drop(ref_counts);
    for (idx, inst) in replacements {
        insts[idx] = inst;
    }
    retain_not_deleted(insts, &delete);
}

pub(crate) fn collapse_fallthrough_out_of_line_sat_clamps(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    collapse_fallthrough_out_of_line_sat_clamps_lir(&mut insts);
    render_stream(&insts, true)
}

/// Runs post-SAT / post-DSP cleanups on typed `Vec<ArmInst>` per function chunk, bridging
/// cleanly with `peephole_cfg` and `peephole_dsp` until Phase 4.3.2d completes the unified
/// single-parse typed LIR pipeline.
pub(crate) fn post_dsp_cleanups(asm: &str) -> String {
    let units = split_fn_units(parse_stream(asm));
    let mut out_insts = Vec::new();
    for unit in units {
        let mut f = unit.items;
        collapse_add_with_carry_lir(&mut f);
        fold_mov_before_store_and_alu_lir(&mut f);
        elide_sxth_fold_shifts_and_cse_lsl_lir(&mut f);
        fold_add_imm_base_zero_mem_lir(&mut f);
        promote_bb_local_frame_spills_lir(&mut f);
        out_insts.extend(f);
    }
    let pass4 = render_stream(&out_insts, true);
    let pass5 = crate::peephole_cfg::run_cfg_post_opts(&pass4);
    let mut pass5_insts = parse_stream(&pass5);
    let units5 = split_fn_units(pass5_insts);
    pass5_insts = Vec::new();
    for unit in units5 {
        let mut f = unit.items;
        fuse_interleaved_smul_add_lir(&mut f);
        pass5_insts.extend(f);
    }
    let pass5 = render_stream(&pass5_insts, true);
    if pass5 != pass4 {
        let pass6 = crate::peephole_dsp::cse_frame_loads(&pass5);
        let pass7 = crate::peephole_dsp::eliminate_dead_frame_stores_cfg(&pass6);
        fold_mov_before_store_and_alu(&pass7)
    } else {
        pass5
    }
}

/// Runs loop scheduling, dual-multiply fusion, and post-scheduling cleanups (#723, #725, #727).
pub(crate) fn schedule_and_post_cleanup(asm: &str) -> String {
    let scheduled = crate::schedule::schedule_cortex_m33_loops(asm);
    let fused = crate::peephole_dsp::dual_mul::fuse(&scheduled);
    let fused = fuse_interleaved_smul_add(&fused);
    let cse = crate::peephole_dsp::cse_frame_loads(&fused);
    let cleaned = if cse != fused {
        crate::peephole_dsp::eliminate_dead_frame_stores_cfg(&cse)
    } else {
        cse
    };
    super::narrow::narrow_dead_flag_thumb_ops(&cleaned)
}

/// Splits ARM assembly on `// fn ` markers and runs `opt_chunk` in parallel per function
/// via `aun_ir::lir_opt::run_parallel_text_peephole_cached`.
pub(crate) fn run_peephole_arm_parallel(
    asm: &str,
    opt_chunk: impl Fn(&str) -> String + Sync,
) -> String {
    aun_ir::lir_opt::run_parallel_text_peephole_cached(
        "arm::peephole",
        asm,
        |line| line.trim_start().starts_with("// fn "),
        opt_chunk,
    )
}

/// Temporary helper for `peephole_dsp::cse_frame_loads` until Phase 4.3.2d migrates `peephole_dsp`.
pub(crate) fn collect_referenced_bb_labels<'a>(chunk: &'a [&'a str]) -> HashSet<&'a str> {
    let mut refs = HashSet::new();
    for &l in chunk {
        let t = l.trim();
        if let Some((mn, ops)) = t.split_once(' ')
            && matches!(
                mn,
                "b" | "beq"
                    | "bne"
                    | "blt"
                    | "ble"
                    | "bgt"
                    | "bge"
                    | "blo"
                    | "bls"
                    | "bhi"
                    | "bhs"
                    | "bmi"
                    | "bpl"
            )
        {
            refs.insert(ops.trim());
        } else if let Some((mn, ops)) = t.split_once(' ')
            && matches!(mn, "cbz" | "cbnz")
            && let Some((_, tgt)) = ops.split_once(',')
        {
            refs.insert(tgt.trim());
        } else if let Some(tgt) = super::tbb::parse_tbb_table_target(t) {
            refs.insert(tgt);
        }
    }
    refs
}

/// Temporary helper for `peephole_dsp::cse_frame_loads` until Phase 4.3.2d migrates `peephole_dsp`.
pub(crate) fn is_arm_uncond_term(t: &str) -> bool {
    t.starts_with("b ")
        || t == "bx lr"
        || (t.starts_with("pop {") && t.ends_with("pc}"))
        || t.starts_with("tbb ")
        || t.starts_with("tbh ")
}
