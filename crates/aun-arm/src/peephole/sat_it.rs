//! Typed LIR Thumb-2 `ssat`/`usat` clamp collapse and IT if-conversion passes
//! (#282, #292, #296, #297, #302, #344, #348).
//!
//! Unifies all branch-to-`ssat`/`usat` and branch-to-`it`/`mov<cc>` passes (previously split
//! across `peephole.rs` and `peephole_dsp.rs`) onto pure typed `Vec<ArmInst>`.

use std::collections::HashMap;

use aun_ir::lir_opt::LabelIndex;

use crate::lir::{ArmAddr, ArmCond, ArmInst, ArmMemOp, ArmReg, CmpOp, DpRhs, Mov16Imm, MovSrc};
use crate::lir_cfg::{as_cmp_imm, as_mov_rr, as_movw_movt_imm, as_r9_mem, branch_target};

fn is_arm_return(inst: &ArmInst) -> bool {
    match inst {
        ArmInst::Bx(r) => *r == ArmReg::LR,
        ArmInst::Pop(regs) => regs.contains("pc"),
        _ => false,
    }
}

fn parse_const_load_u32(slice: &[ArmInst]) -> Option<(ArmReg, u32, usize)> {
    if let Some((false, rd, lo)) = slice.first().and_then(as_movw_movt_imm) {
        if slice.len() >= 2
            && let Some((true, rd2, hi)) = as_movw_movt_imm(&slice[1])
            && rd2 == rd
        {
            return Some((rd, (hi << 16) | (lo & 0xFFFF), 2));
        }
        return Some((rd, lo & 0xFFFF, 1));
    }
    if let Some(ArmInst::Mov {
        dst,
        src: MovSrc::Imm { val, .. },
        cond: None,
        ..
    }) = slice.first()
        && dst.is_gp()
    {
        return Some((*dst, *val as u32, 1));
    }
    None
}

type ParsedCmpConst = (ArmReg, i32, usize, Option<(ArmReg, u32)>);

/// Parses `cmp rX, #imm` or `<const load rT = val>; cmp rX, rT`.
fn parse_cmp_with_const(slice: &[ArmInst]) -> Option<ParsedCmpConst> {
    if let Some(ArmInst::Cmp {
        op: CmpOp::Cmp,
        lhs,
        rhs: DpRhs::Imm { val, .. },
        cond: None,
    }) = slice.first()
        && lhs.is_gp()
    {
        return Some((*lhs, *val as i32, 1, None));
    }
    if let Some((rt, val, n_ld)) = parse_const_load_u32(slice)
        && slice.len() > n_ld
        && let ArmInst::Cmp {
            op: CmpOp::Cmp,
            lhs: rx,
            rhs: DpRhs::Reg(rm, None),
            cond: None,
        } = slice[n_ld]
        && rm == rt
        && rx.is_gp()
        && rx != rt
    {
        return Some((rx, val as i32, n_ld + 1, Some((rt, val))));
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClampTarget {
    Reg(ArmReg),
    FrameSlot(ArmMemOp, u32),
}

fn parse_clamp_arm_const_assign(
    slice: &[ArmInst],
    known_reg_const: Option<(ArmReg, u32)>,
) -> Option<(ClampTarget, i32, usize)> {
    if let Some((ra, val, n_ld)) = parse_const_load_u32(slice) {
        if slice.len() > n_ld {
            if let Some((rd, rs)) = as_mov_rr(&slice[n_ld])
                && rs == ra
            {
                if slice.len() > n_ld + 1
                    && let Some((smn, sreg, off)) = as_r9_mem(&slice[n_ld + 1])
                    && !smn.is_load()
                    && sreg == rd
                {
                    return Some((ClampTarget::FrameSlot(smn, off), val as i32, n_ld + 2));
                }
                return Some((ClampTarget::Reg(rd), val as i32, n_ld + 1));
            }
            if let Some((smn, sreg, off)) = as_r9_mem(&slice[n_ld])
                && !smn.is_load()
                && sreg == ra
            {
                return Some((ClampTarget::FrameSlot(smn, off), val as i32, n_ld + 1));
            }
        }
        return Some((ClampTarget::Reg(ra), val as i32, n_ld));
    }
    if let Some((rt, val)) = known_reg_const {
        if let Some((rd, rs)) = slice.first().and_then(as_mov_rr)
            && rs == rt
        {
            return Some((ClampTarget::Reg(rd), val as i32, 1));
        }
        if let Some((smn, sreg, off)) = slice.first().and_then(as_r9_mem)
            && !smn.is_load()
            && sreg == rt
        {
            return Some((ClampTarget::FrameSlot(smn, off), val as i32, 1));
        }
    }
    None
}

fn sat_op_for_bounds(lo: i32, hi: i32) -> Option<(bool, u8)> {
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
}

fn clamp_bound_matches(val: i32, bound: i32) -> bool {
    val == bound || (bound == -32768 && val == 0x8000) || (bound == -128 && val == 0x80)
}

fn match_clamp_else_transfer(
    insts: &[ArmInst],
    idx: &mut usize,
    rx: ArmReg,
    tgt: ClampTarget,
    spill_slot: Option<u32>,
) -> bool {
    let n = insts.len();
    let mut e = *idx;
    let mut cur_reg = rx;
    if e < n
        && let Some(slot) = spill_slot
        && let Some((lmn, lreg, loff)) = as_r9_mem(&insts[e])
        && lmn.is_load()
        && loff == slot
    {
        cur_reg = lreg;
        e += 1;
    }
    for _ in 0..2 {
        if e >= n {
            break;
        }
        if let ClampTarget::Reg(rd) = tgt
            && cur_reg == rd
        {
            *idx = e;
            return true;
        }
        if let ClampTarget::FrameSlot(smn, off) = tgt
            && as_r9_mem(&insts[e]) == Some((smn, cur_reg, off))
        {
            *idx = e + 1;
            return true;
        }
        if let Some((md, ms)) = as_mov_rr(&insts[e])
            && ms == cur_reg
        {
            cur_reg = md;
            e += 1;
            continue;
        }
        if let ArmInst::Ext {
            dst,
            src,
            cond: None,
            ..
        } = insts[e]
            && src == cur_reg
            && dst.is_gp()
        {
            cur_reg = dst;
            e += 1;
            continue;
        }
        break;
    }
    match tgt {
        ClampTarget::Reg(rd) => {
            if cur_reg == rd {
                *idx = e;
                true
            } else {
                false
            }
        }
        ClampTarget::FrameSlot(smn, off) => {
            if e < n && as_r9_mem(&insts[e]) == Some((smn, cur_reg, off)) {
                *idx = e + 1;
                true
            } else {
                false
            }
        }
    }
}

fn emit_sat_target(out: &mut Vec<ArmInst>, signed: bool, bits: u8, rx: ArmReg, tgt: ClampTarget) {
    match tgt {
        ClampTarget::Reg(rd) => out.push(ArmInst::Sat {
            signed,
            dst: rd,
            bits,
            src: rx,
            shift: None,
            cond: None,
        }),
        ClampTarget::FrameSlot(smn, off) => {
            out.push(ArmInst::Sat {
                signed,
                dst: ArmReg::R0,
                bits,
                src: rx,
                shift: None,
                cond: None,
            });
            out.push(ArmInst::Mem {
                op: smn,
                reg: ArmReg::R0,
                addr: ArmAddr::BaseImm {
                    base: ArmReg::R9,
                    off: off as i32,
                    explicit_zero: off == 0,
                },
                cond: None,
            });
        }
    }
}

/// Parses a 1- or 2-instruction constant/register assignment to a register `rd`:
/// - `mov rd, rm` / `mov[s|w] rd, #imm` (1 insn)
/// - `mov[s|w] rT, #imm; mov rd, rT` (2 insns, `rT` in `r0..=r3`)
fn parse_simple_reg_assign(slice: &[ArmInst]) -> Option<(ArmReg, MovSrc, usize, Option<u32>)> {
    let i0 = slice.first()?;
    let mov_imm16 = |inst: &ArmInst| -> Option<(ArmReg, u32)> {
        match *inst {
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                cond: None,
                ..
            } if dst.is_gp() && (0..=0xFFFF).contains(&val) => Some((dst, val as u32)),
            ArmInst::Movw {
                dst,
                imm: Mov16Imm::Imm { val, .. },
                cond: None,
            } if dst.is_gp() && val <= 0xFFFF => Some((dst, val)),
            _ => None,
        }
    };
    if slice.len() >= 2
        && let Some((rd, rs)) = as_mov_rr(&slice[1])
        && rs.is_scratch()
        && rd != rs
        && let Some((d0, imm)) = mov_imm16(i0)
        && d0 == rs
        && !matches!(
            i0,
            ArmInst::Mov {
                set_flags: false,
                ..
            }
        )
    {
        return Some((
            rd,
            MovSrc::Imm {
                val: i64::from(imm),
                hex: false,
            },
            2,
            Some(imm),
        ));
    }
    if let Some((rd, rs)) = as_mov_rr(i0) {
        return Some((rd, MovSrc::Reg(rs), 1, None));
    }
    if let Some((rd, imm)) = mov_imm16(i0) {
        return Some((
            rd,
            MovSrc::Imm {
                val: i64::from(imm),
                hex: false,
            },
            1,
            Some(imm),
        ));
    }
    None
}

/// Collapses 2-sided power-of-2 signed/unsigned clamp diamonds into single-cycle `ssat`/`usat` (#292).
pub(crate) fn collapse_power_of_2_sat_clamps_lir(insts: &mut Vec<ArmInst>) {
    let mut ref_counts: HashMap<String, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((_, tgt)) = branch_target(inst) {
            *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
        }
    }

    let n = insts.len();
    let mut out = Vec::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if let Some((rx, bound1, n1, kc1)) = parse_cmp_with_const(&insts[i..n.min(i + 3)])
            && i + n1 < n
            && let ArmInst::B {
                target: arm2_lbl,
                cond: Some(br1_cc @ (ArmCond::Ge | ArmCond::Le)),
            } = &insts[i + n1]
            && ref_counts.get(arm2_lbl).copied().unwrap_or(0) == 1
        {
            let mut j = i + n1 + 1;
            let mut ok = true;
            if j < n
                && let ArmInst::Label(lbl) = &insts[j]
            {
                if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                    ok = false;
                } else {
                    j += 1;
                }
            }
            if ok
                && j < n
                && let Some((tgt1, val1, na1)) =
                    parse_clamp_arm_const_assign(&insts[j..n.min(j + 3)], kc1)
                && clamp_bound_matches(val1, bound1)
            {
                let k = j + na1;
                let arm1_join = if k < n
                    && let ArmInst::B { target, cond: None } = &insts[k]
                {
                    Some(target.as_str())
                } else {
                    None
                };
                let arm1_ret = if arm1_join.is_none() && k < n && is_arm_return(&insts[k]) {
                    Some(&insts[k])
                } else {
                    None
                };
                if (arm1_join.is_some() || arm1_ret.is_some())
                    && k + 2 < n
                    && matches!(&insts[k + 1], ArmInst::Label(l) if l == arm2_lbl)
                {
                    let spill_slot = if i > 0
                        && let Some((smn, sreg, soff)) = as_r9_mem(&insts[i - 1])
                        && !smn.is_load()
                        && sreg == rx
                    {
                        Some(soff)
                    } else {
                        None
                    };
                    let mut p2 = k + 2;
                    let mut rx_arm2 = rx;
                    if p2 < n
                        && let Some(slot) = spill_slot
                        && let Some((lmn, lreg, loff)) = as_r9_mem(&insts[p2])
                        && lmn.is_load()
                        && loff == slot
                    {
                        rx_arm2 = lreg;
                        p2 += 1;
                    }
                    if let Some((rx2, bound2, n2, kc2)) =
                        parse_cmp_with_const(&insts[p2..n.min(p2 + 3)])
                        && rx2 == rx_arm2
                        && p2 + n2 < n
                        && let ArmInst::B {
                            target: else_lbl,
                            cond: Some(br2_cc),
                        } = &insts[p2 + n2]
                        && (*br2_cc
                            == if *br1_cc == ArmCond::Ge {
                                ArmCond::Le
                            } else {
                                ArmCond::Ge
                            }
                            || (*br1_cc == ArmCond::Ge && bound1 >= 0 && *br2_cc == ArmCond::Ls))
                    {
                        let (lo, hi) = if *br1_cc == ArmCond::Ge {
                            (bound1, bound2)
                        } else {
                            (bound2, bound1)
                        };
                        if let Some((signed, sat_w)) = sat_op_for_bounds(lo, hi) {
                            let mut q = p2 + n2 + 1;
                            let mut ok2 = true;
                            if q < n
                                && let ArmInst::Label(lbl) = &insts[q]
                            {
                                if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                                    ok2 = false;
                                } else {
                                    q += 1;
                                }
                            }
                            if ok2
                                && q < n
                                && let Some((tgt2, val2, na2)) =
                                    parse_clamp_arm_const_assign(&insts[q..n.min(q + 3)], kc2)
                                && tgt2 == tgt1
                                && clamp_bound_matches(val2, bound2)
                            {
                                let mut r = q + na2;
                                if let Some(ret_inst) = arm1_ret {
                                    if r + 1 < n
                                        && insts[r] == *ret_inst
                                        && matches!(&insts[r + 1], ArmInst::Label(l) if l == else_lbl)
                                        && ref_counts.get(else_lbl).copied().unwrap_or(0) == 1
                                        && let ClampTarget::Reg(rd) = tgt1
                                    {
                                        let mut e = r + 2;
                                        let mut cur_reg = rx;
                                        for _ in 0..2 {
                                            if e < n {
                                                if let Some((md, ms)) = as_mov_rr(&insts[e])
                                                    && ms == cur_reg
                                                {
                                                    cur_reg = md;
                                                    e += 1;
                                                    continue;
                                                }
                                                if let ArmInst::Ext {
                                                    dst,
                                                    src,
                                                    cond: None,
                                                    ..
                                                } = insts[e]
                                                    && src == cur_reg
                                                    && dst.is_gp()
                                                {
                                                    cur_reg = dst;
                                                    e += 1;
                                                    continue;
                                                }
                                            }
                                            break;
                                        }
                                        if e < n && cur_reg == rd && insts[e] == *ret_inst {
                                            out.push(ArmInst::Sat {
                                                signed,
                                                dst: rd,
                                                bits: sat_w,
                                                src: rx,
                                                shift: None,
                                                cond: None,
                                            });
                                            out.push(ret_inst.clone());
                                            i = e + 1;
                                            continue;
                                        }
                                    }
                                } else if let Some(join_lbl) = arm1_join {
                                    if r < n
                                        && matches!(&insts[r], ArmInst::B { target, cond: None } if target == join_lbl)
                                    {
                                        r += 1;
                                    }
                                    if r < n
                                        && matches!(&insts[r], ArmInst::Label(l) if l == else_lbl)
                                    {
                                        let else_refs =
                                            ref_counts.get(else_lbl).copied().unwrap_or(0);
                                        if else_refs == 1 || else_lbl == join_lbl {
                                            let mut end_idx = r + 1;
                                            let fallthrough_ok = match_clamp_else_transfer(
                                                insts,
                                                &mut end_idx,
                                                rx,
                                                tgt1,
                                                spill_slot,
                                            );
                                            if fallthrough_ok {
                                                let mut found_join = else_lbl == join_lbl;
                                                if !found_join {
                                                    let mut scan = end_idx;
                                                    while scan < n
                                                        && let ArmInst::Label(l) = &insts[scan]
                                                    {
                                                        if l == join_lbl {
                                                            found_join = true;
                                                            break;
                                                        }
                                                        scan += 1;
                                                    }
                                                }
                                                if found_join {
                                                    emit_sat_target(
                                                        &mut out, signed, sat_w, rx, tgt1,
                                                    );
                                                    if else_lbl == join_lbl
                                                        && ref_counts
                                                            .get(join_lbl)
                                                            .copied()
                                                            .unwrap_or(0)
                                                            > 2
                                                    {
                                                        out.push(insts[r].clone());
                                                    }
                                                    i = end_idx;
                                                    continue;
                                                }
                                            }
                                        }
                                    }
                                }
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

/// Collapses out-of-order 5-BB power-of-2 clamp diamonds (#296).
pub(crate) fn collapse_out_of_order_sat_clamps_lir(insts: &mut Vec<ArmInst>) {
    let n = insts.len();
    let labels = LabelIndex::build(insts, ArmInst::label_name);
    let mut ref_counts: HashMap<&str, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((_, tgt)) = branch_target(inst) {
            *ref_counts.entry(tgt).or_insert(0) += 1;
        }
    }

    let mut replacements: HashMap<usize, (usize, Vec<ArmInst>)> = HashMap::new();
    let mut dead_mask = vec![false; n];
    let mut i = 0usize;
    while i < n {
        if dead_mask[i] {
            i += 1;
            continue;
        }
        if let Some((rx, bound1, n1, kc1)) = parse_cmp_with_const(&insts[i..n.min(i + 3)])
            && i + n1 + 1 < n
            && let ArmInst::B {
                target: arm2_lbl,
                cond: Some(br1_cc @ (ArmCond::Ge | ArmCond::Le)),
            } = &insts[i + n1]
            && let ArmInst::B {
                target: arm1_lbl,
                cond: None,
            } = &insts[i + n1 + 1]
            && arm1_lbl != arm2_lbl
            && ref_counts.get(arm1_lbl.as_str()).copied().unwrap_or(0) == 1
            && ref_counts.get(arm2_lbl.as_str()).copied().unwrap_or(0) == 1
            && let (Some(arm1_pos), Some(arm2_pos)) =
                (labels.get(arm1_lbl.as_str()), labels.get(arm2_lbl.as_str()))
            && !dead_mask[arm1_pos]
            && !dead_mask[arm2_pos]
        {
            let a1_body = arm1_pos + 1;
            if let Some((tgt1, val1, na1)) =
                parse_clamp_arm_const_assign(&insts[a1_body..n.min(a1_body + 4)], kc1)
                && clamp_bound_matches(val1, bound1)
            {
                let a1_term = a1_body + na1;
                let arm1_join_info = if a1_term < n {
                    match &insts[a1_term] {
                        ArmInst::B { target, cond: None } => Some((target.as_str(), a1_term + 1)),
                        ArmInst::Label(jl) => Some((jl.as_str(), a1_term)),
                        _ => None,
                    }
                } else {
                    None
                };
                if let Some((join_lbl, arm1_end)) = arm1_join_info {
                    let spill_slot = if i > 0
                        && let Some((smn, sreg, soff)) = as_r9_mem(&insts[i - 1])
                        && !smn.is_load()
                        && sreg == rx
                    {
                        Some(soff)
                    } else {
                        None
                    };
                    let mut a2_body = arm2_pos + 1;
                    let mut rx_arm2 = rx;
                    if a2_body < n
                        && let Some(slot) = spill_slot
                        && let Some((lmn, lreg, loff)) = as_r9_mem(&insts[a2_body])
                        && lmn.is_load()
                        && loff == slot
                    {
                        rx_arm2 = lreg;
                        a2_body += 1;
                    }
                    if let Some((rx2, bound2, n2, kc2)) =
                        parse_cmp_with_const(&insts[a2_body..n.min(a2_body + 3)])
                        && rx2 == rx_arm2
                        && a2_body + n2 < n
                        && let ArmInst::B {
                            target: else_lbl,
                            cond: Some(br2_cc),
                        } = &insts[a2_body + n2]
                        && (*br2_cc
                            == if *br1_cc == ArmCond::Ge {
                                ArmCond::Le
                            } else {
                                ArmCond::Ge
                            }
                            || (*br1_cc == ArmCond::Ge && bound1 >= 0 && *br2_cc == ArmCond::Ls))
                    {
                        let (lo, hi) = if *br1_cc == ArmCond::Ge {
                            (bound1, bound2)
                        } else {
                            (bound2, bound1)
                        };
                        if let Some((signed, sat_w)) = sat_op_for_bounds(lo, hi) {
                            let after_br2 = a2_body + n2 + 1;
                            let (a2b_start, a2b_dead_start, arm2_hdr_end) = if after_br2 < n
                                && let ArmInst::B {
                                    target: b_lbl,
                                    cond: None,
                                } = &insts[after_br2]
                                && ref_counts.get(b_lbl.as_str()).copied().unwrap_or(0) == 1
                                && let Some(b_pos) = labels.get(b_lbl.as_str())
                            {
                                (b_pos + 1, b_pos, after_br2 + 1)
                            } else if after_br2 < n
                                && let ArmInst::Label(lbl) = &insts[after_br2]
                                && ref_counts.get(lbl.as_str()).copied().unwrap_or(0) == 0
                            {
                                (after_br2 + 1, after_br2, after_br2)
                            } else {
                                (after_br2, after_br2, after_br2)
                            };
                            if a2b_start < n
                                && !dead_mask[a2b_dead_start]
                                && let Some((tgt2, val2, na2)) = parse_clamp_arm_const_assign(
                                    &insts[a2b_start..n.min(a2b_start + 4)],
                                    kc2,
                                )
                                && tgt2 == tgt1
                                && clamp_bound_matches(val2, bound2)
                            {
                                let a2b_term = a2b_start + na2;
                                let a2b_end = if a2b_term < n {
                                    match &insts[a2b_term] {
                                        ArmInst::B { target, cond: None } if target == join_lbl => {
                                            Some(a2b_term + 1)
                                        }
                                        ArmInst::Label(l) if l == join_lbl => Some(a2b_term),
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                if let Some(a2b_end) = a2b_end {
                                    let else_dead_range: Option<Option<(usize, usize)>> =
                                        if else_lbl == join_lbl {
                                            match tgt1 {
                                                ClampTarget::Reg(rd) if rd == rx => Some(None),
                                                _ => None,
                                            }
                                        } else if ref_counts
                                            .get(else_lbl.as_str())
                                            .copied()
                                            .unwrap_or(0)
                                            == 1
                                            && let Some(epos) = labels.get(else_lbl.as_str())
                                        {
                                            let mut e = epos + 1;
                                            let ok = match_clamp_else_transfer(
                                                insts, &mut e, rx, tgt1, spill_slot,
                                            );
                                            if ok && e < n {
                                                match &insts[e] {
                                                    ArmInst::B { target, cond: None }
                                                        if target == join_lbl =>
                                                    {
                                                        Some(Some((epos, e + 1)))
                                                    }
                                                    ArmInst::Label(l) if l == join_lbl => {
                                                        Some(Some((epos, e)))
                                                    }
                                                    _ => None,
                                                }
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        };
                                    if let Some(opt_else_range) = else_dead_range {
                                        let mut rep = Vec::new();
                                        emit_sat_target(&mut rep, signed, sat_w, rx, tgt1);
                                        rep.push(ArmInst::B {
                                            target: join_lbl.to_string(),
                                            cond: None,
                                        });
                                        replacements.insert(i, (i + n1 + 2, rep));
                                        for d in &mut dead_mask[arm1_pos..arm1_end] {
                                            *d = true;
                                        }
                                        for d in &mut dead_mask[arm2_pos..arm2_hdr_end] {
                                            *d = true;
                                        }
                                        for d in &mut dead_mask[a2b_dead_start..a2b_end] {
                                            *d = true;
                                        }
                                        if let Some((es, ee)) = opt_else_range {
                                            for d in &mut dead_mask[es..ee] {
                                                *d = true;
                                            }
                                        }
                                        i += n1 + 2;
                                        continue;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        i += 1;
    }

    drop(labels);
    drop(ref_counts);
    if replacements.is_empty() {
        return;
    }

    let mut kept = Vec::with_capacity(n);
    let mut k = 0usize;
    while k < n {
        if let Some((end, rep)) = replacements.remove(&k) {
            kept.extend(rep);
            k = end;
            continue;
        }
        if !dead_mask[k] {
            kept.push(insts[k].clone());
        }
        k += 1;
    }

    // Final cleanup: drop any `b L` immediately followed by `L:`.
    let mut out = Vec::with_capacity(kept.len());
    for idx in 0..kept.len() {
        if let ArmInst::B { target, cond: None } = &kept[idx]
            && idx + 1 < kept.len()
            && matches!(&kept[idx + 1], ArmInst::Label(l) if l == target)
        {
            continue;
        }
        out.push(kept[idx].clone());
    }
    *insts = out;
}

fn is_if_conv_cond(c: ArmCond) -> bool {
    matches!(
        c,
        ArmCond::Eq
            | ArmCond::Ne
            | ArmCond::Lt
            | ArmCond::Ge
            | ArmCond::Le
            | ArmCond::Gt
            | ArmCond::Lo
            | ArmCond::Hs
            | ArmCond::Ls
            | ArmCond::Hi
    )
}

/// Converts single-sided and two-step range clamps into branchless Thumb-2 `it`/`mov<cc>` (#282, #344).
pub(crate) fn if_convert_it_clamps_lir(insts: &mut Vec<ArmInst>) {
    for _round in 0..2 {
        let n = insts.len();
        let labels = LabelIndex::build(insts, ArmInst::label_name);
        let mut ref_counts: HashMap<String, usize> = HashMap::new();
        for inst in insts.iter() {
            if let Some((_, tgt)) = branch_target(inst) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            }
        }
        let mut dead = vec![false; n];
        let mut next: Vec<ArmInst> = Vec::with_capacity(n);
        let mut changed = false;
        let mut i = 0usize;

        while i < n {
            if dead[i] {
                i += 1;
                continue;
            }
            // Pattern C (#344): out-of-line 1-assign cold side-arm placed after L_join.
            if i + 1 < n
                && let ArmInst::B {
                    target: arm_lbl,
                    cond: Some(cc),
                } = &insts[i]
                && is_if_conv_cond(*cc)
                && let ArmInst::Label(join_lbl) = &insts[i + 1]
                && ref_counts.get(arm_lbl).copied().unwrap_or(0) == 1
                && let Some(apos) = labels.get(arm_lbl.as_str())
                && apos > i + 1
                && !dead[apos]
                && let Some((rd, rhs, consumed, _)) =
                    parse_simple_reg_assign(&insts[apos + 1..n.min(apos + 3)])
                && apos + 1 + consumed < n
                && matches!(&insts[apos + 1 + consumed], ArmInst::B { target, cond: None } if target == join_lbl)
            {
                next.push(ArmInst::It {
                    mask: String::new(),
                    cond: *cc,
                });
                next.push(ArmInst::Mov {
                    dst: rd,
                    src: rhs,
                    set_flags: false,
                    cond: Some(*cc),
                });
                for d in &mut dead[apos..=apos + 1 + consumed] {
                    *d = true;
                }
                i += 1;
                changed = true;
                continue;
            }

            // Pattern A: single-sided conditional move.
            if let ArmInst::B {
                target: skip_lbl,
                cond: Some(inv_cc),
            } = &insts[i]
                && is_if_conv_cond(*inv_cc)
            {
                let cc = inv_cc.invert();
                let mut j = i + 1;
                let mut arm_ok = true;
                if j < n
                    && let ArmInst::Label(lbl) = &insts[j]
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        arm_ok = false;
                    } else {
                        j += 1;
                    }
                }
                if arm_ok
                    && j < n
                    && let Some((rd, rhs, consumed, _)) =
                        parse_simple_reg_assign(&insts[j..n.min(j + 2)])
                {
                    let mut k = j + consumed;
                    let opt_join = if k < n
                        && let ArmInst::B { target, cond: None } = &insts[k]
                    {
                        k += 1;
                        Some(target.as_str())
                    } else {
                        None
                    };
                    if k < n && matches!(&insts[k], ArmInst::Label(l) if l == skip_lbl) {
                        let join_ok = match opt_join {
                            None => true,
                            Some(jl) => {
                                jl == skip_lbl
                                    || (k + 1 < n
                                        && matches!(&insts[k + 1], ArmInst::Label(l) if l == jl))
                            }
                        };
                        if join_ok {
                            next.push(ArmInst::It {
                                mask: String::new(),
                                cond: cc,
                            });
                            next.push(ArmInst::Mov {
                                dst: rd,
                                src: rhs,
                                set_flags: false,
                                cond: Some(cc),
                            });
                            if ref_counts.get(skip_lbl).copied().unwrap_or(0) > 1 {
                                next.push(insts[k].clone());
                            }
                            i = k + 1;
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            // Pattern B: outer clamp arm wrapping an already-collapsed inner IT clamp.
            if i + 7 < n
                && let Some((rx, lo_val)) = as_cmp_imm(&insts[i])
                && let ArmInst::B {
                    target: hi_lbl,
                    cond: Some(inv_cc @ (ArmCond::Ge | ArmCond::Hs)),
                } = &insts[i + 1]
                && ref_counts.get(hi_lbl).copied().unwrap_or(0) == 1
            {
                let lo_cc = inv_cc.invert();
                let mut j = i + 2;
                let mut ok = true;
                if j < n
                    && let ArmInst::Label(lbl) = &insts[j]
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        ok = false;
                    } else {
                        j += 1;
                    }
                }
                if ok
                    && j < n
                    && let Some((rd, rhs, consumed, Some(assign_lo))) =
                        parse_simple_reg_assign(&insts[j..n.min(j + 2)])
                    && rd == rx
                    && assign_lo == lo_val
                {
                    let k = j + consumed;
                    let want_inner_cond = if *inv_cc == ArmCond::Ge {
                        ArmCond::Gt
                    } else {
                        ArmCond::Hi
                    };
                    if k + 4 < n
                        && let ArmInst::B {
                            target: join_lbl,
                            cond: None,
                        } = &insts[k]
                        && matches!(&insts[k + 1], ArmInst::Label(l) if l == hi_lbl)
                        && let Some((rx2, hi_val)) = as_cmp_imm(&insts[k + 2])
                        && rx2 == rx
                        && lo_val <= hi_val
                        && matches!(&insts[k + 3], ArmInst::It { mask, cond } if mask.is_empty() && *cond == want_inner_cond)
                    {
                        let mut m = k + 5;
                        let mut found_join = false;
                        while m < n
                            && let ArmInst::Label(l) = &insts[m]
                        {
                            if l == join_lbl {
                                found_join = true;
                                break;
                            }
                            m += 1;
                        }
                        if found_join {
                            next.push(insts[i].clone());
                            next.push(ArmInst::It {
                                mask: String::new(),
                                cond: lo_cc,
                            });
                            next.push(ArmInst::Mov {
                                dst: rd,
                                src: rhs,
                                set_flags: false,
                                cond: Some(lo_cc),
                            });
                            next.push(insts[k + 2].clone());
                            next.push(insts[k + 3].clone());
                            next.push(insts[k + 4].clone());
                            i = k + 5;
                            changed = true;
                            continue;
                        }
                    }
                }
            }

            next.push(insts[i].clone());
            i += 1;
        }
        drop(labels);
        *insts = next;
        if !changed {
            break;
        }
    }
}

/// Follow-up to #344 (#348): handles tail-jumping single-sided clamps and out-of-line
/// second-stage two-step SDM clamps placed after `L_join`.
pub(crate) fn if_convert_out_of_line_clamps_lir(insts: &mut Vec<ArmInst>) {
    // Pass 1: tail-jumping single-sided clamps `b<inv_cc> L_join; [L_arm:] <assign>; b L_join`.
    {
        let mut ref_counts: HashMap<String, usize> = HashMap::new();
        for inst in insts.iter() {
            if let Some((_, tgt)) = branch_target(inst) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            }
        }
        let n = insts.len();
        let mut next = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            if let ArmInst::B {
                target: join_lbl,
                cond: Some(inv_cc),
            } = &insts[i]
                && is_if_conv_cond(*inv_cc)
            {
                let cc = inv_cc.invert();
                let mut j = i + 1;
                let mut arm_ok = true;
                if j < n
                    && let ArmInst::Label(lbl) = &insts[j]
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        arm_ok = false;
                    } else {
                        j += 1;
                    }
                }
                if arm_ok
                    && j < n
                    && let Some((rd, rhs, consumed, _)) =
                        parse_simple_reg_assign(&insts[j..n.min(j + 2)])
                    && j + consumed < n
                    && matches!(&insts[j + consumed], ArmInst::B { target, cond: None } if target == join_lbl)
                {
                    next.push(ArmInst::It {
                        mask: String::new(),
                        cond: cc,
                    });
                    next.push(ArmInst::Mov {
                        dst: rd,
                        src: rhs,
                        set_flags: false,
                        cond: Some(cc),
                    });
                    next.push(ArmInst::B {
                        target: join_lbl.clone(),
                        cond: None,
                    });
                    i = j + consumed + 1;
                    continue;
                }
            }
            next.push(insts[i].clone());
            i += 1;
        }
        *insts = next;
    }

    // Pass 2: inline single-ref out-of-line second-stage clamp blocks.
    {
        let n = insts.len();
        let labels = LabelIndex::build(insts, ArmInst::label_name);
        let mut ref_counts: HashMap<String, usize> = HashMap::new();
        for inst in insts.iter() {
            if let Some((_, tgt)) = branch_target(inst) {
                *ref_counts.entry(tgt.to_string()).or_insert(0) += 1;
            }
        }
        let mut dead = vec![false; n];
        let mut next = Vec::with_capacity(n);
        let mut i = 0usize;
        while i < n {
            if dead[i] {
                i += 1;
                continue;
            }
            if i + 2 < n
                && let Some((rx, imm1)) = as_cmp_imm(&insts[i])
                && let ArmInst::B {
                    target: hi_lbl,
                    cond: Some(b1_cc @ (ArmCond::Ge | ArmCond::Hs | ArmCond::Le | ArmCond::Ls)),
                } = &insts[i + 1]
                && ref_counts.get(hi_lbl).copied().unwrap_or(0) == 1
                && let Some(hpos) = labels.get(hi_lbl.as_str())
                && hpos > i + 1
                && hpos + 4 < n
                && !dead[hpos]
            {
                let cc1 = b1_cc.invert();
                let mut j = i + 2;
                let mut arm_ok = true;
                if j < n
                    && let ArmInst::Label(lbl) = &insts[j]
                {
                    if ref_counts.get(lbl).copied().unwrap_or(0) > 0 {
                        arm_ok = false;
                    } else {
                        j += 1;
                    }
                }
                if arm_ok
                    && j < n
                    && let Some((rd1, rhs1, consumed, Some(v1))) =
                        parse_simple_reg_assign(&insts[j..n.min(j + 2)])
                    && rd1 == rx
                    && v1 == imm1
                {
                    let mut k = j + consumed;
                    let has_opt_b = k < n && matches!(&insts[k], ArmInst::B { cond: None, .. });
                    let join_lbl = if has_opt_b {
                        let ArmInst::B { target, .. } = &insts[k] else {
                            unreachable!()
                        };
                        k += 1;
                        Some(target.clone())
                    } else if k < n
                        && let ArmInst::Label(l) = &insts[k]
                    {
                        Some(l.clone())
                    } else {
                        None
                    };
                    if let Some(jl) = join_lbl
                        && let Some((rx2, imm2)) = as_cmp_imm(&insts[hpos + 1])
                        && rx2 == rx
                        && let ArmInst::It { mask, cond: cc2 } = &insts[hpos + 2]
                        && mask.is_empty()
                        && let ArmInst::Mov {
                            dst: rd2,
                            src: MovSrc::Imm { val: v2, .. },
                            set_flags: false,
                            cond: Some(mc2),
                        } = insts[hpos + 3]
                        && mc2 == *cc2
                        && rd2 == rx
                        && v2 == i64::from(imm2)
                        && matches!(&insts[hpos + 4], ArmInst::B { target, cond: None } if *target == jl)
                    {
                        let order_ok = match (*b1_cc, *cc2) {
                            (ArmCond::Ge, ArmCond::Gt) => (imm1 as i32) <= (imm2 as i32),
                            (ArmCond::Hs, ArmCond::Hi) => imm1 <= imm2,
                            (ArmCond::Le, ArmCond::Lt) => (imm2 as i32) <= (imm1 as i32),
                            (ArmCond::Ls, ArmCond::Lo) => imm2 <= imm1,
                            _ => false,
                        };
                        if order_ok {
                            next.push(insts[i].clone());
                            next.push(ArmInst::It {
                                mask: String::new(),
                                cond: cc1,
                            });
                            next.push(ArmInst::Mov {
                                dst: rx,
                                src: rhs1,
                                set_flags: false,
                                cond: Some(cc1),
                            });
                            next.push(insts[hpos + 1].clone());
                            next.push(insts[hpos + 2].clone());
                            next.push(insts[hpos + 3].clone());
                            if has_opt_b {
                                next.push(ArmInst::B {
                                    target: jl,
                                    cond: None,
                                });
                            }
                            for d in &mut dead[hpos..=hpos + 4] {
                                *d = true;
                            }
                            i = k;
                            continue;
                        }
                    }
                }
            }
            next.push(insts[i].clone());
            i += 1;
        }
        drop(labels);
        *insts = next;
    }
}

/// Runs power-of-2, out-of-order, and fallthrough out-of-line `ssat`/`usat` clamp collapse
/// directly on a typed [`ArmInst`] stream.
pub(crate) fn collapse_sat_clamps_lir(insts: &mut Vec<ArmInst>) {
    collapse_power_of_2_sat_clamps_lir(insts);
    collapse_out_of_order_sat_clamps_lir(insts);
    super::post::collapse_fallthrough_out_of_line_sat_clamps_lir(insts);
}

/// Runs IT clamp if-conversion, out-of-line clamp if-conversion, and IT-to-`ssat`/`usat`
/// collapse directly on a typed [`ArmInst`] stream.
pub(crate) fn if_convert_clamps_and_sat_lir(insts: &mut Vec<ArmInst>) {
    if_convert_it_clamps_lir(insts);
    if_convert_out_of_line_clamps_lir(insts);
    super::loop_opt::collapse_it_sat_clamps_lir(insts);
}

#[cfg(test)]
pub(crate) fn if_convert_out_of_line_clamps(asm: &str) -> String {
    let mut insts = crate::lir::parse_stream(asm);
    if_convert_out_of_line_clamps_lir(&mut insts);
    crate::lir::render_stream(&insts, asm.ends_with('\n'))
}
