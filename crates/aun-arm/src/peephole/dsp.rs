//! Typed LIR Cortex-M33 Thumb-2 DSP peephole fusions (#298, #301, #302, #329, #330, #345).
//!
//! Operates directly on [`ArmInst`] streams:
//! - `movw/movs rTmp, #2^w-1` + `and` -> `uxth` / `uxtb` / `ubfx`
//! - `lsr` + `ubfx #0, #w` -> `ubfx #lsb, #w`
//! - `and` + `cmp #0` -> `tst`, plus materialized bit-test `ite` collapse
//! - `smulwb`/`smulwt`/`smmul` + `add` -> `smlawb`/`smlawt`/`smmla` (direct or across 1 `ldr`)
//! - `asr`/`lsl` + `ssat`/`usat` -> shifted `ssat`/`usat` (direct or across 1 dead `mov`)
//! - `uxth` + `orr ..., lsl #16` (or `lsl #16` + `orr`) -> `pkhbt`
//! - `lsl`/`lsr`/`asr` + `sub` -> `rsb ..., shift #k`
//! - `add rP, rBase, #k` + `[rP, #0]` loads/stores -> `[rBase, #k]`
//! - Range-aware per-BB `uxtb`/`uxth` elision and ping-pong / dead-`mov` forwarding & retargeting.

use crate::lir::{
    ArmAddr, ArmCond, ArmInst, ArmReg, BfOp, CmpOp, DpOp, DpRhs, ExtOp, Mov16Imm, MovSrc, Mul3Op,
    Mul4Op, ShiftAmt, ShiftOp, ShiftSpec, parse_stream, reg_list_mask, render_stream,
};
use crate::lir_cfg::{
    as_mov_rr, as_sat_foldable_shift, compute_in_asm_mask, is_bb_barrier, is_non_code,
};

/// Returns `true` if `reg` is guaranteed dead immediately after `insts[after_idx]`:
/// either `overwritten == Some(reg)`, or `reg` is overwritten before being read in the same BB
/// (including full-coverage `ite` blocks where every arm defines `reg`, `#502`).
pub(crate) fn is_reg_dead_after_lir(
    insts: &[ArmInst],
    after_idx: usize,
    reg: ArmReg,
    overwritten: Option<ArmReg>,
) -> bool {
    if overwritten == Some(reg) {
        return true;
    }
    let ret_none = insts
        .first()
        .is_some_and(|i| matches!(i, ArmInst::FnHeader(m) if m.ret_live_mask == 0));
    let dead_on_ret = matches!(reg.0, 1 | 2 | 3 | 12) || (ret_none && reg == ArmReg::R0);
    let is_scratch = reg.is_scratch();
    let reg_m = reg.mask();
    let (mut it_rem, mut it_writes, mut it_len, mut it_full) = (0usize, 0usize, 0usize, false);
    let mut in_asm = false;

    for inst in insts.iter().skip(after_idx + 1) {
        match inst {
            ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) | ArmInst::Directive(_) => {
                continue;
            }
            ArmInst::InlineAsmBegin(_) => {
                in_asm = true;
                continue;
            }
            ArmInst::InlineAsmEnd(_) => {
                in_asm = false;
                continue;
            }
            ArmInst::Raw(s) if in_asm => {
                // Parse the raw inline-asm line read-only to check whether it is a pure
                // non-control-flow instruction that does not reference `reg` (#503).
                let parsed = ArmInst::parse_line(s);
                match parsed {
                    ArmInst::Blank | ArmInst::Comment(_) | ArmInst::Nop => continue,
                    ArmInst::Mov { .. }
                    | ArmInst::Mvn { .. }
                    | ArmInst::Movw { .. }
                    | ArmInst::Movt { .. }
                    | ArmInst::Dp { .. }
                    | ArmInst::Shift { .. }
                    | ArmInst::Ext { .. }
                    | ArmInst::BitField { .. }
                    | ArmInst::Sat { .. }
                    | ArmInst::Mul3 { .. }
                    | ArmInst::Mul4 { .. }
                    | ArmInst::WideMul { .. }
                    | ArmInst::Cmp { .. }
                    | ArmInst::Mem { .. } => {
                        let (u, d) = parsed.unpredicated_use_def_masks();
                        if ((u | d) & reg_m) != 0 {
                            return false;
                        }
                        continue;
                    }
                    _ => return false,
                }
            }
            _ if in_asm => return false,
            _ => {}
        }
        // Predicated instructions inside an IT block (#502): reading `reg` keeps it live; a
        // conditional write only kills it when every arm of an `ite` (containing both T and E
        // slots) writes it.
        if it_rem > 0 {
            it_rem -= 1;
            let (u, d) = inst.unpredicated_use_def_masks();
            if (u & reg_m) != 0 {
                return false;
            }
            if (d & reg_m) != 0 {
                it_writes += 1;
            }
            if it_rem == 0 && it_full && it_writes == it_len {
                return true;
            }
            continue;
        }
        if let ArmInst::It { mask, .. } = inst {
            it_rem = mask.len() + 1;
            it_len = it_rem;
            it_writes = 0;
            it_full = mask.contains('e');
            continue;
        }
        match inst {
            ArmInst::Label(lbl) => {
                // `cse_frame_loads` (#723) can keep `r0..r3` live across fallthrough-only `__bb`
                // labels; keep scanning the fallthrough block instead of assuming dead (#753).
                if is_scratch && lbl.contains("__bb") {
                    continue;
                }
                return false;
            }
            ArmInst::Pop(regs) => {
                return (reg_list_mask(regs) & reg_m) != 0 || (regs.contains("pc") && dead_on_ret);
            }
            ArmInst::Bx(r) if *r == ArmReg::LR => return dead_on_ret,
            // Taken `__bb` targets clear `cse_frame_loads`, so `r0..r3` are dead on `b __bb...` (#300).
            // Conditional `__bb` branches also fall through where `r0..r3` may stay live (#753).
            ArmInst::B { cond: None, target } => return is_scratch && target.contains("__bb"),
            ArmInst::B {
                cond: Some(_),
                target,
            } => {
                if is_scratch && target.contains("__bb") {
                    continue;
                }
                return false;
            }
            ArmInst::Bl(_)
            | ArmInst::Blx(_)
            | ArmInst::Bx(_)
            | ArmInst::Push(_)
            | ArmInst::Cbz { .. }
            | ArmInst::Tbb { .. }
            | ArmInst::RetPlaceholder
            | ArmInst::Raw(_) => return false,
            ArmInst::Nop => continue,
            _ => {
                let (u, d) = inst.use_def_masks(false);
                if (u & reg_m) != 0 {
                    return false;
                }
                if (d & reg_m) != 0 {
                    return true;
                }
            }
        }
    }
    false
}

/// Returns `(dst, imm)` for an unpredicated `movw`/`movs rD, #imm` (`0..=u32::MAX`) on a GP reg.
fn as_movw_or_movs_imm(inst: &ArmInst) -> Option<(ArmReg, u32)> {
    match *inst {
        ArmInst::Movw {
            dst,
            imm: Mov16Imm::Imm { val, .. },
            cond: None,
        } if dst.is_gp() => Some((dst, val)),
        ArmInst::Mov {
            dst,
            src: MovSrc::Imm { val, .. },
            set_flags: true,
            cond: None,
        } if dst.is_gp() && (0..=u32::MAX as i64).contains(&val) => Some((dst, val as u32)),
        _ => None,
    }
}

/// Returns `(target_mac_op, dst, rn, rm)` for unpredicated `smulwb`/`smulwt`/`smmul` on GP regs.
fn as_fusible_smul(inst: &ArmInst) -> Option<(Mul4Op, ArmReg, ArmReg, ArmReg)> {
    match *inst {
        ArmInst::Mul3 {
            op,
            dst,
            lhs,
            rhs,
            shift: None,
            cond: None,
        } if dst.is_gp() && lhs.is_gp() && rhs.is_gp() => {
            let mac = match op {
                Mul3Op::Smulwb => Mul4Op::Smlawb,
                Mul3Op::Smulwt => Mul4Op::Smlawt,
                Mul3Op::Smmul => Mul4Op::Smmla,
                _ => return None,
            };
            Some((mac, dst, lhs, rhs))
        }
        _ => None,
    }
}

/// Returns `(dst, lhs, rhs)` for an unpredicated non-flag `add rD, rA, rB` on GP regs.
fn as_add_3reg(inst: &ArmInst) -> Option<(ArmReg, ArmReg, ArmReg)> {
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

/// Replaces source register occurrences of `from` with `to` on a whitelisted single-destination
/// instruction for immediate dead-`mov` forwarding (#302). Returns `Some(dst)` on success.
fn forward_mov_into_inst(inst: &mut ArmInst, from: ArmReg, to: ArmReg) -> Option<ArmReg> {
    let repl = |r: &mut ArmReg, hit: &mut bool| {
        if *r == from {
            *r = to;
            *hit = true;
        }
    };
    let mut hit = false;
    let dst = match inst {
        ArmInst::Dp {
            op: DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Orr | DpOp::Eor,
            dst,
            lhs,
            rhs,
            set_flags: false,
            cond: None,
        } => {
            repl(lhs, &mut hit);
            if let DpRhs::Reg(r, _) = rhs {
                repl(r, &mut hit);
            }
            *dst
        }
        ArmInst::Shift {
            op: ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr,
            dst,
            lhs,
            amt,
            set_flags: false,
            cond: None,
        } => {
            repl(lhs, &mut hit);
            if let ShiftAmt::Reg(r) = amt {
                repl(r, &mut hit);
            }
            *dst
        }
        ArmInst::BitField {
            op: BfOp::Ubfx | BfOp::Sbfx,
            dst,
            src,
            cond: None,
            ..
        }
        | ArmInst::Ext {
            op: ExtOp::Uxth | ExtOp::Uxtb | ExtOp::Sxth | ExtOp::Sxtb,
            dst,
            src,
            cond: None,
        } => {
            repl(src, &mut hit);
            *dst
        }
        ArmInst::Mem {
            op,
            reg,
            addr,
            cond: None,
        } if op.is_load() && (addr.writeback_mask() & from.mask()) == 0 => {
            match addr {
                ArmAddr::BaseImm { base, .. }
                | ArmAddr::PreIdx { base, .. }
                | ArmAddr::PostIdx { base, .. } => repl(base, &mut hit),
                ArmAddr::BaseReg { base, idx, .. } => {
                    repl(base, &mut hit);
                    repl(idx, &mut hit);
                }
            }
            *reg
        }
        ArmInst::Mul3 {
            op: Mul3Op::Mul | Mul3Op::Smulwb | Mul3Op::Smulwt | Mul3Op::Smmul,
            dst,
            lhs,
            rhs,
            cond: None,
            ..
        } => {
            repl(lhs, &mut hit);
            repl(rhs, &mut hit);
            *dst
        }
        ArmInst::Mul4 {
            op: Mul4Op::Mla | Mul4Op::Mls | Mul4Op::Smlawb | Mul4Op::Smlawt | Mul4Op::Smmla,
            dst,
            rn,
            rm,
            ra,
            cond: None,
        } => {
            repl(rn, &mut hit);
            repl(rm, &mut hit);
            repl(ra, &mut hit);
            *dst
        }
        _ => return None,
    };
    hit.then_some(dst)
}

/// Returns the single GP destination register of an instruction eligible for `<op> rT, ...; mov rD, rT`
/// destination retargeting (#338).
fn retargetable_dst_reg(inst: &ArmInst) -> Option<ArmReg> {
    let dst = match inst {
        ArmInst::Ext {
            op: ExtOp::Uxth | ExtOp::Uxtb | ExtOp::Sxth | ExtOp::Sxtb,
            dst,
            cond: None,
            ..
        }
        | ArmInst::BitField {
            op: BfOp::Ubfx | BfOp::Sbfx,
            dst,
            cond: None,
            ..
        }
        | ArmInst::Shift {
            op: ShiftOp::Lsr | ShiftOp::Lsl | ShiftOp::Asr,
            dst,
            set_flags: false,
            cond: None,
            ..
        }
        | ArmInst::Dp {
            op: DpOp::Add | DpOp::Sub | DpOp::Rsb | DpOp::And | DpOp::Orr | DpOp::Eor,
            dst,
            set_flags: false,
            cond: None,
            ..
        }
        | ArmInst::Sat {
            dst, cond: None, ..
        }
        | ArmInst::Mul3 {
            op: Mul3Op::Smulwb | Mul3Op::Smulwt | Mul3Op::Smmul | Mul3Op::Pkhbt | Mul3Op::Pkhtb,
            dst,
            cond: None,
            ..
        }
        | ArmInst::Mul4 {
            op: Mul4Op::Smlawb | Mul4Op::Smlawt | Mul4Op::Smmla,
            dst,
            cond: None,
            ..
        } => *dst,
        ArmInst::Mem {
            op,
            reg,
            addr,
            cond: None,
        } if op.is_load() && addr.writeback_mask() == 0 => *reg,
        _ => return None,
    };
    dst.is_gp().then_some(dst)
}

fn set_retargetable_dst_reg(inst: &mut ArmInst, new_dst: ArmReg) {
    match inst {
        ArmInst::Ext { dst, .. }
        | ArmInst::BitField { dst, .. }
        | ArmInst::Shift { dst, .. }
        | ArmInst::Dp { dst, .. }
        | ArmInst::Sat { dst, .. }
        | ArmInst::Mul3 { dst, .. }
        | ArmInst::Mul4 { dst, .. } => *dst = new_dst,
        ArmInst::Mem { reg, .. } => *reg = new_dst,
        _ => {}
    }
}

/// Runs all Cortex-M33 DSP peephole fusions, range-aware `uxtb`/`uxth` elision, and dead-`mov`
/// forwarding directly on a typed [`ArmInst`] stream.
pub(crate) fn fuse_cortex_m33_dsp_lir(insts: &mut Vec<ArmInst>) {
    // Run up to 3 passes so `movw #mask; and -> ubfx/uxth` feeds `pkhbt`, `tst`, and `uxt` elision.
    for _ in 0..3 {
        let in_asm = compute_in_asm_mask(insts);
        let n = insts.len();
        let mut out: Vec<ArmInst> = Vec::with_capacity(n);
        let mut i = 0usize;
        let mut changed = false;

        while i < n {
            if in_asm[i] || (i + 1 < n && in_asm[i + 1]) {
                out.push(insts[i].clone());
                i += 1;
                continue;
            }

            // 1. `movw/movs rTmp, #mask` + `and rD, rN, rTmp` (mask = 2^w - 1, 1 <= w <= 16)
            //    -> `uxth` (w=16), `uxtb` (w=8), or `ubfx rD, rN, #0, #w` (#298, #301).
            if i + 1 < n
                && let Some((rtmp, mask)) = as_movw_or_movs_imm(&insts[i])
                && (1..=0xFFFF).contains(&mask)
                && (mask + 1).is_power_of_two()
                && let ArmInst::Dp {
                    op: DpOp::And,
                    dst: rd,
                    lhs: ra,
                    rhs: DpRhs::Reg(rb, None),
                    set_flags: false,
                    cond: None,
                } = insts[i + 1]
                && rd.is_gp()
                && ra.is_gp()
                && rb.is_gp()
            {
                let rn_opt = if rb == rtmp && ra != rtmp {
                    Some(ra)
                } else if ra == rtmp && rb != rtmp {
                    Some(rb)
                } else {
                    None
                };
                if let Some(rn) = rn_opt
                    && is_reg_dead_after_lir(insts, i + 1, rtmp, Some(rd))
                {
                    let w = (mask + 1).trailing_zeros();
                    if w == 16 {
                        out.push(ArmInst::Ext {
                            op: ExtOp::Uxth,
                            dst: rd,
                            src: rn,
                            cond: None,
                        });
                    } else if w == 8 {
                        out.push(ArmInst::Ext {
                            op: ExtOp::Uxtb,
                            dst: rd,
                            src: rn,
                            cond: None,
                        });
                    } else {
                        out.push(ArmInst::BitField {
                            op: BfOp::Ubfx,
                            dst: rd,
                            src: rn,
                            lsb: 0,
                            width: w as u8,
                            cond: None,
                        });
                    }
                    i += 2;
                    changed = true;
                    continue;
                }
            }

            // 1b. `lsr rT, rN, #lsb` + `ubfx rD, rT, #0, #w` -> `ubfx rD, rN, #lsb, #w` (#301).
            if i + 1 < n
                && let ArmInst::Shift {
                    op: ShiftOp::Lsr,
                    dst: rt,
                    lhs: rn,
                    amt: ShiftAmt::Imm(lsb),
                    set_flags: false,
                    cond: None,
                } = insts[i]
                && rt.is_gp()
                && rn.is_gp()
                && let ArmInst::BitField {
                    op: BfOp::Ubfx,
                    dst: rd,
                    src: u_rn,
                    lsb: 0,
                    width: w,
                    cond: None,
                } = insts[i + 1]
                && rd.is_gp()
                && u_rn == rt
                && (lsb as u32) + (w as u32) <= 32
                && is_reg_dead_after_lir(insts, i + 1, rt, Some(rd))
            {
                out.push(ArmInst::BitField {
                    op: BfOp::Ubfx,
                    dst: rd,
                    src: rn,
                    lsb,
                    width: w,
                    cond: None,
                });
                i += 2;
                changed = true;
                continue;
            }

            // 1c. `and rT, rN, #imm|rM` + `cmp rT, #0` -> `tst rN, #imm|rM` when `rT` is dead (#301).
            if i + 1 < n
                && let ArmInst::Dp {
                    op: DpOp::And,
                    dst: rt,
                    lhs: rn,
                    rhs: op2,
                    set_flags: false,
                    cond: None,
                } = insts[i]
                && rt.is_gp()
                && rn.is_gp()
                && matches!(
                    op2,
                    DpRhs::Reg(r, None) if r.is_gp()
                ) | matches!(
                    op2,
                    DpRhs::Imm { val, .. } if (0..=u32::MAX as i64).contains(&val)
                )
                && let ArmInst::Cmp {
                    op: CmpOp::Cmp,
                    lhs: cmp_rt,
                    rhs: DpRhs::Imm { val: 0, .. },
                    cond: None,
                } = insts[i + 1]
                && cmp_rt == rt
                && is_reg_dead_after_lir(insts, i + 1, rt, None)
            {
                out.push(ArmInst::Cmp {
                    op: CmpOp::Tst,
                    lhs: rn,
                    rhs: op2,
                    cond: None,
                });
                i += 2;
                changed = true;
                continue;
            }

            // 1d. Collapse materialized bit-test bool tested by `cmp rD, #0; beq/bne L`
            //     immediately or after independent instructions in the same BB (#301):
            //     `tst rN, op2; ite eq|ne; mov(eq|ne) rD, #1; mov(ne|eq) rD, #0; ...; cmp rD, #0; beq|bne L`
            if i + 5 < n
                && !in_asm[i..i + 4].contains(&true)
                && let ArmInst::Cmp {
                    op: CmpOp::Tst,
                    lhs: tst_rn,
                    rhs: tst_op2,
                    cond: None,
                } = insts[i]
                && let ArmInst::It {
                    ref mask,
                    cond: ite_cc @ (ArmCond::Eq | ArmCond::Ne),
                } = insts[i + 1]
                && mask == "e"
                && let ArmInst::Mov {
                    dst: rd1,
                    src: MovSrc::Imm { val: 1, .. },
                    set_flags: false,
                    cond: Some(c1),
                } = insts[i + 2]
                && c1 == ite_cc
                && let ArmInst::Mov {
                    dst: rd0,
                    src: MovSrc::Imm { val: 0, .. },
                    set_flags: false,
                    cond: Some(c0),
                } = insts[i + 3]
                && c0 == ite_cc.invert()
                && rd0 == rd1
                && rd1.is_gp()
            {
                let rd = rd1;
                let tst_regs = tst_rn.mask() | tst_op2.uses_mask();
                let mut found_cmp = None;
                let mut scan = i + 4;
                while scan + 1 < n {
                    if in_asm[scan] || in_asm[scan + 1] {
                        break;
                    }
                    if let ArmInst::Cmp {
                        op: CmpOp::Cmp,
                        lhs,
                        rhs: DpRhs::Imm { val: 0, .. },
                        cond: None,
                    } = insts[scan]
                        && lhs == rd
                    {
                        if let ArmInst::B {
                            cond: Some(bcond @ (ArmCond::Eq | ArmCond::Ne)),
                            ref target,
                        } = insts[scan + 1]
                            && is_reg_dead_after_lir(insts, scan + 1, rd, None)
                        {
                            found_cmp = Some((scan, bcond, target.clone()));
                        }
                        break;
                    }
                    if matches!(
                        insts[scan],
                        ArmInst::Label(_)
                            | ArmInst::B { .. }
                            | ArmInst::Bl(_)
                            | ArmInst::Blx(_)
                            | ArmInst::Bx(_)
                            | ArmInst::Cbz { .. }
                            | ArmInst::Tbb { .. }
                            | ArmInst::Pop(_)
                            | ArmInst::RetPlaceholder
                    ) {
                        break;
                    }
                    let (u, d) = insts[scan].unpredicated_use_def_masks();
                    if ((u | d) & rd.mask()) != 0 || (d & tst_regs) != 0 {
                        break;
                    }
                    scan += 1;
                }
                if let Some((cmp_idx, bcond, target)) = found_cmp {
                    out.extend(insts[i + 4..cmp_idx].iter().cloned());
                    let new_cond = match (ite_cc, bcond) {
                        (ArmCond::Eq, ArmCond::Eq) | (ArmCond::Ne, ArmCond::Ne) => ArmCond::Ne,
                        _ => ArmCond::Eq,
                    };
                    out.push(ArmInst::Cmp {
                        op: CmpOp::Tst,
                        lhs: tst_rn,
                        rhs: tst_op2,
                        cond: None,
                    });
                    out.push(ArmInst::B {
                        cond: Some(new_cond),
                        target,
                    });
                    i = cmp_idx + 2;
                    changed = true;
                    continue;
                }
            }

            // 2. `smulwb`/`smulwt`/`smmul` + `add` -> `smlawb`/`smlawt`/`smmla`
            //    (direct or across 1 independent `ldr`).
            if let Some((mac_op, rt, rn, rm)) = as_fusible_smul(&insts[i]) {
                if i + 1 < n
                    && let Some((rd, a0, a1)) = as_add_3reg(&insts[i + 1])
                {
                    let ra_opt = if a1 == rt && a0 != rt {
                        Some(a0)
                    } else if a0 == rt && a1 != rt {
                        Some(a1)
                    } else {
                        None
                    };
                    if let Some(ra) = ra_opt
                        && is_reg_dead_after_lir(insts, i + 1, rt, Some(rd))
                    {
                        out.push(ArmInst::Mul4 {
                            op: mac_op,
                            dst: rd,
                            rn,
                            rm,
                            ra,
                            cond: None,
                        });
                        i += 2;
                        changed = true;
                        continue;
                    }
                }
                if i + 2 < n
                    && !in_asm[i + 2]
                    && let ArmInst::Mem {
                        op: ldr_op,
                        reg: ldr_dst,
                        cond: None,
                        ..
                    } = insts[i + 1]
                    && ldr_op.is_load()
                    && ldr_dst.is_gp()
                    && ldr_dst != rt
                    && ldr_dst != rn
                    && ldr_dst != rm
                    && {
                        let (lu, ld) = insts[i + 1].use_def_masks(false);
                        ((lu | ld) & rt.mask()) == 0
                    }
                    && let Some((rd, a0, a1)) = as_add_3reg(&insts[i + 2])
                {
                    let ra_opt = if a1 == rt && a0 == ldr_dst {
                        Some(a0)
                    } else if a0 == rt && a1 == ldr_dst {
                        Some(a1)
                    } else {
                        None
                    };
                    if let Some(ra) = ra_opt
                        && is_reg_dead_after_lir(insts, i + 2, rt, Some(rd))
                    {
                        out.push(insts[i + 1].clone());
                        out.push(ArmInst::Mul4 {
                            op: mac_op,
                            dst: rd,
                            rn,
                            rm,
                            ra,
                            cond: None,
                        });
                        i += 3;
                        changed = true;
                        continue;
                    }
                }
            }

            // 3. `asr`/`lsl` + `ssat`/`usat` -> `ssat/usat rD, #imm, rN, asr/lsl #k`
            //    (also across an intervening dead `mov rM, rT`, #330).
            if let Some((sh_op, rt, rn, k)) = as_sat_foldable_shift(&insts[i]) {
                if i + 1 < n
                    && let ArmInst::Sat {
                        signed,
                        dst: rd,
                        bits,
                        src: sat_rn,
                        shift: None,
                        cond: None,
                    } = insts[i + 1]
                    && rd.is_gp()
                    && sat_rn == rt
                    && is_reg_dead_after_lir(insts, i + 1, rt, Some(rd))
                {
                    out.push(ArmInst::Sat {
                        signed,
                        dst: rd,
                        bits,
                        src: rn,
                        shift: Some(ShiftSpec {
                            op: sh_op,
                            amt: Some(k),
                        }),
                        cond: None,
                    });
                    i += 2;
                    changed = true;
                    continue;
                }
                if i + 2 < n
                    && !in_asm[i + 2]
                    && let Some((rm, mov_src)) = as_mov_rr(&insts[i + 1])
                    && mov_src == rt
                    && let ArmInst::Sat {
                        signed,
                        dst: rd,
                        bits,
                        src: sat_rn,
                        shift: None,
                        cond: None,
                    } = insts[i + 2]
                    && rd.is_gp()
                    && sat_rn == rm
                    && is_reg_dead_after_lir(insts, i + 2, rt, Some(rd))
                    && is_reg_dead_after_lir(insts, i + 2, rm, Some(rd))
                {
                    out.push(ArmInst::Sat {
                        signed,
                        dst: rd,
                        bits,
                        src: rn,
                        shift: Some(ShiftSpec {
                            op: sh_op,
                            amt: Some(k),
                        }),
                        cond: None,
                    });
                    i += 3;
                    changed = true;
                    continue;
                }
            }

            // 4a. `uxth rA, rN` + `orr rD, rA, rM, lsl #16` -> `pkhbt rD, rN, rM, lsl #16`.
            if i + 1 < n
                && let ArmInst::Ext {
                    op: ExtOp::Uxth,
                    dst: ra,
                    src: rn,
                    cond: None,
                } = insts[i]
                && ra.is_gp()
                && rn.is_gp()
                && let ArmInst::Dp {
                    op: DpOp::Orr,
                    dst: rd,
                    lhs: orr_rn,
                    rhs:
                        DpRhs::Reg(
                            rm,
                            Some(ShiftSpec {
                                op: ShiftOp::Lsl,
                                amt: Some(16),
                            }),
                        ),
                    set_flags: false,
                    cond: None,
                } = insts[i + 1]
                && rd.is_gp()
                && rm.is_gp()
                && orr_rn == ra
                && ra != rm
                && is_reg_dead_after_lir(insts, i + 1, ra, Some(rd))
            {
                out.push(ArmInst::Mul3 {
                    op: Mul3Op::Pkhbt,
                    dst: rd,
                    lhs: rn,
                    rhs: rm,
                    shift: Some(ShiftSpec {
                        op: ShiftOp::Lsl,
                        amt: Some(16),
                    }),
                    cond: None,
                });
                i += 2;
                changed = true;
                continue;
            }

            // 4b. `uxth rA, rN` + `lsl rB, rM, #16` + `orr rD, rA, rB` (or `rB, rA`)
            //     -> `pkhbt rD, rN, rM, lsl #16`.
            if i + 2 < n
                && !in_asm[i + 2]
                && let ArmInst::Ext {
                    op: ExtOp::Uxth,
                    dst: ra,
                    src: rn,
                    cond: None,
                } = insts[i]
                && ra.is_gp()
                && rn.is_gp()
                && let ArmInst::Shift {
                    op: ShiftOp::Lsl,
                    dst: rb,
                    lhs: rm,
                    amt: ShiftAmt::Imm(16),
                    set_flags: false,
                    cond: None,
                } = insts[i + 1]
                && rb.is_gp()
                && rm.is_gp()
                && ra != rm
                && rb != rn
                && ra != rb
                && let ArmInst::Dp {
                    op: DpOp::Orr,
                    dst: rd,
                    lhs: o0,
                    rhs: DpRhs::Reg(o1, None),
                    set_flags: false,
                    cond: None,
                } = insts[i + 2]
                && rd.is_gp()
                && ((o0 == ra && o1 == rb) || (o0 == rb && o1 == ra))
                && is_reg_dead_after_lir(insts, i + 2, ra, Some(rd))
                && is_reg_dead_after_lir(insts, i + 2, rb, Some(rd))
            {
                out.push(ArmInst::Mul3 {
                    op: Mul3Op::Pkhbt,
                    dst: rd,
                    lhs: rn,
                    rhs: rm,
                    shift: Some(ShiftSpec {
                        op: ShiftOp::Lsl,
                        amt: Some(16),
                    }),
                    cond: None,
                });
                i += 3;
                changed = true;
                continue;
            }

            // 5. `lsl`/`lsr`/`asr rT, rM, #k` + `sub rD, rT, rN` -> `rsb rD, rN, rM, lsl/lsr/asr #k`.
            if i + 1 < n
                && let ArmInst::Shift {
                    op: sh_op @ (ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr),
                    dst: rt,
                    lhs: rm,
                    amt: ShiftAmt::Imm(k),
                    set_flags: false,
                    cond: None,
                } = insts[i]
                && rt.is_gp()
                && rm.is_gp()
                && (1..=31).contains(&k)
                && let ArmInst::Dp {
                    op: DpOp::Sub,
                    dst: rd,
                    lhs: sub_lhs,
                    rhs: DpRhs::Reg(rn, None),
                    set_flags: false,
                    cond: None,
                } = insts[i + 1]
                && rd.is_gp()
                && rn.is_gp()
                && sub_lhs == rt
                && rt != rn
                && is_reg_dead_after_lir(insts, i + 1, rt, Some(rd))
            {
                out.push(ArmInst::Dp {
                    op: DpOp::Rsb,
                    dst: rd,
                    lhs: rn,
                    rhs: DpRhs::Reg(
                        rm,
                        Some(ShiftSpec {
                            op: sh_op,
                            amt: Some(k),
                        }),
                    ),
                    set_flags: false,
                    cond: None,
                });
                i += 2;
                changed = true;
                continue;
            }

            // 6. `add rP, rBase, #k` + span of `[rP, #0]` scalar loads/stores where `rP` is
            //    dead afterward -> fold `#k` into `[rBase, #k]` (#329).
            if let ArmInst::Dp {
                op: DpOp::Add,
                dst: rp,
                lhs: rbase,
                rhs: DpRhs::Imm { val: k, .. },
                set_flags: false,
                cond: None,
            } = insts[i]
                && rp.is_gp()
                && rbase.is_gp()
                && rp != ArmReg::R9
                && rbase != ArmReg::R9
                && (1..=4095).contains(&k)
            {
                let mut last_use: Option<(usize, bool)> = None;
                let mut aborted = false;
                let max_j = (i + 5).min(n);
                for (j, inst_j) in insts.iter().enumerate().take(max_j).skip(i + 1) {
                    if in_asm[j] || is_non_code(inst_j) || is_bb_barrier(inst_j) {
                        break;
                    }
                    if let ArmInst::Mem {
                        op,
                        reg,
                        addr:
                            ArmAddr::BaseImm {
                                base,
                                off: 0,
                                explicit_zero: true,
                            },
                        cond: None,
                    } = *inst_j
                        && base == rp
                    {
                        let is_load = op.is_load();
                        if !is_load && reg == rp {
                            aborted = true;
                            break;
                        }
                        let overwrites_rp = is_load && reg == rp;
                        last_use = Some((j, overwrites_rp));
                        if overwrites_rp || (is_load && reg == rbase) {
                            break;
                        }
                        continue;
                    }
                    let (u, d) = inst_j.use_def_masks(false);
                    if ((u | d) & rp.mask()) != 0 {
                        aborted = true;
                        break;
                    }
                    if (d & rbase.mask()) != 0 {
                        break;
                    }
                }
                if !aborted
                    && let Some((lu, overwrites_rp)) = last_use
                    && (overwrites_rp || is_reg_dead_after_lir(insts, lu, rp, None))
                {
                    for inst_j in &insts[i + 1..=lu] {
                        if let ArmInst::Mem {
                            op,
                            reg,
                            addr:
                                ArmAddr::BaseImm {
                                    base,
                                    off: 0,
                                    explicit_zero: true,
                                },
                            cond: None,
                        } = *inst_j
                            && base == rp
                        {
                            out.push(ArmInst::Mem {
                                op,
                                reg,
                                addr: ArmAddr::BaseImm {
                                    base: rbase,
                                    off: k as i32,
                                    explicit_zero: false,
                                },
                                cond: None,
                            });
                        } else {
                            out.push(inst_j.clone());
                        }
                    }
                    i = lu + 1;
                    changed = true;
                    continue;
                }
            }

            out.push(insts[i].clone());
            i += 1;
        }

        *insts = out;
        if !changed {
            break;
        }
    }

    strip_redundant_uxt_by_bits_lir(insts);
    elide_ping_pong_and_dead_movs_lir(insts);

    // Second pass of DSP fusion after dead-mov elision (#335, #336): catches `smulwb+add` ->
    // `smlawb` and `asr/lsl+ssat` -> `ssat ..., asr/lsl #k` that were separated by dead `mov`s.
    let in_asm = compute_in_asm_mask(insts);
    let n = insts.len();
    let mut out: Vec<ArmInst> = Vec::with_capacity(n);
    let mut i = 0usize;
    let mut changed2 = false;
    while i < n {
        if !in_asm[i] && i + 1 < n && !in_asm[i + 1] {
            if let Some((mac_op, rt, rn, rm)) = as_fusible_smul(&insts[i])
                && let Some((rd, a0, a1)) = as_add_3reg(&insts[i + 1])
            {
                let ra_opt = if a1 == rt && a0 != rt {
                    Some(a0)
                } else if a0 == rt && a1 != rt {
                    Some(a1)
                } else {
                    None
                };
                if let Some(ra) = ra_opt
                    && is_reg_dead_after_lir(insts, i + 1, rt, Some(rd))
                {
                    out.push(ArmInst::Mul4 {
                        op: mac_op,
                        dst: rd,
                        rn,
                        rm,
                        ra,
                        cond: None,
                    });
                    i += 2;
                    changed2 = true;
                    continue;
                }
            }
            if let Some((sh_op, rt, rn, k)) = as_sat_foldable_shift(&insts[i])
                && let ArmInst::Sat {
                    signed,
                    dst: rd,
                    bits,
                    src: sat_rn,
                    shift: None,
                    cond: None,
                } = insts[i + 1]
                && rd.is_gp()
                && sat_rn == rt
                && is_reg_dead_after_lir(insts, i + 1, rt, Some(rd))
            {
                out.push(ArmInst::Sat {
                    signed,
                    dst: rd,
                    bits,
                    src: rn,
                    shift: Some(ShiftSpec {
                        op: sh_op,
                        amt: Some(k),
                    }),
                    cond: None,
                });
                i += 2;
                changed2 = true;
                continue;
            }
        }
        out.push(insts[i].clone());
        i += 1;
    }
    if changed2 {
        *insts = out;
        elide_ping_pong_and_dead_movs_lir(insts);
    }
}

/// Range-aware per-BB `uxtb`/`uxth` elision (#301): tracks an upper bound on active low bits
/// (`max_bits[0..13]`) across `ldrb`/`ldrh`/`ubfx`/`and`/`lsr`/`add #small`/`mov`, replacing
/// redundant `uxth`/`uxtb` with `mov` (or dropping self-`uxth`/`uxtb`).
fn strip_redundant_uxt_by_bits_lir(insts: &mut Vec<ArmInst>) {
    let mut max_bits = [32u8; 13];
    let mut out: Vec<ArmInst> = Vec::with_capacity(insts.len());
    let mut in_asm = false;
    let mut it_rem = 0usize;

    for inst in insts.drain(..) {
        match &inst {
            ArmInst::InlineAsmBegin(_) => {
                in_asm = true;
                max_bits = [32u8; 13];
                it_rem = 0;
                out.push(inst);
                continue;
            }
            ArmInst::InlineAsmEnd(_) => {
                in_asm = false;
                max_bits = [32u8; 13];
                it_rem = 0;
                out.push(inst);
                continue;
            }
            _ if in_asm => {
                out.push(inst);
                continue;
            }
            ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) | ArmInst::Directive(_) => {
                out.push(inst);
                continue;
            }
            ArmInst::Label(_) => {
                max_bits = [32u8; 13];
                it_rem = 0;
                out.push(inst);
                continue;
            }
            ArmInst::It { mask, .. } => {
                max_bits = [32u8; 13];
                it_rem = mask.len() + 1;
                out.push(inst);
                continue;
            }
            _ => {}
        }

        if it_rem > 0 {
            it_rem -= 1;
            max_bits = [32u8; 13];
            out.push(inst);
            continue;
        }

        match &inst {
            ArmInst::Bl(_) | ArmInst::Blx(_) | ArmInst::Pop(_) | ArmInst::Raw(_) => {
                max_bits = [32u8; 13];
                out.push(inst);
                continue;
            }
            ArmInst::B { .. } | ArmInst::Cbz { .. } | ArmInst::Tbb { .. } | ArmInst::Bx(_) => {
                out.push(inst);
                continue;
            }
            // Check redundant `uxth rD, rS` (max_bits[rS] <= 16) or `uxtb rD, rS` (<= 8).
            ArmInst::Ext {
                op: op @ (ExtOp::Uxth | ExtOp::Uxtb),
                dst,
                src,
                cond: None,
            } if dst.is_gp() && src.is_gp() => {
                let lim = if *op == ExtOp::Uxth { 16 } else { 8 };
                let rdi = dst.0 as usize;
                let rsi = src.0 as usize;
                if max_bits[rsi] <= lim {
                    max_bits[rdi] = max_bits[rsi];
                    if dst != src {
                        out.push(ArmInst::Mov {
                            dst: *dst,
                            src: MovSrc::Reg(*src),
                            set_flags: false,
                            cond: None,
                        });
                    }
                    continue;
                }
                max_bits[rdi] = lim;
                out.push(inst);
                continue;
            }
            ArmInst::Mov {
                dst,
                src: MovSrc::Reg(src),
                set_flags: false,
                cond: None,
            } if dst.is_gp() && src.is_gp() => {
                if dst == src {
                    continue;
                }
                max_bits[dst.0 as usize] = max_bits[src.0 as usize];
                out.push(inst);
                continue;
            }
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                set_flags: true,
                cond: None,
            } if dst.is_gp() => {
                max_bits[dst.0 as usize] = if (0..=u32::MAX as i64).contains(val) {
                    let v = *val as u32;
                    if v == 0 {
                        1
                    } else {
                        (32 - v.leading_zeros()) as u8
                    }
                } else {
                    16
                };
                out.push(inst);
                continue;
            }
            ArmInst::Movw {
                dst,
                imm,
                cond: None,
            } if dst.is_gp() => {
                max_bits[dst.0 as usize] = match *imm {
                    Mov16Imm::Imm { val, .. } => {
                        if val == 0 {
                            1
                        } else {
                            (32 - val.leading_zeros()) as u8
                        }
                    }
                    Mov16Imm::Reloc(_) => 16,
                };
                out.push(inst);
                continue;
            }
            ArmInst::Mem {
                op: op @ (crate::lir::ArmMemOp::Ldrb | crate::lir::ArmMemOp::Ldrh),
                reg,
                addr,
                cond: None,
            } if reg.is_gp() => {
                max_bits[reg.0 as usize] = if *op == crate::lir::ArmMemOp::Ldrb {
                    8
                } else {
                    16
                };
                let wb = addr.writeback_mask();
                for (r, slot) in max_bits.iter_mut().enumerate() {
                    if (wb & (1u16 << r)) != 0 {
                        *slot = 32;
                    }
                }
                out.push(inst);
                continue;
            }
            ArmInst::BitField {
                op: BfOp::Ubfx,
                dst,
                width,
                cond: None,
                ..
            } if dst.is_gp() => {
                max_bits[dst.0 as usize] = *width;
                out.push(inst);
                continue;
            }
            ArmInst::Shift {
                op: ShiftOp::Lsr,
                dst,
                lhs,
                amt: ShiftAmt::Imm(k),
                set_flags: false,
                cond: None,
            } if dst.is_gp() && lhs.is_gp() => {
                max_bits[dst.0 as usize] = max_bits[lhs.0 as usize].saturating_sub(*k).max(1);
                out.push(inst);
                continue;
            }
            ArmInst::Dp {
                op: DpOp::And,
                dst,
                lhs,
                rhs,
                set_flags: false,
                cond: None,
            } if dst.is_gp() && lhs.is_gp() => {
                let rdi = dst.0 as usize;
                let rni = lhs.0 as usize;
                max_bits[rdi] = match *rhs {
                    DpRhs::Imm { val, .. } if (0..=u32::MAX as i64).contains(&val) => {
                        let imm = val as u32;
                        let ib = if imm == 0 {
                            1
                        } else {
                            (32 - imm.leading_zeros()) as u8
                        };
                        max_bits[rni].min(ib)
                    }
                    DpRhs::Reg(rm, None) if rm.is_gp() => {
                        max_bits[rni].min(max_bits[rm.0 as usize])
                    }
                    _ => 32,
                };
                out.push(inst);
                continue;
            }
            ArmInst::Dp {
                op: DpOp::Add,
                dst,
                lhs,
                rhs: DpRhs::Imm { val, .. },
                set_flags: false,
                cond: None,
            } if dst.is_gp() && lhs.is_gp() && (0..=u32::MAX as i64).contains(val) => {
                let rdi = dst.0 as usize;
                let rni = lhs.0 as usize;
                let imm = *val as u32;
                if max_bits[rni] <= 7 && imm <= 127 {
                    let max_val = ((1u32 << max_bits[rni]) - 1).saturating_add(imm);
                    max_bits[rdi] = (32 - max_val.leading_zeros()).max(1) as u8;
                } else {
                    max_bits[rdi] = 32;
                }
                out.push(inst);
                continue;
            }
            _ => {
                let (_, d) = inst.use_def_masks(false);
                for (r, slot) in max_bits.iter_mut().enumerate() {
                    if (d & (1u16 << r)) != 0 {
                        *slot = 32;
                    }
                }
                out.push(inst);
            }
        }
    }
    *insts = out;
}

/// Cleans up back-to-back identity/ping-pong `mov` chains left after `uxth`/`uxtb` elision,
/// forwards dead `mov rA, rB` into following instruction sources (including `WideMul` across up
/// to 2 independent instructions, `#302`, `#345`), and retargets `<op> rT, ...; mov rD, rT` (#338).
fn elide_ping_pong_and_dead_movs_lir(insts: &mut Vec<ArmInst>) {
    for _ in 0..4 {
        let in_asm = compute_in_asm_mask(insts);
        let n = insts.len();
        let mut out: Vec<ArmInst> = Vec::with_capacity(n);
        let mut i = 0usize;
        let mut changed = false;

        while i < n {
            if in_asm[i] {
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
            if let Some((ra, rb)) = as_mov_rr(&insts[i]) {
                if ra == rb {
                    i += 1;
                    changed = true;
                    continue;
                }
                // Ping-pong: `mov rA, rB; mov rB, rA`.
                if i + 1 < n
                    && !in_asm[i + 1]
                    && let Some((rc, rd)) = as_mov_rr(&insts[i + 1])
                    && rc == rb
                    && rd == ra
                {
                    if is_reg_dead_after_lir(insts, i + 1, ra, None) {
                        i += 2;
                    } else {
                        out.push(insts[i].clone());
                        i += 2;
                    }
                    changed = true;
                    continue;
                }

                // Forward dead `mov rA, rB` into a following `WideMul` (up to 2 independent
                // instructions ahead) or immediately following ALU/load/mul instruction (#302, #345).
                let mut forwarded = false;
                let max_k = (i + 4).min(n);
                for k in (i + 1)..max_k {
                    if in_asm[k] || is_non_code(&insts[k]) || is_bb_barrier(&insts[k]) {
                        break;
                    }
                    if let ArmInst::WideMul {
                        op,
                        rd_lo,
                        rd_hi,
                        rn,
                        rm,
                        cond: None,
                    } = insts[k]
                        && rd_lo != ra
                        && rd_hi != ra
                        && (rn == ra || rm == ra)
                        && is_reg_dead_after_lir(insts, k, ra, None)
                    {
                        let new_rn = if rn == ra { rb } else { rn };
                        let new_rm = if rm == ra { rb } else { rm };
                        out.extend(insts[i + 1..k].iter().cloned());
                        out.push(ArmInst::WideMul {
                            op,
                            rd_lo,
                            rd_hi,
                            rn: new_rn,
                            rm: new_rm,
                            cond: None,
                        });
                        i = k + 1;
                        changed = true;
                        forwarded = true;
                        break;
                    } else if k == i + 1 {
                        let mut cand = insts[k].clone();
                        if let Some(dst) = forward_mov_into_inst(&mut cand, ra, rb)
                            && is_reg_dead_after_lir(insts, k, ra, Some(dst))
                        {
                            out.push(cand);
                            i = k + 1;
                            changed = true;
                            forwarded = true;
                            break;
                        }
                    }
                    let (u, d) = insts[k].use_def_masks(false);
                    if ((u | d) & ra.mask()) != 0 || (d & rb.mask()) != 0 {
                        break;
                    }
                }
                if forwarded {
                    continue;
                }
            } else if i + 1 < n
                && !in_asm[i + 1]
                && let Some((rd, rt)) = as_mov_rr(&insts[i + 1])
                && rd != rt
                && rd != ArmReg::R9
                && let Some(op_dst) = retargetable_dst_reg(&insts[i])
                && op_dst == rt
                && is_reg_dead_after_lir(insts, i + 1, rt, Some(rd))
            {
                let mut retargeted = insts[i].clone();
                set_retargetable_dst_reg(&mut retargeted, rd);
                out.push(retargeted);
                i += 2;
                changed = true;
                continue;
            }
            out.push(insts[i].clone());
            i += 1;
        }
        *insts = out;
        if !changed {
            break;
        }
    }
}

/// Text bridge for `peephole/mod.rs` until Phase 4.3.2g completes the single-parse pipeline.
pub(crate) fn fuse_cortex_m33_dsp(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    fuse_cortex_m33_dsp_lir(&mut insts);
    render_stream(&insts, asm.ends_with('\n'))
}
