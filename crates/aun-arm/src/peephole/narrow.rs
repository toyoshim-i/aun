//! Typed LIR 16-bit Thumb narrowing pass when NZCV flags are provably dead (#725).

use crate::lir::{
    ArmInst, ArmReg, CmpOp, DpOp, DpRhs, MovSrc, Mul3Op, ShiftAmt, ShiftOp, parse_stream,
    render_stream,
};
use crate::lir_cfg::{ArmFnCfg, is_non_code};

/// Narrows eligible low-register (`r0..=r7`) 32-bit Thumb-2 ALU/shift/mov instructions to
/// flag-setting 16-bit Thumb forms (`adds`, `subs`, `lsls`, `lsrs`, `asrs`, `ands`, `orrs`,
/// `eors`, `mvns`, `muls`, `movs`) when NZCV flags are provably dead and the instruction is
/// outside `IT` blocks and inline asm (#725).
pub(crate) fn narrow_dead_flag_thumb_ops_lir(insts: &mut [ArmInst]) {
    if insts.is_empty() {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut flags_live = true;

    for i in (0..insts.len()).rev() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            flags_live = true;
            continue;
        }
        if is_non_code(&insts[i]) {
            continue;
        }
        match &insts[i] {
            ArmInst::Label(_) | ArmInst::Directive(_) | ArmInst::It { .. } => {
                flags_live = true;
                continue;
            }
            // Returns and calls kill NZCV per AAPCS.
            ArmInst::Bx(r) if *r == ArmReg::LR => {
                flags_live = false;
                continue;
            }
            ArmInst::Pop(regs) if regs.contains("pc") => {
                flags_live = false;
                continue;
            }
            ArmInst::Bl(_) | ArmInst::Blx(_) => {
                flags_live = false;
                continue;
            }
            // Conditional branches and carry/flag readers make flags live above them.
            ArmInst::B { cond: Some(_), .. } => {
                flags_live = true;
                continue;
            }
            ArmInst::Dp {
                op: DpOp::Adc | DpOp::Sbc,
                ..
            } => {
                flags_live = true;
                continue;
            }
            ArmInst::Raw(s) => {
                let mn = s.split_whitespace().next().unwrap_or("");
                if matches!(mn, "mrs" | "tbh") {
                    flags_live = true;
                }
                continue;
            }
            // Unconditional/register branches conservatively keep flags live.
            ArmInst::B { cond: None, .. }
            | ArmInst::Bx(_)
            | ArmInst::Cbz { .. }
            | ArmInst::Tbb { .. } => {
                flags_live = true;
                continue;
            }
            // Full NZCV flag writers kill incoming `flags_live` above them.
            ArmInst::Cmp {
                op: CmpOp::Cmp | CmpOp::Cmn,
                ..
            } => {
                flags_live = false;
                continue;
            }
            ArmInst::Dp {
                op: DpOp::Add | DpOp::Sub | DpOp::Rsb,
                set_flags: true,
                ..
            } => {
                flags_live = false;
                continue;
            }
            _ => {}
        }

        if flags_live {
            continue;
        }

        // Flags are provably dead here: narrow eligible low-register instructions to 16-bit Thumb.
        match &mut insts[i] {
            ArmInst::Mov {
                dst,
                src: MovSrc::Imm { val, .. },
                set_flags,
                cond: None,
            } if !*set_flags && dst.is_low() && (0..=255).contains(val) => {
                *set_flags = true;
            }
            ArmInst::Dp {
                op: DpOp::Add | DpOp::Sub,
                dst,
                lhs,
                rhs,
                set_flags,
                cond: None,
            } if !*set_flags && dst.is_low() && lhs.is_low() => match *rhs {
                DpRhs::Reg(rm, None) if rm.is_low() => *set_flags = true,
                DpRhs::Imm { val, .. }
                    if (0..=7).contains(&val) || (*dst == *lhs && (0..=255).contains(&val)) =>
                {
                    *set_flags = true;
                }
                _ => {}
            },
            ArmInst::Shift {
                op,
                dst,
                lhs,
                amt,
                set_flags,
                cond: None,
            } if !*set_flags
                && matches!(op, ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr)
                && dst.is_low()
                && lhs.is_low() =>
            {
                let ok = match *amt {
                    ShiftAmt::Imm(k) => {
                        if *op == ShiftOp::Lsl {
                            (1..=31).contains(&k)
                        } else {
                            (1..=32).contains(&k)
                        }
                    }
                    ShiftAmt::Reg(rs) => *dst == *lhs && rs.is_low(),
                };
                if ok {
                    *set_flags = true;
                }
            }
            ArmInst::Dp {
                op: DpOp::And | DpOp::Orr | DpOp::Eor,
                dst,
                lhs,
                rhs: DpRhs::Reg(rm, None),
                set_flags,
                cond: None,
            } if !*set_flags
                && dst.is_low()
                && lhs.is_low()
                && rm.is_low()
                && (*dst == *lhs || *dst == *rm) =>
            {
                *set_flags = true;
            }
            ArmInst::Mul3 {
                op: op @ Mul3Op::Mul,
                dst,
                lhs,
                rhs,
                shift: None,
                cond: None,
            } if dst.is_low() && lhs.is_low() && rhs.is_low() && (*dst == *lhs || *dst == *rhs) => {
                *op = Mul3Op::Muls;
            }
            ArmInst::Mvn {
                dst,
                src: DpRhs::Reg(rm, None),
                set_flags,
                cond: None,
            } if !*set_flags && dst.is_low() && rm.is_low() => {
                *set_flags = true;
            }
            _ => {}
        }
    }
}

/// Text wrapper for unit tests and transitional callers.
pub(crate) fn narrow_dead_flag_thumb_ops(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    narrow_dead_flag_thumb_ops_lir(&mut insts);
    render_stream(&insts, asm.ends_with('\n'))
}
