//! Local Thumb-2 dual signed multiply selection (#658) on typed [`ArmInst`] streams.
//! Keep all memory operations intact, including unaligned and volatile halfword accesses.

use crate::lir::{
    ArmAddr, ArmInst, ArmMemOp, ArmReg, DpOp, DpRhs, ExtOp, Mul3Op, Mul4Op, ShiftAmt, ShiftOp,
    ShiftSpec, parse_stream, reg_list_mask, render_stream,
};
use crate::lir_cfg::compute_in_asm_mask;

fn pair(a: ArmReg, b: ArmReg, x: ArmReg, y: ArmReg) -> bool {
    (a == x && b == y) || (a == y && b == x)
}

fn as_ext(inst: &ArmInst, op: ExtOp) -> Option<(ArmReg, ArmReg)> {
    match *inst {
        ArmInst::Ext {
            op: iop,
            dst,
            src,
            cond: None,
        } if iop == op && dst.is_gp() && src.is_gp() => Some((dst, src)),
        _ => None,
    }
}

fn as_mul(inst: &ArmInst) -> Option<(ArmReg, ArmReg, ArmReg)> {
    match *inst {
        ArmInst::Mul3 {
            op: Mul3Op::Mul,
            dst,
            lhs,
            rhs,
            shift: None,
            cond: None,
        } if dst.is_gp() && lhs.is_gp() && rhs.is_gp() => Some((dst, lhs, rhs)),
        _ => None,
    }
}

fn as_add(inst: &ArmInst) -> Option<(ArmReg, ArmReg, ArmReg)> {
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

fn as_asr16(inst: &ArmInst) -> Option<(ArmReg, ArmReg)> {
    match *inst {
        ArmInst::Shift {
            op: ShiftOp::Asr,
            dst,
            lhs,
            amt: ShiftAmt::Imm(16),
            set_flags: false,
            cond: None,
        } if dst.is_gp() && lhs.is_gp() => Some((dst, lhs)),
        _ => None,
    }
}

// Prove that the most recent definitions are signed halfword/byte loads.
// Stop at the first unfamiliar instruction, writeback or block boundary.
fn signed_load(insts: &[ArmInst], before: usize, r: ArmReg) -> bool {
    for inst in insts[..before].iter().rev().take(8) {
        match *inst {
            ArmInst::Mem {
                op: ArmMemOp::Ldrsh | ArmMemOp::Ldrsb,
                reg,
                addr: ArmAddr::BaseImm { .. } | ArmAddr::BaseReg { .. },
                cond: None,
            } => {
                if reg == r {
                    return true;
                }
            }
            ArmInst::Dp {
                op: DpOp::Add | DpOp::Sub,
                dst,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Mov {
                dst,
                set_flags: false,
                cond: None,
                ..
            } if dst != r => {}
            _ => return false,
        }
    }
    false
}

// Stop at control flow, predication and opaque instructions. In particular,
// MOVT reads the low half of its destination and cannot kill a temporary.
fn dead(insts: &[ArmInst], after: usize, r: ArmReg, result: ArmReg) -> bool {
    if r == result {
        return true;
    }
    let rm = r.mask();
    for inst in insts.iter().skip(after + 1).take(12) {
        match inst {
            ArmInst::Pop(regs) => {
                return (reg_list_mask(regs) & rm) != 0
                    || (regs.contains("pc") && matches!(r.0, 1 | 2 | 3 | 12));
            }
            ArmInst::Mov {
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Movw { cond: None, .. }
            | ArmInst::Dp {
                op: DpOp::Add | DpOp::Sub,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Mul3 {
                op: Mul3Op::Mul,
                cond: None,
                ..
            }
            | ArmInst::Shift {
                op: ShiftOp::Lsl | ShiftOp::Lsr | ShiftOp::Asr,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Mem {
                op:
                    ArmMemOp::Ldr | ArmMemOp::Ldrh | ArmMemOp::Ldrsh | ArmMemOp::Ldrb | ArmMemOp::Ldrsb,
                cond: None,
                ..
            }
            | ArmInst::Ext {
                op: ExtOp::Sxth | ExtOp::Uxth,
                cond: None,
                ..
            } => {
                let (u, d) = inst.use_def_masks(false);
                if (u & rm) != 0 {
                    return false;
                }
                if (d & rm) != 0 {
                    return true;
                }
            }
            _ => return false,
        }
    }
    false
}

fn select(insts: &[ArmInst], i: usize) -> Option<(usize, Vec<ArmInst>)> {
    let w = &insts[i..];
    let mut out = Vec::new();
    let bytes = matches!(
        w.first(),
        Some(ArmInst::Ext {
            op: ExtOp::Sxtb,
            cond: None,
            ..
        })
    );
    let halfs = matches!(
        w.first(),
        Some(ArmInst::Ext {
            op: ExtOp::Sxth,
            cond: None,
            ..
        })
    );
    let (x, y, p, q, n, mut killed) = if bytes || halfs {
        let ext_op = if bytes { ExtOp::Sxtb } else { ExtOp::Sxth };
        let (l, x) = as_ext(&w[0], ext_op)?;
        let (m, y) = as_ext(w.get(1)?, ext_op)?;
        let (p, a, b) = as_mul(w.get(2)?)?;
        let (h, u) = as_asr16(w.get(3)?)?;
        let (k, v) = as_asr16(w.get(if bytes { 5 } else { 4 })?)?;
        let (hi, hj, n) = if bytes {
            let (hi, s) = as_ext(w.get(4)?, ext_op)?;
            let (hj, t) = as_ext(w.get(6)?, ext_op)?;
            if s != h || t != k {
                return None;
            }
            (hi, hj, 8)
        } else {
            (h, k, 6)
        };
        let (q, c, d) = as_mul(w.get(n - 1)?)?;
        if l == m
            || hi == hj
            || hi == k
            || !pair(a, b, l, m)
            || !pair(c, d, hi, hj)
            || !pair(x, y, u, v)
            || [l, m, p].iter().any(|r| [x, y].contains(r))
            || [h, k, hi, hj].contains(&p)
            || h == v
            || hi == v
        {
            return None;
        }
        let (x, y) = if bytes {
            out.push(ArmInst::Ext {
                op: ExtOp::Sxtb16,
                dst: l,
                src: x,
                cond: None,
            });
            out.push(ArmInst::Ext {
                op: ExtOp::Sxtb16,
                dst: m,
                src: y,
                cond: None,
            });
            (l, m)
        } else {
            (x, y)
        };
        (x, y, p, q, n, vec![l, m, h, k, hi, hj])
    } else {
        let (p, a, b) = as_mul(w.first()?)?;
        let (q, c, d) = as_mul(w.get(1)?)?;
        if [c, d].contains(&p) || ![a, b, c, d].iter().all(|&r| signed_load(insts, i, r)) {
            return None;
        }
        // Pack into the original product temporaries, reading p's input first.
        let (a, b) = if p == b { (b, a) } else { (a, b) };
        if p == b {
            return None;
        }
        let sh16 = Some(ShiftSpec {
            op: ShiftOp::Lsl,
            amt: Some(16),
        });
        out.push(ArmInst::Mul3 {
            op: Mul3Op::Pkhbt,
            dst: p,
            lhs: a,
            rhs: c,
            shift: sh16,
            cond: None,
        });
        out.push(ArmInst::Mul3 {
            op: Mul3Op::Pkhbt,
            dst: q,
            lhs: b,
            rhs: d,
            shift: sh16,
            cond: None,
        });
        (p, q, p, q, 2, vec![])
    };

    let (sum, a, b) = as_add(w.get(n)?)?;
    if p == q || !pair(a, b, p, q) {
        return None;
    }
    killed.extend([p, q]);
    let mut len = n + 1;
    let mut result = sum;
    if let Some((dst, l, r)) = w.get(len).and_then(as_add)
        && (l == sum || r == sum)
    {
        let acc = if l == sum { r } else { l };
        if acc != sum && !killed.contains(&acc) && dead(insts, i + len, sum, dst) {
            out.push(ArmInst::Mul4 {
                op: Mul4Op::Smlad,
                dst,
                rn: x,
                rm: y,
                ra: acc,
                cond: None,
            });
            len += 1;
            result = dst;
        }
    }
    if len == n + 1 {
        // Two packs would erase the saving without an accumulator.
        if n == 2 {
            return None;
        }
        out.push(ArmInst::Mul3 {
            op: Mul3Op::Smuad,
            dst: sum,
            lhs: x,
            rhs: y,
            shift: None,
            cond: None,
        });
    }
    if killed.iter().any(|&r| !dead(insts, i + len - 1, r, result)) {
        return None;
    }
    Some((len, out))
}

/// Fuses dual signed multiply patterns directly on a typed [`ArmInst`] stream.
pub(crate) fn fuse_lir(insts: &mut Vec<ArmInst>) {
    let mask = compute_in_asm_mask(insts);
    let mut out = Vec::with_capacity(insts.len());
    let mut i = 0;
    while i < insts.len() {
        if !mask[i]
            && let Some((n, seq)) = select(insts, i)
            && !mask[i..i + n].contains(&true)
        {
            out.extend(seq);
            i += n;
        } else {
            out.push(insts[i].clone());
            i += 1;
        }
    }
    *insts = out;
}

/// Text bridge until Phase 4.3.2g unifies `peephole_arm` onto a single typed LIR pipeline.
pub(crate) fn fuse(asm: &str) -> String {
    let mut insts = parse_stream(asm);
    fuse_lir(&mut insts);
    render_stream(&insts, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keep_unproven_lanes_and_live_products_scalar() {
        let code = "    sxth r3, r4\n    sxth r0, r5\n    mul r3, r3, r0\n    asr r2, r4, #16\n    asr r12, r5, #16\n    mul r2, r2, r12\n    add r0, r3, r2\n    pop {r4, r5, pc}\n";
        assert!(fuse(code).contains("smuad "));
        for original in [
            code.replace("asr r12", "lsr r12"),
            code.replace("r5, #16", "r6, #16"),
            code.replace("pop", "mov r0, r2\n    pop"),
            code.replace("pop", "movt r2, #1\n    pop"),
            code.replace("asr r2, r4", "asr r5, r4")
                .replace("mul r2, r2", "mul r2, r5"),
        ] {
            assert_eq!(fuse(&original), original);
        }
    }
}
