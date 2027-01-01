//! Halves the sum of two bytes without leaving the accumulator.
//!
//! `((a as u16 + b as u16) >> 1) as u8` needs nine bits for the sum. `add a, b` leaves the ninth
//! one in carry, where `rra` takes it from, so neither operand has to become a pair.

use super::*;
use crate::vmir::liveness::VmirCfg;

/// How far above the shift the operands may be widened.
const MAX_DIST: usize = 16;

/// The instruction in `insts` above `at` that writes `v` last.
fn writer(insts: &[VmirInst], at: usize, v: VReg) -> Option<usize> {
    let low = at.saturating_sub(MAX_DIST);
    (low..at).rev().find(|&k| inst_defines_vreg(&insts[k], v))
}

/// The byte whose zero extension `v` holds in front of `at`.
fn widened_byte(
    insts: &[VmirInst],
    mut at: usize,
    mut v: VReg,
    once: &impl Fn(VReg) -> bool,
) -> Option<VOp8> {
    for _ in 0..MAX_DIST {
        at = writer(insts, at, v)?;
        match insts[at] {
            VmirInst::Mov16 { src, .. } => v = src,
            VmirInst::PairJoin { hi, lo, .. } => {
                let zero = writer(insts, at, hi)?;
                let widens = matches!(insts[zero], VmirInst::Const8 { val: 0, .. });
                return (widens && once(lo)).then_some(VOp8::VReg(lo));
            }
            VmirInst::Const16 {
                val: SymExpr::Addr(k),
                ..
            } => return u8::try_from(k).ok().map(VOp8::Imm),
            _ => return None,
        }
    }
    None
}

/// The operands when `insts[at..at + 2]` shifts the sum of two bytes right by one and nothing
/// reads the high half of the result.
fn averaged(
    insts: &[VmirInst],
    at: usize,
    uses: &[u32],
    once: &impl Fn(VReg) -> bool,
) -> Option<(VReg, VOp8)> {
    let (
        VmirInst::Shift8 {
            op: ShiftOp::Srl,
            dst: high,
            src: hi,
        },
        &VmirInst::Shift8 {
            op: ShiftOp::Rr,
            src: lo,
            ..
        },
    ) = (&insts[at], insts.get(at + 1)?)
    else {
        return None;
    };
    if uses[high.0 as usize] != 0 {
        return None;
    }
    let split = writer(insts, at, *hi)?;
    let VmirInst::PairSplit {
        hi: h,
        lo: l,
        src: mut sum,
    } = insts[split]
    else {
        return None;
    };
    if h != *hi || l != lo || !once(l) {
        return None;
    }
    let mut k = split;
    let (lhs, rhs) = loop {
        k = writer(insts, k, sum)?;
        match insts[k] {
            VmirInst::Mov16 { src, .. } => sum = src,
            VmirInst::Add16 { lhs, rhs, .. } => break (lhs, rhs),
            _ => return None,
        }
    };
    let a = widened_byte(insts, k, lhs, once)?;
    let b = widened_byte(insts, k, rhs, once)?;
    match (a, b) {
        (VOp8::VReg(a), b) | (b, VOp8::VReg(a)) => Some((a, b)),
        _ => None,
    }
}

pub(super) fn halve_byte_sums(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let once = |v: VReg| defs[v.0 as usize] == 1;
    let mut found = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut in_volatile = false;
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => in_volatile = true,
                VmirInst::VolatileEnd => in_volatile = false,
                _ => {}
            }
            if !in_volatile && let Some(operands) = averaged(&bb.insts, ii, &uses, &once) {
                found.push((bi, ii, operands));
            }
        }
    }
    if found.is_empty() {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let flags = FlagLiveness::build(func, &vcfg);
    found.retain(|&(bi, ii, _)| flags.dead_after(func, &vcfg, bi, ii + 1));
    for (bi, ii, (a, rhs)) in found.into_iter().rev() {
        let [lhs, sum, half] = std::array::from_fn(|_| func.new_vreg(RegClass::Acc8));
        let VmirInst::Shift8 { dst, .. } = func.blocks[bi].insts[ii + 1] else {
            continue;
        };
        let insts = [
            VmirInst::Mov8 { dst: lhs, src: a },
            VmirInst::Alu8 {
                op: AluOp8::Add,
                dst: Some(sum),
                lhs,
                rhs,
            },
            VmirInst::Rra {
                dst: half,
                src: sum,
            },
            VmirInst::Mov8 { dst, src: half },
        ];
        func.blocks[bi].insts.splice(ii..ii + 2, insts);
    }
    crate::vmir::regalloc::eliminate_dead_pure_defs(func, &vcfg);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_sum_of_two_bytes_is_halved_in_the_accumulator() {
        // A word operand needs the full sum.
        for (bytes, halved) in [(true, true), (false, false)] {
            let mut f = VmirFunction::new(0, "avg", "avg");
            let [a, b, hi, lo, high, low] = std::array::from_fn(|_| f.new_vreg(RegClass::Gpr8));
            let zero = f.new_vreg(RegClass::Gpr8);
            let [wa, sum] = std::array::from_fn(|_| f.new_vreg(RegClass::Hl16));
            let wb = f.new_vreg(RegClass::BcDe16);
            f.entry_params = vec![
                (a, PhysLoc::Reg8(PhysReg8::A)),
                (b, PhysLoc::Reg8(PhysReg8::E)),
            ];
            let hb = if bytes { zero } else { b };
            let shift = |op, dst, src| VmirInst::Shift8 { op, dst, src };
            f.blocks = vec![VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![
                    VmirInst::Const8 { dst: zero, val: 0 },
                    VmirInst::PairJoin {
                        dst: wa,
                        hi: zero,
                        lo: a,
                    },
                    VmirInst::PairJoin {
                        dst: wb,
                        hi: hb,
                        lo: b,
                    },
                    VmirInst::Mov16 { dst: sum, src: wa },
                    VmirInst::Add16 {
                        dst: sum,
                        lhs: sum,
                        rhs: wb,
                    },
                    VmirInst::PairSplit { hi, lo, src: sum },
                    shift(ShiftOp::Srl, high, hi),
                    shift(ShiftOp::Rr, low, lo),
                ],
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![(low, PhysLoc::Reg8(PhysReg8::A))],
                },
            }];
            halve_byte_sums(&mut f);
            let insts = &f.blocks[0].insts;
            let has = |p: fn(&VmirInst) -> bool| insts.iter().any(p);
            assert_eq!(has(|i| matches!(i, VmirInst::Rra { .. })), halved);
            assert_ne!(
                has(|i| matches!(i, VmirInst::Add16 { .. })),
                halved,
                "{insts:#?}"
            );
        }
    }
}
