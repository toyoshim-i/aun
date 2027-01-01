//! Bit tests answered by the carry flag of a shift of the same byte.

use super::*;
use crate::vmir::liveness::VmirCfg;

/// Instructions of a join block that may come before the shift.
const MAX_JOIN_PREFIX: usize = 4;

/// The byte that `inst` shifts and which of its bits goes to carry.
fn shifted_out(inst: &VmirInst) -> Option<(VReg, u8)> {
    match *inst {
        VmirInst::Shift8 { op, src, .. } => Some(match op {
            ShiftOp::Srl | ShiftOp::Sra | ShiftOp::Rr | ShiftOp::Rrc => (src, 0),
            ShiftOp::Sla | ShiftOp::Rl | ShiftOp::Rlc => (src, 7),
        }),
        VmirInst::Rrca { src, .. } | VmirInst::Rra { src, .. } => Some((src, 0)),
        VmirInst::Rlca { src, .. } | VmirInst::Rla { src, .. } => Some((src, 7)),
        VmirInst::Alu8 {
            op: AluOp8::Add,
            lhs,
            rhs: VOp8::VReg(r),
            ..
        } if lhs == r => Some((lhs, 7)),
        _ => None,
    }
}

/// Block `bi` when it ends in a branch on the zero flag of one tested bit.
fn bit_branch(func: &VmirFunction, bi: usize) -> Option<(VReg, u8)> {
    let bb = &func.blocks[bi];
    if !matches!(
        bb.term,
        VmirTerm::CondJump {
            cond: Cond::Z | Cond::NZ,
            ..
        }
    ) {
        return None;
    }
    match bb.insts.last() {
        Some(VmirInst::Bit {
            bit,
            target: VOp8::VReg(v),
        }) => Some((*v, *bit)),
        _ => None,
    }
}

/// Drops the bit test at the end of `bi` and branches on carry.
fn branch_on_carry(func: &mut VmirFunction, bi: usize) {
    let bb = &mut func.blocks[bi];
    bb.insts.pop();
    if let VmirTerm::CondJump { cond, .. } = &mut bb.term {
        *cond = if *cond == Cond::Z { Cond::NC } else { Cond::C };
    }
}

/// Uses the carry of a shift of the tested byte in front of the test.
fn reuse_shift_before(func: &mut VmirFunction, bi: usize, tested: (VReg, u8)) -> bool {
    let insts = &func.blocks[bi].insts;
    for inst in insts[..insts.len() - 1].iter().rev() {
        if shifted_out(inst) == Some(tested) {
            let mut kept = true;
            // In place, the test would see the shifted byte.
            inst.for_each_def(|d| kept &= d != tested.0);
            if kept {
                branch_on_carry(func, bi);
            }
            return kept;
        }
        let mut keeps_flags = flags::keeps_flags(inst);
        inst.for_each_def(|d| keeps_flags &= d != tested.0);
        if !keeps_flags {
            return false;
        }
    }
    false
}

/// Shifts the tested byte before the branch when both ways shift it where they join.
fn raise_shift_from_join(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    flags: &FlagLiveness,
    bi: usize,
    (v, bit): (VReg, u8),
) -> Option<()> {
    let succs = &vcfg.succs[bi];
    // The join is a successor itself or the only way on from both.
    let arm =
        |s: usize| (vcfg.preds[s] == [bi] && vcfg.succs[s].len() == 1).then(|| vcfg.succs[s][0]);
    let &[a, b] = &succs[..] else { return None };
    let join = match (arm(a), arm(b)) {
        (Some(j), _) if j == b => b,
        (_, Some(j)) if j == a => a,
        (Some(j), Some(k)) if j == k => j,
        _ => return None,
    };
    if join == bi
        || join == 0
        || vcfg.preds[join]
            .iter()
            .any(|&p| p != bi && vcfg.preds[p] != [bi])
    {
        return None;
    }
    let at = func.blocks[join]
        .insts
        .iter()
        .take(MAX_JOIN_PREFIX)
        .position(|i| shifted_out(i) == Some((v, bit)))?;
    let shift = func.blocks[join].insts[at].clone();
    // Only these do not depend on carry themselves.
    let plain = matches!(
        shift,
        VmirInst::Shift8 {
            op: ShiftOp::Srl | ShiftOp::Sra | ShiftOp::Rrc | ShiftOp::Sla | ShiftOp::Rlc,
            ..
        }
    );
    let mut dst = None;
    shift.for_each_def(|d| dst = Some(d));
    let dst = dst.filter(|&d| plain && d != v)?;
    if !flags.dead_after(func, vcfg, join, at)
        || !flags.dead_before(func, vcfg, a, 0)
        || !flags.dead_before(func, vcfg, b, 0)
    {
        return None;
    }
    let clear = |insts: &[VmirInst]| {
        insts.iter().all(|i| {
            let mut ok = !matches!(i, VmirInst::VolatileBegin | VmirInst::InlineAsm { .. });
            i.for_each_def(|d| ok &= d != v && d != dst);
            i.for_each_use(|u| ok &= u != dst);
            ok
        })
    };
    let arms = succs.iter().filter(|&&s| s != join);
    if !clear(&func.blocks[join].insts[..at])
        || !arms.clone().all(|&s| clear(&func.blocks[s].insts))
    {
        return None;
    }
    func.blocks[join].insts.remove(at);
    let n = func.blocks[bi].insts.len();
    func.blocks[bi].insts.insert(n - 1, shift);
    branch_on_carry(func, bi);
    Some(())
}

/// Replaces `bit 0` and `bit 7` tests whose bit a shift moves to carry anyway.
pub(super) fn test_bits_by_shifting(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let flags = FlagLiveness::build(func, &vcfg);
    for bi in 0..func.blocks.len() {
        let Some(tested) = bit_branch(func, bi) else {
            continue;
        };
        // Nothing but the branch may use the flags of the test.
        if !flags.dead_into_successors(&vcfg, bi) {
            continue;
        }
        if !reuse_shift_before(func, bi, tested) {
            raise_shift_from_join(func, &vcfg, &flags, bi, tested);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn carry_of_a_shift_answers_the_bit_test_of_its_source() {
        for (bit, expected) in [(0, Cond::C), (3, Cond::NZ)] {
            let mut f = VmirFunction::new(0, "t", "t");
            let [v, half] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
            f.entry_params = vec![(v, PhysLoc::Reg8(PhysReg8::A))];
            let ret = |id, v| VmirBlock {
                id: VBlockId(id),
                label: None,
                insts: Vec::new(),
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![(v, PhysLoc::Reg8(PhysReg8::A))],
                },
            };
            f.blocks = vec![
                VmirBlock {
                    id: VBlockId(0),
                    label: None,
                    insts: vec![
                        VmirInst::Shift8 {
                            op: ShiftOp::Srl,
                            dst: half,
                            src: v,
                        },
                        VmirInst::Bit {
                            bit,
                            target: VOp8::VReg(v),
                        },
                    ],
                    term: VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb: VBlockId(1),
                        else_bb: VBlockId(2),
                    },
                },
                ret(1, half),
                ret(2, v),
            ];
            test_bits_by_shifting(&mut f);
            assert!(
                matches!(f.blocks[0].term, VmirTerm::CondJump { cond, .. } if cond == expected),
                "bit {bit}: {:?}",
                f.blocks[0]
            );
        }
    }
}
