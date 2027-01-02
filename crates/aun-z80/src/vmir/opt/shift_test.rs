//! Bit tests answered by the carry flag of a shift of the same byte.

use super::*;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};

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

/// Block `bi` when its conditional branch tests the zero flag of one `Bit` instruction,
/// returning `(bit_inst_idx, tested_vreg, bit_num)`. Allows trailing flag-ignoring instructions
/// (e.g. `Mov8`/`Mov16`) between `Bit` and `CondJump` as long as they do not touch `tested_vreg`.
fn bit_branch_at(func: &VmirFunction, bi: usize) -> Option<(usize, VReg, u8)> {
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
    for (ii, inst) in bb.insts.iter().enumerate().rev() {
        if let VmirInst::Bit {
            bit,
            target: VOp8::VReg(v),
        } = *inst
        {
            let tail_clean = bb.insts[ii + 1..].iter().all(|t| {
                let mut ok = flags::ignores_flags(t);
                t.for_each_def(|d| ok &= d != v);
                t.for_each_use(|u| ok &= u != v);
                ok
            });
            return tail_clean.then_some((ii, v, bit));
        }
        if !flags::ignores_flags(inst) {
            return None;
        }
    }
    None
}

/// Block `bi` when it ends directly in a branch on the zero flag of one tested bit.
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

/// Finds the unique diamond join block `(join, side_arms)` immediately following conditional block
/// `bi`, guaranteeing that every predecessor of `join` is either `bi` or a single-predecessor arm
/// of `bi` (no external entry into `join`).
fn diamond_join(vcfg: &VmirCfg, bi: usize) -> Option<(usize, Vec<usize>)> {
    let succs = &vcfg.succs[bi];
    let arm =
        |s: usize| (vcfg.preds[s] == [bi] && vcfg.succs[s].len() == 1).then(|| vcfg.succs[s][0]);
    let &[a, b] = &succs[..] else { return None };
    let (join, arms) = match (arm(a), arm(b)) {
        (Some(j), _) if j == b => (b, vec![a]),
        (_, Some(j)) if j == a => (a, vec![b]),
        (Some(j), Some(k)) if j == k => (j, vec![a, b]),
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
    Some((join, arms))
}

/// Flips `bi`'s `CondJump` from `Z`/`NZ` to `NC`/`C`.
fn flip_branch_to_carry(func: &mut VmirFunction, bi: usize) {
    if let VmirTerm::CondJump { cond, .. } = &mut func.blocks[bi].term {
        *cond = if *cond == Cond::Z { Cond::NC } else { Cond::C };
    }
}

/// Drops the bit test at the end of `bi` and branches on carry.
fn branch_on_carry(func: &mut VmirFunction, bi: usize) {
    func.blocks[bi].insts.pop();
    flip_branch_to_carry(func, bi);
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
    let (join, arms) = diamond_join(vcfg, bi)?;
    let &[a, b] = &vcfg.succs[bi][..] else {
        return None;
    };
    let at = func.blocks[join]
        .insts
        .iter()
        .take(MAX_JOIN_PREFIX)
        .position(|i| shifted_out(i) == Some((v, bit)))?;
    let shift = func.blocks[join].insts[at].clone();
    // Only shifts/adds that do not depend on carry themselves can hoist safely.
    let plain = matches!(
        shift,
        VmirInst::Shift8 {
            op: ShiftOp::Srl | ShiftOp::Sra | ShiftOp::Rrc | ShiftOp::Sla | ShiftOp::Rlc,
            ..
        } | VmirInst::Alu8 {
            op: AluOp8::Add,
            dst: Some(_),
            ..
        }
    );
    let mut dst = None;
    shift.for_each_def(|d| dst = Some(d));
    let dst = dst.filter(|_| plain)?;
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
            i.for_each_use(|u| ok &= u != dst && (dst != v || u != v));
            ok
        })
    };
    if !clear(&func.blocks[join].insts[..at]) || !arms.iter().all(|&s| clear(&func.blocks[s].insts))
    {
        return None;
    }
    func.blocks[join].insts.remove(at);
    let n = func.blocks[bi].insts.len();
    func.blocks[bi].insts.insert(n - 1, shift);
    branch_on_carry(func, bi);
    Some(())
}

fn inst_touches_vreg(inst: &VmirInst, v: VReg) -> bool {
    let mut hit = false;
    inst.for_each_use(|u| hit |= u == v);
    inst.for_each_def(|d| hit |= d == v);
    hit
}

fn term_touches_vreg(term: &VmirTerm, v: VReg) -> bool {
    let mut hit = false;
    term.for_each_use(|u| hit |= u == v);
    term.for_each_def(|d| hit |= d == v);
    hit
}

/// Lowers monotonic chains of `>= 2` single-bit branch tests (`bit 7 -> 6 -> ...` or
/// `bit 0 -> 1 -> ...`) on a dead byte `v` into destructive Carry shifts (`Shift8(Sla)` /
/// `Shift8(Rrc)`) + `CondJump(C/NC)`.
///
/// On Z80:
/// - In `A` or `A'`, `Shift8(Sla)` lowers to `add a, a` and `Shift8(Rrc)` to `rrca` (1B / 4T
///   each vs `bit k, r` 2B / 8T, saving 1B and 4T per tested bit).
/// - In a GPR (`B..L` / `B'..L'`), `sla r` / `rrc r` is 2B / 8T — zero regression vs `bit k, r`.
fn chain_bit_tests_to_shifts(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let flags = FlagLiveness::build(func, &vcfg);
    let liveness = VmirLiveness::compute(func, &vcfg);
    let nb = func.blocks.len();
    let mut visited = vec![false; nb];

    for b0 in 0..nb {
        if visited[b0] {
            continue;
        }
        let Some((idx0, v, start_bit)) = bit_branch_at(func, b0) else {
            continue;
        };
        if (start_bit != 7 && start_bit != 0)
            || !flags.dead_into_successors(&vcfg, b0)
            || term_touches_vreg(&func.blocks[b0].term, v)
        {
            continue;
        }
        let step: i8 = if start_bit == 7 { -1 } else { 1 };
        let mut chain: Vec<(usize, usize)> = vec![(b0, idx0)];
        let mut cur_bb = b0;
        let mut cur_bit = start_bit as i8;

        while let Some((join, arms)) = diamond_join(&vcfg, cur_bb) {
            let next_bit_i = cur_bit + step;
            if !(0..=7).contains(&next_bit_i)
                || visited[join]
                || chain.iter().any(|&(b, _)| b == join)
            {
                break;
            }
            let Some((j_idx, jv, jb)) = bit_branch_at(func, join) else {
                break;
            };
            if jv != v
                || jb != next_bit_i as u8
                || !flags.dead_into_successors(&vcfg, join)
                || term_touches_vreg(&func.blocks[join].term, v)
            {
                break;
            }
            let arms_clean = arms.iter().all(|&s| {
                !func.blocks[s].insts.iter().any(|i| inst_touches_vreg(i, v))
                    && !term_touches_vreg(&func.blocks[s].term, v)
            });
            let join_prefix_clean = !func.blocks[join].insts[..j_idx]
                .iter()
                .any(|i| inst_touches_vreg(i, v));
            if !arms_clean || !join_prefix_clean {
                break;
            }
            chain.push((join, j_idx));
            cur_bb = join;
            cur_bit = next_bit_i;
        }

        if chain.len() < 2 {
            continue;
        }
        // `v` must be dead after the last bit test of the chain; because every intermediate
        // diamond funnels exclusively into the next chain block and side arms do not touch `v`,
        // `!live_out[last_bb]` proves `v` is dead on every path leaving the chain.
        let last_bb = chain.last().unwrap().0;
        if liveness.live_out[last_bb].contains(v.0 as usize) {
            continue;
        }

        let op = if start_bit == 7 {
            ShiftOp::Sla
        } else {
            ShiftOp::Rrc
        };
        // Reuse one carrier vreg across the whole shift chain so regalloc keeps all steps in a
        // single register (e.g. `A'` across all 8 bits) instead of splitting mid-chain.
        let chain_v = func.new_vreg(RegClass::Any8);
        let mut cur_v = v;
        for &(bi, bit_idx) in &chain {
            visited[bi] = true;
            func.blocks[bi].insts[bit_idx] = VmirInst::Shift8 {
                op,
                dst: chain_v,
                src: cur_v,
            };
            flip_branch_to_carry(func, bi);
            cur_v = chain_v;
        }
    }
}

/// Replaces `bit 0` and `bit 7` tests whose bit a shift moves to carry anyway, and lowers
/// monotonic dead-value bit-test chains (`7..0` / `0..7`) into destructive Carry shifts.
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
    chain_bit_tests_to_shifts(func);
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

    #[test]
    fn in_place_shift_hoists_from_join_for_rolled_bit_loop() {
        let mut f = VmirFunction::new(0, "t", "t");
        let v = f.new_vreg(RegClass::Any8);
        f.entry_params = vec![(v, PhysLoc::Reg8(PhysReg8::C))];
        f.blocks = vec![
            VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![VmirInst::Bit {
                    bit: 7,
                    target: VOp8::VReg(v),
                }],
                term: VmirTerm::CondJump {
                    cond: Cond::Z,
                    then_bb: VBlockId(2),
                    else_bb: VBlockId(1),
                },
            },
            VmirBlock {
                id: VBlockId(1),
                label: None,
                insts: vec![VmirInst::Nop],
                term: VmirTerm::Jump(VBlockId(2)),
            },
            VmirBlock {
                id: VBlockId(2),
                label: None,
                insts: vec![VmirInst::Shift8 {
                    op: ShiftOp::Sla,
                    dst: v,
                    src: v,
                }],
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![(v, PhysLoc::Reg8(PhysReg8::A))],
                },
            },
        ];
        test_bits_by_shifting(&mut f);
        assert!(matches!(
            f.blocks[0].insts.as_slice(),
            [VmirInst::Shift8 {
                op: ShiftOp::Sla,
                dst,
                src
            }] if *dst == v && *src == v
        ));
        assert!(matches!(
            f.blocks[0].term,
            VmirTerm::CondJump { cond: Cond::NC, .. }
        ));
        assert!(f.blocks[2].insts.is_empty());
    }

    #[test]
    fn monotonic_dead_bit_test_chain_lowers_to_carry_shifts_and_respects_liveness() {
        for (bits, keep_live, expected_op) in [
            ([7u8, 6u8], false, Some(ShiftOp::Sla)),
            ([0u8, 1u8], false, Some(ShiftOp::Rrc)),
            ([7u8, 6u8], true, None),
        ] {
            let mut f = VmirFunction::new(0, "t", "t");
            let v = f.new_vreg(RegClass::Any8);
            f.entry_params = vec![(v, PhysLoc::Reg8(PhysReg8::C))];
            let ret_vals = if keep_live {
                vec![(v, PhysLoc::Reg8(PhysReg8::A))]
            } else {
                Vec::new()
            };
            f.blocks = vec![
                VmirBlock {
                    id: VBlockId(0),
                    label: None,
                    insts: vec![VmirInst::Bit {
                        bit: bits[0],
                        target: VOp8::VReg(v),
                    }],
                    term: VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: VBlockId(2),
                        else_bb: VBlockId(1),
                    },
                },
                VmirBlock {
                    id: VBlockId(1),
                    label: None,
                    insts: vec![VmirInst::Nop],
                    term: VmirTerm::Jump(VBlockId(2)),
                },
                VmirBlock {
                    id: VBlockId(2),
                    label: None,
                    insts: vec![VmirInst::Bit {
                        bit: bits[1],
                        target: VOp8::VReg(v),
                    }],
                    term: VmirTerm::CondJump {
                        cond: Cond::Z,
                        then_bb: VBlockId(4),
                        else_bb: VBlockId(3),
                    },
                },
                VmirBlock {
                    id: VBlockId(3),
                    label: None,
                    insts: vec![VmirInst::Nop],
                    term: VmirTerm::Jump(VBlockId(4)),
                },
                VmirBlock {
                    id: VBlockId(4),
                    label: None,
                    insts: Vec::new(),
                    term: VmirTerm::Ret {
                        cond: None,
                        vals: ret_vals,
                    },
                },
            ];
            test_bits_by_shifting(&mut f);
            match expected_op {
                Some(op) => {
                    assert!(matches!(
                        f.blocks[0].insts.as_slice(),
                        [VmirInst::Shift8 { op: o, src, .. }] if *o == op && *src == v
                    ));
                    assert!(matches!(
                        f.blocks[2].insts.as_slice(),
                        [VmirInst::Shift8 { op: o, .. }] if *o == op
                    ));
                    assert!(matches!(
                        f.blocks[0].term,
                        VmirTerm::CondJump { cond: Cond::NC, .. }
                    ));
                    assert!(matches!(
                        f.blocks[2].term,
                        VmirTerm::CondJump { cond: Cond::NC, .. }
                    ));
                }
                None => {
                    assert!(matches!(
                        f.blocks[0].insts.as_slice(),
                        [VmirInst::Bit { bit: 7, .. }]
                    ));
                    assert!(matches!(
                        f.blocks[2].insts.as_slice(),
                        [VmirInst::Bit { bit: 6, .. }]
                    ));
                }
            }
        }
    }
}
