//! Sinks side-effect-free definitions next to their first use.
//!
//! Instruction selection evaluates operands in source order, so constants, zero extensions and
//! loads are often created long before they are consumed. Nothing else on the Z80 register file
//! can use those registers in between. Moving the definition down shortens its live range without
//! lengthening the range of any register it reads.

use super::*;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};
use std::collections::HashSet;

/// Upper bound on the distance one definition moves, keeping the pass linear.
const MAX_SINK_DIST: usize = 48;

/// Memory read by a sinkable definition.
enum Reads<'a> {
    None,
    Mem(&'a SymExpr, i32),
    Frame(FrameSlotId),
}

fn sinkable<'a>(
    prev: Option<&'a VmirInst>,
    inst: &'a VmirInst,
    once: &impl Fn(VReg) -> bool,
    zero: &HashSet<VReg>,
) -> Option<(VReg, Reads<'a>)> {
    Some(match inst {
        VmirInst::Const8 { dst, .. }
        | VmirInst::ConstHi8 { dst, .. }
        | VmirInst::Const16 { dst, .. }
        | VmirInst::FrameAddr { dst, .. } => (*dst, Reads::None),
        // Zero extension: the pair is wider than the byte it reads.
        VmirInst::PairJoin { dst, hi, .. } if zero.contains(hi) => (*dst, Reads::None),
        VmirInst::LoadMem8 { dst, addr } => (*dst, Reads::Mem(addr, 1)),
        VmirInst::LoadMem16 { dst, addr } => (*dst, Reads::Mem(addr, 2)),
        VmirInst::LoadFrame8 { dst, slot, .. } | VmirInst::LoadFrame16 { dst, slot, .. } => {
            (*dst, Reads::Frame(*slot))
        }
        // A copy out of the accumulator follows the load that feeds it.
        VmirInst::Mov8 { dst, src } if once(*src) => match prev? {
            VmirInst::LoadMem8 { dst: loaded, addr } if loaded == src => {
                (*dst, Reads::Mem(addr, 1))
            }
            _ => return None,
        },
        _ => return None,
    })
}

/// `true` when moving a read of `reads` below `inst` could observe a different value.
fn blocks_read(reads: &Reads<'_>, inst: &VmirInst, slots: &[FrameSlotInfo]) -> bool {
    let (mem, frame) = match reads {
        Reads::None => return false,
        Reads::Mem(addr, w) => (Some((*addr, *w)), None),
        Reads::Frame(slot) => (None, Some(*slot)),
    };
    let escaped = frame.is_none_or(|s| slots.get(s.0 as usize).is_none_or(|i| i.addr_taken));
    match inst {
        VmirInst::StoreMem8 { addr, .. } => {
            mem.is_some_and(|(a, w)| sym_ranges_may_overlap(a, w, addr, 1))
        }
        VmirInst::StoreMem16 { addr, .. } => {
            mem.is_some_and(|(a, w)| sym_ranges_may_overlap(a, w, addr, 2))
        }
        VmirInst::StoreFrame8 { slot, .. } | VmirInst::StoreFrame16 { slot, .. } => {
            frame == Some(*slot)
        }
        VmirInst::StoreInd8 { .. } | VmirInst::StoreInd16 { .. } | VmirInst::RmwInd { .. } => {
            escaped
        }
        // Calls, port I/O, interrupt masking and block copies may change any memory.
        VmirInst::Call { .. }
        | VmirInst::CallInd { .. }
        | VmirInst::InlineAsm { .. }
        | VmirInst::Ldi
        | VmirInst::Ldir
        | VmirInst::Di
        | VmirInst::Ei
        | VmirInst::Nop
        | VmirInst::PortIn { .. }
        | VmirInst::PortOut { .. }
        | VmirInst::PortInReg { .. }
        | VmirInst::PortOutReg { .. } => true,
        _ => false,
    }
}

/// Loads and constants that end up in `A` must come last: other 8-bit loads pass through `A`.
fn wants_accumulator(func: &VmirFunction, consumer: &VmirInst, v: VReg) -> bool {
    is_acc_class_opt(func.vregs[v.0 as usize].class)
        || matches!(consumer, VmirInst::Call { args, .. } | VmirInst::CallInd { args, .. }
            if args.contains(&(v, PhysLoc::Reg8(PhysReg8::A))))
}

/// Moves each sinkable definition directly above its first use in the same block.
pub(super) fn sink_defs_to_first_use(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let once = |v: VReg| uses[v.0 as usize] == 1 && defs[v.0 as usize] == 1;
    let zero: HashSet<VReg> = func
        .blocks
        .iter()
        .flat_map(|bb| &bb.insts)
        .filter_map(|inst| match inst {
            VmirInst::Const8 { dst, val: 0 } if defs[dst.0 as usize] == 1 => Some(*dst),
            _ => None,
        })
        .collect();
    for bi in 0..func.blocks.len() {
        let mut insts = std::mem::take(&mut func.blocks[bi].insts);
        // Bottom-up, so a chain of definitions follows its consumer.
        for i in (0..insts.len()).rev() {
            let Some((dst, reads)) =
                sinkable(i.checked_sub(1).map(|p| &insts[p]), &insts[i], &once, &zero)
            else {
                continue;
            };
            let end = insts.len().min(i + 1 + MAX_SINK_DIST);
            let mut target = None;
            for (j, inst) in insts.iter().enumerate().take(end).skip(i + 1) {
                if matches!(inst, VmirInst::VolatileBegin | VmirInst::VolatileEnd)
                    || inst_defines_vreg(inst, dst)
                {
                    break;
                }
                if inst_touches_vreg(inst, dst) {
                    target = Some(j);
                    break;
                }
                let mut redefines_operand = false;
                insts[i].for_each_use(|u| redefines_operand |= inst_defines_vreg(inst, u));
                if redefines_operand || blocks_read(&reads, inst, &func.frame_slots) {
                    break;
                }
            }
            let Some(mut j) = target else {
                continue;
            };
            // Operands of the same consumer keep their source order.
            if !wants_accumulator(func, &insts[j], dst) {
                let consumer = j;
                while j > i + 1
                    && sinkable(
                        j.checked_sub(2).map(|p| &insts[p]),
                        &insts[j - 1],
                        &once,
                        &zero,
                    )
                    .is_some_and(|(d, _)| inst_touches_vreg(&insts[consumer], d))
                {
                    j -= 1;
                }
            }
            insts[i..j].rotate_left(1);
        }
        func.blocks[bi].insts = insts;
    }
}

/// Moves a definition that only one arm of a branch needs into that arm, where the in-block pass
/// then carries it to its first use. The other path no longer pays for it.
pub(super) fn sink_defs_into_arms(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single_def = |v: VReg| defs[v.0 as usize] == 1;
    let once = |v: VReg| uses[v.0 as usize] == 1 && single_def(v);
    let no_zero = HashSet::new();
    for bi in 0..func.blocks.len() {
        let VmirTerm::CondJump {
            then_bb, else_bb, ..
        } = func.blocks[bi].term
        else {
            continue;
        };
        let (Some(&ti), Some(&ei)) = (vcfg.block_idx.get(&then_bb), vcfg.block_idx.get(&else_bb))
        else {
            continue;
        };
        if ti == ei || ti == bi || ei == bi {
            continue;
        }
        let end = func.blocks[bi].insts.len();
        let mut i = end;
        while i > end.saturating_sub(MAX_SINK_DIST) {
            i -= 1;
            let insts = &func.blocks[bi].insts;
            let prev = i.checked_sub(1).map(|p| &insts[p]);
            let Some((dst, reads)) = sinkable(prev, &insts[i], &once, &no_zero) else {
                continue;
            };
            let alive = |b: usize| live.live_in[b].contains(dst.0 as usize);
            // An accumulator temporary whose only reader already moved is in neither set.
            let moved = |b: usize| {
                let first = func.blocks[b].insts.first();
                once(dst) && first.is_some_and(|f| inst_reads_vreg(f, dst))
            };
            let arm = match (alive(ti) || moved(ti), alive(ei) || moved(ei)) {
                (true, false) => ti,
                (false, true) => ei,
                _ => continue,
            };
            if !single_def(dst)
                || vcfg.preds[arm].len() != 1
                || insts[i + 1..].iter().any(|later| {
                    matches!(later, VmirInst::VolatileBegin | VmirInst::VolatileEnd)
                        || inst_touches_vreg(later, dst)
                        || blocks_read(&reads, later, &func.frame_slots)
                })
            {
                continue;
            }
            let inst = func.blocks[bi].insts.remove(i);
            func.blocks[arm].insts.insert(0, inst);
        }
    }
}

fn inst_reads_vreg(inst: &VmirInst, v: VReg) -> bool {
    let mut found = false;
    inst.for_each_use(|u| found |= u == v);
    found
}
