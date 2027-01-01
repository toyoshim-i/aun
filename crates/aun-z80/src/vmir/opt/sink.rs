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
    /// Somewhere behind a pointer.
    Ind(VReg),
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
        VmirInst::LoadInd8 { dst, base, .. } | VmirInst::LoadInd16 { dst, base, .. } => {
            (*dst, Reads::Ind(*base))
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
        Reads::Ind(_) => {
            return match inst {
                // No pointer leads to an argument of a call that has not started yet.
                VmirInst::StoreMem8 { addr, .. } | VmirInst::StoreMem16 { addr, .. } => {
                    !matches!(addr, SymExpr::Sym(name) if name.starts_with("__aun_vmir_p"))
                }
                VmirInst::StoreFrame8 { slot, .. } | VmirInst::StoreFrame16 { slot, .. } => {
                    slots.get(slot.0 as usize).is_none_or(|i| i.addr_taken)
                }
                _ => blocks_read(&Reads::Frame(FrameSlotId(u32::MAX)), inst, slots),
            };
        }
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

/// Moves each sinkable definition directly above its first use in the same block, or only loads if
/// `loads_only` is set.
pub(super) fn sink_defs_to_first_use(func: &mut VmirFunction, loads_only: bool) {
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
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
            if loads_only && matches!(reads, Reads::None) {
                continue;
            }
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
            // Keeping a pointer longer costs more than keeping what it points to.
            if let Reads::Ind(base) = reads
                && !live.live_out[bi].contains(base.0 as usize)
                && !insts[j..].iter().any(|l| inst_reads_vreg(l, base))
            {
                continue;
            }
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
            // `xor a` is only possible where no flags are waiting to be read.
            if matches!(insts[i], VmirInst::Const8 { val: 0, .. })
                && is_acc_class_opt(func.vregs[dst.0 as usize].class)
            {
                let branches = matches!(
                    func.blocks[bi].term,
                    VmirTerm::CondJump { .. } | VmirTerm::Ret { cond: Some(_), .. }
                );
                j = above_waiting_flags(&insts, branches, i + 1, j);
            }
            insts[i..j].rotate_left(1);
        }
        func.blocks[bi].insts = insts;
    }
}

/// Last position in `first..=at` with no flags set above it that `insts[at..]` reads, or the
/// terminator if it `branches` on them.
fn above_waiting_flags(insts: &[VmirInst], branches: bool, first: usize, mut at: usize) -> usize {
    let touches = |i: &&VmirInst| inst_reads_flags(i) || inst_writes_flags(i);
    let mut waiting = insts[at..]
        .iter()
        .find(touches)
        .map_or(branches, inst_reads_flags);
    for k in (first..at).rev() {
        if !waiting {
            break;
        }
        if inst_writes_flags(&insts[k]) {
            (at, waiting) = (k, inst_reads_flags(&insts[k]));
        }
    }
    at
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
                || matches!(reads, Reads::Ind(_))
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

/// Longest address computation that moves as a whole.
const MAX_ADDRESS_INSTS: usize = 8;

/// Computes the address of a byte store after the value to store, when the value needs `HL` too.
///
/// `table[i] = f(x)` evaluates the address first. If `f` walks a pointer itself, the address has
/// to leave `HL` meanwhile, which costs more than keeping the byte in another register.
pub(super) fn sink_store_addresses(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let flags = FlagLiveness::build(func, &vcfg);
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single_def = |v: VReg| defs[v.0 as usize] == 1;
    for bi in 0..func.blocks.len() {
        let insts = &func.blocks[bi].insts;
        let mut moves: Vec<(usize, usize, usize)> = Vec::new();
        for (j, store) in insts.iter().enumerate() {
            let VmirInst::StoreInd8 {
                base,
                src: VOp8::VReg(src),
                ..
            } = *store
            else {
                continue;
            };
            if uses[base.0 as usize] != 1 || !single_def(base) {
                continue;
            }
            // The value is ready here; its copy into `A` stays next to the store.
            let mut to = j;
            if to > 0 && matches!(insts[to - 1], VmirInst::VolatileBegin) {
                to -= 1;
            }
            match insts[..to].last() {
                Some(VmirInst::Mov8 { dst, .. }) if *dst == src => to -= 1,
                _ if is_acc_class_opt(func.vregs[src.0 as usize].class) => continue,
                _ => {}
            }
            let low = j.saturating_sub(MAX_SINK_DIST);
            let Some(join) = (low..to)
                .rev()
                .find(|&k| inst_defines_vreg(&insts[k], base))
            else {
                continue;
            };
            if !matches!(insts[join], VmirInst::PairJoin { .. }) {
                continue;
            }
            let Some(from) = address_start(insts, join, &uses, &defs) else {
                continue;
            };
            if moves.last().is_some_and(|m| from < m.2) {
                continue;
            }
            let between = &insts[join + 1..to];
            let needs_hl = between.iter().any(|i| {
                let mut found = false;
                i.for_each_def(|v| {
                    found |= matches!(
                        func.vregs[v.0 as usize].class,
                        RegClass::Hl16 | RegClass::Ptr16
                    );
                });
                found
            });
            let fixed_regs = between.iter().any(|i| {
                i.extra_clobbers() != RegMask::NONE
                    || matches!(i, VmirInst::VolatileBegin | VmirInst::VolatileEnd)
            });
            if !needs_hl
                || fixed_regs
                || !flags.dead_after(func, &vcfg, bi, join)
                || !flags.dead_before(func, &vcfg, bi, to)
            {
                continue;
            }
            // What the address is made of stays alive and unchanged on its own account.
            let kept = insts[from..=join].iter().all(|i| {
                let mut ok = true;
                i.for_each_use(|u| {
                    let inside = insts[from..=join].iter().any(|d| inst_defines_vreg(d, u));
                    ok &= inside
                        || !between.iter().any(|b| inst_defines_vreg(b, u))
                            && (live.live_out[bi].contains(u.0 as usize)
                                || insts[to..].iter().any(|l| inst_reads_vreg(l, u)));
                });
                ok
            });
            if kept {
                moves.push((from, join, to));
            }
        }
        let insts = &mut func.blocks[bi].insts;
        for (from, join, to) in moves {
            insts[from..to].rotate_left(join + 1 - from);
        }
    }
}

/// First of the adjacent instructions ending at `join` that compute its operands and nothing
/// else, provided that they use the accumulator and do not depend on earlier flags.
fn address_start(insts: &[VmirInst], join: usize, uses: &[u32], defs: &[u32]) -> Option<usize> {
    let movable = |i: &VmirInst| {
        matches!(
            i,
            VmirInst::Mov8 { .. }
                | VmirInst::Const8 { .. }
                | VmirInst::ConstHi8 { .. }
                | VmirInst::Alu8 {
                    dst: Some(_),
                    rhs: VOp8::VReg(_)
                        | VOp8::Imm(_)
                        | VOp8::GlobalLo { .. }
                        | VOp8::GlobalHi { .. },
                    ..
                }
        )
    };
    let mut from = join;
    while from > 0 && join - from < MAX_ADDRESS_INSTS && movable(&insts[from - 1]) {
        let mut local = true;
        insts[from - 1].for_each_def(|d| {
            let read: u32 = insts[from..=join]
                .iter()
                .map(|i| {
                    let mut n = 0;
                    i.for_each_use(|u| n += u32::from(u == d));
                    n
                })
                .sum();
            local &= defs[d.0 as usize] == 1 && read > 0 && read == uses[d.0 as usize];
        });
        if !local {
            break;
        }
        from -= 1;
    }
    let computes = insts[from..join]
        .iter()
        .any(|i| matches!(i, VmirInst::Alu8 { .. }));
    (computes
        && insts[from..join]
            .iter()
            .find(|i| inst_reads_flags(i) || inst_writes_flags(i))
            .is_none_or(|i| !inst_reads_flags(i)))
    .then_some(from)
}

fn inst_reads_vreg(inst: &VmirInst, v: VReg) -> bool {
    let mut found = false;
    inst.for_each_use(|u| found |= u == v);
    found
}
