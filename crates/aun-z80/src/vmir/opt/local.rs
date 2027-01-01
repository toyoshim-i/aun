//! Small block-local rewrites that leave fewer live values for the register allocator.

use super::*;
use crate::vmir::flags::FlagLiveness;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};

/// Rewrites `t1 = v; t2 = t1 +- 1; v = t2` to step `v` in place and lets later reads of `t2` in
/// the block use `v`, e.g. the zero test of a 16-bit countdown.
pub(super) fn step_in_place(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| defs[v.0 as usize] == 1;
    for bb in &mut func.blocks {
        let mut i = 0;
        while i + 2 < bb.insts.len() {
            let Some((t1, v, t2, wide)) = (match (&bb.insts[i], &bb.insts[i + 1], &bb.insts[i + 2])
            {
                (
                    &VmirInst::Mov16 { dst: t1, src: v },
                    &(VmirInst::Dec16 { dst: t2, src } | VmirInst::Inc16 { dst: t2, src }),
                    &VmirInst::Mov16 {
                        dst: back,
                        src: from,
                    },
                ) if src == t1 && from == t2 && back == v => Some((t1, v, t2, true)),
                (
                    &VmirInst::Mov8 { dst: t1, src: v },
                    &(VmirInst::Dec8 { dst: t2, src } | VmirInst::Inc8 { dst: t2, src }),
                    &VmirInst::Mov8 {
                        dst: back,
                        src: from,
                    },
                ) if src == t1 && from == t2 && back == v => Some((t1, v, t2, false)),
                _ => None,
            }) else {
                i += 1;
                continue;
            };
            // Every other read of `t2` must follow in this block, before `v` changes again.
            let mut reads = 1;
            for inst in &bb.insts[i + 3..] {
                inst.for_each_use(|u| reads += u32::from(u == t2));
                if inst_defines_vreg(inst, v) {
                    break;
                }
            }
            if t1 == v
                || t2 == v
                || t1 == t2
                || uses[t1.0 as usize] != 1
                || !single(t1)
                || !single(t2)
                || reads != uses[t2.0 as usize]
            {
                i += 1;
                continue;
            }
            bb.insts[i] = match (&bb.insts[i + 1], wide) {
                (VmirInst::Dec16 { .. }, true) => VmirInst::Dec16 { dst: v, src: v },
                (_, true) => VmirInst::Inc16 { dst: v, src: v },
                (VmirInst::Dec8 { .. }, false) => VmirInst::Dec8 { dst: v, src: v },
                (_, false) => VmirInst::Inc8 { dst: v, src: v },
            };
            bb.insts.drain(i + 1..i + 3);
            let repl = HashMap::from([(t2, v)]);
            for inst in &mut bb.insts[i + 1..] {
                rewrite_vreg_uses_in_inst(inst, &repl);
            }
            i += 1;
        }
    }
}

/// `ld a, (nn); op a; ld (nn), a` -> `ld hl, nn; op (hl)` for `set`/`res`/`inc`/`dec`.
pub(super) fn fold_static_rmw(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| defs[v.0 as usize] == 1 && uses[v.0 as usize] == 1;
    for bi in 0..func.blocks.len() {
        let mut in_volatile = 0usize;
        let mut i = 0;
        while i < func.blocks[bi].insts.len() {
            let insts = &func.blocks[bi].insts;
            match &insts[i] {
                VmirInst::VolatileBegin => in_volatile += 1,
                VmirInst::VolatileEnd => in_volatile = in_volatile.saturating_sub(1),
                _ => {}
            }
            let VmirInst::LoadMem8 { dst, addr } = &insts[i] else {
                i += 1;
                continue;
            };
            let mut cur = *dst;
            let mut op = None;
            let mut end = None;
            if in_volatile == 0 && single(cur) {
                for (j, inst) in insts.iter().enumerate().skip(i + 1).take(4) {
                    if let Some((next, dst, src)) = MemRmw::of_inst(inst)
                        && src == cur
                        && single(dst)
                        && op.is_none()
                    {
                        op = Some(next);
                        cur = dst;
                        continue;
                    }
                    match *inst {
                        VmirInst::Mov8 { dst, src } if src == cur && single(dst) => cur = dst,
                        VmirInst::StoreMem8 {
                            addr: ref to,
                            src: s,
                        } if s == cur && to == addr => {
                            end = Some(j);
                            break;
                        }
                        _ => break,
                    }
                }
            }
            let (Some(end), Some(op)) = (end, op) else {
                i += 1;
                continue;
            };
            let val = addr.clone();
            let base = func.new_vreg(RegClass::Ptr16);
            func.blocks[bi].insts.splice(
                i..=end,
                [
                    VmirInst::Const16 { dst: base, val },
                    VmirInst::RmwInd { op, base, disp: 0 },
                ],
            );
            i += 2;
        }
    }
}

/// Upper bound on the distance one store moves, keeping the pass linear.
const MAX_RAISE_DIST: usize = 32;

/// Stored value, static address with its width, and frame slot of a store.
type StoreTarget<'a> = (VReg, Option<(&'a SymExpr, i32)>, Option<FrameSlotId>);

fn store_target(inst: &VmirInst) -> Option<StoreTarget<'_>> {
    match inst {
        VmirInst::StoreMem8 { addr, src } => Some((*src, Some((addr, 1)), None)),
        VmirInst::StoreMem16 { addr, src } => Some((*src, Some((addr, 2)), None)),
        VmirInst::StoreFrame8 { slot, src, .. } | VmirInst::StoreFrame16 { slot, src, .. } => {
            Some((*src, None, Some(*slot)))
        }
        _ => None,
    }
}

/// `true` when a store to `mem`/`frame` may move above `inst`.
fn store_passes(
    mem: Option<(&SymExpr, i32)>,
    frame: Option<FrameSlotId>,
    escaped: bool,
    inst: &VmirInst,
) -> bool {
    let static_ok =
        |addr: &SymExpr, w: i32| mem.is_none_or(|(a, aw)| !sym_ranges_may_overlap(a, aw, addr, w));
    match inst {
        VmirInst::LoadMem8 { addr, .. } | VmirInst::StoreMem8 { addr, .. } => static_ok(addr, 1),
        VmirInst::LoadMem16 { addr, .. } | VmirInst::StoreMem16 { addr, .. } => static_ok(addr, 2),
        VmirInst::LoadFrame8 { slot, .. }
        | VmirInst::LoadFrame16 { slot, .. }
        | VmirInst::StoreFrame8 { slot, .. }
        | VmirInst::StoreFrame16 { slot, .. } => frame != Some(*slot),
        VmirInst::LoadInd8 { .. }
        | VmirInst::LoadInd16 { .. }
        | VmirInst::Alu8 {
            rhs: VOp8::Ind { .. },
            ..
        }
        | VmirInst::Bit {
            target: VOp8::Ind { .. },
            ..
        } => !escaped,
        VmirInst::Mov8 { .. }
        | VmirInst::Mov16 { .. }
        | VmirInst::Const8 { .. }
        | VmirInst::ConstHi8 { .. }
        | VmirInst::Const16 { .. }
        | VmirInst::FrameAddr { .. }
        | VmirInst::PairSplit { .. }
        | VmirInst::PairJoin { .. }
        | VmirInst::Alu8 { .. }
        | VmirInst::Inc8 { .. }
        | VmirInst::Dec8 { .. }
        | VmirInst::Inc16 { .. }
        | VmirInst::Dec16 { .. }
        | VmirInst::Add16 { .. }
        | VmirInst::AdcHl { .. }
        | VmirInst::SbcHl { .. }
        | VmirInst::Shift8 { .. }
        | VmirInst::Bit { .. }
        | VmirInst::Set { .. }
        | VmirInst::Res { .. }
        | VmirInst::Neg { .. }
        | VmirInst::Cpl { .. }
        | VmirInst::Rlca { .. }
        | VmirInst::Rrca { .. }
        | VmirInst::Rla { .. }
        | VmirInst::Rra { .. }
        | VmirInst::ClearCarry => true,
        _ => false,
    }
}

/// Moves a static store up to the definition of the value it kills, so the register is free for
/// whatever was evaluated in between.
pub(super) fn raise_last_use_stores(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let slots = func.frame_slots.clone();
    for bi in 0..func.blocks.len() {
        let mut insts = std::mem::take(&mut func.blocks[bi].insts);
        for i in 1..insts.len() {
            let Some((src, mem, frame)) = store_target(&insts[i]) else {
                continue;
            };
            let mut read_later = live.live_out[bi].contains(src.0 as usize);
            func.blocks[bi]
                .term
                .for_each_use(|u| read_later |= u == src);
            for inst in &insts[i + 1..] {
                if read_later || inst_defines_vreg(inst, src) {
                    break;
                }
                inst.for_each_use(|u| read_later |= u == src);
            }
            if read_later {
                continue;
            }
            let escaped =
                frame.is_none_or(|s| slots.get(s.0 as usize).is_none_or(|x| x.addr_taken));
            let lo = i.saturating_sub(MAX_RAISE_DIST);
            let mut to = None;
            for j in (lo..i).rev() {
                if inst_touches_vreg(&insts[j], src) {
                    to = Some(j + 1);
                    break;
                }
                if !store_passes(mem, frame, escaped, &insts[j]) {
                    break;
                }
            }
            if let Some(to) = to
                && to < i
            {
                insts[to..=i].rotate_right(1);
            }
        }
        func.blocks[bi].insts = insts;
    }
}

/// Instructions both arms of a branch may execute before testing its flags.
fn hoistable(inst: &VmirInst) -> bool {
    matches!(
        inst,
        VmirInst::Mov8 { .. }
            | VmirInst::Mov16 { .. }
            | VmirInst::Const8 { .. }
            | VmirInst::ConstHi8 { .. }
            | VmirInst::Const16 { .. }
            | VmirInst::FrameAddr { .. }
            | VmirInst::LoadFrame8 { .. }
            | VmirInst::LoadFrame16 { .. }
            | VmirInst::LoadMem8 { .. }
            | VmirInst::LoadMem16 { .. }
            | VmirInst::StoreFrame8 { .. }
            | VmirInst::StoreFrame16 { .. }
            | VmirInst::StoreMem8 { .. }
            | VmirInst::StoreMem16 { .. }
    )
}

/// Emits a prefix shared by both arms of a conditional branch once, above the branch.
pub(super) fn hoist_common_arm_prefix(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let (_, defs) = compute_vreg_use_def_counts(func);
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
        if ti == ei
            || vcfg.preds[ti].len() != 1
            || vcfg.preds[ei].len() != 1
            || ti == bi
            || ei == bi
        {
            continue;
        }
        let mut repl: HashMap<VReg, VReg> = HashMap::new();
        loop {
            let (Some(a), Some(b)) = (
                func.blocks[ti].insts.first().cloned(),
                func.blocks[ei].insts.first().cloned(),
            ) else {
                break;
            };
            if !hoistable(&a) {
                break;
            }
            let mut renamed = b.clone();
            rewrite_vreg_uses_in_inst(&mut renamed, &repl);
            let (mut da, mut db) = (None, None);
            a.for_each_def(|v| da = Some(v));
            b.for_each_def(|v| db = Some(v));
            if let (Some(x), Some(y)) = (da, db)
                && x != y
            {
                let ok = defs[x.0 as usize] == 1
                    && defs[y.0 as usize] == 1
                    && func.vregs[x.0 as usize].class == func.vregs[y.0 as usize].class;
                if !ok {
                    break;
                }
                schedule::rewrite_vreg_def_in_inst(&mut renamed, y, x);
            }
            if renamed != a {
                break;
            }
            if let (Some(x), Some(y)) = (da, db)
                && x != y
            {
                repl.insert(y, x);
            }
            func.blocks[ti].insts.remove(0);
            func.blocks[ei].insts.remove(0);
            func.blocks[bi].insts.push(a);
        }
        if !repl.is_empty() {
            for bb in &mut func.blocks {
                for inst in &mut bb.insts {
                    rewrite_vreg_uses_in_inst(inst, &repl);
                }
                rewrite_vreg_uses_in_term(&mut bb.term, &repl);
            }
        }
    }
}

/// Splits a pair into halves only once: later splits of an unchanged pair copy the first halves.
pub(super) fn share_pair_splits(func: &mut VmirFunction) {
    for bb in &mut func.blocks {
        let mut avail: HashMap<VReg, (VReg, VReg)> = HashMap::new();
        let mut out = Vec::with_capacity(bb.insts.len());
        for inst in std::mem::take(&mut bb.insts) {
            if let VmirInst::PairSplit { hi, lo, src } = inst
                && let Some(&(h, l)) = avail.get(&src)
                && hi != l
                && hi != h
                && lo != h
                && lo != l
            {
                avail.retain(|&p, &mut (a, b)| ![p, a, b].iter().any(|v| *v == hi || *v == lo));
                out.push(VmirInst::Mov8 { dst: hi, src: h });
                out.push(VmirInst::Mov8 { dst: lo, src: l });
                continue;
            }
            inst.for_each_def(|d| avail.retain(|&p, &mut (a, b)| p != d && a != d && b != d));
            if let VmirInst::PairSplit { hi, lo, src } = inst
                && hi != src
                && lo != src
            {
                avail.insert(src, (hi, lo));
            }
            out.push(inst);
        }
        bb.insts = out;
    }
}

/// Reads the halves of a joined pair through its later split, `w = h:l; store w; h2:l2 = w`, so
/// that `h` and `l` end at the join and the pair can take their registers.
pub(super) fn read_halves_from_split(func: &mut VmirFunction) {
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let (_, defs) = compute_vreg_use_def_counts(func);
    let once = |v: VReg| defs[v.0 as usize] == 1;
    for bi in 0..func.blocks.len() {
        // Joins whose pair and halves are unchanged so far.
        let mut joined: HashMap<VReg, (VReg, VReg, usize)> = HashMap::new();
        let mut s = 0;
        while s < func.blocks[bi].insts.len() {
            let inst = func.blocks[bi].insts[s].clone();
            if let VmirInst::PairSplit { hi, lo, src } = inst
                && let Some(&(h, l, j)) = joined.get(&src)
                && [hi, lo, h, l].into_iter().all(once)
                && h != l
                && [h, l]
                    .iter()
                    .all(|v| !live.live_out[bi].contains(v.0 as usize))
            {
                let bb = &mut func.blocks[bi];
                let reads = |i: &VmirInst, vs: &[VReg]| {
                    let mut found = false;
                    i.for_each_use(|v| found |= vs.contains(&v));
                    found
                };
                let first = (j + 1..s)
                    .find(|&i| reads(&bb.insts[i], &[h, l]))
                    .unwrap_or(s);
                if !bb.insts[first..s].iter().any(|i| reads(i, &[src])) {
                    let split = bb.insts.remove(s);
                    bb.insts.insert(first, split);
                    for (_, _, at) in joined.values_mut() {
                        *at += usize::from(*at >= first);
                    }
                    let repl = HashMap::from([(h, hi), (l, lo)]);
                    for i in &mut bb.insts[first + 1..] {
                        rewrite_vreg_uses_in_inst(i, &repl);
                    }
                    rewrite_vreg_uses_in_term(&mut bb.term, &repl);
                }
            }
            inst.for_each_def(|d| joined.retain(|&w, &mut (h, l, _)| ![w, h, l].contains(&d)));
            if let VmirInst::PairJoin { dst, hi, lo } = inst {
                joined.insert(dst, (hi, lo, s));
            }
            s += 1;
        }
    }
}

/// Reads a stack argument again at each copy instead of holding it in a register pair: two loads
/// cost no more than one load and two copies, and the pair stays free in between.
pub(super) fn reload_params_at_copies(func: &mut VmirFunction) {
    let mut written = vec![false; func.frame_slots.len()];
    for inst in func.blocks.iter().flat_map(|b| &b.insts) {
        if let Some(s) = inst.referenced_frame_slot()
            && !matches!(
                inst,
                VmirInst::LoadFrame8 { .. } | VmirInst::LoadFrame16 { .. }
            )
        {
            written[s.0 as usize] = true;
        }
    }
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let vcfg = VmirCfg::build(func);
    let mut loads: HashMap<VReg, (FrameSlotId, i16, u64)> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let VmirInst::LoadFrame16 { dst, slot, offset } = *inst
                && defs[dst.0 as usize] == 1
                && uses[dst.0 as usize] == 2
                && !written[slot.0 as usize]
            {
                loads.insert(dst, (slot, offset, vcfg.block_weight(bi)));
            }
        }
    }
    if loads.is_empty() {
        return;
    }
    let mut copies: HashMap<VReg, u32> = HashMap::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if let VmirInst::Mov16 { src, .. } = inst
                && let Some(&(_, _, w)) = loads.get(src)
                && vcfg.block_weight(bi) <= w
            {
                *copies.entry(*src).or_default() += 1;
            }
        }
    }
    loads.retain(|v, _| copies.get(v) == Some(&2));
    for bb in &mut func.blocks {
        bb.insts
            .retain(|i| !matches!(i, VmirInst::LoadFrame16 { dst, .. } if loads.contains_key(dst)));
        for inst in &mut bb.insts {
            if let VmirInst::Mov16 { dst, src } = *inst
                && let Some(&(slot, offset, _)) = loads.get(&src)
            {
                *inst = VmirInst::LoadFrame16 { dst, slot, offset };
            }
        }
    }
}

/// Drops `and k` when every later use ignores the bits it clears, as in `((x >> 2) ^ y) & 1`.
pub(super) fn drop_undemanded_masks(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let vcfg = VmirCfg::build(func);
    // Dropping a mask nobody tests leaves the liveness of the flags unchanged.
    let flags = FlagLiveness::build(func, &vcfg);
    for bi in 0..func.blocks.len() {
        // Bits demanded so far and the number of uses seen, walking backward.
        let mut demand: HashMap<VReg, (u8, u32)> = HashMap::new();
        let mut redundant = Vec::new();
        func.blocks[bi].term.for_each_use(|v| {
            let d = demand.entry(v).or_default();
            *d = (0xFF, d.1 + 1);
        });
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate().rev() {
            let result = |v: VReg| match demand.get(&v) {
                Some(&(bits, seen)) if seen == uses[v.0 as usize] && defs[v.0 as usize] == 1 => {
                    bits
                }
                _ => 0xFF,
            };
            let (out, operand) = match *inst {
                VmirInst::Bit {
                    bit,
                    target: VOp8::VReg(src),
                } => (1 << bit, Some(src)),
                VmirInst::Mov8 { dst, src } => (result(dst), Some(src)),
                VmirInst::Alu8 {
                    op: AluOp8::And,
                    dst: Some(dst),
                    lhs,
                    rhs: VOp8::Imm(k),
                } => {
                    let bits = result(dst);
                    if bits & !k == 0 {
                        redundant.push((ii, dst, lhs));
                    }
                    (bits & k, Some(lhs))
                }
                VmirInst::Alu8 {
                    op: AluOp8::And | AluOp8::Or | AluOp8::Xor,
                    dst: Some(dst),
                    ..
                } => (result(dst), None),
                _ => (0xFF, None),
            };
            let bitwise = matches!(
                inst,
                VmirInst::Alu8 {
                    op: AluOp8::And | AluOp8::Or | AluOp8::Xor,
                    dst: Some(_),
                    rhs: VOp8::VReg(_) | VOp8::Imm(_),
                    ..
                }
            );
            inst.for_each_use(|v| {
                let bits = if operand == Some(v) || bitwise {
                    out
                } else {
                    0xFF
                };
                let d = demand.entry(v).or_default();
                *d = (d.0 | bits, d.1 + 1);
            });
        }
        // Flags of a dropped mask must be dead; ascending order keeps every check valid.
        redundant.retain(|&(ii, ..)| flags.dead_after(func, &vcfg, bi, ii));
        for (ii, dst, src) in redundant {
            func.blocks[bi].insts[ii] = VmirInst::Mov8 { dst, src };
        }
    }
}

/// Lets a sum that was just computed in `HL` stay there. `a = x; b = y; a += b` needs its first
/// operand in `HL`, so with the newer `HL` result as `y` the two would have to trade places.
pub(super) fn add_onto_latest_sum(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    for bb in &mut func.blocks {
        let mut latest: Option<VReg> = None;
        for ii in 0..bb.insts.len() {
            if let [
                VmirInst::Mov16 { dst: a, src: x },
                VmirInst::Mov16 { dst: b, src: y },
                VmirInst::Add16 { lhs, rhs, .. },
            ] = bb.insts[..=ii][(ii + 1).saturating_sub(3)..]
                && (a, b) == (lhs, rhs)
                && a != b
                && x != y
                && latest == Some(y)
                && uses[y.0 as usize] == 1
                && uses[b.0 as usize] == 1
                && y != a
                && x != b
            {
                bb.insts[ii - 2] = VmirInst::Mov16 { dst: a, src: y };
                bb.insts[ii - 1] = VmirInst::Mov16 { dst: b, src: x };
            }
            match bb.insts[ii] {
                VmirInst::Add16 { dst, .. }
                    if func.vregs[dst.0 as usize].class == RegClass::Hl16
                        && defs[dst.0 as usize] == 1 =>
                {
                    latest = Some(dst);
                }
                VmirInst::Mov16 { .. } => {}
                _ => bb.insts[ii].for_each_def(|d| {
                    if func.vregs[d.0 as usize].class == RegClass::Hl16 {
                        latest = None;
                    }
                }),
            }
        }
    }
}

/// Steps only the low byte of a word whose high half nobody reads, as in `table[(i - 1) as u8]`.
pub(super) fn step_only_low_byte(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let once = |v: VReg| defs[v.0 as usize] == 1;
    // For each word, how many splits read nothing but its low half.
    let mut low_reads: HashMap<VReg, u32> = HashMap::new();
    for inst in func.blocks.iter().flat_map(|bb| &bb.insts) {
        if let VmirInst::PairSplit { hi, lo, src } = *inst
            && once(hi)
            && uses[hi.0 as usize] == 0
            && hi != lo
        {
            *low_reads.entry(src).or_default() += 1;
        }
    }
    low_reads.retain(|v, n| once(*v) && *n == uses[v.0 as usize]);
    if low_reads.is_empty() {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let flags = FlagLiveness::build(func, &vcfg);
    let mut low_bytes: HashMap<VReg, VReg> = HashMap::new();
    for bi in 0..func.blocks.len() {
        // Every new step has dead flags behind it, so walking backward keeps the checks valid.
        for ii in (0..func.blocks[bi].insts.len()).rev() {
            let (dst, src, up) = match func.blocks[bi].insts[ii] {
                VmirInst::Inc16 { dst, src } => (dst, src, true),
                VmirInst::Dec16 { dst, src } => (dst, src, false),
                _ => continue,
            };
            if dst == src || !low_reads.contains_key(&dst) || !flags.dead_after(func, &vcfg, bi, ii)
            {
                continue;
            }
            let [hi, lo, low] = std::array::from_fn(|_| func.new_vreg(RegClass::Gpr8));
            let step = if up {
                VmirInst::Inc8 { dst: low, src: lo }
            } else {
                VmirInst::Dec8 { dst: low, src: lo }
            };
            func.blocks[bi]
                .insts
                .splice(ii..=ii, [VmirInst::PairSplit { hi, lo, src }, step]);
            low_bytes.insert(dst, low);
        }
    }
    for inst in func.blocks.iter_mut().flat_map(|bb| &mut bb.insts) {
        if let VmirInst::PairSplit { lo, src, .. } = *inst
            && let Some(&low) = low_bytes.get(&src)
        {
            *inst = VmirInst::Mov8 { dst: lo, src: low };
        }
    }
}
