//! Splits live ranges around calls by parking them on the hardware stack.
//!
//! `caller_save` brackets only the call instruction, so a pair that also carries an argument can
//! never hold a value that lives through the call. Here the value is pushed before the argument
//! setup and popped after the call, as in `push bc; ld b, ..; ld c, ..; call f; pop bc`. Its
//! register is free in between.

use super::*;
use crate::vmir::flags::FlagLiveness;
use crate::vmir::liveness::BitSet;

/// Most byte candidates combined into pairs in one round.
const MAX_BYTE_CANDIDATES: usize = 6;

/// How far above the argument setup the values it copies may be computed.
const MAX_SETUP_REACH: usize = 12;

/// Longest stretch searched for the copies into the fixed operands of an instruction.
const MAX_OPERAND_SETUP: usize = 32;

/// Instructions that a restore may move down over.
const MAX_DELAY: usize = 24;

/// Calls in a row that one bracket may span.
const MAX_JOINED: usize = 8;

/// A region `[start, end]` of one block that a parked value skips; `end` is the clobbering
/// instruction and `skip` the number of stack restores that must run first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Region {
    bi: usize,
    start: usize,
    end: usize,
    skip: usize,
    /// `pop af` would destroy flags that the instruction returns.
    returns_flags: bool,
    /// Bit `k` is set when neither the setup nor the instruction touches `HALVES[k]`.
    spared: u8,
}

/// Registers that can hold a parked byte.
const HALVES: [PhysReg8; 4] = [PhysReg8::B, PhysReg8::C, PhysReg8::D, PhysReg8::E];

struct Candidate {
    v: VReg,
    regions: Vec<Region>,
    bytes: u64,
    tstates: u64,
}

/// Values live after the last instruction of a region, by block and that instruction.
type LiveAfter = HashMap<(usize, usize), BitSet>;

/// Undoes the split of every value that still did not get a register, so that it spills normally.
pub(super) fn undo_splits(
    func: &mut VmirFunction,
    spilled: &[VReg],
    split: &mut Vec<VReg>,
) -> bool {
    let failed: Vec<VReg> = split
        .iter()
        .copied()
        .filter(|v| spilled.contains(v))
        .collect();
    if failed.is_empty() {
        return false;
    }
    split.retain(|v| !failed.contains(v));
    for bb in &mut func.blocks {
        bb.insts.retain(|i| match i {
            VmirInst::SaveByte(v)
            | VmirInst::RestoreByte(v)
            | VmirInst::SaveWord(v)
            | VmirInst::RestoreWord(v) => !failed.contains(v),
            _ => true,
        });
    }
    true
}

/// Parks the spilled value, or the two bytes, whose stack traffic saves the most over a RAM home.
pub(super) fn split_around_calls(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    spilled: &[VReg],
    banned: &[VReg],
    ram: &[(u64, u64)],
    strategy: AllocStrategy,
) -> Vec<VReg> {
    let mut wanted = BitSet::new(func.vregs.len());
    for &v in spilled {
        let info = &func.vregs[v.0 as usize];
        if !info.unspillable
            && !banned.contains(&v)
            && !matches!(info.class, RegClass::Fixed8(_) | RegClass::Fixed16(_))
            && !is_acc_class(info.class)
            && liveness.is_rematerializable(v).is_none()
        {
            wanted.insert(v.0 as usize);
        }
    }
    let mut ram = ram.to_vec();
    // A register still pays for copies into the fixed operands that a RAM reload would reach.
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            let (a, b, bytes) = match *inst {
                VmirInst::Mov8 { dst, src } => (dst, src, 1),
                VmirInst::Mov16 { dst, src } => (dst, src, 2),
                _ => continue,
            };
            for (v, other) in [(a, b), (b, a)] {
                let class = func.vregs[other.0 as usize].class;
                if is_acc_class(class)
                    || matches!(
                        class,
                        RegClass::Hl16 | RegClass::Fixed8(_) | RegClass::Fixed16(_)
                    )
                {
                    let r = &mut ram[v.0 as usize];
                    r.0 = r.0.saturating_sub(bytes);
                    r.1 = r.1.saturating_sub(4 * bytes * vcfg.block_weight(bi));
                }
            }
        }
    }
    let (mut cands, live_after) = candidates(func, vcfg, liveness, &wanted, &ram);
    cands.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.v.cmp(&b.v)));

    let weight = |r: &Region| vcfg.block_weight(r.bi);
    let score = |bytes: u64, tstates: u64, regions: &[(Region, u8)]| {
        let save_b = 2 * regions.len() as u64;
        let save_t: u64 = regions.iter().map(|(r, _)| 21 * weight(r)).sum();
        let (db, dt) = (
            bytes as i128 - save_b as i128,
            tstates as i128 - save_t as i128,
        );
        if func.size_mode {
            (db > 0 && 10 * tstates >= 9 * save_t).then_some((db, dt))
        } else {
            (dt > 0).then_some((dt, db))
        }
    };
    let is_byte: Vec<bool> = (0..cands.len())
        .map(|i| func.vregs[cands[i].v.0 as usize].width == VRegWidth::W8)
        .collect();
    let bracketed = |set: &[usize]| {
        let members: Vec<&Candidate> = set.iter().map(|&i| &cands[i]).collect();
        let regions = shared_regions(&members);
        if strategy.park_until_use {
            join_regions(func, &live_after, &members, &regions)
        } else {
            regions
        }
    };
    let traffic = |set: &[usize]| -> u64 { bracketed(set).iter().map(|(r, _)| weight(r)).sum() };
    type Parked = (Vec<usize>, Vec<(Region, u8)>);
    let mut best: Option<((i128, i128), Parked, Option<PhysReg8>)> = None;
    // With `home`, the value stays there across the calls that spare it.
    let mut offer = |set: Vec<usize>, home: Option<usize>| {
        let members: Vec<&Candidate> = set.iter().map(|&i| &cands[i]).collect();
        let mut regions = shared_regions(&members);
        if let Some(k) = home {
            let all = regions.len();
            regions.retain(|(r, _)| r.spared >> k & 1 == 0);
            if regions.is_empty() || regions.len() == all {
                return;
            }
        }
        let bytes = members.iter().map(|c| c.bytes).sum();
        let tstates = members.iter().map(|c| c.tstates).sum();
        let regions = if strategy.park_until_use {
            join_regions(func, &live_after, &members, &regions)
        } else {
            regions
        };
        if let Some(sc) = score(bytes, tstates, &regions)
            && best.as_ref().is_none_or(|(b, ..)| sc > *b)
        {
            best = Some((sc, (set, regions), home.map(|k| HALVES[k])));
        }
    };
    for (i, &byte) in is_byte.iter().enumerate() {
        offer(vec![i], None);
        if byte {
            for k in 0..HALVES.len() {
                offer(vec![i], Some(k));
            }
        }
    }
    let bytes: Vec<usize> = (0..cands.len())
        .filter(|&i| is_byte[i])
        .take(MAX_BYTE_CANDIDATES)
        .collect();
    for (k, &i) in bytes.iter().enumerate() {
        for &j in &bytes[k + 1..] {
            // Two separate brackets leave the choice of registers open.
            if strategy.pair_parked_bytes || traffic(&[i, j]) < traffic(&[i]) + traffic(&[j]) {
                offer(vec![i, j], None);
            }
        }
    }
    let Some((_, (set, regions), home)) = best else {
        return Vec::new();
    };
    let chosen: Vec<VReg> = set.iter().map(|&i| cands[i].v).collect();
    for (rank, &v) in chosen.iter().enumerate() {
        let info = &mut func.vregs[v.0 as usize];
        if regions
            .iter()
            .any(|(r, members)| r.returns_flags && members >> rank & 1 != 0)
            && let Some(c) = info.class.intersect(RegClass::Gpr8)
        {
            info.class = c;
        }
    }
    if let Some(home) = home {
        func.vregs[chosen[0].0 as usize].hint = Some(PhysLoc::Reg8(home));
    }
    if let [a, b] = chosen[..] {
        for (v, r) in [(a, PhysReg8::B), (b, PhysReg8::C)] {
            func.vregs[v.0 as usize]
                .hint
                .get_or_insert(PhysLoc::Reg8(r));
        }
    }
    // (block, position, rank) orders restores before the saves of a following region; later
    // candidates nest inside earlier ones.
    let mut edits: Vec<(usize, usize, usize, VmirInst)> = Vec::new();
    for (rank, (&i, &v)) in set.iter().zip(&chosen).enumerate() {
        for (r, _) in regions.iter().filter(|(_, m)| m >> rank & 1 != 0) {
            let (save, restore) = if is_byte[i] {
                (VmirInst::SaveByte(v), VmirInst::RestoreByte(v))
            } else {
                (VmirInst::SaveWord(v), VmirInst::RestoreWord(v))
            };
            edits.push((r.bi, r.start, 2 + rank, save));
            edits.push((r.bi, r.end + 1 + r.skip, 1 - rank, restore));
        }
    }
    edits.sort_by_key(|&(bi, at, rank, _)| (bi, at, rank));
    for (bi, at, _, inst) in edits.into_iter().rev() {
        func.blocks[bi].insts.insert(at, inst);
    }
    chosen
}

/// Regions that the values skip together, each with the set of values live across it.
fn shared_regions(members: &[&Candidate]) -> Vec<(Region, u8)> {
    let mut all: Vec<(Region, u8)> = Vec::new();
    for (k, c) in members.iter().enumerate() {
        for r in &c.regions {
            match all.iter_mut().find(|(s, _)| (s.bi, s.end) == (r.bi, r.end)) {
                // Both bytes of a pair skip the larger region, keeping the stack nested.
                Some((s, m)) => {
                    (s.start, s.skip) = (s.start, s.skip).min((r.start, r.skip));
                    *m |= 1 << k;
                }
                None => all.push((*r, 1 << k)),
            }
        }
    }
    all.sort_unstable();
    all
}

/// Joins the regions of several calls in a row with no use in between.
fn join_regions(
    func: &VmirFunction,
    live_after: &LiveAfter,
    members: &[&Candidate],
    regions: &[(Region, u8)],
) -> Vec<(Region, u8)> {
    let mut out: Vec<(Region, u8)> = Vec::new();
    let mut i = 0;
    while let Some(&(mut r, m)) = regions.get(i) {
        // A longer bracket may be possible where a shorter one would cut through a value that
        // is parked in between, so look for the farthest end first.
        let last = (i + 1..regions.len().min(i + 1 + MAX_JOINED))
            .rev()
            .find(|&j| {
                regions[i + 1..=j].iter().all(|&(_, n)| n == m)
                    && stays_parked(func, live_after, members, &r, &regions[j].0)
            });
        if let Some(j) = last {
            r = Region {
                start: r.start,
                ..regions[j].0
            };
            i = j;
        }
        out.push((r, m));
        i += 1;
    }
    out
}

/// `true` when the values may stay on the stack from region `a` to the end of the next one, `b`.
fn stays_parked(
    func: &VmirFunction,
    live_after: &LiveAfter,
    members: &[&Candidate],
    a: &Region,
    b: &Region,
) -> bool {
    let resumed = a.end + 1 + a.skip;
    if a.bi != b.bi || b.start < resumed {
        return false;
    }
    let insts = &func.blocks[a.bi].insts;
    // Values parked in between must come back before these do.
    let mut depth = 0i32;
    for i in &insts[a.start..(b.end + 1 + b.skip).min(insts.len())] {
        match i {
            VmirInst::SaveByte(_) | VmirInst::SaveWord(_) => depth += 1,
            VmirInst::RestoreByte(_) | VmirInst::RestoreWord(_) => depth -= 1,
            _ => {}
        }
        if depth < 0 {
            return false;
        }
    }
    let reads_parked = |i: &VmirInst| {
        let mut reads = false;
        i.for_each_use(|v| reads |= members.iter().any(|c| c.v == v));
        i.for_each_def(|v| reads |= members.iter().any(|c| c.v == v));
        reads
    };
    if depth != 0
        || insts[resumed..b.start].iter().any(moves_stack)
        || insts[a.end + 1..=b.end].iter().any(reads_parked)
    {
        return false;
    }
    if members
        .iter()
        .all(|c| func.vregs[c.v.0 as usize].width == VRegWidth::W16)
    {
        return true;
    }
    // `pop` also reloads the other half of the pair, which must not have changed.
    let Some(after) = live_after.get(&(b.bi, b.end)) else {
        return false;
    };
    insts[a.start..b.end].iter().all(|i| {
        let mut outlives = false;
        i.for_each_def(|v| outlives |= after.contains(v.0 as usize));
        !outlives
    })
}

/// `true` for instructions that no value may stay parked over, because they use the stack
/// themselves or may look at it.
fn moves_stack(inst: &VmirInst) -> bool {
    match inst {
        VmirInst::SaveAcc(_)
        | VmirInst::RestoreAcc(_)
        | VmirInst::Push16(_)
        | VmirInst::PushByte8(_)
        | VmirInst::Pop16(_)
        | VmirInst::PushAf(_)
        | VmirInst::PopAf(_)
        | VmirInst::Exx
        | VmirInst::ExAf
        | VmirInst::VolatileBegin
        | VmirInst::VolatileEnd => true,
        VmirInst::InlineAsm { template, .. } => {
            !crate::regalloc::inline_asm_can_caller_save(template)
        }
        VmirInst::Call { target, .. } => {
            crate::peephole::liveness::is_stack_arg_runtime_helper(target)
        }
        _ => false,
    }
}

/// Moves restores down to the next use of their value if a spilled one is read or written on the
/// way, where the register can serve it. Returns `true` on a change.
pub(super) fn delay_restores(
    func: &mut VmirFunction,
    liveness: &VmirLiveness,
    spilled: &[VReg],
) -> bool {
    let mentions = |i: &VmirInst, set: &[VReg]| {
        let mut found = false;
        i.for_each_use(|v| found |= set.contains(&v));
        i.for_each_def(|v| found |= set.contains(&v));
        found
    };
    let mut changed = false;
    for (bi, bb) in func.blocks.iter_mut().enumerate() {
        let mut leaving = liveness.live_out[bi].clone();
        bb.term.for_each_use(|v| {
            leaving.insert(v.0 as usize);
        });
        let insts = &mut bb.insts;
        let mut end = insts.len();
        while let Some(last) = insts[..end].iter().rposition(is_restore) {
            let others = insts[..last].iter().rev().take_while(|i| is_restore(i));
            let first = last - others.count();
            end = first;
            let group: Vec<VReg> = insts[first..=last]
                .iter()
                .filter_map(|i| match i {
                    VmirInst::RestoreByte(v) | VmirInst::RestoreWord(v) => Some(*v),
                    _ => None,
                })
                .collect();
            let stops = |i: &VmirInst| {
                is_restore(i)
                    || matches!(i, VmirInst::SaveByte(_) | VmirInst::SaveWord(_))
                    || moves_stack(i)
                    || mentions(i, &group)
            };
            let mut to = insts[last + 1..]
                .iter()
                .take(MAX_DELAY)
                .position(stops)
                .map_or(insts.len().min(last + 1 + MAX_DELAY), |n| last + 1 + n);
            // `pop` for a byte overwrites the other half of its pair.
            while let Some(at) = (last + 1..to).find(|&at| {
                let mut outlives = false;
                insts[at].for_each_def(|d| {
                    outlives |= func.vregs[d.0 as usize].width == VRegWidth::W8
                        && (leaving.contains(d.0 as usize)
                            || insts[to..].iter().any(|i| mentions(i, &[d])));
                });
                outlives
            }) {
                to = at;
            }
            if insts[last + 1..to].iter().any(|i| mentions(i, spilled)) {
                insts[first..to].rotate_left(group.len());
                changed = true;
            }
        }
    }
    changed
}

fn is_restore(inst: &VmirInst) -> bool {
    matches!(inst, VmirInst::RestoreByte(_) | VmirInst::RestoreWord(_))
}

fn candidates(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    wanted: &BitSet,
    ram: &[(u64, u64)],
) -> (Vec<Candidate>, LiveAfter) {
    let mut live_after = LiveAfter::new();
    let mut regions: HashMap<VReg, Option<Vec<Region>>> = wanted
        .iter()
        .map(|v| (VReg(v as u32), Some(Vec::new())))
        .collect();
    let flags = FlagLiveness::build(func, vcfg);
    for &bi in &vcfg.rpo {
        let bb = &func.blocks[bi];
        let mut live = liveness.live_out[bi].clone();
        bb.term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        bb.term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for (ii, inst) in bb.insts.iter().enumerate().rev() {
            let mut after = live.clone();
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            if inst.extra_clobbers() != RegMask::NONE {
                let crossing: Vec<usize> = live.iter().filter(|&v| wanted.contains(v)).collect();
                if !crossing.is_empty() {
                    // Values that earlier rounds parked come back right behind the call.
                    for i in bb.insts[ii + 1..].iter().take_while(|i| is_restore(i)) {
                        i.for_each_def(|v| {
                            after.insert(v.0 as usize);
                        });
                    }
                    let region = call_region(func, vcfg, &flags, bi, ii, &after);
                    if let Some(Some(r)) = &region {
                        live_after.insert((r.bi, r.end), after);
                    }
                    for v in crossing {
                        let v = VReg(v as u32);
                        let list = regions.get_mut(&v).unwrap();
                        match &region {
                            Some(None) => {}
                            Some(Some(r)) => {
                                // The value may not change while its copy is parked.
                                let redefined = bb.insts[r.start..=r.end].iter().any(|i| {
                                    let mut defines = false;
                                    i.for_each_def(|d| defines |= d == v);
                                    defines
                                });
                                if redefined {
                                    *list = None;
                                } else if let Some(l) = list {
                                    l.push(*r);
                                }
                            }
                            None => *list = None,
                        }
                    }
                }
            }
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }
    }
    let cands = regions
        .into_iter()
        .filter_map(|(v, r)| {
            let r = r.filter(|r| !r.is_empty())?;
            let (bytes, tstates) = ram[v.0 as usize];
            Some(Candidate {
                v,
                regions: r,
                bytes,
                tstates,
            })
        })
        .collect();
    (cands, live_after)
}

/// `Some(None)` when `BC` or `DE` can hold a value across the instruction anyway, `None` when it
/// cannot be bracketed.
fn call_region(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    flags: &FlagLiveness,
    bi: usize,
    end: usize,
    live_after: &BitSet,
) -> Option<Option<Region>> {
    let insts = &func.blocks[bi].insts;
    let inst = &insts[end];
    // Registers the setup fills before the instruction destroys them.
    let fixed = |v: VReg| match func.vregs[v.0 as usize].class {
        RegClass::Fixed8(r) => r.mask(),
        RegClass::Fixed16(r) => r.mask(),
        _ => RegMask::NONE,
    };
    let mut pending: Vec<VReg> = Vec::new();
    let mut taken = inst.extra_clobbers();
    inst.for_each_use(|v| {
        if fixed(v) != RegMask::NONE && !pending.contains(&v) {
            taken = taken.union(fixed(v));
            pending.push(v);
        }
    });
    if !(taken.intersects(RegMask::BC) && taken.intersects(RegMask::DE)) {
        return Some(None);
    }
    let returns_byte_in_pair = |rets: &[(VReg, PhysLoc)]| {
        rets.iter()
            .any(|(_, l)| matches!(l, PhysLoc::Reg8(r) if *r != PhysReg8::A))
    };
    match inst {
        VmirInst::Call { target, rets, .. } => {
            if crate::peephole::liveness::is_stack_arg_runtime_helper(target)
                || returns_byte_in_pair(rets)
            {
                return None;
            }
        }
        VmirInst::CallInd { rets, .. } => {
            if returns_byte_in_pair(rets) {
                return None;
            }
        }
        VmirInst::InlineAsm { template, defs, .. } => {
            if template.to_ascii_lowercase().contains("sp") || returns_byte_in_pair(defs) {
                return None;
            }
        }
        _ => return None,
    }
    let mut start = end;
    let mut sources: Vec<VReg> = Vec::new();
    // An operand that already holds its register above this stretch needs no setup.
    for at in (end.saturating_sub(MAX_OPERAND_SETUP)..end).rev() {
        if pending.is_empty() || bracketable(insts, at, end, live_after).is_none() {
            break;
        }
        let waiting = pending.len();
        insts[at].for_each_def(|v| pending.retain(|p| *p != v));
        if pending.len() == waiting {
            continue;
        }
        for i in &insts[at..start] {
            if let VmirInst::Mov8 { src, .. } | VmirInst::Mov16 { src, .. } = i
                && fixed(*src) == RegMask::NONE
            {
                sources.push(*src);
            }
        }
        start = at;
    }
    let mut skip = bracketable(insts, start, end, live_after)?;
    // Values computed just for the setup can use the freed pair as well.
    for at in (start.saturating_sub(MAX_SETUP_REACH)..start).rev() {
        let mut feeds = false;
        insts[at].for_each_def(|v| feeds |= sources.contains(&v));
        if !feeds {
            continue;
        }
        match bracketable(insts, at, end, live_after) {
            Some(k) => (start, skip) = (at, k),
            None => break,
        }
    }
    let restores = insts[end + 1..]
        .iter()
        .take_while(|i| is_restore(i))
        .count();
    if restores < skip {
        return None;
    }
    Some(Some(Region {
        bi,
        start,
        end,
        skip,
        returns_flags: !flags.dead_after(func, vcfg, bi, end),
        spared: (0..HALVES.len())
            .filter(|&k| !taken.intersects(HALVES[k].mask()))
            .fold(0, |m, k| m | 1 << k),
    }))
}

/// Number of saves that open inside `insts[start..end]`, or `None` when a value cannot stay parked
/// over that range.
fn bracketable(insts: &[VmirInst], start: usize, end: usize, live_after: &BitSet) -> Option<usize> {
    let mut skip = 0;
    for i in &insts[start..end] {
        match i {
            VmirInst::SaveByte(_) | VmirInst::SaveWord(_) => skip += 1,
            VmirInst::Call { .. }
            | VmirInst::CallInd { .. }
            | VmirInst::InlineAsm { .. }
            | VmirInst::Push16(_)
            | VmirInst::PushByte8(_)
            | VmirInst::Pop16(_)
            | VmirInst::SaveAcc(_)
            | VmirInst::RestoreAcc(_)
            | VmirInst::RestoreByte(_)
            | VmirInst::RestoreWord(_)
            | VmirInst::PushAf(_)
            | VmirInst::PopAf(_)
            | VmirInst::Exx
            | VmirInst::ExAf
            | VmirInst::VolatileBegin
            | VmirInst::VolatileEnd => return None,
            _ => {}
        }
        // `pop` also reloads the other half of the pair, which must not have changed.
        let mut outlives = false;
        i.for_each_def(|v| outlives |= live_after.contains(v.0 as usize));
        if outlives {
            return None;
        }
    }
    // Stack arguments pushed earlier would end up below the saved value.
    let pushed = insts[..start].iter().rev().find(|i| {
        matches!(
            i,
            VmirInst::Push16(_)
                | VmirInst::PushByte8(_)
                | VmirInst::Call { .. }
                | VmirInst::CallInd { .. }
        )
    });
    (!matches!(pushed, Some(VmirInst::Push16(_) | VmirInst::PushByte8(_)))).then_some(skip)
}

/// Rejects an allocation in which `pop` for a parked byte brings back an old value of the other
/// half of its pair although a newer one is still needed.
pub(super) fn check_other_halves(func: &VmirFunction, vcfg: &VmirCfg) -> Result<(), String> {
    let parks = |i: &VmirInst| matches!(i, VmirInst::SaveByte(_));
    if !func.blocks.iter().flat_map(|bb| &bb.insts).any(parks) {
        return Ok(());
    }
    let live_out = crate::vmir::liveness::compute_phys_reg_liveness(func, vcfg);
    for (bi, bb) in func.blocks.iter().enumerate() {
        if !bb.insts.iter().any(parks) {
            continue;
        }
        let live = refine::live_after(func, bi, live_out[bi]);
        // Which write produced the current content of each register of `HALVES`.
        let mut content = [0usize; HALVES.len()];
        let mut saved = Vec::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            let (_, written) = crate::vmir::liveness::inst_phys_rw(func, inst);
            let before = content;
            // Coalesced copies leave the register as it is; other copies pass the content on.
            let copied = |k: usize| {
                let loc = |v: VReg| func.allocated.get(&v).copied();
                let (d, s) = match *inst {
                    VmirInst::Mov8 { dst, src } | VmirInst::Mov16 { dst, src } => {
                        (loc(dst)?, loc(src)?)
                    }
                    _ => return None,
                };
                if d == s {
                    return Some(before[k]);
                }
                let from = HALVES.iter().position(|&r| s == PhysLoc::Reg8(r))?;
                (d == PhysLoc::Reg8(HALVES[k])).then_some(before[from])
            };
            for (k, r) in HALVES.iter().enumerate() {
                if written.intersects(r.mask()) {
                    content[k] = copied(k).unwrap_or(ii + 1);
                }
            }
            match inst {
                VmirInst::SaveByte(_) | VmirInst::SaveWord(_) | VmirInst::SaveAcc(_) => {
                    saved.push(before);
                }
                VmirInst::RestoreByte(v) => {
                    let Some(then) = saved.pop() else { continue };
                    let Some(k) = HALVES
                        .iter()
                        .position(|&r| func.allocated.get(v) == Some(&PhysLoc::Reg8(r)))
                    else {
                        continue;
                    };
                    let other = k ^ 1;
                    if before[other] != then[other] && live[ii].0.intersects(HALVES[other].mask()) {
                        return Err(format!(
                            "VMIR stack restore of {v:?} loses {:?} in `{}`",
                            HALVES[other], func.name
                        ));
                    }
                    (content[k], content[other]) = (then[k], then[other]);
                }
                VmirInst::RestoreWord(v) => {
                    let Some(then) = saved.pop() else { continue };
                    for (k, r) in HALVES.iter().enumerate() {
                        if func
                            .allocated
                            .get(v)
                            .is_some_and(|l| l.mask().intersects(r.mask()))
                        {
                            content[k] = then[k];
                        }
                    }
                }
                VmirInst::RestoreAcc(_) => {
                    saved.pop();
                }
                _ => {}
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_restored_byte_must_not_bring_back_the_old_other_half() {
        for (inside, ok) in [(false, true), (true, false)] {
            let mut f = VmirFunction::new(0, "halves", "halves");
            let d = f.new_vreg(RegClass::Gpr8);
            let e = f.new_vreg(RegClass::Gpr8);
            f.allocated.insert(d, PhysLoc::Reg8(PhysReg8::D));
            f.allocated.insert(e, PhysLoc::Reg8(PhysReg8::E));
            let mut insts = vec![
                VmirInst::Const8 { dst: d, val: 1 },
                VmirInst::SaveByte(d),
                VmirInst::SaveByte(e),
                VmirInst::RestoreByte(e),
                VmirInst::RestoreByte(d),
            ];
            insts.insert(1 + usize::from(inside), VmirInst::Const8 { dst: e, val: 2 });
            f.blocks = vec![VmirBlock {
                id: VBlockId(0),
                label: None,
                insts,
                term: VmirTerm::Ret {
                    cond: None,
                    vals: vec![
                        (d, PhysLoc::Reg8(PhysReg8::D)),
                        (e, PhysLoc::Reg8(PhysReg8::E)),
                    ],
                },
            }];
            let vcfg = VmirCfg::build(&f);
            assert_eq!(check_other_halves(&f, &vcfg).is_ok(), ok);
        }
    }

    #[test]
    fn a_word_stays_parked_around_another_one() {
        let mut f = VmirFunction::new(0, "nested", "nested");
        let outer = f.new_vreg(RegClass::Any16);
        let inner = f.new_vreg(RegClass::Any16);
        f.blocks = vec![VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Nop,
                VmirInst::SaveWord(inner),
                VmirInst::Nop,
                VmirInst::Nop,
                VmirInst::RestoreWord(inner),
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![],
            },
        }];
        let region = |at, skip| Region {
            bi: 0,
            start: at,
            end: at,
            skip,
            returns_flags: false,
            spared: 0,
        };
        let member = Candidate {
            v: outer,
            regions: vec![region(0, 0), region(2, 0), region(3, 1)],
            bytes: 0,
            tstates: 0,
        };
        let separate: Vec<_> = member.regions.iter().map(|&r| (r, 1)).collect();
        let join = |r: &[(Region, u8)]| join_regions(&f, &LiveAfter::new(), &[&member], r);
        let joined = join(&separate);
        assert_eq!(joined.len(), 1);
        assert_eq!(
            (joined[0].0.start, joined[0].0.end, joined[0].0.skip),
            (0, 3, 1)
        );
        // Ending between the other save and its restore would cut through that value.
        assert_eq!(join(&separate[..2]).len(), 2);
    }

    #[test]
    fn a_restore_waits_while_a_spilled_value_needs_the_register() {
        for (width_class, delayed) in [(RegClass::Any16, true), (RegClass::Gpr8, false)] {
            let mut f = VmirFunction::new(0, "delay", "delay");
            let parked = f.new_vreg(RegClass::Any16);
            let spilled = f.new_vreg(width_class);
            let step = if delayed {
                VmirInst::Inc16 {
                    dst: spilled,
                    src: spilled,
                }
            } else {
                // A byte written here and read later may sit in the pair that `pop` fills.
                VmirInst::Const8 {
                    dst: spilled,
                    val: 1,
                }
            };
            let vals = if delayed {
                vec![]
            } else {
                vec![(spilled, PhysLoc::Reg8(PhysReg8::A))]
            };
            f.blocks = vec![VmirBlock {
                id: VBlockId(0),
                label: None,
                insts: vec![
                    VmirInst::SaveWord(parked),
                    VmirInst::RestoreWord(parked),
                    step,
                    VmirInst::Inc16 {
                        dst: parked,
                        src: parked,
                    },
                ],
                term: VmirTerm::Ret { cond: None, vals },
            }];
            let vcfg = VmirCfg::build(&f);
            let live = VmirLiveness::compute(&f, &vcfg);
            assert!(!delay_restores(&mut f, &live, &[]), "nothing to gain");
            assert_eq!(delay_restores(&mut f, &live, &[spilled]), delayed);
            let at = f.blocks[0].insts.iter().position(is_restore);
            assert_eq!(at, Some(if delayed { 2 } else { 1 }));
        }
    }
}
