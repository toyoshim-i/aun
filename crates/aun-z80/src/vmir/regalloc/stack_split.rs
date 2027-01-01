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
}

struct Candidate {
    v: VReg,
    regions: Vec<Region>,
    bytes: u64,
    tstates: u64,
}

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
    let mut cands = candidates(func, vcfg, liveness, &wanted, &ram);
    cands.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.v.cmp(&b.v)));

    let weight = |r: &Region| vcfg.block_weight(r.bi);
    let score = |bytes: u64, tstates: u64, regions: &[Region]| {
        let save_b = 2 * regions.len() as u64;
        let save_t: u64 = regions.iter().map(|r| 21 * weight(r)).sum();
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
    let mut best: Option<((i128, i128), Vec<usize>)> = None;
    let mut offer = |sc: Option<(i128, i128)>, set: Vec<usize>| {
        if let Some(sc) = sc
            && best.as_ref().is_none_or(|(b, _)| sc > *b)
        {
            best = Some((sc, set));
        }
    };
    for (i, c) in cands.iter().enumerate() {
        offer(score(c.bytes, c.tstates, &c.regions), vec![i]);
    }
    let bytes: Vec<usize> = (0..cands.len())
        .filter(|&i| is_byte[i])
        .take(MAX_BYTE_CANDIDATES)
        .collect();
    for (k, &i) in bytes.iter().enumerate() {
        for &j in &bytes[k + 1..] {
            let (a, b) = (&cands[i], &cands[j]);
            // Regions shared by both bytes cost one `push`/`pop`.
            let mut all = a.regions.clone();
            for r in &b.regions {
                if !a.regions.iter().any(|s| (s.bi, s.end) == (r.bi, r.end)) {
                    all.push(*r);
                }
            }
            offer(
                score(a.bytes + b.bytes, a.tstates + b.tstates, &all),
                vec![i, j],
            );
        }
    }
    let Some((_, set)) = best else {
        return Vec::new();
    };
    let chosen: Vec<VReg> = set.iter().map(|&i| cands[i].v).collect();
    for &i in &set {
        let info = &mut func.vregs[cands[i].v.0 as usize];
        if cands[i].regions.iter().any(|r| r.returns_flags)
            && let Some(c) = info.class.intersect(RegClass::Gpr8)
        {
            info.class = c;
        }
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
    for (rank, &i) in set.iter().enumerate() {
        let c = &cands[i];
        let wide = !is_byte[i];
        for r in &c.regions {
            // Both bytes of a pair skip the larger region, keeping the stack nested.
            let start = set
                .iter()
                .flat_map(|&k| &cands[k].regions)
                .filter(|s| (s.bi, s.end) == (r.bi, r.end))
                .map(|s| (s.start, s.skip))
                .min()
                .unwrap_or((r.start, r.skip));
            let (save, restore) = if wide {
                (VmirInst::SaveWord(c.v), VmirInst::RestoreWord(c.v))
            } else {
                (VmirInst::SaveByte(c.v), VmirInst::RestoreByte(c.v))
            };
            edits.push((r.bi, start.0, 2 + rank, save));
            edits.push((r.bi, r.end + 1 + start.1, 1 - rank, restore));
        }
    }
    edits.sort_by_key(|&(bi, at, rank, _)| (bi, at, rank));
    for (bi, at, _, inst) in edits.into_iter().rev() {
        func.blocks[bi].insts.insert(at, inst);
    }
    chosen
}

fn candidates(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    liveness: &VmirLiveness,
    wanted: &BitSet,
    ram: &[(u64, u64)],
) -> Vec<Candidate> {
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
            let after = live.clone();
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            if inst.extra_clobbers() != RegMask::NONE {
                let crossing: Vec<usize> = live.iter().filter(|&v| wanted.contains(v)).collect();
                if !crossing.is_empty() {
                    let region = call_region(func, vcfg, &flags, bi, ii, &after);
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
    regions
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
        .collect()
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
    while !pending.is_empty() {
        start = start.checked_sub(1)?;
        insts[start].for_each_def(|v| pending.retain(|p| *p != v));
        if let VmirInst::Mov8 { src, .. } | VmirInst::Mov16 { src, .. } = insts[start]
            && fixed(src) == RegMask::NONE
        {
            sources.push(src);
        }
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
        .take_while(|i| matches!(i, VmirInst::RestoreByte(_) | VmirInst::RestoreWord(_)))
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
