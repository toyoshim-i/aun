//! Steps one pointer through the constant offsets that are read from it.
//!
//! `q1 = p + 80`, `q2 = p + 160` in successive blocks keep `p` alive next to every derived
//! pointer and rebuild each address from a 16-bit constant. Advancing `p` itself needs one
//! register pair and one addition per step. The same holds for a pointer that walked a counted
//! loop from `p + k`: its final value is `p + k + count * step`.
//!
//! The rewrite is planned on the distance between what `p` holds and what the program asks for.
//! A forward pass over the plan rejects it unless every path agrees on that distance.

use super::*;
use crate::vmir::flags::FlagLiveness;
use crate::vmir::liveness::{VmirCfg, VmirLiveness};

/// Largest distance covered by `inc` / `dec` instead of an addition.
const MAX_STEP: i32 = 3;
/// Readers of one pointer considered for a plan.
const MAX_SITES: usize = 64;

/// How a reader uses the pointer.
enum SiteKind {
    /// `q = p + off`, formed by the listed instructions (the first one is the copy or the sum).
    Form { q: VReg, drop: Vec<usize> },
    /// `(p + off)`, one or two bytes.
    Access(u64),
    /// `p = p + off`.
    Advance,
}

struct Site {
    bi: usize,
    ii: usize,
    off: i32,
    kind: SiteKind,
    /// Constant that the sum reads.
    held: Option<VReg>,
    /// `p` is read again later.
    live_after: bool,
    /// The formed pointer goes on to change while `p` is still needed.
    forks: bool,
}

/// Makes `p` hold its original value plus `to`.
#[derive(Clone, Copy)]
struct Step {
    to: i32,
    /// The walked pointer that already has the value.
    from: Option<VReg>,
}

/// Steps before an instruction, keyed by block and instruction index.
type Steps = HashMap<(usize, usize), Vec<Step>>;

struct Plan {
    steps: Steps,
    /// Distance seen by every reader and every in-place `inc` / `dec`.
    dist: HashMap<(usize, usize), i32>,
    /// Distance moved by each step.
    deltas: HashMap<(usize, usize, usize), i32>,
    /// Distance at the end of each block.
    dist_out: Vec<Option<i32>>,
}

/// Applies every plan that looks profitable, and returns the unchanged function if there was one.
pub(super) fn step_through_offsets(func: &mut VmirFunction) -> Option<VmirFunction> {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let mut consts: HashMap<VReg, i32> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let VmirInst::Const16 {
                dst,
                val: SymExpr::Addr(k),
            } = *inst
                && defs[dst.0 as usize] == 1
            {
                consts.insert(dst, i32::from(k as i16));
            }
        }
    }
    let mut roots: Vec<(VReg, Vec<Site>)> = collect_sites(func, &consts)
        .into_iter()
        .filter(|(_, sites)| {
            sites.len() <= MAX_SITES
                && sites
                    .iter()
                    .any(|s| s.off != 0 && !matches!(s.kind, SiteKind::Advance))
        })
        .collect();
    if roots.is_empty() {
        return None;
    }
    roots.sort_unstable_by_key(|(p, _)| *p);
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let flags = FlagLiveness::build(func, &vcfg);
    let mut rpo_pos = vec![usize::MAX; func.blocks.len()];
    for (i, &b) in vcfg.rpo.iter().enumerate() {
        rpo_pos[b] = i;
    }
    let mut edits: HashMap<(usize, usize), Edit> = HashMap::new();
    // Distances of the pointers rewritten so far, and where walked pointers were handed on with
    // the value the program gave them.
    let mut ends: HashMap<VReg, Vec<Option<i32>>> = HashMap::new();
    let mut handed: Vec<(VReg, usize)> = Vec::new();
    for (p, mut sites) in roots {
        if sites.iter().any(|s| rpo_pos[s.bi] == usize::MAX) {
            continue;
        }
        sites.sort_by_key(|s| (rpo_pos[s.bi], s.ii));
        for s in &mut sites {
            let out = live.live_out[s.bi].contains(p.0 as usize);
            s.live_after = out
                || func.blocks[s.bi].insts[s.last() + 1..]
                    .iter()
                    .any(|i| inst_touches_vreg(i, p));
            let drop_defs = match &s.kind {
                SiteKind::Form { q, drop } => Some((*q, drop.len())),
                _ => None,
            };
            s.forks = out
                && walker_of(func, s).is_some_and(|w| {
                    let base_defs = match drop_defs {
                        Some((q, n)) if w == q => n,
                        _ => 1,
                    };
                    (live.def_count[w.0 as usize] as usize) > base_defs
                });
        }
        let place = place_steps(&vcfg, &sites);
        let walkers: Vec<_> = walker_steps(func, &vcfg, &live, p, &sites)
            .into_iter()
            .filter(|(e, step)| {
                let ends = step.from.and_then(|w| ends.get(&w));
                ends.is_none_or(|d| vcfg.preds[*e].iter().all(|&b| d[b] == Some(0)))
            })
            .collect();
        let before = cost_before(&vcfg, &uses, &sites);
        let in_memory = lives_in_memory(func, &live, p, &sites);
        let best = [!walkers.is_empty(), false]
            .into_iter()
            .filter_map(|with_walkers| {
                let mut steps = place.clone();
                if with_walkers {
                    for &(e, step) in &walkers {
                        steps.entry((e, 0)).or_default().insert(0, step);
                    }
                }
                let plan =
                    simulate_pruning_conflicts(func, &vcfg, &live, &flags, p, &sites, steps)?;
                if handed
                    .iter()
                    .any(|&(w, b)| w == p && plan.dist_out[b] != Some(0))
                {
                    return None;
                }
                let cost = cost_after(&vcfg, &live, p, &sites, &plan, in_memory);
                (cost.0 <= before.0 && cost.1 <= before.1 && cost != before).then_some((cost, plan))
            })
            .min_by_key(|(cost, _)| cost.1 + 4 * cost.0);
        if let Some((_, plan)) = best {
            for (&(e, _), list) in &plan.steps {
                for w in list.iter().filter_map(|step| step.from) {
                    handed.extend(vcfg.preds[e].iter().map(|&b| (w, b)));
                }
            }
            record_edits(func, p, &sites, &plan, &rpo_pos, &mut edits);
            ends.insert(p, plan.dist_out);
        }
    }
    if edits.is_empty() {
        return None;
    }
    let fixed = func.clone();
    apply_edits(func, edits);
    Some(fixed)
}

/// Every reader of each pointer that is only dereferenced or copied at constant offsets.
fn collect_sites(func: &VmirFunction, consts: &HashMap<VReg, i32>) -> HashMap<VReg, Vec<Site>> {
    let mut out: HashMap<VReg, Vec<Site>> = HashMap::new();
    let mut opaque = vec![false; func.vregs.len()];
    for (i, v) in func.vregs.iter().enumerate() {
        opaque[i] = !matches!(v.class, RegClass::Any16 | RegClass::Ptr16 | RegClass::Gpr16);
    }
    for &(v, loc) in &func.entry_params {
        opaque[v.0 as usize] |= matches!(loc, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY));
    }
    for (bi, bb) in func.blocks.iter().enumerate() {
        // Sums that complete an address copied from another pointer.
        let mut summed: Vec<usize> = Vec::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            let site = |off: i32, held: Option<VReg>, kind: SiteKind| Site {
                bi,
                ii,
                off,
                kind,
                held,
                live_after: false,
                forks: false,
            };
            let form = |q: VReg, drop: Vec<usize>| SiteKind::Form { q, drop };
            let scan_inc_dec = |dst: VReg, src: VReg, start_off: i32| -> (i32, Vec<usize>) {
                let mut off = start_off;
                let mut drop = vec![ii];
                for (k, next_inst) in bb.insts[ii + 1..].iter().enumerate() {
                    if !inst_touches_vreg(next_inst, dst) {
                        if inst_touches_vreg(next_inst, src) {
                            break;
                        }
                        continue;
                    }
                    match *next_inst {
                        VmirInst::Inc16 { dst: d, src: s } if d == dst && s == dst => {
                            off += 1;
                            drop.push(ii + 1 + k);
                        }
                        VmirInst::Dec16 { dst: d, src: s } if d == dst && s == dst => {
                            off -= 1;
                            drop.push(ii + 1 + k);
                        }
                        _ => break,
                    }
                }
                (off, drop)
            };
            let found = match *inst {
                VmirInst::Mov16 { dst, src } if dst != src => {
                    let add = bb.insts[ii + 1..]
                        .iter()
                        .position(|i| inst_touches_vreg(i, dst))
                        .map(|k| ii + 1 + k);
                    let sum = add.and_then(|ai| match bb.insts[ai] {
                        VmirInst::Add16 { dst: d, lhs, rhs } if d == dst && lhs == dst => {
                            consts.get(&rhs).map(|&k| (ai, rhs, k))
                        }
                        _ => None,
                    });
                    summed.extend(sum.map(|(ai, ..)| ai));
                    Some((
                        src,
                        match sum {
                            Some((ai, k, off)) => site(off, Some(k), form(dst, vec![ii, ai])),
                            None => {
                                let (off, drop) = scan_inc_dec(dst, src, 0);
                                site(off, None, form(dst, drop))
                            }
                        },
                    ))
                }
                VmirInst::Add16 { dst, lhs, rhs } if lhs != rhs && !summed.contains(&ii) => {
                    consts.get(&rhs).map(|&off| {
                        let kind = if dst == lhs {
                            SiteKind::Advance
                        } else {
                            form(dst, vec![ii])
                        };
                        (lhs, site(off, Some(rhs), kind))
                    })
                }
                VmirInst::Inc16 { dst, src } if dst != src => {
                    let (off, drop) = scan_inc_dec(dst, src, 1);
                    Some((src, site(off, None, form(dst, drop))))
                }
                VmirInst::Dec16 { dst, src } if dst != src => {
                    let (off, drop) = scan_inc_dec(dst, src, -1);
                    Some((src, site(off, None, form(dst, drop))))
                }
                _ => pointer::mem_base(inst)
                    .filter(|&(base, _)| pointer::use_count(inst, base) == 1)
                    .map(|(base, disp)| {
                        let bytes = match inst {
                            VmirInst::LoadInd16 { .. } | VmirInst::StoreInd16 { .. } => 2,
                            _ => 1,
                        };
                        (base, site(i32::from(disp), None, SiteKind::Access(bytes)))
                    }),
            };
            let known = found.as_ref().map(|(p, _)| *p);
            inst.for_each_use(|v| {
                opaque[v.0 as usize] |= known != Some(v) && !steps_in_place(inst, v);
            });
            if let Some((p, s)) = found {
                out.entry(p).or_default().push(s);
            }
        }
        bb.term.for_each_use(|v| opaque[v.0 as usize] = true);
    }
    out.retain(|p, _| !opaque[p.0 as usize]);
    out
}

/// `true` when `inst` moves `v` by an amount that does not depend on its value.
fn steps_in_place(inst: &VmirInst, v: VReg) -> bool {
    match *inst {
        VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src } => dst == v && src == v,
        VmirInst::Add16 { dst, lhs, rhs } => dst == v && lhs == v && rhs != v,
        _ => false,
    }
}

/// Puts each step into the lowest block that dominates the reader and everything after it.
fn place_steps(vcfg: &VmirCfg, sites: &[Site]) -> Steps {
    let mut dom = vec![0usize; sites.len()];
    for i in (0..sites.len()).rev() {
        dom[i] = match dom.get(i + 1) {
            Some(&next) => common_dominator(vcfg, sites[i].bi, next),
            None => sites[i].bi,
        };
    }
    let mut steps = Steps::new();
    let mut last_far = None;
    for (i, s) in sites.iter().enumerate() {
        if dom[i] == s.bi {
            // Do not step `p` right before its last use forms a derived pointer `q`:
            // advancing `q` directly costs the same without extending or mutating `p`
            // (which would otherwise inflate `p`'s spill weight across calls).
            if matches!(s.kind, SiteKind::Form { .. }) && !s.live_after {
                continue;
            }
            steps.entry((s.bi, s.ii)).or_default().push(Step {
                to: s.off,
                from: None,
            });
        } else if last_far != Some(dom[i]) {
            last_far = Some(dom[i]);
            let at = sites[..i]
                .iter()
                .rev()
                .find(|x| x.bi == dom[i])
                .map_or(0, |x| x.last() + 1);
            steps.entry((dom[i], at)).or_default().push(Step {
                to: s.off,
                from: None,
            });
        }
    }
    steps
}

impl Site {
    /// Last instruction that belongs to the reader.
    fn last(&self) -> usize {
        match &self.kind {
            SiteKind::Form { drop, .. } => *drop.last().unwrap_or(&self.ii),
            SiteKind::Access(_) | SiteKind::Advance => self.ii,
        }
    }
}

fn common_dominator(vcfg: &VmirCfg, a: usize, b: usize) -> usize {
    let mut x = a;
    loop {
        if dominates_bb(vcfg, x, b) {
            return x;
        }
        match vcfg.idom[x] {
            Some(up) if up != x => x = up,
            _ => return 0,
        }
    }
}

/// The last copy of the formed address in its block, if nothing else changes it there.
fn walker_of(func: &VmirFunction, s: &Site) -> Option<VReg> {
    let SiteKind::Form { q, .. } = s.kind else {
        return None;
    };
    let mut walker = q;
    for inst in &func.blocks[s.bi].insts[s.last() + 1..] {
        match *inst {
            VmirInst::Mov16 { dst, src } if src == walker => walker = dst,
            _ if inst_defines_vreg(inst, walker) => return None,
            _ => {}
        }
    }
    Some(walker)
}

/// Final values of pointers that leave `p` and walk a counted single-block loop.
fn walker_steps(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    live: &VmirLiveness,
    p: VReg,
    sites: &[Site],
) -> Vec<(usize, Step)> {
    let mut out = Vec::new();
    for s in sites {
        let Some(walker) = walker_of(func, s) else {
            continue;
        };
        let insts = &func.blocks[s.bi].insts;
        let [body] = vcfg.succs[s.bi][..] else {
            continue;
        };
        let VmirTerm::Djnz {
            counter_in,
            counter_out,
            target,
            fallthrough,
        } = func.blocks[body].term
        else {
            continue;
        };
        let Some(&exit) = vcfg.block_idx.get(&fallthrough) else {
            continue;
        };
        let looped = vcfg.block_idx.get(&target) == Some(&body)
            && vcfg.preds[body].len() == 2
            && vcfg.preds[exit] == [body]
            && counter_in == counter_out;
        let count = insts
            .iter()
            .rev()
            .find(|i| inst_defines_vreg(i, counter_in))
            .and_then(|i| match *i {
                VmirInst::Const8 { val: 0, .. } => Some(256),
                VmirInst::Const8 { val, .. } => Some(i32::from(val)),
                _ => None,
            });
        let mut per_turn = Some(0);
        for inst in &func.blocks[body].insts {
            if inst_defines_vreg(inst, counter_in) {
                per_turn = None;
            }
            if inst_defines_vreg(inst, walker) {
                per_turn = match *inst {
                    VmirInst::Inc16 { src, .. } if src == walker => per_turn.map(|n| n + 1),
                    VmirInst::Dec16 { src, .. } if src == walker => per_turn.map(|n| n - 1),
                    _ => None,
                };
            }
        }
        let (true, Some(count), Some(per_turn)) = (looped, count, per_turn) else {
            continue;
        };
        if live.live_in[exit].contains(p.0 as usize)
            && !live.live_in[exit].contains(walker.0 as usize)
        {
            out.push((
                exit,
                Step {
                    to: s.off + count * per_turn,
                    from: Some(walker),
                },
            ));
        }
    }
    out
}

/// Maximum number of join-conflict pruning retries in [`simulate_pruning_conflicts`].
const MAX_JOIN_RETRIES: usize = 4;

/// Runs [`simulate`]; if paths into a `p`-live join block disagree because a step was placed
/// inside a branch that does not dominate that join, drops those non-dominating steps and
/// retries so dominating steps earlier in the CFG are preserved.
fn simulate_pruning_conflicts(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    live: &VmirLiveness,
    flags: &FlagLiveness,
    p: VReg,
    sites: &[Site],
    mut steps: Steps,
) -> Option<Plan> {
    for _ in 0..=MAX_JOIN_RETRIES {
        match simulate(func, vcfg, live, flags, p, sites, steps.clone()) {
            Ok(plan) => return Some(plan),
            Err(None) => return None,
            Err(Some(join_bi)) => {
                let mut removed = false;
                steps.retain(|&(bi, _), list| {
                    if dominates_bb(vcfg, bi, join_bi) {
                        return true;
                    }
                    let before = list.len();
                    list.retain(|step| step.from.is_some());
                    removed |= list.len() != before;
                    !list.is_empty()
                });
                if !removed {
                    return None;
                }
            }
        }
    }
    None
}

/// Follows the distance of `p` from its original value along every path. Returns
/// `Err(Some(join_bi))` when incoming edges of `join_bi` disagree on `p`'s distance, or
/// `Err(None)` on any other failure (live carry flag or unencodable displacement).
fn simulate(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    live: &VmirLiveness,
    flags: &FlagLiveness,
    p: VReg,
    sites: &[Site],
    steps: Steps,
) -> Result<Plan, Option<usize>> {
    let p_i = p.0 as usize;
    let at: HashMap<(usize, usize), &Site> = sites.iter().map(|s| ((s.bi, s.ii), s)).collect();
    let mut plan = Plan {
        steps,
        dist: HashMap::new(),
        deltas: HashMap::new(),
        dist_out: Vec::new(),
    };
    let mut dist_out: Vec<Option<i32>> = vec![None; func.blocks.len()];
    for &bi in &vcfg.rpo {
        let mut dist = if bi == 0 {
            Some(0)
        } else {
            vcfg.preds[bi].iter().find_map(|&q| dist_out[q])
        };
        if !live.live_in[bi].contains(p_i) {
            dist = Some(0);
        }
        let insts = &func.blocks[bi].insts;
        for ii in 0..=insts.len() {
            if let Some(list) = plan.steps.get(&(bi, ii)) {
                for (k, step) in list.iter().enumerate() {
                    let delta = match step.from {
                        Some(_) => 0,
                        None => step.to - dist.ok_or(None)?,
                    };
                    if delta.abs() > MAX_STEP && !flags.carry_dead_before(func, vcfg, bi, ii) {
                        return Err(None);
                    }
                    plan.deltas.insert((bi, ii, k), delta);
                    dist = Some(step.to);
                }
            }
            let Some(inst) = insts.get(ii) else {
                break;
            };
            if let Some(s) = at.get(&(bi, ii)) {
                plan.dist.insert((bi, ii), dist.ok_or(None)?);
                if matches!(s.kind, SiteKind::Advance) {
                    dist = dist.map(|d| d - s.off);
                    continue;
                }
            }
            match *inst {
                VmirInst::Inc16 { dst, src } if dst == p && src == p && dist.ok_or(None)? > 0 => {
                    plan.dist.insert((bi, ii), 1);
                    dist = dist.map(|d| d - 1);
                }
                VmirInst::Dec16 { dst, src } if dst == p && src == p && dist.ok_or(None)? < 0 => {
                    plan.dist.insert((bi, ii), -1);
                    dist = dist.map(|d| d + 1);
                }
                _ if inst_defines_vreg(inst, p) && !steps_in_place(inst, p) => dist = Some(0),
                _ => {}
            }
        }
        dist_out[bi] = dist;
    }
    // Every edge into a block that reads `p` must carry the distance assumed above.
    for &bi in &vcfg.rpo {
        if !live.live_in[bi].contains(p_i) {
            continue;
        }
        let mut seen = (bi == 0).then_some(0);
        for &q in &vcfg.preds[bi] {
            if vcfg.idom[q].is_none() {
                continue;
            }
            let d = dist_out[q].ok_or(None)?;
            if *seen.get_or_insert(d) != d {
                return Err(Some(bi));
            }
        }
    }
    let encodable = sites.iter().all(|s| {
        !matches!(s.kind, SiteKind::Access(_))
            || i8::try_from(s.off - plan.dist[&(s.bi, s.ii)]).is_ok()
    });
    plan.dist_out = dist_out;
    if encodable { Ok(plan) } else { Err(None) }
}

/// Bytes and T-states of a set of pointer moves.
#[derive(Default)]
struct Tally {
    bytes: u64,
    cycles: u64,
    /// Heaviest block that needs each far distance in a register pair.
    far: HashMap<Far, u64>,
}

#[derive(PartialEq, Eq, Hash)]
enum Far {
    /// A constant that the function already holds.
    Held(VReg),
    New(i32),
}

impl Tally {
    fn add(&mut self, bytes: u64, cycles: u64, w: u64) {
        self.bytes += bytes;
        self.cycles += cycles * w;
    }

    fn advance(&mut self, delta: i32, held: Option<VReg>, w: u64) {
        if delta.abs() <= MAX_STEP {
            let d = u64::from(delta.unsigned_abs());
            self.add(d, 6 * d, w);
        } else {
            self.add(1, 11, w);
            let load = self
                .far
                .entry(held.map_or(Far::New(delta), Far::Held))
                .or_default();
            *load = (*load).max(w);
        }
    }

    fn read(&mut self, s: &Site, off: i32, held: Option<VReg>, forks: bool, w: u64) {
        match s.kind {
            SiteKind::Form { .. } => {
                // A copy that changes next to `p` needs its own register pair.
                if s.live_after && (off != 0 || forks) {
                    self.add(2, 8, w);
                }
                self.advance(off, held, w);
            }
            // `(ix+d)` instead of `(hl)`, where the second byte needs one `inc hl`.
            SiteKind::Access(n) if off != 0 => self.add(n + 1, 6 * n + 6, w),
            SiteKind::Access(_) => {}
            SiteKind::Advance => self.advance(off, held, w),
        }
    }

    /// Totals, where constants with `other_readers` are loaded in any case.
    fn total(self, other_readers: impl Fn(VReg) -> bool) -> (u64, u64) {
        let loads = self
            .far
            .iter()
            .filter(|(k, _)| !matches!(k, Far::Held(v) if other_readers(*v)));
        loads.fold((self.bytes, self.cycles), |(b, t), (_, w)| {
            (b + 3, t + 10 * w)
        })
    }
}

fn cost_before(vcfg: &VmirCfg, uses: &[u32], sites: &[Site]) -> (u64, u64) {
    let mut tally = Tally::default();
    for s in sites {
        tally.read(s, s.off, s.held, s.forks, vcfg.block_weight(s.bi));
    }
    tally.total(|k| {
        let ours = sites.iter().filter(|s| s.held == Some(k)).count();
        uses[k.0 as usize] as usize > ours
    })
}

/// `true` when too much is live next to `p` for it to keep a register pair.
fn lives_in_memory(func: &VmirFunction, live: &VmirLiveness, p: VReg, sites: &[Site]) -> bool {
    let p_i = p.0 as usize;
    func.blocks.iter().enumerate().any(|(bi, bb)| {
        let first = if live.live_in[bi].contains(p_i) {
            0
        } else {
            match sites.iter().find(|s| s.bi == bi) {
                Some(s) => s.ii,
                None => return false,
            }
        };
        let last = if live.live_out[bi].contains(p_i) {
            bb.insts.len()
        } else {
            match sites.iter().rfind(|s| s.bi == bi) {
                Some(s) => s.ii,
                None => return false,
            }
        };
        let own = |v: VReg| v == p;
        let calls = |i: &VmirInst| matches!(i, VmirInst::Call { .. } | VmirInst::CallInd { .. });
        bb.insts[first..last].iter().any(calls)
            || pointer::max_live_bytes_beside(func, &live.live_out[bi], bi, first..=last, &own)
                > pointer::MAX_LIVE_BYTES
    })
}

fn cost_after(
    vcfg: &VmirCfg,
    live: &VmirLiveness,
    p: VReg,
    sites: &[Site],
    plan: &Plan,
    in_memory: bool,
) -> (u64, u64) {
    let mut tally = Tally::default();
    for (&(bi, _, _), &delta) in &plan.deltas {
        tally.advance(delta, None, vcfg.block_weight(bi));
        if in_memory && delta != 0 && live.live_out[bi].contains(p.0 as usize) {
            tally.add(3, 16, vcfg.block_weight(bi));
        }
    }
    // A walk that hands its value back does not coexist with `p`.
    let handed_back = |s: &Site| {
        vcfg.succs[s.bi].iter().any(|b| {
            vcfg.succs[*b].iter().any(|e| {
                plan.steps
                    .get(&(*e, 0))
                    .is_some_and(|l| l.iter().any(|x| x.from.is_some()))
            })
        })
    };
    for s in sites {
        if !matches!(s.kind, SiteKind::Advance) {
            let off = s.off - plan.dist[&(s.bi, s.ii)];
            let forks = s.forks && !handed_back(s);
            tally.read(s, off, None, forks, vcfg.block_weight(s.bi));
        }
    }
    tally.total(|_| false)
}

/// Replacement of one instruction, and what goes in front of it.
#[derive(Default)]
struct Edit {
    before: Vec<VmirInst>,
    drop: bool,
    disp: Option<(VReg, i8)>,
}

fn record_edits(
    func: &mut VmirFunction,
    p: VReg,
    sites: &[Site],
    plan: &Plan,
    rpo_pos: &[usize],
    edits: &mut HashMap<(usize, usize), Edit>,
) {
    let mut uses_of: HashMap<i32, usize> = HashMap::new();
    for &delta in plan.deltas.values() {
        *uses_of.entry(delta).or_default() += 1;
    }
    let far = |func: &mut VmirFunction, out: &mut Vec<VmirInst>, dst: VReg, d: i32| {
        let k = func.new_vreg(RegClass::BcDe16);
        out.push(VmirInst::Const16 {
            dst: k,
            val: SymExpr::Addr(d as u16),
        });
        out.push(VmirInst::Add16 {
            dst,
            lhs: dst,
            rhs: k,
        });
        k
    };
    // Each step dominates the later ones, so the first one can define a repeated distance.
    let mut shared: HashMap<i32, VReg> = HashMap::new();
    let mut keys: Vec<_> = plan.steps.keys().copied().collect();
    keys.sort_unstable_by_key(|&(bi, ii)| (rpo_pos[bi], ii));
    for at in keys {
        let mut out = Vec::new();
        for (k, step) in plan.steps[&at].iter().enumerate() {
            if let Some(src) = step.from {
                out.push(VmirInst::Mov16 { dst: p, src });
            }
            let delta = plan.deltas[&(at.0, at.1, k)];
            if delta.abs() <= MAX_STEP {
                push_small(&mut out, p, p, delta);
                continue;
            }
            let t = func.new_vreg(RegClass::Ptr16);
            out.push(VmirInst::Mov16 { dst: t, src: p });
            if let Some(&rhs) = shared.get(&delta) {
                out.push(VmirInst::Add16 {
                    dst: t,
                    lhs: t,
                    rhs,
                });
            } else {
                let k = far(func, &mut out, t, delta);
                if uses_of[&delta] > 1 {
                    shared.insert(delta, k);
                }
            }
            out.push(VmirInst::Mov16 { dst: p, src: t });
        }
        if !out.is_empty() {
            edits.entry(at).or_default().before.extend(out);
        }
    }
    for s in sites {
        let rest = s.off - plan.dist[&(s.bi, s.ii)];
        match &s.kind {
            SiteKind::Access(_) => {
                edits.entry((s.bi, s.ii)).or_default().disp = Some((p, rest as i8));
            }
            SiteKind::Advance => edits.entry((s.bi, s.ii)).or_default().drop = true,
            SiteKind::Form { q, drop } => {
                let mut out = vec![VmirInst::Mov16 { dst: *q, src: p }];
                if rest.abs() <= MAX_STEP {
                    push_small(&mut out, *q, *q, rest);
                } else {
                    far(func, &mut out, *q, rest);
                }
                for &ii in drop {
                    edits.entry((s.bi, ii)).or_default().drop = true;
                }
                edits.entry((s.bi, s.ii)).or_default().before.extend(out);
            }
        }
    }
    let readers: std::collections::HashSet<_> = sites.iter().map(|s| (s.bi, s.ii)).collect();
    for at in plan.dist.keys().filter(|at| !readers.contains(at)) {
        // An in-place step that `p` has already taken.
        edits.entry(*at).or_default().drop = true;
    }
}

fn push_small(out: &mut Vec<VmirInst>, dst: VReg, src: VReg, delta: i32) {
    for _ in 0..delta.abs() {
        out.push(if delta > 0 {
            VmirInst::Inc16 { dst, src }
        } else {
            VmirInst::Dec16 { dst, src }
        });
    }
}

fn apply_edits(func: &mut VmirFunction, mut edits: HashMap<(usize, usize), Edit>) {
    for bi in 0..func.blocks.len() {
        let old = std::mem::take(&mut func.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        let n = old.len();
        for (ii, mut inst) in old.into_iter().enumerate() {
            let Some(e) = edits.remove(&(bi, ii)) else {
                out.push(inst);
                continue;
            };
            out.extend(e.before);
            if let Some((base, disp)) = e.disp {
                pointer::set_mem_base(&mut inst, base, disp);
            }
            if !e.drop {
                out.push(inst);
            }
        }
        if let Some(e) = edits.remove(&(bi, n)) {
            out.extend(e.before);
        }
        func.blocks[bi].insts = out;
    }
    // Constants of the sums that were folded away.
    let (uses, _) = compute_vreg_use_def_counts(func);
    for bb in &mut func.blocks {
        bb.insts
            .retain(|i| !matches!(i, VmirInst::Const16 { dst, .. } if uses[dst.0 as usize] == 0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steps_pointer_through_mov16_inc16_chains() {
        let mut f = VmirFunction::new(0, "step_small_inc", "step_small_inc");
        let p = f.new_vreg(RegClass::Ptr16);
        let q1 = f.new_vreg(RegClass::Ptr16);
        let q2 = f.new_vreg(RegClass::Ptr16);
        let a0 = f.new_vreg(RegClass::Any8);
        let a1 = f.new_vreg(RegClass::Any8);
        let a2 = f.new_vreg(RegClass::Any8);
        f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: Some("bb0".to_string()),
            insts: vec![
                VmirInst::LoadInd8 {
                    dst: a0,
                    base: p,
                    disp: 0,
                },
                VmirInst::Mov16 { dst: q1, src: p },
                VmirInst::Inc16 { dst: q1, src: q1 },
                VmirInst::LoadInd8 {
                    dst: a1,
                    base: q1,
                    disp: 0,
                },
                VmirInst::Mov16 { dst: q2, src: p },
                VmirInst::Inc16 { dst: q2, src: q2 },
                VmirInst::Inc16 { dst: q2, src: q2 },
                VmirInst::LoadInd8 {
                    dst: a2,
                    base: q2,
                    disp: 0,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(a2, PhysLoc::Reg8(PhysReg8::A))],
            },
        });

        let orig = step_through_offsets(&mut f);
        assert!(
            orig.is_some(),
            "expected stepping to rewrite Mov16 + Inc16* chains"
        );
        // `p` steps in place once for `q1` (which leaves `q1` with 0 increments), while last-use
        // `q2` takes the remaining `+1` directly (avoiding mutating `p` at its death; total 2
        // increments instead of 3).
        let p_incs = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, VmirInst::Inc16 { dst, src } if *dst == p && *src == p))
            .count();
        let q1_incs = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, VmirInst::Inc16 { dst, .. } if *dst == q1))
            .count();
        let q2_incs = f.blocks[0]
            .insts
            .iter()
            .filter(|i| matches!(i, VmirInst::Inc16 { dst, .. } if *dst == q2))
            .count();
        assert_eq!(p_incs, 1, "insts: {:?}", f.blocks[0].insts);
        assert_eq!(q1_incs, 0, "insts: {:?}", f.blocks[0].insts);
        assert_eq!(q2_incs, 1, "insts: {:?}", f.blocks[0].insts);
    }

    #[test]
    fn prunes_non_dominating_branch_step_instead_of_aborting_loop_step() {
        let mut f = VmirFunction::new(0, "loop_branch_step", "loop_branch_step");
        let p = f.new_vreg(RegClass::Ptr16);
        let cnt = f.new_vreg(RegClass::B8);
        let q1 = f.new_vreg(RegClass::Ptr16);
        let q2 = f.new_vreg(RegClass::Ptr16);
        let a1 = f.new_vreg(RegClass::Acc8);
        let a2 = f.new_vreg(RegClass::Acc8);
        f.entry_params.push((p, PhysLoc::Reg16(PhysReg16::HL)));
        f.entry_params.push((cnt, PhysLoc::Reg8(PhysReg8::B)));
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: Some("bb0".to_string()),
            insts: vec![
                VmirInst::Inc16 { dst: q1, src: p },
                VmirInst::LoadInd8 {
                    dst: a1,
                    base: q1,
                    disp: 0,
                },
                VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: a1,
                    rhs: VOp8::Imm(1),
                },
            ],
            term: VmirTerm::CondJump {
                cond: Cond::C,
                then_bb: VBlockId(1),
                else_bb: VBlockId(2),
            },
        });
        f.blocks.push(VmirBlock {
            id: VBlockId(1),
            label: Some("bb1".to_string()),
            insts: vec![
                VmirInst::Inc16 { dst: q2, src: p },
                VmirInst::Inc16 { dst: q2, src: q2 },
                VmirInst::LoadInd8 {
                    dst: a2,
                    base: q2,
                    disp: 0,
                },
            ],
            term: VmirTerm::Jump(VBlockId(2)),
        });
        f.blocks.push(VmirBlock {
            id: VBlockId(2),
            label: Some("bb2".to_string()),
            insts: vec![
                VmirInst::Inc16 { dst: p, src: p },
                VmirInst::Inc16 { dst: p, src: p },
                VmirInst::Inc16 { dst: p, src: p },
            ],
            term: VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(0),
                fallthrough: VBlockId(3),
            },
        });
        f.blocks.push(VmirBlock {
            id: VBlockId(3),
            label: Some("bb3".to_string()),
            insts: Vec::new(),
            term: VmirTerm::Ret {
                cond: None,
                vals: Vec::new(),
            },
        });

        let orig = step_through_offsets(&mut f);
        assert!(
            orig.is_some(),
            "expected dominating bb0 step to succeed after pruning conflicting bb1 step"
        );
        // bb0 steps `p` by +1; bb1 keeps 1 remaining increment on `q2`; latch drops 1 of 3 `inc p`.
        let latch_incs = f.blocks[2]
            .insts
            .iter()
            .filter(|i| matches!(i, VmirInst::Inc16 { dst, src } if *dst == p && *src == p))
            .count();
        assert_eq!(latch_incs, 2, "latch insts: {:?}", f.blocks[2].insts);
    }
}
