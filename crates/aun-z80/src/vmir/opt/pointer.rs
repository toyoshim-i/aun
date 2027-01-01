//! Keeps field and element pointers in `HL` instead of forcing an index register.
//!
//! A non-zero displacement is only encodable through `IX`/`IY`, which costs a prefix byte and
//! twelve T-states on every access, a transfer through the stack and usually a saved register.

use super::*;
use crate::vmir::flags::FlagLiveness;
use crate::vmir::liveness::{BitSet, VmirCfg, VmirLiveness};
use std::collections::HashSet;

/// Returns `(base, disp)` when `inst` dereferences a pointer.
pub(in crate::vmir) fn mem_base(inst: &VmirInst) -> Option<(VReg, i8)> {
    match inst {
        VmirInst::LoadInd8 { base, disp, .. }
        | VmirInst::StoreInd8 { base, disp, .. }
        | VmirInst::LoadInd16 { base, disp, .. }
        | VmirInst::StoreInd16 { base, disp, .. }
        | VmirInst::RmwInd { base, disp, .. }
        | VmirInst::Alu8 {
            rhs: VOp8::Ind { base, disp },
            ..
        }
        | VmirInst::Bit {
            target: VOp8::Ind { base, disp },
            ..
        } => Some((*base, *disp)),
        _ => None,
    }
}

pub(in crate::vmir) fn set_mem_base(inst: &mut VmirInst, new_base: VReg, new_disp: i8) {
    match inst {
        VmirInst::LoadInd8 { base, disp, .. }
        | VmirInst::StoreInd8 { base, disp, .. }
        | VmirInst::LoadInd16 { base, disp, .. }
        | VmirInst::StoreInd16 { base, disp, .. }
        | VmirInst::RmwInd { base, disp, .. }
        | VmirInst::Alu8 {
            rhs: VOp8::Ind { base, disp },
            ..
        }
        | VmirInst::Bit {
            target: VOp8::Ind { base, disp },
            ..
        } => {
            *base = new_base;
            *disp = new_disp;
        }
        _ => unreachable!("not a pointer access"),
    }
}

/// Counts how often `inst` reads `v`.
pub(in crate::vmir) fn use_count(inst: &VmirInst, v: VReg) -> u32 {
    let mut n = 0;
    inst.for_each_use(|u| n += u32::from(u == v));
    n
}

fn is_index_class(cls: RegClass) -> bool {
    matches!(
        cls,
        RegClass::Index16 | RegClass::Fixed16(PhysReg16::IX | PhysReg16::IY)
    )
}

/// `true` when `inst` is inline assembly that takes `v` in `HL` and leaves it there (`rld`).
fn keeps_hl_operand(inst: &VmirInst, v: VReg) -> bool {
    let hl = PhysLoc::Reg16(PhysReg16::HL);
    matches!(inst, VmirInst::InlineAsm { uses, defs, clobbers, .. }
        if uses.contains(&(v, hl))
            && use_count(inst, v) == 1
            && !clobbers.intersects(RegMask::HL)
            && !defs.iter().any(|(_, l)| l.mask().intersects(RegMask::HL)))
}

/// How each vreg is used as a pointer across the whole function.
#[derive(Clone, Copy, Default)]
struct PtrUses {
    accesses: u32,
    min_disp: i8,
    max_disp: i8,
    /// Some use is not a plain dereference, or accesses span several blocks.
    other: bool,
    block: usize,
    multi_block: bool,
}

fn collect_ptr_uses(func: &VmirFunction) -> Vec<PtrUses> {
    let mut out = vec![PtrUses::default(); func.vregs.len()];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            let mem = mem_base(inst);
            inst.for_each_use(|v| {
                let u = &mut out[v.0 as usize];
                match mem {
                    Some((base, disp)) if base == v && use_count(inst, v) == 1 => {
                        if u.accesses == 0 {
                            (u.min_disp, u.max_disp, u.block) = (disp, disp, bi);
                        }
                        u.multi_block |= u.block != bi;
                        u.accesses += 1;
                        u.min_disp = u.min_disp.min(disp);
                        u.max_disp = u.max_disp.max(disp);
                    }
                    _ => u.other = true,
                }
            });
        }
        bb.term.for_each_use(|v| out[v.0 as usize].other = true);
    }
    out
}

/// Folds a displacement shared by every access into the constant that forms the pointer:
/// `p = x + K; (p + d)` becomes `p = x + (K + d); (p)`.
pub(super) fn fold_shared_disp_into_base(func: &mut VmirFunction) {
    let ptr = collect_ptr_uses(func);
    let (uses, defs) = compute_vreg_use_def_counts(func);
    for bi in 0..func.blocks.len() {
        let mut const_at: HashMap<VReg, usize> = HashMap::new();
        for ii in 0..func.blocks[bi].insts.len() {
            let VmirInst::Add16 { dst, lhs, rhs } = func.blocks[bi].insts[ii] else {
                if let VmirInst::Const16 { dst, .. } | VmirInst::FrameAddr { dst, .. } =
                    func.blocks[bi].insts[ii]
                {
                    const_at.insert(dst, ii);
                }
                continue;
            };
            let p = dst.0 as usize;
            // An in-place add reads its own copy of the base once.
            let in_place = lhs == dst && defs[p] == 2 && uses[p] == ptr[p].accesses + 1;
            let fresh = lhs != dst && defs[p] == 1 && !ptr[p].other;
            let d = ptr[p].min_disp;
            if d == 0
                || d != ptr[p].max_disp
                || ptr[p].accesses == 0
                || !(fresh || in_place)
                || is_index_class(func.vregs[p].class)
            {
                continue;
            }
            let Some(c) = [rhs, lhs]
                .into_iter()
                .find(|c| *c != dst && uses[c.0 as usize] == 1 && defs[c.0 as usize] == 1)
            else {
                continue;
            };
            let Some(&ci) = const_at.get(&c) else {
                continue;
            };
            if in_place && !in_place_copy_is_local(&func.blocks[bi].insts[..ii], dst) {
                continue;
            }
            let folded = match &mut func.blocks[bi].insts[ci] {
                VmirInst::Const16 { val, .. } => match val {
                    SymExpr::Addr(a) => {
                        *a = a.wrapping_add_signed(i16::from(d));
                        true
                    }
                    SymExpr::Sym(s) => {
                        *val = SymExpr::SymOffset(std::mem::take(s), i16::from(d));
                        true
                    }
                    SymExpr::SymOffset(_, off) => match off.checked_add(i16::from(d)) {
                        Some(o) => {
                            *off = o;
                            true
                        }
                        None => false,
                    },
                },
                VmirInst::FrameAddr { offset, .. } => match offset.checked_add(i16::from(d)) {
                    Some(o) => {
                        *offset = o;
                        true
                    }
                    None => false,
                },
                _ => false,
            };
            if !folded {
                continue;
            }
            for bb in &mut func.blocks {
                for inst in &mut bb.insts {
                    if mem_base(inst).is_some_and(|(b, _)| b == dst) {
                        set_mem_base(inst, dst, 0);
                    }
                }
            }
        }
    }
}

/// [`fold_shared_disp_into_base`] for an address assembled bytewise from a global's low and high
/// bytes: `lo = i + lo(g); hi = hi(g) + carry`.
pub(super) fn fold_shared_disp_into_global_bytes(func: &mut VmirFunction) {
    let ptr = collect_ptr_uses(func);
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| defs[v.0 as usize] == 1;
    for bi in 0..func.blocks.len() {
        let mut def_at: HashMap<VReg, usize> = HashMap::new();
        for ii in 0..func.blocks[bi].insts.len() {
            let insts = &func.blocks[bi].insts;
            insts[ii].for_each_def(|d| {
                def_at.insert(d, ii);
            });
            let VmirInst::PairJoin { dst, hi, lo } = insts[ii] else {
                continue;
            };
            // Follow the single copy that instruction selection puts between pair and pointer.
            let p = match insts.get(ii + 1) {
                Some(VmirInst::Mov16 { dst: q, src })
                    if *src == dst && single(*q) && uses[dst.0 as usize] == 1 =>
                {
                    *q
                }
                _ => dst,
            };
            let u = ptr[p.0 as usize];
            let d = u.min_disp;
            if d == 0
                || d != u.max_disp
                || u.accesses == 0
                || u.other
                || ![dst, p, hi, lo].into_iter().all(single)
                || is_index_class(func.vregs[p.0 as usize].class)
            {
                continue;
            }
            let alu = |v: VReg| match insts[*def_at.get(&v)?] {
                VmirInst::Alu8 { lhs, rhs, .. } if single(v) => Some((lhs, rhs)),
                _ => None,
            };
            let through_mov = |v: VReg| match insts[*def_at.get(&v)?] {
                VmirInst::Mov8 { src, .. } if single(v) => Some(src),
                _ => None,
            };
            let Some(((lo_a, hi_sum), lo_rhs)) = (|| {
                let lo_a = through_mov(lo)?;
                let (sum, _) = alu(through_mov(hi)?)?;
                Some(((lo_a, sum), alu(lo_a)?.1))
            })() else {
                continue;
            };
            let Some((_, hi_rhs)) = alu(hi_sum) else {
                continue;
            };
            let (
                VOp8::GlobalLo { gid, off, max },
                VOp8::GlobalHi {
                    gid: hi_gid,
                    off: hi_off,
                    ..
                },
            ) = (lo_rhs, hi_rhs)
            else {
                continue;
            };
            let Some(new_off) = off.checked_add(i16::from(d)) else {
                continue;
            };
            if (gid, off) != (hi_gid, hi_off) {
                continue;
            }
            let (lo_at, hi_at) = (def_at[&lo_a], def_at[&hi_sum]);
            for (at, new_rhs) in [
                (
                    lo_at,
                    VOp8::GlobalLo {
                        gid,
                        off: new_off,
                        max,
                    },
                ),
                (
                    hi_at,
                    VOp8::GlobalHi {
                        gid,
                        off: new_off,
                        max,
                    },
                ),
            ] {
                if let VmirInst::Alu8 { rhs, .. } = &mut func.blocks[bi].insts[at] {
                    *rhs = new_rhs;
                }
            }
            for inst in func.blocks.iter_mut().flat_map(|bb| &mut bb.insts) {
                if mem_base(inst).is_some_and(|(b, _)| b == p) {
                    set_mem_base(inst, p, 0);
                }
            }
        }
    }
}

/// The first definition of an in-place pointer must be in the same block, above the add, with no
/// access in between.
fn in_place_copy_is_local(before: &[VmirInst], p: VReg) -> bool {
    before
        .iter()
        .rev()
        .find(|i| inst_touches_vreg(i, p))
        .is_some_and(|i| inst_defines_vreg(i, p) && use_count(i, p) == 0)
}

/// Longest `inc hl` / `dec hl` run between two accesses.
const MAX_STEP: i32 = 3;

/// Live bytes tolerated next to an `HL` cursor: `BC`, `DE`, `A` and one spilled word.
pub(super) const MAX_LIVE_BYTES: u32 = 7;

/// Largest number of bytes live next to the `own` pointers inside `range` of block `bi`.
pub(super) fn max_live_bytes_beside(
    func: &VmirFunction,
    live_out: &BitSet,
    bi: usize,
    range: std::ops::RangeInclusive<usize>,
    own: &dyn Fn(VReg) -> bool,
) -> u32 {
    let width = |i: usize| match func.vregs[i].width {
        _ if own(VReg(i as u32)) => 0u32,
        VRegWidth::W8 => 1,
        VRegWidth::W16 => 2,
    };
    let bb = &func.blocks[bi];
    let mut live = live_out.clone();
    let mut bytes: u32 = live.iter().map(width).sum();
    bb.term.for_each_def(|v| {
        if live.remove(v.0 as usize) {
            bytes -= width(v.0 as usize);
        }
    });
    bb.term.for_each_use(|v| {
        if live.insert(v.0 as usize) {
            bytes += width(v.0 as usize);
        }
    });
    let mut max = 0;
    for (i, inst) in bb.insts.iter().enumerate().rev() {
        if i < *range.start() {
            break;
        }
        if range.contains(&i) {
            max = max.max(bytes);
        }
        inst.for_each_def(|v| {
            if live.remove(v.0 as usize) {
                bytes -= width(v.0 as usize);
            }
        });
        inst.for_each_use(|v| {
            if live.insert(v.0 as usize) {
                bytes += width(v.0 as usize);
            }
        });
    }
    max
}

/// `true` when `p` copies a pointer that other code keeps dereferencing with a displacement,
/// so the original already occupies an index register.
fn copies_indexed_pointer(func: &VmirFunction, ptr: &[PtrUses], p: VReg) -> bool {
    func.blocks.iter().flat_map(|bb| &bb.insts).any(|inst| {
        matches!(inst, VmirInst::Mov16 { dst, src } if *dst == p
            && (is_index_class(func.vregs[src.0 as usize].class)
                || ptr[src.0 as usize].min_disp != 0
                || ptr[src.0 as usize].max_disp != 0))
    })
}

/// `true` when `inst` needs `HL` for something other than the walked pointer.
fn needs_hl(func: &VmirFunction, inst: &VmirInst, p: VReg) -> bool {
    if matches!(
        inst,
        VmirInst::Call { .. }
            | VmirInst::CallInd { .. }
            | VmirInst::InlineAsm { .. }
            | VmirInst::Add16 { .. }
            | VmirInst::AdcHl { .. }
            | VmirInst::SbcHl { .. }
            | VmirInst::Ldi
            | VmirInst::Ldir
            | VmirInst::ExDeHl
            | VmirInst::LoadMem16 { .. }
            | VmirInst::StoreMem16 { .. }
            | VmirInst::LoadFrame16 { .. }
            | VmirInst::StoreFrame16 { .. }
    ) || mem_base(inst).is_some_and(|(b, _)| {
        b != p && !is_index_class(func.vregs[b.0 as usize].class) && !is_index_param(func, b)
    }) {
        return true;
    }
    let mut hit = false;
    let mut check = |v: VReg| {
        hit |= v != p
            && matches!(
                func.vregs[v.0 as usize].class,
                RegClass::Hl16
                    | RegClass::Ptr16
                    | RegClass::Fixed16(PhysReg16::HL | PhysReg16::HLAlt)
                    | RegClass::Fixed8(PhysReg8::H | PhysReg8::L | PhysReg8::HAlt | PhysReg8::LAlt)
            );
    };
    inst.for_each_use(&mut check);
    inst.for_each_def(&mut check);
    hit
}

/// Longest chain of `q = p + k` definitions folded into one walk.
const MAX_DERIVED_DEPTH: u32 = 8;

/// Constant offsets of pointers formed from another pointer, `q = p + k`.
struct DerivedPtrs {
    /// Root pointer and offset of every vreg (itself and zero when not derived).
    root: Vec<(VReg, i32)>,
    /// Instructions that only form derived pointers.
    defs: HashMap<(usize, usize), VReg>,
    /// Pointers completed by an in-place add, `p = x; p = p + y`, before anything else reads them.
    sum: Vec<bool>,
}

/// Finds `q = p +- 1` and `c = k; q = p + c`, also in the in-place form `q = p; q = q + c`.
fn collect_derived_ptrs(func: &VmirFunction) -> DerivedPtrs {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let n = |v: VReg| (uses[v.0 as usize], defs[v.0 as usize]);
    let mut parent: Vec<Option<(VReg, i32)>> = vec![None; func.vregs.len()];
    let mut sites: Vec<(VReg, Vec<(usize, usize)>)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut consts: HashMap<VReg, (usize, u16)> = HashMap::new();
        for (ii, inst) in bb.insts.iter().enumerate() {
            match *inst {
                VmirInst::Const16 {
                    dst,
                    val: SymExpr::Addr(k),
                } if n(dst) == (1, 1) => {
                    consts.insert(dst, (ii, k));
                }
                VmirInst::Inc16 { dst, src } | VmirInst::Dec16 { dst, src }
                    if dst != src && n(dst).1 == 1 =>
                {
                    let k = if matches!(inst, VmirInst::Inc16 { .. }) {
                        1
                    } else {
                        -1
                    };
                    parent[dst.0 as usize] = Some((src, k));
                    sites.push((dst, vec![(bi, ii)]));
                }
                VmirInst::Mov16 { dst, src } if dst != src && n(dst).1 == 1 => {
                    parent[dst.0 as usize] = Some((src, 0));
                    sites.push((dst, vec![(bi, ii)]));
                }
                VmirInst::Add16 { dst, lhs, rhs } => {
                    let Some(&(ci, k)) = consts.get(&rhs) else {
                        continue;
                    };
                    let k = i32::from(k as i16);
                    if dst != lhs && n(dst).1 == 1 {
                        parent[dst.0 as usize] = Some((lhs, k));
                        sites.push((dst, vec![(bi, ci), (bi, ii)]));
                    } else if dst == lhs && n(dst).1 == 2 {
                        let copy = bb.insts[..ii]
                            .iter()
                            .rposition(|i| inst_touches_vreg(i, dst));
                        if let Some(mi) = copy
                            && let VmirInst::Mov16 { dst: d, src } = bb.insts[mi]
                            && d == dst
                            && src != dst
                        {
                            parent[dst.0 as usize] = Some((src, k));
                            sites.push((dst, vec![(bi, mi), (bi, ci), (bi, ii)]));
                        }
                    }
                }
                _ => {}
            }
        }
    }
    let mut sum = vec![false; func.vregs.len()];
    for bb in &func.blocks {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let VmirInst::Add16 { dst, lhs, .. } = *inst
                && dst == lhs
                && n(dst).1 == 2
                && in_place_copy_is_local(&bb.insts[..ii], dst)
            {
                sum[dst.0 as usize] = true;
            }
        }
    }
    let root = (0..func.vregs.len())
        .map(|i| {
            let (mut v, mut off) = (VReg(i as u32), 0);
            for _ in 0..MAX_DERIVED_DEPTH {
                // The offset only holds while the source pointer keeps one value.
                let Some((p, k)) = parent[v.0 as usize] else {
                    break;
                };
                let p_i = p.0 as usize;
                if n(p).1 > 1 && parent[p_i].is_none() && !sum[p_i] {
                    break;
                }
                (v, off) = (p, off + k);
            }
            (v, off)
        })
        .collect::<Vec<_>>();
    let defs = sites
        .into_iter()
        .filter(|(q, _)| root[q.0 as usize].0 != *q)
        .flat_map(|(q, at)| at.into_iter().map(move |a| (a, q)))
        .collect();
    DerivedPtrs { root, defs, sum }
}

/// One dereference on a walk: block, instruction and offset from the root pointer.
struct WalkSite {
    bi: usize,
    ii: usize,
    off: i32,
}

/// Bytes and T-states of moving an `HL` cursor by `delta`.
fn step_cost(delta: i32) -> (u64, u64) {
    let d = u64::from(delta.unsigned_abs());
    if d <= MAX_STEP as u64 {
        (d, d * 6)
    } else {
        // `ld de, n; add hl, de`
        (4, 21)
    }
}

/// Replaces `(ix+d)` accesses, and accesses through pointers at constant offsets from each
/// other, with one `HL` cursor stepped between them. The cursor may continue into blocks that
/// have no other predecessor, where its position is known.
pub(super) fn walk_fields_with_cursor(func: &mut VmirFunction) {
    let derived = collect_derived_ptrs(func);
    let mut family: HashMap<VReg, Vec<WalkSite>> = HashMap::new();
    let mut plain_use = vec![false; func.vregs.len()];
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if derived.defs.contains_key(&(bi, ii)) {
                continue;
            }
            let mem = mem_base(inst);
            let sum = match *inst {
                VmirInst::Add16 { dst, lhs, rhs } if dst == lhs && dst != rhs => {
                    derived.sum[dst.0 as usize].then_some(dst)
                }
                _ => None,
            };
            inst.for_each_use(|v| {
                if sum == Some(v) {
                    return;
                }
                let (root, off) = derived.root[v.0 as usize];
                match mem {
                    None if keeps_hl_operand(inst, v) => {
                        family
                            .entry(root)
                            .or_default()
                            .push(WalkSite { bi, ii, off });
                    }
                    Some((base, disp)) if base == v && use_count(inst, v) == 1 => {
                        family.entry(root).or_default().push(WalkSite {
                            bi,
                            ii,
                            off: off + i32::from(disp),
                        });
                    }
                    _ => plain_use[root.0 as usize] = true,
                }
            });
        }
        bb.term
            .for_each_use(|v| plain_use[derived.root[v.0 as usize].0.0 as usize] = true);
    }
    family.retain(|p, sites| {
        !plain_use[p.0 as usize]
            && sites.iter().any(|s| s.off != 0)
            && !is_index_class(func.vregs[p.0 as usize].class)
            && !is_index_param(func, *p)
    });
    if family.is_empty() {
        return;
    }
    let ptr = collect_ptr_uses(func);
    let (_, defs) = compute_vreg_use_def_counts(func);
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let flags = FlagLiveness::build(func, &vcfg);
    let mut roots: Vec<_> = family.into_iter().collect();
    roots.sort_unstable_by_key(|(p, _)| *p);

    // (block, instruction) -> work, applied in one sweep at the end.
    let mut plans: Vec<WalkPlan> = Vec::new();
    for (p, sites) in roots {
        if defs[p.0 as usize] > 2 || copies_indexed_pointer(func, &ptr, p) {
            continue;
        }
        if let Some(plan) = plan_walk(func, &vcfg, &live, &flags, &derived, p, &sites) {
            plans.push(plan);
        }
    }
    apply_walks(func, &derived, plans);
}

/// `true` when `p` arrives in an index register, which the caller already paid for.
fn is_index_param(func: &VmirFunction, p: VReg) -> bool {
    func.entry_params
        .iter()
        .any(|&(v, loc)| v == p && matches!(loc, PhysLoc::Reg16(PhysReg16::IX | PhysReg16::IY)))
}

struct WalkPlan {
    root: VReg,
    start: (usize, usize),
    /// Cursor position before and at each access.
    steps: HashMap<(usize, usize), (i32, i32)>,
    /// Constant under the pointer that absorbs the offset of the first access.
    rebase: Option<((usize, usize), i16)>,
}

fn plan_walk(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    live: &VmirLiveness,
    flags: &FlagLiveness,
    derived: &DerivedPtrs,
    p: VReg,
    sites: &[WalkSite],
) -> Option<WalkPlan> {
    let in_family = |v: VReg| derived.root[v.0 as usize].0 == p;
    let family_live = |set: &BitSet| set.iter().any(|i| in_family(VReg(i as u32)));
    // A derived pointer must not outlive the value of `p` it was formed from.
    for (bi, bb) in func.blocks.iter().enumerate() {
        let mut defines = false;
        for inst in &bb.insts {
            inst.for_each_def(|d| defines |= d == p);
        }
        if defines && family_live(&live.live_in[bi]) {
            return None;
        }
    }
    let rpo_at = |b: usize| vcfg.rpo.iter().position(|&x| x == b);
    let start_bi = sites.iter().map(|s| s.bi).min_by_key(|&b| rpo_at(b))?;
    let start_ii = sites.iter().find(|s| s.bi == start_bi)?.ii;
    let entry_w = vcfg.block_weight(start_bi);
    let mut steps = HashMap::new();
    let (mut bytes, mut cycles, mut saved_cycles) = (0u64, 0u64, 40 * entry_w);
    let mut seen = 0usize;
    let first_off = sites.iter().find(|s| s.bi == start_bi)?.off;
    let rebase = (first_off != 0)
        .then(|| base_const_site(func, p))
        .flatten()
        .map(|at| (at, first_off as i16));
    let mut work = vec![(start_bi, if rebase.is_some() { first_off } else { 0 })];
    while let Some((bi, mut pos)) = work.pop() {
        let w = vcfg.block_weight(bi);
        let insts = &func.blocks[bi].insts;
        let first = if bi == start_bi { start_ii } else { 0 };
        let goes_on = family_live(&live.live_out[bi]);
        let here: Vec<&WalkSite> = sites.iter().filter(|s| s.bi == bi).collect();
        let last = match (goes_on, here.last()) {
            (true, _) => insts.len().checked_sub(1),
            (false, Some(s)) => Some(s.ii),
            (false, None) => None,
        };
        let mut far = false;
        for s in &here {
            if s.off != pos {
                let (b, t) = step_cost(s.off - pos);
                if b == 4 {
                    far = true;
                    if !flags.carry_dead_before(func, vcfg, bi, s.ii) {
                        return None;
                    }
                }
                bytes += b;
                cycles += t * w;
            }
            steps.insert((bi, s.ii), (pos, s.off));
            pos = s.off;
            saved_cycles += 12 * w;
            seen += 1;
        }
        if let Some(last) = last
            && first <= last
        {
            for (ii, inst) in insts.iter().enumerate().take(last + 1).skip(first) {
                if derived.defs.get(&(bi, ii)).is_some_and(|q| in_family(*q)) {
                    continue;
                }
                let access = steps.contains_key(&(bi, ii));
                let mut redefined = false;
                inst.for_each_def(|d| redefined |= in_family(d));
                if redefined || (!access && needs_hl(func, inst, p)) {
                    return None;
                }
            }
            let room = MAX_LIVE_BYTES - if far { 2 } else { 0 };
            let elsewhere = |v: VReg| in_family(v) || is_index_param(func, v);
            if max_live_bytes_beside(func, &live.live_out[bi], bi, first..=last, &elsewhere) > room
            {
                return None;
            }
        }
        if goes_on {
            for &si in &vcfg.succs[bi] {
                if !family_live(&live.live_in[si]) {
                    continue;
                }
                if vcfg.preds[si].len() != 1 {
                    return None;
                }
                work.push((si, pos));
            }
        }
    }
    // Each access saves two bytes and twelve T-states over its indexed form.
    if seen != sites.len() || bytes > 2 * sites.len() as u64 + 3 || cycles > saved_cycles {
        return None;
    }
    Some(WalkPlan {
        root: p,
        start: (start_bi, start_ii),
        steps,
        rebase,
    })
}

/// Finds the constant that `p` is formed from, `p = k` or `p = x + k`, when nothing else reads
/// it, so that `p` itself can start at another offset.
fn base_const_site(func: &VmirFunction, p: VReg) -> Option<(usize, usize)> {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let n = |v: VReg| (uses[v.0 as usize], defs[v.0 as usize]);
    let find_def = |v: VReg| {
        func.blocks.iter().enumerate().find_map(|(bi, bb)| {
            let ii = bb.insts.iter().rposition(|i| inst_defines_vreg(i, v))?;
            Some((bi, ii))
        })
    };
    let mut v = p;
    for _ in 0..4 {
        let (bi, ii) = find_def(v)?;
        let insts = &func.blocks[bi].insts;
        match insts[ii] {
            VmirInst::Const16 { .. } if n(v).1 == 1 => return Some((bi, ii)),
            VmirInst::Mov16 { src, .. } if n(v).1 == 1 && n(src).0 == 1 => v = src,
            VmirInst::Mov16 { src, .. }
                if n(v).1 == 1
                    && n(src).0 == 2
                    && matches!(find_def(src).map(|(b, i)| &func.blocks[b].insts[i]),
                        Some(VmirInst::Add16 { dst, lhs, .. }) if dst == lhs) =>
            {
                v = src;
            }
            VmirInst::Add16 { dst, lhs, rhs } => {
                let local = if dst == lhs {
                    n(v).1 == 2 && in_place_copy_is_local(&insts[..ii], dst)
                } else {
                    n(v).1 == 1
                };
                let ci = insts[..ii]
                    .iter()
                    .rposition(|i| matches!(i, VmirInst::Const16 { dst, .. } if *dst == rhs))?;
                return (local && n(rhs) == (1, 1)).then_some((bi, ci));
            }
            _ => return None,
        }
    }
    None
}

fn apply_walks(func: &mut VmirFunction, derived: &DerivedPtrs, plans: Vec<WalkPlan>) {
    if plans.is_empty() {
        return;
    }
    for ((bi, ii), d) in plans.iter().filter_map(|x| x.rebase) {
        if let VmirInst::Const16 { val, .. } = &mut func.blocks[bi].insts[ii] {
            *val = offset_sym(val, d);
        }
    }
    let walked: HashMap<VReg, VReg> = plans
        .iter()
        .map(|plan| (plan.root, func.new_vreg(RegClass::Hl16)))
        .collect();
    let starts: HashMap<(usize, usize), VReg> = plans.iter().map(|x| (x.start, x.root)).collect();
    let steps: HashMap<(usize, usize), (VReg, i32, i32)> = plans
        .iter()
        .flat_map(|x| x.steps.iter().map(|(&at, &(a, b))| (at, (x.root, a, b))))
        .collect();
    for bi in 0..func.blocks.len() {
        let old = std::mem::take(&mut func.blocks[bi].insts);
        let mut out = Vec::with_capacity(old.len() + 8);
        for (ii, mut inst) in old.into_iter().enumerate() {
            if let Some(q) = derived.defs.get(&(bi, ii))
                && walked.contains_key(&derived.root[q.0 as usize].0)
            {
                continue;
            }
            if let Some(&p) = starts.get(&(bi, ii)) {
                out.push(VmirInst::Mov16 {
                    dst: walked[&p],
                    src: p,
                });
            }
            if let Some(&(p, from, to)) = steps.get(&(bi, ii)) {
                let cur = walked[&p];
                let delta = to - from;
                if delta.abs() <= MAX_STEP {
                    for _ in 0..delta.abs() {
                        out.push(if delta > 0 {
                            VmirInst::Inc16 { dst: cur, src: cur }
                        } else {
                            VmirInst::Dec16 { dst: cur, src: cur }
                        });
                    }
                } else {
                    let k = func.new_vreg(RegClass::BcDe16);
                    out.push(VmirInst::Const16 {
                        dst: k,
                        val: SymExpr::Addr(delta as u16),
                    });
                    out.push(VmirInst::Add16 {
                        dst: cur,
                        lhs: cur,
                        rhs: k,
                    });
                }
                if let VmirInst::InlineAsm { uses, .. } = &mut inst {
                    for (v, loc) in uses {
                        if *loc == PhysLoc::Reg16(PhysReg16::HL) {
                            *v = cur;
                        }
                    }
                } else {
                    set_mem_base(&mut inst, cur, 0);
                }
            }
            out.push(inst);
        }
        func.blocks[bi].insts = out;
    }
}

/// Gives a computed address that is needed on both sides of a call the choice of an index
/// register. Joining two bytes only works in a plain pair, which the call usually clobbers.
pub(super) fn copy_joined_pointers_over_calls(func: &VmirFunction) -> Option<VmirFunction> {
    let (_, defs) = compute_vreg_use_def_counts(func);
    let ptr = collect_ptr_uses(func);
    let joined: HashSet<VReg> = func
        .blocks
        .iter()
        .flat_map(|bb| &bb.insts)
        .filter_map(|inst| match *inst {
            VmirInst::PairJoin { dst, .. } => Some(dst),
            _ => None,
        })
        .filter(|p| {
            let u = &ptr[p.0 as usize];
            defs[p.0 as usize] == 1 && !u.other && u.accesses > 1
        })
        .collect();
    if joined.is_empty() {
        return None;
    }
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let mut over_call: HashMap<VReg, VReg> = HashMap::new();
    for bi in 0..func.blocks.len() {
        let mut alive: HashSet<VReg> = joined
            .iter()
            .copied()
            .filter(|p| live.live_out[bi].contains(p.0 as usize))
            .collect();
        for ii in (0..func.blocks[bi].insts.len()).rev() {
            let inst = &func.blocks[bi].insts[ii];
            if let VmirInst::PairJoin { dst, .. } = inst {
                alive.remove(dst);
            }
            if matches!(inst, VmirInst::Call { .. } | VmirInst::CallInd { .. }) {
                for &p in &alive {
                    over_call.entry(p).or_insert(p);
                }
            }
            if let Some((base, _)) = mem_base(inst)
                && joined.contains(&base)
            {
                alive.insert(base);
            }
        }
    }
    if over_call.is_empty() {
        return None;
    }
    let mut func = func.clone();
    let mut pointers: Vec<VReg> = over_call.keys().copied().collect();
    pointers.sort_unstable();
    for p in pointers {
        over_call.insert(p, func.new_vreg(RegClass::Ptr16));
    }
    for bb in &mut func.blocks {
        for ii in (0..bb.insts.len()).rev() {
            rewrite_vreg_uses_in_inst(&mut bb.insts[ii], &over_call);
            if let VmirInst::PairJoin { dst: src, .. } = bb.insts[ii]
                && let Some(&dst) = over_call.get(&src)
            {
                bb.insts.insert(ii + 1, VmirInst::Mov16 { dst, src });
            }
        }
    }
    Some(func)
}

/// Reads a global through the pointer that dominated blocks hand to a call anyway:
/// `a = [g]; .. hl = g` in several arms becomes `hl = g; a = [hl]` once.
pub(super) fn share_static_pointer(func: &mut VmirFunction) {
    let (_, defs) = compute_vreg_use_def_counts(func);
    let mut consts: Vec<(usize, usize, VReg)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        for (ii, inst) in bb.insts.iter().enumerate() {
            if let VmirInst::Const16 { dst, val } = inst
                && defs[dst.0 as usize] == 1
                && !matches!(val, SymExpr::Addr(_))
                && bb.insts[ii + 1..].iter().any(|i| {
                    matches!(i, VmirInst::Call { args, .. } if args.iter().any(|(v, _)| v == dst))
                })
            {
                consts.push((bi, ii, *dst));
            }
        }
    }
    if consts.is_empty() {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let live = VmirLiveness::compute(func, &vcfg);
    let mut shared = vec![false; func.blocks.len()];
    for &bi in &vcfg.rpo {
        let Some((li, sym)) =
            func.blocks[bi]
                .insts
                .iter()
                .enumerate()
                .find_map(|(ii, i)| match i {
                    VmirInst::LoadMem8 { addr, .. } => Some((ii, addr.clone())),
                    _ => None,
                })
        else {
            continue;
        };
        let readers: Vec<(usize, usize, VReg)> = consts
            .iter()
            .filter(|&&(b, ii, _)| {
                b != bi
                    && !shared[b]
                    && dominates_bb(&vcfg, bi, b)
                    && matches!(&func.blocks[b].insts[ii],
                        VmirInst::Const16 { val, .. } if *val == sym)
            })
            .copied()
            .collect();
        if readers.is_empty() || !pointer_reaches(func, &vcfg, &live, (bi, li), &readers) {
            continue;
        }
        let ptr = func.new_vreg(RegClass::Ptr16);
        for &(b, ii, v) in &readers {
            shared[b] = true;
            func.blocks[b].insts[ii] = VmirInst::Mov16 { dst: v, src: ptr };
        }
        if let VmirInst::LoadMem8 { dst, .. } = func.blocks[bi].insts[li] {
            func.blocks[bi].insts[li] = VmirInst::LoadInd8 {
                dst,
                base: ptr,
                disp: 0,
            };
        }
        func.blocks[bi]
            .insts
            .insert(li, VmirInst::Const16 { dst: ptr, val: sym });
        return;
    }
}

/// `true` when a pointer formed at `from` can stay in `HL` up to every reader.
fn pointer_reaches(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    live: &VmirLiveness,
    from: (usize, usize),
    readers: &[(usize, usize, VReg)],
) -> bool {
    /// Other live bytes that still fit next to the pointer without spilling.
    const ROOM: u32 = 4;
    let none = VReg(u32::MAX);
    let free = |bi: usize, lo: usize, hi: usize| {
        let insts = &func.blocks[bi].insts;
        !insts[lo..hi].iter().any(|i| needs_hl(func, i, none))
            && (lo >= hi
                || max_live_bytes_beside(func, &live.live_out[bi], bi, lo..=hi - 1, &|v| {
                    is_index_param(func, v)
                }) <= ROOM)
    };
    let mut seen = vec![false; func.blocks.len()];
    let mut work: Vec<usize> = Vec::new();
    for &(b, ii, _) in readers {
        if !free(b, 0, ii) {
            return false;
        }
        work.extend(&vcfg.preds[b]);
    }
    while let Some(b) = work.pop() {
        if std::mem::replace(&mut seen[b], true) {
            continue;
        }
        let n = func.blocks[b].insts.len();
        if b == from.0 {
            if !free(b, from.1 + 1, n) {
                return false;
            }
            continue;
        }
        if !free(b, 0, n) {
            return false;
        }
        work.extend(&vcfg.preds[b]);
    }
    true
}
