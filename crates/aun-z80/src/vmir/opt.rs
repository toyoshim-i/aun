//! Pre-allocation, bank-agnostic local VMIR optimizations (Phase 5.1c).
//!
//! Runs on virtual-register [`VmirFunction`] *before* register allocation and lazy shadow-bank
//! mode switching (`Exx`/`ExAf` do not exist yet), so every transformation applies identically
//! to both Main-bank and Shadow-bank code with zero bank-switching complexity:
//!
//! 1. Single-use temporary `Mov8`/`Mov16` chain collapse (`a -> tmp -> dst` => `a -> dst`).
//! 2. Intra-block short-window redundant `LoadMem*`/`LoadFrame*` forwarding and dead local
//!    frame store elimination (strictly non-volatile, alias-safe).
//! 3. Consecutive static byte access `HL` pointer chaining (`ld hl, sym; ld r, (hl); inc hl; ...`,
//!    `ld (hl), imm`, `add a, (hl)`) gated on exact Z80 byte and T-state profitability so neither
//!    `OptGoal::Speed` nor `OptGoal::Size` ever regresses.

use super::*;
use std::collections::HashMap;

/// Runs pre-allocation local and loop-level optimizations on `func` in $O(N)$ / $O(N \log N)$ time.
pub fn optimize_vmir_pre_alloc(func: &mut VmirFunction, size_mode: bool) {
    if func.blocks.is_empty() {
        return;
    }
    fold_pair_join_split(func);
    collapse_local_single_use_moves(func);
    forward_local_mem_and_kill_dead_stores(func);
    collapse_local_single_use_moves(func);
    canonicalize_add16_const_rhs(func);
    hoist_loop_invariant_const16(func);
    chain_consecutive_static_byte_ops(func, size_mode);
}

/// Folds intra-block `PairJoin { dst: p, hi, lo }` followed (within `<= 4` insts, optionally via
/// a single-use `Mov16`) by `PairSplit { hi: h2, lo: l2, src: p }` into direct `Mov8` copies.
fn fold_pair_join_split(func: &mut VmirFunction) {
    const MAX_DIST: usize = 4;
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| defs[v.0 as usize] == 1 && uses[v.0 as usize] == 1;
    for bb in &mut func.blocks {
        let n = bb.insts.len();
        if n < 2 {
            continue;
        }
        let mut origins: HashMap<VReg, (VReg, VReg, usize, Vec<usize>)> = HashMap::new();
        let mut dead = vec![false; n];
        let mut repl: HashMap<usize, Vec<VmirInst>> = HashMap::new();
        let mut in_volatile = 0usize;
        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile += 1;
                    origins.clear();
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    origins.clear();
                    continue;
                }
                _ if in_volatile > 0 => continue,
                _ => {}
            }
            if let VmirInst::PairSplit {
                hi: h2,
                lo: l2,
                src,
            } = *inst
                && h2 != l2
                && let Some((hi, lo, start_ii, kills)) = origins.get(&src).cloned()
                && ii - start_ii <= MAX_DIST
                && (h2 != lo || l2 != hi)
            {
                let order = if h2 != lo {
                    [(h2, hi), (l2, lo)]
                } else {
                    [(l2, lo), (h2, hi)]
                };
                let seq = order
                    .into_iter()
                    .filter(|(d, s)| d != s)
                    .map(|(dst, src)| VmirInst::Mov8 { dst, src })
                    .collect();
                for ki in kills {
                    dead[ki] = true;
                }
                repl.insert(ii, seq);
            }
            inst.for_each_def(|d| {
                origins.retain(|&k, (h, l, _, _)| k != d && *h != d && *l != d);
            });
            match *inst {
                VmirInst::PairJoin { dst, hi, lo } => {
                    let kills = if single(dst) { vec![ii] } else { Vec::new() };
                    origins.insert(dst, (hi, lo, ii, kills));
                }
                VmirInst::Mov16 { dst, src } if dst != src => {
                    if let Some((hi, lo, start_ii, mut kills)) = origins.get(&src).cloned()
                        && ii - start_ii <= MAX_DIST
                    {
                        if single(dst) {
                            kills.push(ii);
                        } else {
                            kills.clear();
                        }
                        origins.insert(dst, (hi, lo, start_ii, kills));
                    }
                }
                _ => {}
            }
        }
        if !repl.is_empty() {
            let old = std::mem::take(&mut bb.insts);
            let mut next = Vec::with_capacity(old.len());
            for (ii, inst) in old.into_iter().enumerate() {
                if dead[ii] {
                    continue;
                }
                if let Some(seq) = repl.remove(&ii) {
                    next.extend(seq);
                } else {
                    next.push(inst);
                }
            }
            bb.insts = next;
        }
    }
}

fn compute_vreg_use_def_counts(func: &VmirFunction) -> (Vec<u32>, Vec<u32>) {
    let nv = func.vregs.len();
    let mut uses = vec![0u32; nv];
    let mut defs = vec![0u32; nv];
    for &(v, _) in &func.entry_params {
        if let Some(c) = defs.get_mut(v.0 as usize) {
            *c = c.saturating_add(1);
        }
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            inst.for_each_use(|v| {
                if let Some(c) = uses.get_mut(v.0 as usize) {
                    *c = c.saturating_add(1);
                }
            });
            inst.for_each_def(|v| {
                if let Some(c) = defs.get_mut(v.0 as usize) {
                    *c = c.saturating_add(1);
                }
            });
        }
        bb.term.for_each_use(|v| {
            if let Some(c) = uses.get_mut(v.0 as usize) {
                *c = c.saturating_add(1);
            }
        });
        bb.term.for_each_def(|v| {
            if let Some(c) = defs.get_mut(v.0 as usize) {
                *c = c.saturating_add(1);
            }
        });
    }
    (uses, defs)
}

fn frame_store_info(inst: &VmirInst) -> Option<(bool, FrameSlotId, i16, VReg)> {
    match *inst {
        VmirInst::StoreFrame8 { slot, offset, src } => Some((false, slot, offset, src)),
        VmirInst::StoreFrame16 { slot, offset, src } => Some((true, slot, offset, src)),
        _ => None,
    }
}

fn frame_load_info(inst: &VmirInst) -> Option<(bool, FrameSlotId, i16, VReg)> {
    match *inst {
        VmirInst::LoadFrame8 { dst, slot, offset } => Some((false, slot, offset, dst)),
        VmirInst::LoadFrame16 { dst, slot, offset } => Some((true, slot, offset, dst)),
        _ => None,
    }
}

fn mov_info(inst: &VmirInst) -> Option<(bool, VReg, VReg)> {
    match *inst {
        VmirInst::Mov8 { dst, src } => Some((false, dst, src)),
        VmirInst::Mov16 { dst, src } => Some((true, dst, src)),
        _ => None,
    }
}

fn make_frame_store(w16: bool, slot: FrameSlotId, offset: i16, src: VReg) -> VmirInst {
    if w16 {
        VmirInst::StoreFrame16 { slot, offset, src }
    } else {
        VmirInst::StoreFrame8 { slot, offset, src }
    }
}

fn make_mov(w16: bool, dst: VReg, src: VReg) -> VmirInst {
    if w16 {
        VmirInst::Mov16 { dst, src }
    } else {
        VmirInst::Mov8 { dst, src }
    }
}

/// Collapses adjacent single-use copy chains, redundant ping-pong copies (`Mov(r2,r1); Mov(r1,r2)`),
/// single-use `Mov; StoreFrame`, and single-load `StoreFrame(s1,x); LoadFrame(y,s1); StoreFrame(s2,y)`.
fn collapse_local_single_use_moves(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let single = |v: VReg| uses[v.0 as usize] == 1 && defs[v.0 as usize] == 1;
    let mut slot_reads = vec![0u32; func.frame_slots.len()];
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let VmirInst::LoadFrame8 { slot, .. }
            | VmirInst::LoadFrame16 { slot, .. }
            | VmirInst::FrameAddr { slot, .. } = *inst
                && let Some(c) = slot_reads.get_mut(slot.0 as usize)
            {
                *c = c.saturating_add(1);
            }
        }
    }
    let single_read_slot = |slot: FrameSlotId| {
        !func
            .frame_slots
            .get(slot.0 as usize)
            .is_none_or(|s| s.addr_taken)
            && slot_reads.get(slot.0 as usize).copied() == Some(1)
    };
    let is_acc = |v: VReg| {
        matches!(
            func.vregs[v.0 as usize].class,
            RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
        )
    };

    for bb in &mut func.blocks {
        if bb.insts.is_empty() {
            continue;
        }
        let mut out = Vec::with_capacity(bb.insts.len());
        let (mut in_vol, mut i) = (0usize, 0usize);
        while i < bb.insts.len() {
            match bb.insts[i] {
                VmirInst::VolatileBegin => {
                    in_vol += 1;
                    out.push(bb.insts[i].clone());
                    i += 1;
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_vol = in_vol.saturating_sub(1);
                    out.push(bb.insts[i].clone());
                    i += 1;
                    continue;
                }
                _ if in_vol > 0 => {
                    out.push(bb.insts[i].clone());
                    i += 1;
                    continue;
                }
                _ if mov_info(&bb.insts[i]).is_some_and(|(_, d, s)| d == s) => {
                    i += 1;
                    continue;
                }
                _ => {}
            }
            if i + 2 < bb.insts.len()
                && let (Some((w1, s1, o1, x)), Some((w2, s1b, o1b, y)), Some((w3, s2, o2, y2))) = (
                    frame_store_info(&bb.insts[i]),
                    frame_load_info(&bb.insts[i + 1]),
                    frame_store_info(&bb.insts[i + 2]),
                )
                && w1 == w2
                && w2 == w3
                && s1 == s1b
                && o1 == o1b
                && y == y2
                && single(y)
                && single_read_slot(s1)
            {
                out.push(make_frame_store(w1, s2, o2, x));
                i += 3;
                continue;
            }
            if i + 1 < bb.insts.len() {
                if let (Some((w1, r2, r1)), Some((w2, r1b, r2b))) =
                    (mov_info(&bb.insts[i]), mov_info(&bb.insts[i + 1]))
                    && w1 == w2
                {
                    if r1 == r1b && r2 == r2b {
                        if !single(r2) {
                            out.push(bb.insts[i].clone());
                        }
                        i += 2;
                        continue;
                    }
                    let any_cls = if w1 { RegClass::Any16 } else { RegClass::Any8 };
                    if r2 == r2b
                        && r2 != r1
                        && r2 != r1b
                        && single(r2)
                        && func.vregs[r2.0 as usize].class == any_cls
                    {
                        out.push(make_mov(w1, r1b, r1));
                        i += 2;
                        continue;
                    }
                }
                if let (VmirInst::Const16 { dst: mid, val }, VmirInst::Mov16 { dst, src: mid2 }) =
                    (&bb.insts[i], &bb.insts[i + 1])
                    && mid == mid2
                    && mid != dst
                    && single(*mid)
                {
                    out.push(VmirInst::Const16 {
                        dst: *dst,
                        val: val.clone(),
                    });
                    i += 2;
                    continue;
                }
                if let (Some((wm, mid, src)), Some((ws, slot, offset, mid2))) =
                    (mov_info(&bb.insts[i]), frame_store_info(&bb.insts[i + 1]))
                    && wm == ws
                    && mid == mid2
                    && single(mid)
                    && (wm || is_acc(src))
                {
                    out.push(make_frame_store(ws, slot, offset, src));
                    i += 2;
                    continue;
                }
            }
            out.push(bb.insts[i].clone());
            i += 1;
        }
        bb.insts = out;
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum MemKey {
    Sym8(SymExpr),
    Sym16(SymExpr),
    Frame8(FrameSlotId, i16),
    Frame16(FrameSlotId, i16),
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum SymBase {
    Sym(String),
    Abs,
}

fn split_sym_expr(expr: &SymExpr) -> (SymBase, i32) {
    match expr {
        SymExpr::Sym(s) => (SymBase::Sym(s.clone()), 0),
        SymExpr::SymOffset(s, off) => (SymBase::Sym(s.clone()), i32::from(*off)),
        SymExpr::Addr(a) => (SymBase::Abs, i32::from(*a)),
    }
}

fn sym_ranges_may_overlap(a: &SymExpr, aw: i32, b: &SymExpr, bw: i32) -> bool {
    let (ba, oa) = split_sym_expr(a);
    let (bb, ob) = split_sym_expr(b);
    match (&ba, &bb) {
        (SymBase::Sym(sa), SymBase::Sym(sb)) => {
            if sa != sb {
                // Distinct Aun global / callee-param symbols (`__aun_vmir_g*` / `__aun_vmir_p*`)
                // are disjoint; conservatively treat unknown external symbol names as possibly
                // aliasing only if one lacks the synthetic prefix.
                let a_synth = sa.starts_with("__aun_vmir_");
                let b_synth = sb.starts_with("__aun_vmir_");
                if a_synth && b_synth {
                    return false;
                }
                return true;
            }
            oa < ob + bw && ob < oa + aw
        }
        (SymBase::Abs, SymBase::Abs) => oa < ob + bw && ob < oa + aw,
        _ => true,
    }
}

/// Forwards short-window (`<= 4` insts) intra-block store-to-load / duplicate loads and removes
/// overwritten unread stores to non-escaped local frame slots.
fn forward_local_mem_and_kill_dead_stores(func: &mut VmirFunction) {
    const MAX_FWD_DIST: usize = 4;

    let slot_addr_taken: Vec<bool> = func.frame_slots.iter().map(|s| s.addr_taken).collect();
    let is_slot_escaped =
        |sid: FrameSlotId| -> bool { slot_addr_taken.get(sid.0 as usize).copied().unwrap_or(true) };

    for bb in &mut func.blocks {
        let mut known: HashMap<MemKey, (VReg, usize)> = HashMap::new();
        let mut last_frame_store: HashMap<(FrameSlotId, i16, u8), usize> = HashMap::new();
        let mut dead_indices: Vec<usize> = Vec::new();
        let mut rewrites: Vec<(usize, VmirInst)> = Vec::new();
        let mut in_volatile = 0usize;

        for (ii, inst) in bb.insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    known.clear();
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    known.clear();
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                    continue;
                }
                _ => {}
            }
            if in_volatile > 0 {
                match inst {
                    VmirInst::LoadFrame8 { slot, .. }
                    | VmirInst::LoadFrame16 { slot, .. }
                    | VmirInst::StoreFrame8 { slot, .. }
                    | VmirInst::StoreFrame16 { slot, .. } => {
                        last_frame_store.retain(|&(s, _, _), _| s != *slot);
                    }
                    _ => {}
                }
                continue;
            }
            // 1. Check forwarding opportunities before invalidation/def updates.
            match inst {
                VmirInst::LoadMem8 { dst, addr } => {
                    if let Some(&(src, pos)) = known.get(&MemKey::Sym8(addr.clone()))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov8 { dst: *dst, src }));
                    }
                }
                VmirInst::LoadMem16 { dst, addr } => {
                    if let Some(&(src, pos)) = known.get(&MemKey::Sym16(addr.clone()))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov16 { dst: *dst, src }));
                    }
                }
                VmirInst::LoadFrame8 { dst, slot, offset } => {
                    last_frame_store.retain(|&(s, _, _), _| s != *slot);
                    if let Some(&(src, pos)) = known.get(&MemKey::Frame8(*slot, *offset))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov8 { dst: *dst, src }));
                    }
                }
                VmirInst::LoadFrame16 { dst, slot, offset } => {
                    last_frame_store.retain(|&(s, _, _), _| s != *slot);
                    if let Some(&(src, pos)) = known.get(&MemKey::Frame16(*slot, *offset))
                        && ii.saturating_sub(pos) <= MAX_FWD_DIST
                    {
                        rewrites.push((ii, VmirInst::Mov16 { dst: *dst, src }));
                    }
                }
                _ => {}
            }

            // 2. Any VReg defined by `inst` invalidates cached entries holding that VReg.
            inst.for_each_def(|d| {
                known.retain(|_, (v, _)| *v != d);
            });

            // 3. Update memory alias state and dead-store tracker.
            match inst {
                VmirInst::LoadMem8 { dst, addr } => {
                    known.insert(MemKey::Sym8(addr.clone()), (*dst, ii));
                }
                VmirInst::LoadMem16 { dst, addr } => {
                    known.insert(MemKey::Sym16(addr.clone()), (*dst, ii));
                }
                VmirInst::LoadFrame8 { dst, slot, offset } => {
                    known.insert(MemKey::Frame8(*slot, *offset), (*dst, ii));
                }
                VmirInst::LoadFrame16 { dst, slot, offset } => {
                    known.insert(MemKey::Frame16(*slot, *offset), (*dst, ii));
                }
                VmirInst::StoreMem8 { addr, src } => {
                    known.retain(|k, _| match k {
                        MemKey::Sym8(a) => !sym_ranges_may_overlap(addr, 1, a, 1),
                        MemKey::Sym16(a) => !sym_ranges_may_overlap(addr, 1, a, 2),
                        MemKey::Frame8(_, _) | MemKey::Frame16(_, _) => true,
                    });
                    known.insert(MemKey::Sym8(addr.clone()), (*src, ii));
                }
                VmirInst::StoreMem16 { addr, src } => {
                    known.retain(|k, _| match k {
                        MemKey::Sym8(a) => !sym_ranges_may_overlap(addr, 2, a, 1),
                        MemKey::Sym16(a) => !sym_ranges_may_overlap(addr, 2, a, 2),
                        MemKey::Frame8(_, _) | MemKey::Frame16(_, _) => true,
                    });
                    known.insert(MemKey::Sym16(addr.clone()), (*src, ii));
                }
                VmirInst::StoreFrame8 { slot, offset, src } => {
                    if !is_slot_escaped(*slot) {
                        if let Some(prev) = last_frame_store.insert((*slot, *offset, 1), ii) {
                            dead_indices.push(prev);
                        }
                        last_frame_store.retain(|&(s, o, w), _| {
                            s != *slot
                                || (w == 1 && o == *offset)
                                || (o + i16::from(w) <= *offset)
                                || (*offset < o)
                        });
                    }
                    known.retain(|k, _| match k {
                        MemKey::Frame8(s, o) => *s != *slot || *o != *offset,
                        MemKey::Frame16(s, o) => *s != *slot || (*o + 2 <= *offset || *offset < *o),
                        _ => true,
                    });
                    known.insert(MemKey::Frame8(*slot, *offset), (*src, ii));
                }
                VmirInst::StoreFrame16 { slot, offset, src } => {
                    if !is_slot_escaped(*slot) {
                        if let Some(prev) = last_frame_store.insert((*slot, *offset, 2), ii) {
                            dead_indices.push(prev);
                        }
                        last_frame_store.retain(|&(s, o, w), _| {
                            s != *slot
                                || (w == 2 && o == *offset)
                                || (o + i16::from(w) <= *offset)
                                || (*offset + 2 <= o)
                        });
                    }
                    known.retain(|k, _| match k {
                        MemKey::Frame8(s, o) => *s != *slot || (*o < *offset || *offset + 2 <= *o),
                        MemKey::Frame16(s, o) => {
                            *s != *slot || (*o + 2 <= *offset || *offset + 2 <= *o)
                        }
                        _ => true,
                    });
                    known.insert(MemKey::Frame16(*slot, *offset), (*src, ii));
                }
                VmirInst::StoreInd8 { .. } | VmirInst::StoreInd16 { .. } => {
                    known.retain(|k, _| match k {
                        MemKey::Frame8(s, _) | MemKey::Frame16(s, _) => !is_slot_escaped(*s),
                        MemKey::Sym8(_) | MemKey::Sym16(_) => false,
                    });
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                }
                VmirInst::LoadInd8 { .. } | VmirInst::LoadInd16 { .. } => {
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                }
                VmirInst::Call { .. }
                | VmirInst::CallInd { .. }
                | VmirInst::InlineAsm { .. }
                | VmirInst::Ldi
                | VmirInst::Ldir
                | VmirInst::PortIn { .. }
                | VmirInst::PortOut { .. }
                | VmirInst::PortInReg { .. }
                | VmirInst::PortOutReg { .. }
                | VmirInst::Di
                | VmirInst::Ei => {
                    known.retain(|k, _| match k {
                        MemKey::Frame8(s, _) | MemKey::Frame16(s, _) => !is_slot_escaped(*s),
                        MemKey::Sym8(_) | MemKey::Sym16(_) => false,
                    });
                    last_frame_store.retain(|&(s, _, _), _| !is_slot_escaped(s));
                }
                _ => {}
            }
        }

        for (idx, repl) in rewrites {
            bb.insts[idx] = repl;
        }
        if !dead_indices.is_empty() {
            dead_indices.sort_unstable();
            dead_indices.dedup();
            let mut keep = vec![true; bb.insts.len()];
            for di in dead_indices {
                keep[di] = false;
            }
            let mut idx = 0usize;
            bb.insts.retain(|_| {
                let k = keep[idx];
                idx += 1;
                k
            });
        }
    }
}

#[derive(Debug, Clone)]
enum Const16Def {
    Const(SymExpr),
    Frame(FrameSlotId, i16),
}

fn inst_touches_vreg(inst: &VmirInst, target: VReg) -> bool {
    let mut hit = false;
    inst.for_each_use(|v| {
        if v == target {
            hit = true;
        }
    });
    inst.for_each_def(|v| {
        if v == target {
            hit = true;
        }
    });
    hit
}

fn inst_defines_vreg(inst: &VmirInst, target: VReg) -> bool {
    let mut hit = false;
    inst.for_each_def(|v| {
        if v == target {
            hit = true;
        }
    });
    hit
}

/// Canonicalizes commutative `Add16(const16, var)` -> `Add16(var, const16)` when `const16` is a
/// local single-use `Const16`/`FrameAddr` and `var` is dead after the add (or prefers `HL`/`IX`/`IY`
/// over `BC`/`DE`). Putting the immediate on `rhs` (`BcDe16`) keeps `var` in `HL` without a
/// `Mov16` or artificial `IX` spill (e.g. `0xC000 + row_init` and `TABLE + (idx << k)`).
fn canonicalize_add16_const_rhs(func: &mut VmirFunction) {
    use super::liveness::{VmirCfg, VmirLiveness};

    let (uses, defs) = compute_vreg_use_def_counts(func);
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);

    let nv = func.vregs.len();
    let mut prefers_bcde = vec![false; nv];
    for &(v, loc) in &func.entry_params {
        if matches!(
            loc,
            PhysLoc::Reg16(PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt)
        ) {
            prefers_bcde[v.0 as usize] = true;
        }
    }
    for (vi, info) in func.vregs.iter().enumerate() {
        if matches!(
            info.hint,
            Some(PhysLoc::Reg16(
                PhysReg16::BC | PhysReg16::DE | PhysReg16::BCAlt | PhysReg16::DEAlt
            ))
        ) {
            prefers_bcde[vi] = true;
        }
    }

    let nb = func.blocks.len();
    for bi in 0..nb {
        let n = func.blocks[bi].insts.len();
        if n < 2 {
            continue;
        }
        // Compute exact live-after sets for each instruction in block `bi`.
        let mut live_after = Vec::with_capacity(n);
        let mut live = liveness.live_out[bi].clone();
        func.blocks[bi].term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        func.blocks[bi].term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for inst in func.blocks[bi].insts.iter().rev() {
            live_after.push(live.clone());
            inst.for_each_def(|v| {
                live.remove(v.0 as usize);
            });
            inst.for_each_use(|v| {
                live.insert(v.0 as usize);
            });
        }
        live_after.reverse();

        let mut deleted = vec![false; n];
        let mut replacements: HashMap<usize, Vec<VmirInst>> = HashMap::new();
        let mut in_volatile = 0usize;

        for (ii, live_after_ii) in live_after.iter().enumerate() {
            match func.blocks[bi].insts[ii] {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    continue;
                }
                _ if in_volatile > 0 => continue,
                _ => {}
            }
            let VmirInst::Add16 { dst, lhs, rhs } = func.blocks[bi].insts[ii] else {
                continue;
            };
            if lhs == rhs {
                continue;
            }
            // Look back up to 6 instructions in the same block for the single-use const definition of `lhs`.
            let win_start = ii.saturating_sub(6);
            let mut lhs_def_idx: Option<usize> = None;
            let mut lhs_const: Option<Const16Def> = None;
            let mut lhs_extra_del: Option<usize> = None;
            let mut scan_ok = true;
            for j in (win_start..ii).rev() {
                if deleted[j] {
                    continue;
                }
                let inst_j = &func.blocks[bi].insts[j];
                if matches!(inst_j, VmirInst::VolatileBegin | VmirInst::VolatileEnd) {
                    scan_ok = false;
                    break;
                }
                if inst_touches_vreg(inst_j, lhs) {
                    match inst_j {
                        VmirInst::Const16 { dst: d, val } if *d == lhs => {
                            if dst == lhs
                                || (defs[lhs.0 as usize] == 1 && uses[lhs.0 as usize] == 1)
                            {
                                lhs_def_idx = Some(j);
                                lhs_const = Some(Const16Def::Const(val.clone()));
                            }
                        }
                        VmirInst::FrameAddr {
                            dst: d,
                            slot,
                            offset,
                        } if *d == lhs => {
                            if dst == lhs
                                || (defs[lhs.0 as usize] == 1 && uses[lhs.0 as usize] == 1)
                            {
                                lhs_def_idx = Some(j);
                                lhs_const = Some(Const16Def::Frame(*slot, *offset));
                            }
                        }
                        VmirInst::Mov16 { dst: d, src: c }
                            if *d == lhs
                                && *c != lhs
                                && (dst == lhs
                                    || (defs[lhs.0 as usize] == 1
                                        && uses[lhs.0 as usize] == 1))
                                && defs[c.0 as usize] == 1
                                && uses[c.0 as usize] == 1 =>
                        {
                            // Check if `c` was defined by `Const16`/`FrameAddr` right before `j`.
                            for k in (win_start..j).rev() {
                                if deleted[k] {
                                    continue;
                                }
                                let inst_k = &func.blocks[bi].insts[k];
                                if matches!(inst_k, VmirInst::VolatileBegin | VmirInst::VolatileEnd)
                                {
                                    break;
                                }
                                if inst_touches_vreg(inst_k, *c) {
                                    match inst_k {
                                        VmirInst::Const16 { dst: cd, val } if cd == c => {
                                            lhs_def_idx = Some(j);
                                            lhs_extra_del = Some(k);
                                            lhs_const = Some(Const16Def::Const(val.clone()));
                                        }
                                        VmirInst::FrameAddr {
                                            dst: cd,
                                            slot,
                                            offset,
                                        } if cd == c => {
                                            lhs_def_idx = Some(j);
                                            lhs_extra_del = Some(k);
                                            lhs_const = Some(Const16Def::Frame(*slot, *offset));
                                        }
                                        _ => {}
                                    }
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                    break;
                }
            }
            let find_mov16 = |target: VReg, skip_a: Option<usize>, skip_b: Option<usize>| {
                for j in (win_start..ii).rev() {
                    if deleted[j] || skip_a == Some(j) || skip_b == Some(j) {
                        continue;
                    }
                    let ij = &func.blocks[bi].insts[j];
                    if matches!(ij, VmirInst::VolatileBegin | VmirInst::VolatileEnd) {
                        break;
                    }
                    if inst_touches_vreg(ij, target) {
                        if let VmirInst::Mov16 { dst: d, src } = *ij
                            && d == target
                            && src != target
                            && !func.blocks[bi].insts[(j + 1)..ii]
                                .iter()
                                .any(|ins| inst_defines_vreg(ins, src))
                        {
                            return Some((j, src));
                        }
                        break;
                    }
                }
                None
            };
            let (Some(def_i), Some(cdef)) = (lhs_def_idx, lhs_const) else {
                // Also commute `Add16 { dst, lhs, rhs }` when `rhs` copies from a dead
                // `HL`-producing op (`Add16`/`AdcHl`/`SbcHl`/`Call(HL)`) right before the add
                // and `lhs` copies from a non-`HL` value compatible with `BcDe16`.
                let last_def_is_hl = |upto: usize, v: VReg| {
                    for k in (win_start..upto).rev() {
                        if deleted[k] {
                            continue;
                        }
                        let ik = &func.blocks[bi].insts[k];
                        if matches!(ik, VmirInst::VolatileBegin | VmirInst::VolatileEnd) {
                            break;
                        }
                        if inst_defines_vreg(ik, v) {
                            return match ik {
                                VmirInst::Add16 { dst: d, .. }
                                | VmirInst::AdcHl { dst: d, .. }
                                | VmirInst::SbcHl { dst: d, .. } => *d == v,
                                VmirInst::Call { rets, .. } | VmirInst::CallInd { rets, .. } => {
                                    rets.iter().any(|&(rv, loc)| {
                                        rv == v && loc == PhysLoc::Reg16(PhysReg16::HL)
                                    })
                                }
                                _ => false,
                            };
                        }
                    }
                    false
                };
                if scan_ok
                    && (dst == lhs || (defs[lhs.0 as usize] == 1 && uses[lhs.0 as usize] == 1))
                    && defs[rhs.0 as usize] == 1
                    && uses[rhs.0 as usize] == 1
                    && func.vregs[lhs.0 as usize]
                        .class
                        .intersect(RegClass::Ptr16)
                        .is_some()
                    && let (Some((jl, lhs_orig)), Some((jr, t))) =
                        (find_mov16(lhs, None, None), find_mov16(rhs, None, None))
                    && jl != jr
                    && lhs_orig != t
                    && lhs_orig != lhs
                    && t != lhs
                    && !live_after_ii.contains(t.0 as usize)
                    && !prefers_bcde[t.0 as usize]
                    && func.vregs[t.0 as usize]
                        .class
                        .intersect(RegClass::Ptr16)
                        .is_some()
                    && func.vregs[lhs_orig.0 as usize]
                        .class
                        .intersect(RegClass::BcDe16)
                        .is_some()
                    && last_def_is_hl(jr, t)
                    && !last_def_is_hl(jl, lhs_orig)
                {
                    deleted[jl] = true;
                    deleted[jr] = true;
                    let new_rhs = func.new_vreg(RegClass::BcDe16);
                    replacements.insert(
                        ii,
                        vec![
                            VmirInst::Mov16 { dst: lhs, src: t },
                            VmirInst::Mov16 {
                                dst: new_rhs,
                                src: lhs_orig,
                            },
                            VmirInst::Add16 {
                                dst,
                                lhs,
                                rhs: new_rhs,
                            },
                        ],
                    );
                }
                continue;
            };
            if !scan_ok {
                continue;
            }
            // If `rhs` was moved from `var` via a single-use `Mov16`, look through it.
            let (rhs_mov_idx, var) = if defs[rhs.0 as usize] == 1
                && uses[rhs.0 as usize] == 1
                && let Some((j, src)) = find_mov16(rhs, Some(def_i), lhs_extra_del)
            {
                (Some(j), src)
            } else {
                (None, rhs)
            };
            if var == lhs {
                continue;
            }
            // Do not commute if `var` is itself a constant/address, cannot live in `Ptr16`,
            // prefers `BC`/`DE`, or stays live after `Add16` (where `ld hl, const; add hl, de`
            // preserves `var` in `DE`/`BC` with zero copy).
            if liveness.is_rematerializable(var).is_some() {
                continue;
            }
            if func.vregs[var.0 as usize]
                .class
                .intersect(RegClass::Ptr16)
                .is_none()
                || func.vregs[lhs.0 as usize]
                    .class
                    .intersect(RegClass::Ptr16)
                    .is_none()
            {
                continue;
            }
            if prefers_bcde[var.0 as usize] {
                continue;
            }
            if live_after_ii.contains(var.0 as usize) {
                continue;
            }

            deleted[def_i] = true;
            if let Some(k) = lhs_extra_del {
                deleted[k] = true;
            }
            if let Some(rm) = rhs_mov_idx {
                deleted[rm] = true;
            }
            let new_rhs = func.new_vreg(RegClass::BcDe16);
            let mat_const = match cdef {
                Const16Def::Const(val) => VmirInst::Const16 { dst: new_rhs, val },
                Const16Def::Frame(slot, offset) => VmirInst::FrameAddr {
                    dst: new_rhs,
                    slot,
                    offset,
                },
            };
            replacements.insert(
                ii,
                vec![
                    VmirInst::Mov16 { dst: lhs, src: var },
                    mat_const,
                    VmirInst::Add16 {
                        dst,
                        lhs,
                        rhs: new_rhs,
                    },
                ],
            );
        }

        if !replacements.is_empty() {
            let old = std::mem::take(&mut func.blocks[bi].insts);
            let mut next = Vec::with_capacity(old.len() + replacements.len() * 2);
            for (ii, inst) in old.into_iter().enumerate() {
                if deleted[ii] {
                    continue;
                }
                if let Some(repl) = replacements.remove(&ii) {
                    next.extend(repl);
                } else {
                    next.push(inst);
                }
            }
            func.blocks[bi].insts = next;
        }
    }
}

fn rewrite_vreg_uses_in_inst(inst: &mut VmirInst, repl: &HashMap<VReg, VReg>) {
    let ru = |v: &mut VReg| {
        if let Some(&t) = repl.get(v) {
            *v = t;
        }
    };
    let rop = |op: &mut VOp8| match op {
        VOp8::VReg(v) => ru(v),
        VOp8::Ind { base, .. } => ru(base),
        VOp8::Imm(_) => {}
    };
    match inst {
        VmirInst::Mov8 { src, .. }
        | VmirInst::Mov16 { src, .. }
        | VmirInst::StoreFrame8 { src, .. }
        | VmirInst::StoreFrame16 { src, .. }
        | VmirInst::StoreMem8 { src, .. }
        | VmirInst::StoreMem16 { src, .. }
        | VmirInst::Inc8 { src, .. }
        | VmirInst::Dec8 { src, .. }
        | VmirInst::Inc16 { src, .. }
        | VmirInst::Dec16 { src, .. }
        | VmirInst::Shift8 { src, .. }
        | VmirInst::Set { src, .. }
        | VmirInst::Res { src, .. }
        | VmirInst::Neg { src, .. }
        | VmirInst::Cpl { src, .. }
        | VmirInst::Rlca { src, .. }
        | VmirInst::Rrca { src, .. }
        | VmirInst::Rla { src, .. }
        | VmirInst::Rra { src, .. }
        | VmirInst::PairSplit { src, .. }
        | VmirInst::Push16(src)
        | VmirInst::PushByte8(src)
        | VmirInst::PortOut { src, .. } => ru(src),
        VmirInst::PortInReg { port, .. } => ru(port),
        VmirInst::PortOutReg { port, src } => {
            ru(port);
            ru(src);
        }
        VmirInst::LoadInd8 { base, .. } | VmirInst::LoadInd16 { base, .. } => ru(base),
        VmirInst::StoreInd8 { base, src, .. } => {
            ru(base);
            rop(src);
        }
        VmirInst::StoreInd16 { base, src, .. } => {
            ru(base);
            ru(src);
        }
        VmirInst::Alu8 { lhs, rhs, .. } => {
            ru(lhs);
            rop(rhs);
        }
        VmirInst::Add16 { lhs, rhs, .. }
        | VmirInst::AdcHl { lhs, rhs, .. }
        | VmirInst::SbcHl { lhs, rhs, .. } => {
            ru(lhs);
            ru(rhs);
        }
        VmirInst::Bit { target, .. } => rop(target),
        VmirInst::PairJoin { hi, lo, .. } => {
            ru(hi);
            ru(lo);
        }
        VmirInst::Call { args, .. } => {
            for (v, _) in args.iter_mut() {
                ru(v);
            }
        }
        VmirInst::CallInd { target, args, .. } => {
            ru(target);
            for (v, _) in args.iter_mut() {
                ru(v);
            }
        }
        VmirInst::InlineAsm { uses, .. } => {
            for (v, _) in uses.iter_mut() {
                ru(v);
            }
        }
        _ => {}
    }
}

/// Hoists loop-invariant single-def `Const16` values (especially `Add16`/`AdcHl`/`SbcHl` strides
/// and non-mutated indirect base addresses) out of call-free innermost natural loops into a
/// preheader whenever Z80 GPR/index register pressure permits, deduplicating identical constants.
fn hoist_loop_invariant_const16(func: &mut VmirFunction) {
    use super::liveness::{VmirCfg, VmirLiveness};
    use std::cmp::Reverse;
    use std::collections::{BTreeMap, VecDeque};

    let nb = func.blocks.len();
    if nb < 2 {
        return;
    }
    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);
    let (uses, defs) = compute_vreg_use_def_counts(func);

    let dominates = |h: usize, mut u: usize| -> bool {
        if vcfg.idom[u].is_none() || vcfg.idom[h].is_none() {
            return false;
        }
        loop {
            if u == h {
                return true;
            }
            let p = vcfg.idom[u].unwrap();
            if p == u {
                return false;
            }
            u = p;
        }
    };

    let mut header_latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in &vcfg.rpo {
        for &h in &vcfg.succs[u] {
            if dominates(h, u) {
                header_latches.entry(h).or_default().push(u);
            }
        }
    }
    if header_latches.is_empty() {
        return;
    }

    struct NatLoop {
        header: usize,
        depth: u32,
        body: Vec<usize>,
        in_loop: Vec<bool>,
    }

    let mut loops: Vec<NatLoop> = Vec::with_capacity(header_latches.len());
    for (h, latches) in header_latches {
        let mut in_loop = vec![false; nb];
        in_loop[h] = true;
        let mut wl = VecDeque::new();
        for l in latches {
            if !in_loop[l] {
                in_loop[l] = true;
                wl.push_back(l);
            }
        }
        while let Some(cur) = wl.pop_front() {
            for &p in &vcfg.preds[cur] {
                if vcfg.idom[p].is_some() && !in_loop[p] {
                    in_loop[p] = true;
                    wl.push_back(p);
                }
            }
        }
        let body: Vec<usize> = (0..nb).filter(|&b| in_loop[b]).collect();
        loops.push(NatLoop {
            header: h,
            depth: vcfg.loop_depth[h],
            body,
            in_loop,
        });
    }
    loops.sort_by_key(|lp| (Reverse(lp.depth), lp.header));

    let nv = func.vregs.len();
    let mut next_vbid = func.blocks.iter().map(|b| b.id.0).max().unwrap_or(0) + 1;

    for lp in loops {
        // Restrict hoisting to innermost loops so outer-loop constants never starve inner loops.
        if lp.body.iter().any(|&b| vcfg.loop_depth[b] > lp.depth) {
            continue;
        }
        let outside_preds: Vec<usize> = vcfg.preds[lp.header]
            .iter()
            .copied()
            .filter(|&p| !lp.in_loop[p] && vcfg.idom[p].is_some())
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0];

        // Skip loops with calls/asm/block-ops/ExDeHl that clobber DE/BC/HL.
        let mut has_barrier = false;
        let mut has_djnz_or_bc_pin = false;
        let mut used_as_add16_rhs = vec![false; nv];
        let mut used_as_ind_base = vec![false; nv];
        let mut used_as_ptr_in_loop = vec![false; nv];
        let mut used_destructively = vec![false; nv];
        let mut uses_in_loop = vec![0u32; nv];

        for &bi in &lp.body {
            let bb = &func.blocks[bi];
            if matches!(bb.term, VmirTerm::Djnz { .. }) {
                has_djnz_or_bc_pin = true;
            }
            bb.term.for_each_use(|v| {
                uses_in_loop[v.0 as usize] += 1;
                used_destructively[v.0 as usize] = true;
            });
            for inst in &bb.insts {
                match inst {
                    VmirInst::Call { .. }
                    | VmirInst::CallInd { .. }
                    | VmirInst::InlineAsm { .. }
                    | VmirInst::Ldi
                    | VmirInst::Ldir
                    | VmirInst::ExDeHl => {
                        has_barrier = true;
                    }
                    VmirInst::Add16 { lhs, rhs, .. }
                    | VmirInst::AdcHl { lhs, rhs, .. }
                    | VmirInst::SbcHl { lhs, rhs, .. } => {
                        used_destructively[lhs.0 as usize] = true;
                        used_as_ptr_in_loop[lhs.0 as usize] = true;
                        if rhs != lhs {
                            used_as_add16_rhs[rhs.0 as usize] = true;
                        }
                    }
                    VmirInst::Inc16 { src, .. } | VmirInst::Dec16 { src, .. } => {
                        used_destructively[src.0 as usize] = true;
                        used_as_ptr_in_loop[src.0 as usize] = true;
                    }
                    VmirInst::PairSplit { src, .. } => {
                        used_destructively[src.0 as usize] = true;
                    }
                    VmirInst::LoadInd8 { base, .. }
                    | VmirInst::StoreInd8 { base, .. }
                    | VmirInst::LoadInd16 { base, .. }
                    | VmirInst::StoreInd16 { base, .. } => {
                        used_as_ind_base[base.0 as usize] = true;
                        used_as_ptr_in_loop[base.0 as usize] = true;
                    }
                    VmirInst::Alu8 {
                        rhs: VOp8::Ind { base, .. },
                        ..
                    }
                    | VmirInst::Bit {
                        target: VOp8::Ind { base, .. },
                        ..
                    } => {
                        used_as_ind_base[base.0 as usize] = true;
                        used_as_ptr_in_loop[base.0 as usize] = true;
                    }
                    VmirInst::Mov16 { src, .. }
                    | VmirInst::Push16(src)
                    | VmirInst::StoreFrame16 { src, .. }
                    | VmirInst::StoreMem16 { src, .. } => {
                        used_destructively[src.0 as usize] = true;
                    }
                    _ => {}
                }
                inst.for_each_use(|v| {
                    uses_in_loop[v.0 as usize] += 1;
                    if matches!(
                        func.vregs[v.0 as usize].class,
                        RegClass::B8
                            | RegClass::Fixed8(
                                PhysReg8::B | PhysReg8::C | PhysReg8::BAlt | PhysReg8::CAlt
                            )
                            | RegClass::Fixed16(PhysReg16::BC | PhysReg16::BCAlt)
                    ) {
                        has_djnz_or_bc_pin = true;
                    }
                });
                inst.for_each_def(|v| {
                    if matches!(
                        func.vregs[v.0 as usize].class,
                        RegClass::B8
                            | RegClass::Fixed8(
                                PhysReg8::B | PhysReg8::C | PhysReg8::BAlt | PhysReg8::CAlt
                            )
                            | RegClass::Fixed16(PhysReg16::BC | PhysReg16::BCAlt)
                    ) {
                        has_djnz_or_bc_pin = true;
                    }
                });
            }
        }
        if has_barrier {
            continue;
        }
        // Propagate pointer role across intra-loop `Mov16` copies so persistent loop-header
        // pointer VRegs copied into `Add16`/`Inc16` temporaries are recognized as pointers.
        for _ in 0..2 {
            for &bi in &lp.body {
                for inst in &func.blocks[bi].insts {
                    if let VmirInst::Mov16 { dst, src } = *inst {
                        let di = dst.0 as usize;
                        let si = src.0 as usize;
                        if used_as_ptr_in_loop[di] || used_as_ptr_in_loop[si] {
                            used_as_ptr_in_loop[di] = true;
                            used_as_ptr_in_loop[si] = true;
                        }
                    }
                }
            }
        }

        // Discover hoistable single-def Const16 candidates inside `lp.body`.
        struct Cand {
            bi: usize,
            ii: usize,
            dst: VReg,
            val: SymExpr,
            is_add16_rhs: bool,
        }
        let mut cands: Vec<Cand> = Vec::new();
        for &bi in &lp.body {
            let mut in_volatile = 0usize;
            for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
                match inst {
                    VmirInst::VolatileBegin => {
                        in_volatile = in_volatile.saturating_add(1);
                        continue;
                    }
                    VmirInst::VolatileEnd => {
                        in_volatile = in_volatile.saturating_sub(1);
                        continue;
                    }
                    _ if in_volatile > 0 => continue,
                    _ => {}
                }
                if let VmirInst::Const16 { dst, val } = inst {
                    let di = dst.0 as usize;
                    if defs[di] != 1
                        || uses[di] == 0
                        || uses_in_loop[di] != uses[di]
                        || used_destructively[di]
                        || matches!(func.vregs[di].class, RegClass::Fixed16(_))
                    {
                        continue;
                    }
                    let is_rhs = used_as_add16_rhs[di];
                    let is_base = used_as_ind_base[di];
                    if !is_rhs && !is_base {
                        continue;
                    }
                    cands.push(Cand {
                        bi,
                        ii,
                        dst: *dst,
                        val: val.clone(),
                        is_add16_rhs: is_rhs,
                    });
                }
            }
        }
        if cands.is_empty() {
            continue;
        }

        // Estimate Z80 Main GPR8 + IX/IY occupancy from loop header live-ins.
        let mut live_8_gpr = 0usize;
        let mut live_16_ptr = 0usize;
        let mut live_16_other = 0usize;
        for vi in liveness.live_in[lp.header].iter() {
            let info = &func.vregs[vi];
            if liveness.is_rematerializable(VReg(vi as u32)).is_some() {
                continue;
            }
            match info.width {
                VRegWidth::W8 => {
                    if !matches!(
                        info.class,
                        RegClass::Acc8 | RegClass::Fixed8(PhysReg8::A | PhysReg8::AAlt)
                    ) {
                        live_8_gpr += 1;
                    }
                }
                VRegWidth::W16 => {
                    if used_as_ptr_in_loop[vi]
                        || matches!(
                            info.class,
                            RegClass::Ptr16 | RegClass::Index16 | RegClass::Hl16
                        )
                    {
                        live_16_ptr += 1;
                    } else {
                        live_16_other += 1;
                    }
                }
            }
        }
        let gpr8_used = live_8_gpr + 2 * (live_16_ptr.saturating_sub(2) + live_16_other);
        let gpr8_free = 6usize.saturating_sub(gpr8_used);
        let avail_bcde = if has_djnz_or_bc_pin { 1 } else { 2 };
        let max_bcde_hoist = avail_bcde.min(gpr8_free / 2);
        let mut rem_bcde = max_bcde_hoist;
        let mut rem_ptr_slots = 2usize.saturating_sub(live_16_ptr);
        let mut rem_gpr8 = gpr8_free;

        // Group candidates by `(is_add16_rhs, val)` so duplicate loop constants share one register.
        let mut groups: Vec<(bool, SymExpr, Vec<usize>)> = Vec::new();
        for (ci, c) in cands.iter().enumerate() {
            if let Some((_, _, idxs)) = groups
                .iter_mut()
                .find(|(is_rhs, v, _)| *is_rhs == c.is_add16_rhs && *v == c.val)
            {
                idxs.push(ci);
            } else {
                groups.push((c.is_add16_rhs, c.val.clone(), vec![ci]));
            }
        }
        // Prioritize `Add16` strides first, then highest occurrence count.
        groups.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| b.2.len().cmp(&a.2.len()))
                .then_with(|| a.2[0].cmp(&b.2[0]))
        });

        let mut hoisted_insts: Vec<VmirInst> = Vec::new();
        let mut remove_set: HashMap<usize, Vec<usize>> = HashMap::new();
        let mut repl_vreg: HashMap<VReg, VReg> = HashMap::new();

        for (is_rhs, val, member_idxs) in groups {
            if is_rhs {
                if rem_bcde == 0 || rem_gpr8 < 2 {
                    continue;
                }
                rem_bcde -= 1;
                rem_gpr8 -= 2;
            } else if rem_ptr_slots > 0 {
                rem_ptr_slots -= 1;
            } else if rem_gpr8 >= 2 {
                rem_gpr8 -= 2;
            } else {
                continue;
            }

            let primary = &cands[member_idxs[0]];
            let keep_v = primary.dst;
            if is_rhs
                && let Some(inter) = func.vregs[keep_v.0 as usize]
                    .class
                    .intersect(RegClass::BcDe16)
            {
                func.vregs[keep_v.0 as usize].class = inter;
            }
            hoisted_insts.push(VmirInst::Const16 { dst: keep_v, val });
            for &mi in &member_idxs {
                let c = &cands[mi];
                remove_set.entry(c.bi).or_default().push(c.ii);
                if c.dst != keep_v {
                    repl_vreg.insert(c.dst, keep_v);
                }
            }
        }

        if hoisted_insts.is_empty() {
            continue;
        }

        // Remove hoisted Const16s from loop body and rewrite deduplicated uses.
        for (bi, mut idxs) in remove_set {
            idxs.sort_unstable();
            idxs.dedup();
            let mut keep = vec![true; func.blocks[bi].insts.len()];
            for ii in idxs {
                keep[ii] = false;
            }
            let mut k = 0usize;
            func.blocks[bi].insts.retain(|_| {
                let flag = keep[k];
                k += 1;
                flag
            });
        }
        if !repl_vreg.is_empty() {
            for &bi in &lp.body {
                for inst in &mut func.blocks[bi].insts {
                    rewrite_vreg_uses_in_inst(inst, &repl_vreg);
                }
            }
        }

        // Place hoisted instructions at the end of `pre` (when single-successor `Jump(header)`)
        // or in a fresh dedicated preheader block splicing `pre -> header`.
        let h_id = func.blocks[lp.header].id;
        if matches!(func.blocks[pre].term, VmirTerm::Jump(t) if t == h_id) {
            func.blocks[pre].insts.extend(hoisted_insts);
        } else {
            let ph_id = VBlockId(next_vbid);
            next_vbid += 1;
            match &mut func.blocks[pre].term {
                VmirTerm::Jump(t) if *t == h_id => *t = ph_id,
                VmirTerm::CondJump {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == h_id {
                        *then_bb = ph_id;
                    }
                    if *else_bb == h_id {
                        *else_bb = ph_id;
                    }
                }
                VmirTerm::Djnz {
                    target,
                    fallthrough,
                    ..
                } => {
                    if *target == h_id {
                        *target = ph_id;
                    }
                    if *fallthrough == h_id {
                        *fallthrough = ph_id;
                    }
                }
                _ => {}
            }
            func.blocks.push(VmirBlock {
                id: ph_id,
                label: None,
                insts: hoisted_insts,
                term: VmirTerm::Jump(h_id),
            });
        }
    }
}

#[derive(Debug, Clone)]
enum ChainOpKind {
    /// `LoadMem8(a); Mov8(dst, a)` -> `LoadInd8 { dst, base: ptr, disp: 0 }`
    LoadMove { dst: VReg },
    /// `LoadMem8(a); [Mov8(r, a);] Alu8 { op, dst, lhs, rhs: VReg(r|a) }` -> `Alu8 { ..., rhs: Ind { base: ptr, disp: 0 } }`
    LoadAlu {
        op: AluOp8,
        dst: Option<VReg>,
        lhs: VReg,
    },
    /// `LoadMem8(dst)` -> `LoadInd8 { dst, base: ptr, disp: 0 }`
    LoadDirect { dst: VReg },
    /// `Const8(a, imm); StoreMem8(a)` -> `StoreInd8 { base: ptr, disp: 0, src: Imm(imm) }`
    StoreConst { imm: u8 },
    /// `Mov8(a, src); StoreMem8(a)` -> `StoreInd8 { base: ptr, disp: 0, src: VReg(src) }`
    StoreMove { src: VReg },
    /// `StoreMem8(src)` -> `StoreInd8 { base: ptr, disp: 0, src: VReg(src) }`
    StoreDirect { src: VReg },
}

#[derive(Debug, Clone)]
struct ChainOp {
    start: usize,
    end: usize,
    addr: SymExpr,
    base: SymBase,
    off: i32,
    direct_bytes: u32,
    direct_tstates: u32,
    chained_bytes: u32,
    chained_tstates: u32,
    kind: ChainOpKind,
}

fn is_fixed_hl_half(cls: RegClass) -> bool {
    matches!(
        cls,
        RegClass::Fixed8(PhysReg8::H | PhysReg8::L | PhysReg8::HAlt | PhysReg8::LAlt)
    )
}

/// Chains contiguous runs of `>= 2` static byte accesses (`LoadMem8`/`StoreMem8` and their
/// adjacent `Mov8`/`Const8`/`Alu8` consumers/producers) sharing a symbol base within `±2` bytes
/// onto an `Hl16` cursor (`ld hl, sym; ld r/(hl), ...; inc/dec hl`).
fn chain_consecutive_static_byte_ops(func: &mut VmirFunction, size_mode: bool) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let nb = func.blocks.len();

    for bi in 0..nb {
        let n = func.blocks[bi].insts.len();
        if n < 2 {
            continue;
        }
        // 1. Parse block instructions into candidate `ChainOp` spans.
        // Track whether `A` already holds constant `k` from a preceding `Const8; StoreMem8`
        // sequence so repeated stores of the same constant are priced at their true post-peephole
        // direct cost (3B / 13T for `ld (nn), a`) rather than over-counting `ld a, k` (5B / 20T).
        let mut ops: Vec<ChainOp> = Vec::new();
        let mut prev_const_a: Option<u8> = None;
        let mut in_volatile = 0usize;
        let mut i = 0usize;
        while i < n {
            let insts = &func.blocks[bi].insts;
            match &insts[i] {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    prev_const_a = None;
                    i += 1;
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    prev_const_a = None;
                    i += 1;
                    continue;
                }
                _ if in_volatile > 0 => {
                    prev_const_a = None;
                    i += 1;
                    continue;
                }
                _ => {}
            }
            let mut next_const_a: Option<u8> = None;
            let matched = match &insts[i] {
                VmirInst::LoadMem8 { dst: a, addr } => {
                    let (base, off) = split_sym_expr(addr);
                    // LoadMem8(a); Mov8(r, a); Alu8(lhs, r)
                    if i + 2 < n
                        && let VmirInst::Mov8 { dst: r, src: a2 } = insts[i + 1]
                        && a2 == *a
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                        && let VmirInst::Alu8 {
                            op,
                            dst: alu_dst,
                            lhs,
                            rhs: VOp8::VReg(r2),
                        } = insts[i + 2]
                        && r2 == r
                        && lhs != r
                        && uses[r.0 as usize] == 1
                        && defs[r.0 as usize] == 1
                    {
                        Some(ChainOp {
                            start: i,
                            end: i + 3,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 5,
                            direct_tstates: 21,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadAlu {
                                op,
                                dst: alu_dst,
                                lhs,
                            },
                        })
                    } else if i + 1 < n
                        && let VmirInst::Alu8 {
                            op,
                            dst: alu_dst,
                            lhs,
                            rhs: VOp8::VReg(a2),
                        } = insts[i + 1]
                        && a2 == *a
                        && lhs != *a
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                    {
                        Some(ChainOp {
                            start: i,
                            end: i + 2,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 4,
                            direct_tstates: 17,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadAlu {
                                op,
                                dst: alu_dst,
                                lhs,
                            },
                        })
                    } else if i + 1 < n
                        && let VmirInst::Mov8 { dst: r, src: a2 } = insts[i + 1]
                        && a2 == *a
                        && r != *a
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                        && !is_fixed_hl_half(func.vregs[r.0 as usize].class)
                    {
                        Some(ChainOp {
                            start: i,
                            end: i + 2,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 4,
                            direct_tstates: 17,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadMove { dst: r },
                        })
                    } else if !is_fixed_hl_half(func.vregs[a.0 as usize].class) {
                        Some(ChainOp {
                            start: i,
                            end: i + 1,
                            addr: addr.clone(),
                            base,
                            off,
                            direct_bytes: 3,
                            direct_tstates: 13,
                            chained_bytes: 1,
                            chained_tstates: 7,
                            kind: ChainOpKind::LoadDirect { dst: *a },
                        })
                    } else {
                        None
                    }
                }
                VmirInst::Const8 { dst: a, val: imm }
                    if i + 1 < n
                        && matches!(
                            &insts[i + 1],
                            VmirInst::StoreMem8 { src, .. } if src == a
                        )
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1 =>
                {
                    let VmirInst::StoreMem8 { addr, .. } = &insts[i + 1] else {
                        unreachable!()
                    };
                    let (base, off) = split_sym_expr(addr);
                    let same_const = prev_const_a == Some(*imm);
                    next_const_a = Some(*imm);
                    Some(ChainOp {
                        start: i,
                        end: i + 2,
                        addr: addr.clone(),
                        base,
                        off,
                        direct_bytes: if same_const { 3 } else { 5 },
                        direct_tstates: if same_const { 13 } else { 20 },
                        chained_bytes: 2,
                        chained_tstates: 10,
                        kind: ChainOpKind::StoreConst { imm: *imm },
                    })
                }
                VmirInst::Mov8 { dst: a, src }
                    if i + 1 < n
                        && matches!(
                            &insts[i + 1],
                            VmirInst::StoreMem8 { src: s2, .. } if s2 == a
                        )
                        && uses[a.0 as usize] == 1
                        && defs[a.0 as usize] == 1
                        && !is_fixed_hl_half(func.vregs[src.0 as usize].class) =>
                {
                    let VmirInst::StoreMem8 { addr, .. } = &insts[i + 1] else {
                        unreachable!()
                    };
                    let (base, off) = split_sym_expr(addr);
                    Some(ChainOp {
                        start: i,
                        end: i + 2,
                        addr: addr.clone(),
                        base,
                        off,
                        direct_bytes: 4,
                        direct_tstates: 17,
                        chained_bytes: 1,
                        chained_tstates: 7,
                        kind: ChainOpKind::StoreMove { src: *src },
                    })
                }
                VmirInst::StoreMem8 { addr, src }
                    if !is_fixed_hl_half(func.vregs[src.0 as usize].class) =>
                {
                    let (base, off) = split_sym_expr(addr);
                    Some(ChainOp {
                        start: i,
                        end: i + 1,
                        addr: addr.clone(),
                        base,
                        off,
                        direct_bytes: 3,
                        direct_tstates: 13,
                        chained_bytes: 1,
                        chained_tstates: 7,
                        kind: ChainOpKind::StoreDirect { src: *src },
                    })
                }
                _ => None,
            };
            prev_const_a = next_const_a;
            if let Some(op) = matched {
                i = op.end;
                ops.push(op);
            } else {
                i += 1;
            }
        }

        if ops.len() < 2 {
            continue;
        }

        // 2. Partition `ops` into contiguous runs sharing `base` with `|delta| <= 2`.
        let mut runs: Vec<(usize, usize, bool)> = Vec::new();
        let mut rstart = 0usize;
        while rstart < ops.len() {
            let mut rend = rstart + 1;
            while rend < ops.len() {
                let prev = &ops[rend - 1];
                let cur = &ops[rend];
                let contiguous = prev.end == cur.start;
                let same_base = prev.base == cur.base;
                let delta = cur.off - prev.off;
                let abs_safe = prev.base != SymBase::Abs
                    || (prev.off + delta >= 0 && prev.off + delta <= 0xFFFF);
                if contiguous && same_base && (-2..=2).contains(&delta) && abs_safe {
                    rend += 1;
                } else {
                    break;
                }
            }
            if rend - rstart >= 2 {
                let run = &ops[rstart..rend];
                let gpr_move_count = run
                    .iter()
                    .filter(|o| {
                        matches!(
                            o.kind,
                            ChainOpKind::LoadMove { .. } | ChainOpKind::StoreMove { .. }
                        )
                    })
                    .count();
                // Keep direct `ld r, (hl)` / `ld (hl), r` for <= 3 GPR moves (fits comfortably
                // alongside `HL` without constraining shadow-bank freedom); for >= 4 GPR moves,
                // route through `Acc8` (`ld a, (hl); ld r, a`) so values remain free to color into
                // either Main or Shadow GPRs.
                let via_acc = gpr_move_count >= 4;
                let extra_b = if via_acc { gpr_move_count as u32 } else { 0 };
                let extra_t = if via_acc {
                    (gpr_move_count as u32) * 4
                } else {
                    0
                };
                let direct_bytes: u32 = run.iter().map(|o| o.direct_bytes).sum();
                let direct_tstates: u32 = run.iter().map(|o| o.direct_tstates).sum();
                let steps: u32 = run
                    .windows(2)
                    .map(|w| (w[1].off - w[0].off).unsigned_abs())
                    .sum();
                let chained_bytes =
                    3 + steps + extra_b + run.iter().map(|o| o.chained_bytes).sum::<u32>();
                let chained_tstates =
                    10 + 6 * steps + extra_t + run.iter().map(|o| o.chained_tstates).sum::<u32>();
                let profitable = if size_mode {
                    chained_bytes < direct_bytes
                } else {
                    (chained_bytes < direct_bytes && chained_tstates <= direct_tstates)
                        || (chained_bytes <= direct_bytes && chained_tstates < direct_tstates)
                };
                if profitable {
                    runs.push((rstart, rend, via_acc));
                }
            }
            rstart = rend;
        }

        if runs.is_empty() {
            continue;
        }

        // 3. Materialize rewritten block instructions with fresh `Hl16` cursors.
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        let mut cursor = 0usize;
        for (rs, re, via_acc) in runs {
            let run = &ops[rs..re];
            let span_start = run[0].start;
            let span_end = run[run.len() - 1].end;
            new_insts.extend_from_slice(&old_insts[cursor..span_start]);

            let mut ptr = func.new_vreg(RegClass::Hl16);
            new_insts.push(VmirInst::Const16 {
                dst: ptr,
                val: run[0].addr.clone(),
            });
            for (k, op) in run.iter().enumerate() {
                if k > 0 {
                    let delta = op.off - run[k - 1].off;
                    if delta > 0 {
                        for _ in 0..delta {
                            let next = func.new_vreg(RegClass::Hl16);
                            new_insts.push(VmirInst::Inc16 {
                                dst: next,
                                src: ptr,
                            });
                            ptr = next;
                        }
                    } else if delta < 0 {
                        for _ in 0..(-delta) {
                            let next = func.new_vreg(RegClass::Hl16);
                            new_insts.push(VmirInst::Dec16 {
                                dst: next,
                                src: ptr,
                            });
                            ptr = next;
                        }
                    }
                }
                match op.kind {
                    ChainOpKind::LoadMove { dst } if via_acc => {
                        let tmp = func.new_vreg(RegClass::Acc8);
                        new_insts.push(VmirInst::LoadInd8 {
                            dst: tmp,
                            base: ptr,
                            disp: 0,
                        });
                        new_insts.push(VmirInst::Mov8 { dst, src: tmp });
                    }
                    ChainOpKind::LoadMove { dst } | ChainOpKind::LoadDirect { dst } => {
                        new_insts.push(VmirInst::LoadInd8 {
                            dst,
                            base: ptr,
                            disp: 0,
                        });
                    }
                    ChainOpKind::LoadAlu { op: aop, dst, lhs } => {
                        new_insts.push(VmirInst::Alu8 {
                            op: aop,
                            dst,
                            lhs,
                            rhs: VOp8::Ind { base: ptr, disp: 0 },
                        });
                    }
                    ChainOpKind::StoreConst { imm } => {
                        new_insts.push(VmirInst::StoreInd8 {
                            base: ptr,
                            disp: 0,
                            src: VOp8::Imm(imm),
                        });
                    }
                    ChainOpKind::StoreMove { src } if via_acc => {
                        let tmp = func.new_vreg(RegClass::Acc8);
                        new_insts.push(VmirInst::Mov8 { dst: tmp, src });
                        new_insts.push(VmirInst::StoreInd8 {
                            base: ptr,
                            disp: 0,
                            src: VOp8::VReg(tmp),
                        });
                    }
                    ChainOpKind::StoreMove { src } | ChainOpKind::StoreDirect { src } => {
                        new_insts.push(VmirInst::StoreInd8 {
                            base: ptr,
                            disp: 0,
                            src: VOp8::VReg(src),
                        });
                    }
                }
            }
            cursor = span_end;
        }
        new_insts.extend_from_slice(&old_insts[cursor..]);
        func.blocks[bi].insts = new_insts;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_bb(id: u32, insts: Vec<VmirInst>, term: VmirTerm) -> VmirBlock {
        VmirBlock {
            id: VBlockId(id),
            label: None,
            insts,
            term,
        }
    }
    fn m8(dst: VReg, src: VReg) -> VmirInst {
        VmirInst::Mov8 { dst, src }
    }
    fn m16(dst: VReg, src: VReg) -> VmirInst {
        VmirInst::Mov16 { dst, src }
    }
    fn c8(dst: VReg, val: u8) -> VmirInst {
        VmirInst::Const8 { dst, val }
    }
    fn c16(dst: VReg, addr: u16) -> VmirInst {
        VmirInst::Const16 {
            dst,
            val: SymExpr::Addr(addr),
        }
    }
    fn add16(dst: VReg, lhs: VReg, rhs: VReg) -> VmirInst {
        VmirInst::Add16 { dst, lhs, rhs }
    }
    fn sf8(slot: FrameSlotId, src: VReg) -> VmirInst {
        VmirInst::StoreFrame8 {
            slot,
            offset: 0,
            src,
        }
    }
    fn ret_void() -> VmirTerm {
        VmirTerm::Ret {
            cond: None,
            vals: Vec::new(),
        }
    }

    #[test]
    fn chains_consecutive_const_stores_and_loads_onto_hl_cursor() {
        let mut f = VmirFunction::new(0, "chain_demo", "chain_demo");
        let [a0, a1, a2, c0, c1] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
        let [r0, r1, r2] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        let g = |n: &str, o: i16| SymExpr::SymOffset(n.into(), o);
        f.blocks.push(mk_bb(
            0,
            vec![
                VmirInst::LoadMem8 {
                    dst: a0,
                    addr: g("__aun_vmir_g0", 0),
                },
                m8(r0, a0),
                VmirInst::LoadMem8 {
                    dst: a1,
                    addr: g("__aun_vmir_g0", 1),
                },
                m8(r1, a1),
                VmirInst::LoadMem8 {
                    dst: a2,
                    addr: g("__aun_vmir_g0", 2),
                },
                m8(r2, a2),
                c8(c0, 0x11),
                VmirInst::StoreMem8 {
                    addr: g("__aun_vmir_g1", 0),
                    src: c0,
                },
                c8(c1, 0x22),
                VmirInst::StoreMem8 {
                    addr: g("__aun_vmir_g1", 1),
                    src: c1,
                },
            ],
            VmirTerm::Ret {
                cond: None,
                vals: vec![(r0, PhysLoc::Reg8(PhysReg8::A))],
            },
        ));
        optimize_vmir_pre_alloc(&mut f, false);
        let insts = &f.blocks[0].insts;
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i, VmirInst::LoadMem8 { .. } | VmirInst::StoreMem8 { .. })),
            "expected all adjacent LoadMem8/StoreMem8 to chain onto HL: {insts:#?}"
        );
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::LoadInd8 { .. }))
                .count(),
            3
        );
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(
                    i,
                    VmirInst::StoreInd8 {
                        src: VOp8::Imm(_),
                        ..
                    }
                ))
                .count(),
            2
        );
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::Inc16 { .. }))
                .count(),
            3
        );
    }

    #[test]
    fn forwards_short_window_store_to_load_and_kills_dead_frame_store() {
        let mut f = VmirFunction::new(0, "fwd_demo", "fwd_demo");
        let s0 = f.new_frame_slot(1, FrameSlotKind::Local(0), "s0", false);
        let [v_in, v_in2, v_ld] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
        f.blocks.push(mk_bb(
            0,
            vec![
                c8(v_in, 5),
                sf8(s0, v_in),
                c8(v_in2, 9),
                sf8(s0, v_in2),
                VmirInst::LoadFrame8 {
                    dst: v_ld,
                    slot: s0,
                    offset: 0,
                },
            ],
            VmirTerm::Ret {
                cond: None,
                vals: vec![(v_ld, PhysLoc::Reg8(PhysReg8::A))],
            },
        ));
        optimize_vmir_pre_alloc(&mut f, false);
        let insts = &f.blocks[0].insts;
        assert_eq!(
            insts
                .iter()
                .filter(|i| matches!(i, VmirInst::StoreFrame8 { .. }))
                .count(),
            1,
            "first overwritten StoreFrame8 must be eliminated: {insts:#?}"
        );
        assert!(
            !insts
                .iter()
                .any(|i| matches!(i, VmirInst::LoadFrame8 { .. })),
            "immediate LoadFrame8 must be forwarded from StoreFrame8: {insts:#?}"
        );
    }

    #[test]
    fn hoists_loop_invariant_add16_stride_and_deduplicates() {
        let mut f = VmirFunction::new(0, "stride_licm", "stride_licm");
        let [p0, p1] = std::array::from_fn(|_| f.new_vreg(RegClass::Ptr16));
        let cnt = f.new_vreg(RegClass::B8);
        let [c0, c1] = std::array::from_fn(|_| f.new_vreg(RegClass::BcDe16));
        let acc = f.new_vreg(RegClass::Acc8);
        f.blocks.push(mk_bb(
            0,
            vec![
                VmirInst::Const16 {
                    dst: p0,
                    val: SymExpr::Sym("__aun_vmir_g0".into()),
                },
                VmirInst::Const16 {
                    dst: p1,
                    val: SymExpr::Sym("__aun_vmir_g1".into()),
                },
                c8(cnt, 6),
            ],
            VmirTerm::Jump(VBlockId(1)),
        ));
        f.blocks.push(mk_bb(
            1,
            vec![
                VmirInst::LoadInd8 {
                    dst: acc,
                    base: p0,
                    disp: 0,
                },
                VmirInst::StoreInd8 {
                    base: p1,
                    disp: 0,
                    src: VOp8::VReg(acc),
                },
                c16(c0, 5),
                add16(p0, p0, c0),
                c16(c1, 5),
                add16(p1, p1, c1),
            ],
            VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        ));
        f.blocks.push(mk_bb(2, Vec::new(), ret_void()));

        optimize_vmir_pre_alloc(&mut f, false);
        verify::verify_vmir(&f, false).expect("post-LICM verify");
        assert!(
            !f.blocks[1].insts.iter().any(|i| matches!(
                i,
                VmirInst::Const16 {
                    val: SymExpr::Addr(5),
                    ..
                }
            )),
            "stride Const16(5) must be hoisted out of loop bb1: {:#?}",
            f.blocks[1].insts
        );
        assert_eq!(
            f.blocks[0]
                .insts
                .iter()
                .filter(|i| matches!(
                    i,
                    VmirInst::Const16 {
                        val: SymExpr::Addr(5),
                        ..
                    }
                ))
                .count(),
            1,
            "duplicate loop strides must deduplicate into one preheader Const16: {:#?}",
            f.blocks[0].insts
        );
    }

    #[test]
    fn canonicalizes_commutative_add16_const_lhs_to_bcde_rhs() {
        let mut f = VmirFunction::new(0, "add16_comm", "add16_comm");
        let row_init = f.new_vreg(RegClass::Any16);
        let [h_param, c_param, b_param] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        f.entry_params.extend([
            (row_init, PhysLoc::Reg16(PhysReg16::HL)),
            (h_param, PhysLoc::Reg8(PhysReg8::E)),
            (c_param, PhysLoc::Reg8(PhysReg8::C)),
            (b_param, PhysLoc::Reg8(PhysReg8::B)),
        ]);
        let s_h = f.new_frame_slot(1, FrameSlotKind::Local(1), "h", false);
        let s_c = f.new_frame_slot(1, FrameSlotKind::Local(2), "c", false);
        let s_b = f.new_frame_slot(1, FrameSlotKind::Local(3), "b", false);
        let [a_h, a_c, a_b] = std::array::from_fn(|_| f.new_vreg(RegClass::Acc8));
        let v_c000 = f.new_vreg(RegClass::Any16);
        let out = f.new_vreg(RegClass::Ptr16);
        let r_idx = f.new_vreg(RegClass::BcDe16);
        f.blocks.push(mk_bb(
            0,
            vec![
                m8(a_h, h_param),
                sf8(s_h, a_h),
                m8(a_c, c_param),
                sf8(s_c, a_c),
                m8(a_b, b_param),
                sf8(s_b, a_b),
                c16(v_c000, 0xC000),
                m16(out, v_c000),
                m16(r_idx, row_init),
                add16(out, out, r_idx),
            ],
            VmirTerm::Ret {
                cond: None,
                vals: vec![(out, PhysLoc::Reg16(PhysReg16::HL))],
            },
        ));
        optimize_vmir_pre_alloc(&mut f, true);
        verify::verify_vmir(&f, false).expect("post-canon verify");
        let mut cfg = super::regalloc::RegAllocConfig::main_only(true, false);
        cfg.save_ix_if_used = true;
        cfg.save_iy_if_used = true;
        super::regalloc::allocate_vregs(&mut f, &cfg).expect("alloc ok");
        assert!(
            !f.save_ix && !f.save_iy,
            "commuted Add16 must avoid IX/IY: {:?}",
            f.allocated
        );
    }

    #[test]
    fn does_not_hoist_const16_across_call() {
        let mut f = VmirFunction::new(0, "no_licm_call", "no_licm_call");
        let p = f.new_vreg(RegClass::Ptr16);
        let cnt = f.new_vreg(RegClass::B8);
        let c = f.new_vreg(RegClass::BcDe16);
        f.blocks.push(mk_bb(
            0,
            vec![c16(p, 0xC000), c8(cnt, 4)],
            VmirTerm::Jump(VBlockId(1)),
        ));
        f.blocks.push(mk_bb(
            1,
            vec![
                VmirInst::Call {
                    target: "side_fx".into(),
                    args: Vec::new(),
                    rets: Vec::new(),
                    clobbers: RegMask::MAIN_CALLER_SAVED,
                },
                c16(c, 5),
                add16(p, p, c),
            ],
            VmirTerm::Djnz {
                counter_in: cnt,
                counter_out: cnt,
                target: VBlockId(1),
                fallthrough: VBlockId(2),
            },
        ));
        f.blocks.push(mk_bb(2, Vec::new(), ret_void()));
        optimize_vmir_pre_alloc(&mut f, false);
        assert!(
            f.blocks[1].insts.iter().any(|i| matches!(
                i,
                VmirInst::Const16 {
                    val: SymExpr::Addr(5),
                    ..
                }
            )),
            "Const16 stride must not hoist across a loop containing a Call"
        );
    }

    #[test]
    fn issue823_depth2_hl_cursor_and_commuted_base_avoid_ix_iy_save() {
        let mut f = VmirFunction::new(0, "fill_split_live_ptr", "fill_split_live_ptr");
        let row_init = f.new_vreg(RegClass::Any16);
        let [h_p, full_p, trail_p, r_cnt] = std::array::from_fn(|_| f.new_vreg(RegClass::Any8));
        f.entry_params.extend([
            (row_init, PhysLoc::Reg16(PhysReg16::HL)),
            (h_p, PhysLoc::Reg8(PhysReg8::E)),
            (full_p, PhysLoc::Reg8(PhysReg8::C)),
            (trail_p, PhysLoc::Reg8(PhysReg8::B)),
        ]);
        let [v_c000, row] = std::array::from_fn(|_| f.new_vreg(RegClass::Any16));
        let [row_base, p, row_tmp] = std::array::from_fn(|_| f.new_vreg(RegClass::Ptr16));
        let [r_idx, stride80] = std::array::from_fn(|_| f.new_vreg(RegClass::BcDe16));
        let [x1, x2] = std::array::from_fn(|_| f.new_vreg(RegClass::B8));
        let a_cmp = f.new_vreg(RegClass::Acc8);
        let vstore = |imm: u8| {
            vec![
                VmirInst::VolatileBegin,
                VmirInst::StoreInd8 {
                    base: p,
                    disp: 0,
                    src: VOp8::Imm(imm),
                },
                VmirInst::VolatileEnd,
                VmirInst::Inc16 { dst: p, src: p },
            ]
        };
        f.blocks.push(mk_bb(
            0,
            vec![
                c16(v_c000, 0xC000),
                m16(row_base, v_c000),
                m16(r_idx, row_init),
                add16(row_base, row_base, r_idx),
                m16(row, row_base),
                c8(r_cnt, 0),
            ],
            VmirTerm::Jump(VBlockId(1)),
        ));
        f.blocks.push(mk_bb(
            1,
            vec![
                m8(a_cmp, r_cnt),
                VmirInst::Alu8 {
                    op: AluOp8::Cp,
                    dst: None,
                    lhs: a_cmp,
                    rhs: VOp8::VReg(h_p),
                },
            ],
            VmirTerm::CondJump {
                cond: Cond::C,
                then_bb: VBlockId(2),
                else_bb: VBlockId(7),
            },
        ));
        f.blocks.push(mk_bb(
            2,
            vec![m16(p, row), m8(x1, full_p)],
            VmirTerm::Jump(VBlockId(3)),
        ));
        f.blocks.push(mk_bb(
            3,
            vstore(0xFF),
            VmirTerm::Djnz {
                counter_in: x1,
                counter_out: x1,
                target: VBlockId(3),
                fallthrough: VBlockId(4),
            },
        ));
        let mut b4 = vstore(0x55);
        b4.push(m8(x2, trail_p));
        f.blocks.push(mk_bb(4, b4, VmirTerm::Jump(VBlockId(5))));
        f.blocks.push(mk_bb(
            5,
            vstore(0xAA),
            VmirTerm::Djnz {
                counter_in: x2,
                counter_out: x2,
                target: VBlockId(5),
                fallthrough: VBlockId(6),
            },
        ));
        f.blocks.push(mk_bb(
            6,
            vec![
                m16(row_tmp, row),
                c16(stride80, 80),
                add16(row_tmp, row_tmp, stride80),
                m16(row, row_tmp),
                VmirInst::Inc8 {
                    dst: r_cnt,
                    src: r_cnt,
                },
            ],
            VmirTerm::Jump(VBlockId(1)),
        ));
        f.blocks.push(mk_bb(7, Vec::new(), ret_void()));

        optimize_vmir_pre_alloc(&mut f, true);
        let mut cfg = super::regalloc::RegAllocConfig::main_only(true, false);
        cfg.save_ix_if_used = true;
        cfg.save_iy_if_used = true;
        super::regalloc::allocate_vregs(&mut f, &cfg).expect("alloc ok");
        assert!(
            !f.save_ix && !f.save_iy,
            "issue #823 must avoid IX/IY: {:?}",
            f.allocated
        );
        assert_eq!(f.allocated.get(&p), Some(&PhysLoc::Reg16(PhysReg16::HL)));
    }

    #[test]
    fn folds_pair_join_split_ping_pong_frame_relay_and_hl_rhs_add16() {
        // 1. PairJoin -> PairSplit folds to Mov8s and drops dead PairJoin.
        let mut f = VmirFunction::new(0, "pjs", "pjs");
        let [hi, lo, h2, l2] = std::array::from_fn(|_| f.new_vreg(RegClass::Gpr8));
        let p = f.new_vreg(RegClass::Gpr16);
        f.blocks.push(mk_bb(
            0,
            vec![
                c8(hi, 1),
                c8(lo, 2),
                VmirInst::PairJoin { dst: p, hi, lo },
                VmirInst::PairSplit {
                    hi: h2,
                    lo: l2,
                    src: p,
                },
            ],
            VmirTerm::Ret {
                cond: None,
                vals: vec![(l2, PhysLoc::Reg8(PhysReg8::A))],
            },
        ));
        optimize_vmir_pre_alloc(&mut f, false);
        assert!(
            !f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, VmirInst::PairJoin { .. } | VmirInst::PairSplit { .. }))
        );

        // 2. Mov16 ping-pong & single-load StoreFrame -> LoadFrame -> StoreFrame relay.
        let mut f2 = VmirFunction::new(0, "relay", "relay");
        let s1 = f2.new_frame_slot(2, FrameSlotKind::Local(0), "s1", false);
        let s2 = f2.new_frame_slot(2, FrameSlotKind::Local(1), "s2", false);
        let [r1, r2, y] = std::array::from_fn(|_| f2.new_vreg(RegClass::Any16));
        f2.blocks.push(mk_bb(
            0,
            vec![
                c16(r1, 0x1234),
                m16(r2, r1),
                m16(r1, r2),
                VmirInst::StoreFrame16 {
                    slot: s1,
                    offset: 0,
                    src: r1,
                },
                VmirInst::LoadFrame16 {
                    dst: y,
                    slot: s1,
                    offset: 0,
                },
                VmirInst::StoreFrame16 {
                    slot: s2,
                    offset: 0,
                    src: y,
                },
            ],
            ret_void(),
        ));
        optimize_vmir_pre_alloc(&mut f2, false);
        assert_eq!(
            f2.blocks[0].insts,
            vec![
                c16(r1, 0x1234),
                VmirInst::StoreFrame16 {
                    slot: s2,
                    offset: 0,
                    src: r1
                }
            ]
        );

        // 3. Commute Add16 when rhs comes from an HL-producing Add16.
        let mut f3 = VmirFunction::new(0, "hl_rhs", "hl_rhs");
        let base = f3.new_vreg(RegClass::Any16);
        let idx = f3.new_vreg(RegClass::Hl16);
        let out = f3.new_vreg(RegClass::Ptr16);
        let rv = f3.new_vreg(RegClass::BcDe16);
        f3.entry_params.extend([
            (base, PhysLoc::Reg16(PhysReg16::DE)),
            (idx, PhysLoc::Reg16(PhysReg16::HL)),
        ]);
        f3.blocks.push(mk_bb(
            0,
            vec![
                add16(idx, idx, idx),
                m16(out, base),
                m16(rv, idx),
                add16(out, out, rv),
            ],
            VmirTerm::Ret {
                cond: None,
                vals: vec![(out, PhysLoc::Reg16(PhysReg16::HL))],
            },
        ));
        optimize_vmir_pre_alloc(&mut f3, false);
        verify::verify_vmir(&f3, false).expect("hl_rhs verify");
        assert!(
            f3.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, VmirInst::Mov16 { dst, src } if *dst == out && *src == idx)),
            "expected idx (HL producer) commuted onto Add16 lhs: {:#?}",
            f3.blocks[0].insts
        );
    }
}
