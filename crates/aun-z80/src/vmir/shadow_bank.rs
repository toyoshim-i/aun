//! Z80 shadow-bank cross-bank copy lowering and lazy `ex af, af'` / `exx` mode-switching
//! dataflow pass (Phase 4.4.3c).
//!
//! Guarantees:
//! - **Zero-cost fast path** when no vreg was assigned to `RegBank::Alt` (non-shadow / default /
//!   `--no-shadow-regs` modes emit zero bank-switching instructions and zero overhead).
//! - **Exact `AF` / `GPR` separation**: `ex af, af'` (4T) and `exx` (4T) are tracked as two
//!   independent state axes, allowing mixed instructions like `add a, c` (`A'` + Main `C` or
//!   Main `A` + `C'`) with zero extra moves.
//! - **Loop hoisting & lazy persistence**: pure-`Alt` loop bodies keep their entry/exit state in
//!   `Alt` so `ex af, af'` / `exx` are hoisted into preheaders and exit trampolines.
//! - **Z80 `F`-flag preservation**: `ex af, af'` is NEVER inserted before a `CondJump`; any
//!   `AF`-bank transition on a conditional branch edge is placed on a split-edge trampoline.
//! - **Exact 16-bit WPO-IPRA clobber feedback**: recomputes `func.clobber_mask` strictly from
//!   registers actually allocated/touched (never touching shadow regs excluded from
//!   `allowed_shadow_mask`).

use super::liveness::{VmirCfg, compute_phys_reg_liveness, inst_phys_rw, term_phys_rw};
use super::regalloc::{RegAllocConfig, RegAllocStats, allocate_vregs};
use super::*;

/// Statistics emitted by [`run_shadow_mode_switching`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ShadowSwitchStats {
    pub ex_af_inserted: u32,
    pub exx_inserted: u32,
    pub cross_bank_moves_lowered: u32,
    pub split_edges: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct BankState {
    af: RegBank,
    gpr: RegBank,
}

impl BankState {
    const MAIN: Self = Self {
        af: RegBank::Main,
        gpr: RegBank::Main,
    };
}

/// Runs unified register allocation followed by lazy shadow-bank mode switching and full
/// post-switch CFG bank verification.
pub fn allocate_and_switch(
    func: &mut VmirFunction,
    cfg: &RegAllocConfig,
) -> Result<(RegAllocStats, ShadowSwitchStats), String> {
    let alloc_stats = allocate_vregs(func, cfg)?;
    let switch_stats = run_shadow_mode_switching(func, cfg.allowed_shadow_mask)?;
    Ok((alloc_stats, switch_stats))
}

/// Lowers any cross-bank `Mov8`/`Mov16` copies and inserts minimal lazy `ExAf`/`Exx` switches
/// across `func`'s CFG so every instruction, merge, call, and return satisfies Z80 bank rules.
pub fn run_shadow_mode_switching(
    func: &mut VmirFunction,
    allowed_shadow_mask: RegMask,
) -> Result<ShadowSwitchStats, String> {
    let mut stats = ShadowSwitchStats::default();
    if func.blocks.is_empty() {
        func.bank_switched = true;
        return Ok(stats);
    }

    // Fast path: if no vreg uses shadow registers, no switching is required (0 overhead!).
    let uses_shadow = func
        .allocated
        .values()
        .any(|loc| loc.mask().intersects(RegMask::SHADOW_ALL));
    if !uses_shadow {
        func.bank_switched = true;
        func.clobber_mask = func.compute_allocated_clobbers();
        if func.save_ix {
            func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IX.0);
        }
        if func.save_iy {
            func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IY.0);
        }
        return Ok(stats);
    }

    // Step 1: expand cross-bank Mov8 / Mov16 so every remaining instruction has a single valid
    // `(Option<RegBank>, Option<RegBank>)` requirement.
    lower_cross_bank_moves(func, allowed_shadow_mask, &mut stats);

    // Step 1b: reuse values now held in `A` / `A'` after cross-bank `Mov8` expansion (e.g.
    // `ld a, d'; ld b, a; ...; srl a` instead of reloading `d'` across a second `exx` pair).
    if stats.cross_bank_moves_lowered > 0 {
        let vcfg = VmirCfg::build(func);
        super::regalloc::reuse::reuse_held_values(func, &vcfg);
    }

    // Step 2: solve per-block entry bank states, then schedule independent instructions within
    // each barrier-free region using those exact incoming bank states so mid-block switch count
    // strictly decreases (or aligns region tails) without oscillating entry states.
    let vcfg = VmirCfg::build(func);
    let flags = super::flags::FlagLiveness::build(func, &vcfg);
    let entry_states = compute_block_entry_states(func, &vcfg, &flags);
    schedule_blocks_for_bank_cohesion(func, &entry_states);

    // Step 3: lazily insert ExAf / Exx inside blocks and split any conflicting edges cleanly.
    insert_lazy_switches(func, &vcfg, &flags, &entry_states, &mut stats)?;

    func.bank_switched = true;
    func.clobber_mask = func.compute_allocated_clobbers();
    if func.save_ix {
        func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IX.0);
    }
    if func.save_iy {
        func.clobber_mask = RegMask(func.clobber_mask.0 & !RegMask::IY.0);
    }
    if let Err(errs) = verify::verify_vmir(func, true) {
        return Err(format!(
            "post-shadow-switch VMIR verification failed for `{}`:\n{}",
            func.name,
            errs.join("\n")
        ));
    }
    Ok(stats)
}

fn alloc_temp_vreg(func: &mut VmirFunction, loc: PhysLoc) -> VReg {
    let cls = match loc {
        PhysLoc::Reg8(r) => RegClass::Fixed8(r),
        PhysLoc::Reg16(r) => RegClass::Fixed16(r),
        PhysLoc::Frame(_) => unreachable!("temp vreg must be a physical register"),
    };
    let v = func.new_vreg(cls);
    func.allocated.insert(v, loc);
    v
}

/// Expands cross-bank `Mov8` (Main GPR <-> Alt GPR, or `A` <-> `A'`) and cross-bank `Mov16`
/// (Main GPR pair <-> Alt GPR pair) into valid single-bank primitives using live-register info.
fn lower_cross_bank_moves(
    func: &mut VmirFunction,
    allowed_shadow_mask: RegMask,
    stats: &mut ShadowSwitchStats,
) {
    let vcfg = VmirCfg::build(func);
    // Use exact post-allocation physical-register liveness: `eliminate_redundant_moves` drops
    // same-register `Mov` defs, so VReg-level liveness would falsely keep dead registers live.
    let phys_live_out = compute_phys_reg_liveness(func, &vcfg);

    for (bi, &block_live_out) in phys_live_out.iter().enumerate() {
        let n_insts = func.blocks[bi].insts.len();
        // Compute physical RegMask live *across* each instruction (live after inst minus defs).
        let mut live_after_mask = vec![RegMask::NONE; n_insts];
        let (tr, tw) = term_phys_rw(func, &func.blocks[bi].term);
        let mut live = RegMask(block_live_out.0 & !tw.0).union(tr);
        for ii in (0..n_insts).rev() {
            let inst = &func.blocks[bi].insts[ii];
            let (r, w) = inst_phys_rw(func, inst);
            live_after_mask[ii] = RegMask(live.0 & !w.0);
            live = RegMask(live.0 & !w.0).union(r);
        }

        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        let mut ii = 0usize;
        while ii < old_insts.len() {
            // Batch consecutive same-direction cross-bank `Mov16`s into `push s1; push s2; ...;
            // pop d2; pop d1` so one `exx` transition serves the whole run instead of 2 per move.
            if let VmirInst::Mov16 { dst, src } = old_insts[ii] {
                let dl = func.allocated[&dst];
                let sl = func.allocated[&src];
                if let (Some(db), Some(sb)) = (dl.gpr_bank(), sl.gpr_bank())
                    && matches!(
                        (db, sb),
                        (RegBank::Main, RegBank::Alt) | (RegBank::Alt, RegBank::Main)
                    )
                {
                    let mut batch: Vec<(VReg, VReg, PhysLoc)> = vec![(dst, src, dl)];
                    let mut next = ii + 1;
                    while next < old_insts.len()
                        && let VmirInst::Mov16 { dst: nd, src: ns } = old_insts[next]
                    {
                        let ndl = func.allocated[&nd];
                        let nsl = func.allocated[&ns];
                        if ndl.gpr_bank() == Some(db)
                            && nsl.gpr_bank() == Some(sb)
                            && !batch.iter().any(|&(_, _, pdl)| pdl == ndl)
                        {
                            batch.push((nd, ns, ndl));
                            next += 1;
                        } else {
                            break;
                        }
                    }
                    for &(_, s, _) in &batch {
                        new_insts.push(VmirInst::Push16(s));
                    }
                    for &(d, _, _) in batch.iter().rev() {
                        new_insts.push(VmirInst::Pop16(d));
                    }
                    stats.cross_bank_moves_lowered += batch.len() as u32;
                    ii = next;
                    continue;
                }
            }
            let inst = old_insts[ii].clone();
            match inst {
                VmirInst::Mov16 { .. } => {
                    new_insts.push(inst);
                }
                VmirInst::Mov8 { dst, src } => {
                    let dl = func.allocated[&dst];
                    let sl = func.allocated[&src];
                    let cross_gpr = matches!(
                        (dl.gpr_bank(), sl.gpr_bank()),
                        (Some(RegBank::Main), Some(RegBank::Alt))
                            | (Some(RegBank::Alt), Some(RegBank::Main))
                    );
                    let cross_af = matches!(
                        (dl.af_bank(), sl.af_bank()),
                        (Some(RegBank::Main), Some(RegBank::Alt))
                            | (Some(RegBank::Alt), Some(RegBank::Main))
                    );
                    let live_m = live_after_mask[ii];
                    if cross_gpr {
                        // Fast path 1: two consecutive same-direction cross-bank `Mov8`s moving
                        // both halves of one source pair into the matching halves of one dest pair
                        // lower to `push src_pair; exx; pop dst_pair; exx` (4B/29T vs 8B/32T or
                        // 12B/82T when `A` is live).
                        if ii + 1 < old_insts.len()
                            && let VmirInst::Mov8 { dst: d2, src: s2 } = old_insts[ii + 1]
                            && let (
                                PhysLoc::Reg8(dr1),
                                PhysLoc::Reg8(sr1),
                                PhysLoc::Reg8(dr2),
                                PhysLoc::Reg8(sr2),
                            ) = (dl, sl, func.allocated[&d2], func.allocated[&s2])
                            && let (Some(dp1), Some(sp1), Some(dp2), Some(sp2)) = (
                                dr1.parent_pair(),
                                sr1.parent_pair(),
                                dr2.parent_pair(),
                                sr2.parent_pair(),
                            )
                            && dp1 == dp2
                            && sp1 == sp2
                            && dr1 != dr2
                            && sr1 != sr2
                            && let (Some((dhi, _)), Some((shi, _))) = (dp1.halves(), sp1.halves())
                            && (dr1 == dhi) == (sr1 == shi)
                        {
                            let tmp_sp = alloc_temp_vreg(func, PhysLoc::Reg16(sp1));
                            let tmp_dp = alloc_temp_vreg(func, PhysLoc::Reg16(dp1));
                            new_insts.push(VmirInst::Push16(tmp_sp));
                            new_insts.push(VmirInst::Pop16(tmp_dp));
                            stats.cross_bank_moves_lowered += 2;
                            ii += 2;
                            continue;
                        }
                        // Transfer between Main GPR and Alt GPR via A (or A' if allowed & free);
                        // when A is live and A' unavailable, prefer `push src_pair; pop dst_pair`
                        // (4B/29T) if the half positions match and the destination partner half is
                        // dead, otherwise fall back to `push af; mov; mov; pop af` (6B/41T).
                        if !live_m.intersects(RegMask::A) {
                            let tmp_a = alloc_temp_vreg(func, PhysLoc::Reg8(PhysReg8::A));
                            new_insts.push(VmirInst::Mov8 { dst: tmp_a, src });
                            new_insts.push(VmirInst::Mov8 { dst, src: tmp_a });
                        } else if allowed_shadow_mask.contains(RegMask::A_ALT)
                            && !live_m.intersects(RegMask::A_ALT)
                        {
                            let tmp_a = alloc_temp_vreg(func, PhysLoc::Reg8(PhysReg8::AAlt));
                            new_insts.push(VmirInst::Mov8 { dst: tmp_a, src });
                            new_insts.push(VmirInst::Mov8 { dst, src: tmp_a });
                        } else if let (PhysLoc::Reg8(dr), PhysLoc::Reg8(sr)) = (dl, sl)
                            && let (Some(dp), Some(sp)) = (dr.parent_pair(), sr.parent_pair())
                            && let (Some((dhi, dlo)), Some((shi, _))) = (dp.halves(), sp.halves())
                            && (dr == dhi) == (sr == shi)
                            && !live_m.intersects(if dr == dhi { dlo.mask() } else { dhi.mask() })
                        {
                            let tmp_sp = alloc_temp_vreg(func, PhysLoc::Reg16(sp));
                            let tmp_dp = alloc_temp_vreg(func, PhysLoc::Reg16(dp));
                            new_insts.push(VmirInst::Push16(tmp_sp));
                            new_insts.push(VmirInst::Pop16(tmp_dp));
                        } else {
                            let tmp_a = alloc_temp_vreg(func, PhysLoc::Reg8(PhysReg8::A));
                            new_insts.push(VmirInst::PushAf(RegBank::Main));
                            new_insts.push(VmirInst::Mov8 { dst: tmp_a, src });
                            new_insts.push(VmirInst::Mov8 { dst, src: tmp_a });
                            new_insts.push(VmirInst::PopAf(RegBank::Main));
                        }
                        stats.cross_bank_moves_lowered += 1;
                    } else if cross_af {
                        // Transfer between A and A': prefer any free Main GPR, then any allowed
                        // free Alt GPR (0 stack, flag-preserving); else save/restore Main BC via
                        // stack (`push bc; ld c, a; ex af, af'; ld a, c; pop bc`) rather than
                        // `push af; pop af`, which would overwrite live flags in the target bank.
                        let free_gpr = PhysReg8::ALL_MAIN_GPR
                            .into_iter()
                            .find(|r| !live_m.intersects(r.mask()))
                            .or_else(|| {
                                PhysReg8::ALL_ALT_GPR.into_iter().find(|r| {
                                    allowed_shadow_mask.contains(r.mask())
                                        && !live_m.intersects(r.mask())
                                })
                            });
                        if let Some(r) = free_gpr {
                            let tmp_r = alloc_temp_vreg(func, PhysLoc::Reg8(r));
                            new_insts.push(VmirInst::Mov8 { dst: tmp_r, src });
                            new_insts.push(VmirInst::Mov8 { dst, src: tmp_r });
                        } else {
                            let tmp_bc = alloc_temp_vreg(func, PhysLoc::Reg16(PhysReg16::BC));
                            let tmp_c = alloc_temp_vreg(func, PhysLoc::Reg8(PhysReg8::C));
                            new_insts.push(VmirInst::Push16(tmp_bc));
                            new_insts.push(VmirInst::Mov8 { dst: tmp_c, src });
                            new_insts.push(VmirInst::Mov8 { dst, src: tmp_c });
                            new_insts.push(VmirInst::Pop16(tmp_bc));
                        }
                        stats.cross_bank_moves_lowered += 1;
                    } else {
                        new_insts.push(inst);
                    }
                }
                _ => new_insts.push(inst),
            }
            ii += 1;
        }
        // Batch consecutive same-direction cross-bank `(Push16(s), Pop16(d))` pairs (from `Mov16`,
        // matched `Mov8` pairs, or dead-partner `Mov8`s) into `push s1..sk; pop dk..d1` so one
        // `exx` transition serves the whole run.
        let mut batched = Vec::with_capacity(new_insts.len());
        let mut k = 0usize;
        while k < new_insts.len() {
            if k + 1 < new_insts.len()
                && let (VmirInst::Push16(s0), VmirInst::Pop16(d0)) =
                    (&new_insts[k], &new_insts[k + 1])
                && let (Some(sb), Some(db)) =
                    (func.allocated[s0].gpr_bank(), func.allocated[d0].gpr_bank())
                && matches!(
                    (sb, db),
                    (RegBank::Main, RegBank::Alt) | (RegBank::Alt, RegBank::Main)
                )
            {
                let mut run = vec![(*s0, *d0, func.allocated[d0])];
                let mut end = k + 2;
                while end + 1 < new_insts.len()
                    && let (VmirInst::Push16(si), VmirInst::Pop16(di)) =
                        (&new_insts[end], &new_insts[end + 1])
                    && func.allocated[si].gpr_bank() == Some(sb)
                    && func.allocated[di].gpr_bank() == Some(db)
                    && !run.iter().any(|&(_, _, pdl)| pdl == func.allocated[di])
                {
                    run.push((*si, *di, func.allocated[di]));
                    end += 2;
                }
                if run.len() >= 2 {
                    for &(s, _, _) in &run {
                        batched.push(VmirInst::Push16(s));
                    }
                    for &(_, d, _) in run.iter().rev() {
                        batched.push(VmirInst::Pop16(d));
                    }
                    k = end;
                    continue;
                }
            }
            batched.push(new_insts[k].clone());
            k += 1;
        }
        func.blocks[bi].insts = batched;
    }
}

/// Computes `(need_af, need_gpr)` required before executing `inst`.
fn inst_bank_need(func: &VmirFunction, inst: &VmirInst) -> (Option<RegBank>, Option<RegBank>) {
    match inst {
        VmirInst::PushAf(b) | VmirInst::PopAf(b) => return (Some(*b), None),
        VmirInst::ExAf | VmirInst::Exx | VmirInst::VolatileBegin | VmirInst::VolatileEnd => {
            return (None, None);
        }
        _ => {}
    }
    if inst.requires_main_bank() {
        return (Some(RegBank::Main), Some(RegBank::Main));
    }
    let mut need_af = None;
    let mut need_gpr = None;
    let mut record = |v: VReg| {
        if let Some(&loc) = func.allocated.get(&v) {
            if let Some(ab) = loc.af_bank() {
                need_af = Some(ab);
            }
            if let Some(gb) = loc.gpr_bank()
                && gb != RegBank::Shared
            {
                need_gpr = Some(gb);
            }
        }
    };
    inst.for_each_use(&mut record);
    inst.for_each_def(&mut record);
    (need_af, need_gpr)
}

fn term_bank_need(func: &VmirFunction, term: &VmirTerm) -> (Option<RegBank>, Option<RegBank>) {
    match term {
        VmirTerm::Ret { .. } | VmirTerm::Reti => (Some(RegBank::Main), Some(RegBank::Main)),
        VmirTerm::Djnz { counter_in, .. } => {
            let g = func
                .allocated
                .get(counter_in)
                .and_then(|l| l.gpr_bank())
                .filter(|&b| b != RegBank::Shared);
            (None, g)
        }
        VmirTerm::JpInd(v) => {
            let g = func
                .allocated
                .get(v)
                .and_then(|l| l.gpr_bank())
                .filter(|&b| b != RegBank::Shared);
            (None, g)
        }
        VmirTerm::Jump(_) | VmirTerm::CondJump { .. } | VmirTerm::Unreachable => (None, None),
    }
}

/// Returns `true` if `inst` acts as a scheduling barrier (calls, stack ops, explicit bank
/// switches, port/block I/O, interrupt control, or inline assembly).
fn is_sched_barrier(inst: &VmirInst) -> bool {
    matches!(
        inst,
        VmirInst::Call { .. }
            | VmirInst::CallInd { .. }
            | VmirInst::InlineAsm { .. }
            | VmirInst::SaveAcc(_)
            | VmirInst::RestoreAcc(_)
            | VmirInst::Push16(_)
            | VmirInst::SaveWord(_)
            | VmirInst::RestoreWord(_)
            | VmirInst::SaveByte(_)
            | VmirInst::RestoreByte(_)
            | VmirInst::PushByte8(_)
            | VmirInst::Pop16(_)
            | VmirInst::PushAf(_)
            | VmirInst::PopAf(_)
            | VmirInst::ExAf
            | VmirInst::Exx
            | VmirInst::ExDeHl
            | VmirInst::Ldi
            | VmirInst::Ldir
            | VmirInst::Di
            | VmirInst::Ei
            | VmirInst::PortIn { .. }
            | VmirInst::PortOut { .. }
            | VmirInst::PortInReg { .. }
            | VmirInst::PortOutReg { .. }
            | VmirInst::VolatileBegin
            | VmirInst::VolatileEnd
            | VmirInst::Nop
    )
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MemLoc {
    None,
    /// Non-address-taken private frame slot; never aliases other slots or general memory.
    PrivateSlot(FrameSlotId),
    /// Global, indirect, or address-taken memory access.
    Any,
}

fn mem_locs_alias(a: MemLoc, b: MemLoc) -> bool {
    match (a, b) {
        (MemLoc::None, _) | (_, MemLoc::None) => false,
        (MemLoc::PrivateSlot(x), MemLoc::PrivateSlot(y)) => x == y,
        (MemLoc::PrivateSlot(_), MemLoc::Any) | (MemLoc::Any, MemLoc::PrivateSlot(_)) => false,
        (MemLoc::Any, MemLoc::Any) => true,
    }
}

fn inst_mem_access(func: &VmirFunction, inst: &VmirInst) -> (MemLoc, MemLoc) {
    let slot_loc = |slot: FrameSlotId| {
        if func
            .frame_slots
            .get(slot.0 as usize)
            .is_some_and(|s| !s.addr_taken)
        {
            MemLoc::PrivateSlot(slot)
        } else {
            MemLoc::Any
        }
    };
    match *inst {
        VmirInst::LoadFrame8 { slot, .. } | VmirInst::LoadFrame16 { slot, .. } => {
            (slot_loc(slot), MemLoc::None)
        }
        VmirInst::StoreFrame8 { slot, .. } | VmirInst::StoreFrame16 { slot, .. } => {
            (MemLoc::None, slot_loc(slot))
        }
        VmirInst::LoadMem8 { .. }
        | VmirInst::LoadMem16 { .. }
        | VmirInst::LoadInd8 { .. }
        | VmirInst::LoadInd16 { .. }
        | VmirInst::Alu8 {
            rhs: VOp8::Ind { .. },
            ..
        }
        | VmirInst::Bit {
            target: VOp8::Ind { .. },
            ..
        } => (MemLoc::Any, MemLoc::None),
        VmirInst::StoreMem8 { .. }
        | VmirInst::StoreMem16 { .. }
        | VmirInst::StoreInd8 { .. }
        | VmirInst::StoreInd16 { .. } => (MemLoc::None, MemLoc::Any),
        VmirInst::RmwInd { .. } => (MemLoc::Any, MemLoc::Any),
        _ => (MemLoc::None, MemLoc::None),
    }
}

pub(super) fn inst_reads_flags(inst: &VmirInst) -> bool {
    matches!(
        inst,
        VmirInst::AdcHl { .. }
            | VmirInst::SbcHl { .. }
            | VmirInst::Rla { .. }
            | VmirInst::Rra { .. }
            | VmirInst::Shift8 {
                op: ShiftOp::Rl | ShiftOp::Rr,
                ..
            }
            | VmirInst::Alu8 {
                op: AluOp8::Adc | AluOp8::Sbc,
                ..
            }
    )
}

pub(super) fn inst_writes_flags(inst: &VmirInst) -> bool {
    matches!(
        inst,
        VmirInst::Alu8 { .. }
            | VmirInst::Inc8 { .. }
            | VmirInst::Dec8 { .. }
            | VmirInst::Add16 { .. }
            | VmirInst::AdcHl { .. }
            | VmirInst::SbcHl { .. }
            | VmirInst::Shift8 { .. }
            | VmirInst::Bit { .. }
            | VmirInst::Neg { .. }
            | VmirInst::Cpl { .. }
            | VmirInst::Rlca { .. }
            | VmirInst::Rrca { .. }
            | VmirInst::Rla { .. }
            | VmirInst::Rra { .. }
            | VmirInst::PortInReg { .. }
            | VmirInst::ClearCarry
    ) || matches!(inst, VmirInst::RmwInd { op, .. } if op.writes_flags())
        || matches!(inst, VmirInst::Call { target, .. } if target == "__aun_cmp_s16")
}

/// Counts total `(ex af, af' + exx)` bank transitions and final GPR bank across `order`.
fn simulate_region_switches(
    order: &[usize],
    needs: &[(Option<RegBank>, Option<RegBank>)],
    init_af: Option<RegBank>,
    init_gpr: Option<RegBank>,
) -> (u32, Option<RegBank>, Option<RegBank>) {
    let mut cur_af = init_af;
    let mut cur_gpr = init_gpr;
    let mut sw = 0u32;
    for &idx in order {
        let (naf, ngpr) = needs[idx];
        if let Some(a) = naf {
            if let Some(ca) = cur_af
                && ca != a
            {
                sw += 1;
            }
            cur_af = Some(a);
        }
        if let Some(g) = ngpr {
            if let Some(cg) = cur_gpr
                && cg != g
            {
                sw += 1;
            }
            cur_gpr = Some(g);
        }
    }
    (sw, cur_af, cur_gpr)
}

/// Reorders independent instructions inside each barrier-free scheduling region (`<= 64` insts)
/// using exact physical `RegMask` RAW/WAR/WAW, slot-disambiguated memory dependencies, and
/// flag-order dependencies to batch same-bank operations and eliminate mid-block `exx` flips.
/// Strictly monotone: leaves a region unchanged unless switch count strictly decreases (or ties
/// while aligning the final GPR bank with the block terminator).
fn schedule_blocks_for_bank_cohesion(func: &mut VmirFunction, entry_states: &[BankState]) {
    const MAX_REGION: usize = 64;
    for (bi, &entry_state) in entry_states.iter().enumerate() {
        let n = func.blocks[bi].insts.len();
        if n < 2 {
            continue;
        }
        let term_end_gpr = term_bank_need(func, &func.blocks[bi].term).1;
        let term_reads_flags = matches!(
            func.blocks[bi].term,
            VmirTerm::CondJump { .. } | VmirTerm::Ret { cond: Some(_), .. }
        );
        let mut prev_af = Some(entry_state.af);
        let mut prev_gpr = Some(entry_state.gpr);

        let mut in_volatile = 0usize;
        let mut pos = 0usize;
        while pos < n {
            let inst = &func.blocks[bi].insts[pos];
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    pos += 1;
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    pos += 1;
                    continue;
                }
                _ => {}
            }
            if in_volatile > 0 || is_sched_barrier(inst) {
                match inst {
                    VmirInst::ExAf => {
                        prev_af = prev_af.map(|b| match b {
                            RegBank::Main => RegBank::Alt,
                            _ => RegBank::Main,
                        });
                    }
                    VmirInst::Exx => {
                        prev_gpr = prev_gpr.map(|b| match b {
                            RegBank::Main => RegBank::Alt,
                            _ => RegBank::Main,
                        });
                    }
                    _ => {
                        let (naf, ngpr) = inst_bank_need(func, inst);
                        if naf.is_some() {
                            prev_af = naf;
                        }
                        if ngpr.is_some() {
                            prev_gpr = ngpr;
                        }
                    }
                }
                pos += 1;
                continue;
            }
            let start = pos;
            while pos < n
                && pos - start < MAX_REGION
                && !is_sched_barrier(&func.blocks[bi].insts[pos])
            {
                pos += 1;
            }
            let end = pos;
            let m = end - start;
            if m < 2 {
                let (naf, ngpr) = inst_bank_need(func, &func.blocks[bi].insts[start]);
                if naf.is_some() {
                    prev_af = naf;
                }
                if ngpr.is_some() {
                    prev_gpr = ngpr;
                }
                continue;
            }

            let mut needs = Vec::with_capacity(m);
            let mut has_main_gpr = false;
            let mut has_alt_gpr = false;
            let mut has_main_af = false;
            let mut has_alt_af = false;
            for inst in &func.blocks[bi].insts[start..end] {
                let (naf, ngpr) = inst_bank_need(func, inst);
                if naf == Some(RegBank::Main) {
                    has_main_af = true;
                } else if naf == Some(RegBank::Alt) {
                    has_alt_af = true;
                }
                if ngpr == Some(RegBank::Main) {
                    has_main_gpr = true;
                } else if ngpr == Some(RegBank::Alt) {
                    has_alt_gpr = true;
                }
                needs.push((naf, ngpr));
            }
            let is_last_region = end == n;
            let region_mixed = (has_main_gpr && has_alt_gpr) || (has_main_af && has_alt_af);
            if !region_mixed {
                let orig_order: Vec<usize> = (0..m).collect();
                let (_, end_af, end_gpr) =
                    simulate_region_switches(&orig_order, &needs, prev_af, prev_gpr);
                prev_af = end_af;
                prev_gpr = end_gpr;
                continue;
            }

            let mut uses_m = vec![RegMask::NONE; m];
            let mut defs_m = vec![RegMask::NONE; m];
            let mut rmem = vec![MemLoc::None; m];
            let mut wmem = vec![MemLoc::None; m];
            let mut rflg = vec![false; m];
            let mut wflg = vec![false; m];
            for (k, inst) in func.blocks[bi].insts[start..end].iter().enumerate() {
                inst.for_each_use(|v| {
                    if let Some(&loc) = func.allocated.get(&v) {
                        uses_m[k] = uses_m[k].union(loc.mask());
                    }
                });
                inst.for_each_def(|v| {
                    if let Some(&loc) = func.allocated.get(&v) {
                        defs_m[k] = defs_m[k].union(loc.mask());
                    }
                });
                let (rl, wl) = inst_mem_access(func, inst);
                rmem[k] = rl;
                wmem[k] = wl;
                rflg[k] = inst_reads_flags(inst);
                wflg[k] = inst_writes_flags(inst);
            }

            let mut flags_live_after = vec![false; m];
            let mut flg_live = is_last_region && term_reads_flags;
            for k in (0..m).rev() {
                flags_live_after[k] = flg_live;
                if wflg[k] {
                    flg_live = false;
                }
                if rflg[k] {
                    flg_live = true;
                }
            }

            let mut succ_mask = [0u64; MAX_REGION];
            let mut in_deg = [0u8; MAX_REGION];
            for i in 0..m {
                for j in (i + 1)..m {
                    let reg_dep = defs_m[i].intersects(uses_m[j])
                        || uses_m[i].intersects(defs_m[j])
                        || defs_m[i].intersects(defs_m[j]);
                    let mem_dep = mem_locs_alias(wmem[i], rmem[j])
                        || mem_locs_alias(wmem[i], wmem[j])
                        || mem_locs_alias(rmem[i], wmem[j]);
                    let flg_dep = (wflg[i] && (rflg[j] || wflg[j])) || (rflg[i] && wflg[j]);
                    // Z80 `ex af, af'` swaps `F` along with `A`: never slide an AF-banked
                    // instruction into a live-flag window `[w, r]` (including before a
                    // flag-reading block terminator like `CondJump`).
                    let af_flag_dep = (wflg[j]
                        && flags_live_after[j]
                        && needs[i].0.is_some()
                        && needs[i].0 != needs[j].0)
                        || (rflg[i] && needs[j].0.is_some() && needs[j].0 != needs[i].0);
                    if reg_dep || mem_dep || flg_dep || af_flag_dep {
                        succ_mask[i] |= 1u64 << j;
                        in_deg[j] += 1;
                    }
                }
            }

            let mut ready: u64 = 0;
            for (k, &deg) in in_deg.iter().enumerate().take(m) {
                if deg == 0 {
                    ready |= 1u64 << k;
                }
            }
            let mut cur_af = prev_af;
            let mut cur_gpr = prev_gpr;
            let mut sched = Vec::with_capacity(m);
            for _ in 0..m {
                let mut best_k = usize::MAX;
                let mut best_key = (u8::MAX, u8::MAX, usize::MAX);
                let mut rem = ready;
                while rem != 0 {
                    let k = rem.trailing_zeros() as usize;
                    rem &= rem - 1;
                    let (naf, ngpr) = needs[k];
                    let af_sw = u8::from(naf.is_some() && cur_af.is_some() && naf != cur_af);
                    let gpr_sw = u8::from(ngpr.is_some() && cur_gpr.is_some() && ngpr != cur_gpr);
                    let sw = af_sw + gpr_sw;
                    let defer_term = u8::from(
                        sw > 0 && is_last_region && term_end_gpr.is_some() && ngpr == term_end_gpr,
                    );
                    let key = (sw, defer_term, k);
                    if key < best_key {
                        best_key = key;
                        best_k = k;
                    }
                }
                debug_assert!(best_k < m);
                ready &= !(1u64 << best_k);
                sched.push(best_k);
                let (naf, ngpr) = needs[best_k];
                if naf.is_some() {
                    cur_af = naf;
                }
                if ngpr.is_some() {
                    cur_gpr = ngpr;
                }
                let mut sm = succ_mask[best_k];
                while sm != 0 {
                    let s = sm.trailing_zeros() as usize;
                    sm &= sm - 1;
                    in_deg[s] -= 1;
                    if in_deg[s] == 0 {
                        ready |= 1u64 << s;
                    }
                }
            }

            let orig_order: Vec<usize> = (0..m).collect();
            let (orig_sw, orig_end_af, orig_end_gpr) =
                simulate_region_switches(&orig_order, &needs, prev_af, prev_gpr);
            let (sched_sw, sched_end_af, sched_end_gpr) =
                simulate_region_switches(&sched, &needs, prev_af, prev_gpr);
            let better_tail = sched_sw == orig_sw
                && is_last_region
                && term_end_gpr.is_some()
                && sched_end_gpr == term_end_gpr
                && orig_end_gpr != term_end_gpr;
            if sched_sw < orig_sw || better_tail {
                let snapshot: Vec<VmirInst> = func.blocks[bi].insts[start..end].to_vec();
                for (dst_off, &src_k) in sched.iter().enumerate() {
                    func.blocks[bi].insts[start + dst_off] = snapshot[src_k].clone();
                }
                prev_af = sched_end_af;
                prev_gpr = sched_end_gpr;
            } else {
                prev_af = orig_end_af;
                prev_gpr = orig_end_gpr;
            }
        }
    }
}

/// Solves weighted per-block canonical entry [`BankState`]s across `func`'s CFG so both pure-`Alt`
/// loops and mixed-bank loops whose entry/back-edge use `Alt` avoid redundant `exx` / `ex af, af'`
/// switches on hot edges, while keeping `bb0 == Main` and avoiding unnecessary conditional edge
/// splits or pulling Main-bank `Djnz` latches into `Alt`.
fn compute_block_entry_states(
    func: &VmirFunction,
    vcfg: &VmirCfg,
    flags: &super::flags::FlagLiveness,
) -> Vec<BankState> {
    let nb = func.blocks.len();
    let mut states = vec![BankState::MAIN; nb];
    if nb <= 1 {
        return states;
    }

    let mut first_af: Vec<Option<RegBank>> = vec![None; nb];
    let mut last_af: Vec<Option<RegBank>> = vec![None; nb];
    let mut first_gpr: Vec<Option<RegBank>> = vec![None; nb];
    let mut last_gpr: Vec<Option<RegBank>> = vec![None; nb];
    let mut forbid_alt_af = vec![false; nb];
    let mut has_explicit_switch = vec![false; nb];

    for (bi, bb) in func.blocks.iter().enumerate() {
        for inst in &bb.insts {
            if matches!(inst, VmirInst::ExAf | VmirInst::Exx) {
                has_explicit_switch[bi] = true;
            }
            let (af, gpr) = inst_bank_need(func, inst);
            if let Some(b) = af {
                first_af[bi].get_or_insert(b);
                last_af[bi] = Some(b);
            }
            if let Some(b) = gpr {
                first_gpr[bi].get_or_insert(b);
                last_gpr[bi] = Some(b);
            }
        }
        match bb.term {
            VmirTerm::Ret { cond, .. } => {
                if cond.is_some() {
                    forbid_alt_af[bi] = true;
                }
                first_af[bi].get_or_insert(RegBank::Main);
                last_af[bi] = Some(RegBank::Main);
                first_gpr[bi].get_or_insert(RegBank::Main);
                last_gpr[bi] = Some(RegBank::Main);
            }
            VmirTerm::Reti => {
                first_af[bi].get_or_insert(RegBank::Main);
                last_af[bi] = Some(RegBank::Main);
                first_gpr[bi].get_or_insert(RegBank::Main);
                last_gpr[bi] = Some(RegBank::Main);
            }
            VmirTerm::Djnz { .. } => {
                // `Djnz` counter bank is modeled explicitly on outgoing edges so a Main-bank
                // loop with an Alt `B'` counter still emits the zero-trampoline `exx; dec b; exx`.
            }
            _ => {
                let (taf, tgpr) = term_bank_need(func, &bb.term);
                if let Some(b) = taf {
                    first_af[bi].get_or_insert(b);
                    last_af[bi] = Some(b);
                }
                if let Some(b) = tgpr {
                    first_gpr[bi].get_or_insert(b);
                    last_gpr[bi] = Some(b);
                }
            }
        }
    }

    // Seed pure-Alt blocks to `Alt` first so loop back-edge fixed-point starts from the natural
    // Alt basin rather than getting trapped in a local all-Main minimum.
    for bi in 1..nb {
        if has_explicit_switch[bi] {
            continue;
        }
        if !forbid_alt_af[bi]
            && first_af[bi] == Some(RegBank::Alt)
            && last_af[bi] == Some(RegBank::Alt)
        {
            states[bi].af = RegBank::Alt;
        }
        if first_gpr[bi] == Some(RegBank::Alt) && last_gpr[bi] == Some(RegBank::Alt) {
            states[bi].gpr = RegBank::Alt;
        }
    }

    // Bounded fixed-point refinement (max 8 passes, O(E) per pass).
    for _ in 0..8 {
        let mut changed = false;
        for bi in 1..nb {
            if has_explicit_switch[bi] {
                continue;
            }
            let bw = vcfg.block_weight(bi);

            // 1. Optimize GPR entry bank (`Main` vs `Alt`).
            let gpr_cost = |cand: RegBank, cur_states: &[BankState]| -> u64 {
                let mut cost = 0u64;
                if let Some(fg) = first_gpr[bi]
                    && fg != cand
                {
                    cost = cost.saturating_add(bw);
                }
                for &p in &vcfg.preds[bi] {
                    let pw = vcfg.block_weight(p);
                    let p_entry = if p == bi { cand } else { cur_states[p].gpr };
                    match func.blocks[p].term {
                        VmirTerm::Jump(_) => {
                            let out_g = last_gpr[p].unwrap_or(p_entry);
                            if out_g != cand {
                                cost = cost.saturating_add(pw);
                            }
                        }
                        VmirTerm::CondJump {
                            then_bb, else_bb, ..
                        } => {
                            let out_g = last_gpr[p].unwrap_or(p_entry);
                            if out_g != cand {
                                let ti = vcfg.block_idx[&then_bb];
                                let ei = vcfg.block_idx[&else_bb];
                                let other_i = if ti == bi { ei } else { ti };
                                let other_g = if other_i == bi {
                                    cand
                                } else {
                                    cur_states[other_i].gpr
                                };
                                // When both targets agree on `cand`, one pre-branch `exx` serves
                                // both edges (1x); otherwise a split-edge trampoline is required (4x).
                                let mult = if other_g == cand { 1 } else { 4 };
                                cost = cost.saturating_add(pw.saturating_mul(mult));
                            }
                        }
                        VmirTerm::Djnz {
                            counter_in,
                            target,
                            fallthrough,
                            ..
                        } => {
                            let out_g = last_gpr[p].unwrap_or(p_entry);
                            let need_g = func
                                .allocated
                                .get(&counter_in)
                                .and_then(|l| l.gpr_bank())
                                .filter(|&b| b != RegBank::Shared)
                                .unwrap_or(out_g);
                            let ti = vcfg.block_idx[&target];
                            let fi = vcfg.block_idx[&fallthrough];
                            let t_g = if ti == bi { cand } else { cur_states[ti].gpr };
                            let f_g = if fi == bi { cand } else { cur_states[fi].gpr };
                            if need_g != t_g && t_g == f_g {
                                // Compact `exx; dec b; exx; jr nz` lowering: 2 switches, 0 splits.
                                cost = cost.saturating_add(pw.saturating_mul(2));
                            } else if need_g != cand {
                                // Forces trampoline on a `Djnz` edge (4x).
                                cost = cost.saturating_add(pw.saturating_mul(4));
                            }
                        }
                        _ => {
                            let out_g = last_gpr[p].unwrap_or(p_entry);
                            if out_g != cand {
                                cost = cost.saturating_add(pw);
                            }
                        }
                    }
                }
                if first_gpr[bi].is_none() {
                    // Pass-through block (e.g. Djnz-only latch or empty merge): respect successors.
                    for &s in &vcfg.succs[bi] {
                        if s != bi && cur_states[s].gpr != cand {
                            cost = cost.saturating_add(bw);
                        }
                    }
                }
                cost
            };
            let next_gpr = if gpr_cost(RegBank::Alt, &states) < gpr_cost(RegBank::Main, &states) {
                RegBank::Alt
            } else {
                RegBank::Main
            };
            if next_gpr != states[bi].gpr {
                states[bi].gpr = next_gpr;
                changed = true;
            }

            // 2. Optimize AF entry bank (`Main` vs `Alt`), respecting Z80's F-flag rule.
            //    Blocks with incoming live flags (`flags.has_live_in(bi)`, e.g. `jp pe -> jp m/p`
            //    signed 16-bit compare) must inherit their predecessors' outgoing AF bank so no
            //    `ex af, af'` is ever inserted on the incoming edge.
            if flags.has_live_in(bi) {
                let mut pred_af: Option<RegBank> = None;
                let mut consistent = !vcfg.preds[bi].is_empty();
                for &p in &vcfg.preds[bi] {
                    if p == bi {
                        continue;
                    }
                    let out_a = last_af[p].unwrap_or(states[p].af);
                    match pred_af {
                        None => pred_af = Some(out_a),
                        Some(prev) if prev != out_a => {
                            consistent = false;
                            break;
                        }
                        _ => {}
                    }
                }
                let next_af = if consistent {
                    pred_af.unwrap_or(RegBank::Main)
                } else {
                    RegBank::Main
                };
                if next_af != states[bi].af {
                    states[bi].af = next_af;
                    changed = true;
                }
                continue;
            }
            //    Also allow `AF=Alt` entry for a `first_af == Main` block when every incoming
            //    predecessor already exits in `AF=Alt` (e.g. a taken arm of a `CondJump` testing
            //    `A'`), so lazy `ex af, af'` sits inside the taken block with zero trampoline and
            //    zero `Main -> Alt -> Main` round-trips.
            let all_preds_alt_af = !vcfg.preds[bi].is_empty()
                && vcfg.preds[bi]
                    .iter()
                    .all(|&p| p != bi && last_af[p].unwrap_or(states[p].af) == RegBank::Alt);
            if !forbid_alt_af[bi]
                && (first_af[bi] == Some(RegBank::Alt)
                    || first_af[bi].is_none()
                    || all_preds_alt_af)
            {
                let af_cost = |cand: RegBank, cur_states: &[BankState]| -> u64 {
                    let mut cost = 0u64;
                    if let Some(fa) = first_af[bi]
                        && fa != cand
                    {
                        cost = cost.saturating_add(bw);
                    }
                    for &p in &vcfg.preds[bi] {
                        let pw = vcfg.block_weight(p);
                        let p_entry = if p == bi { cand } else { cur_states[p].af };
                        let out_a = last_af[p].unwrap_or(p_entry);
                        if out_a != cand {
                            let mult = if matches!(func.blocks[p].term, VmirTerm::CondJump { .. }) {
                                6
                            } else {
                                1
                            };
                            cost = cost.saturating_add(pw.saturating_mul(mult));
                        }
                    }
                    if first_af[bi].is_none() {
                        for &s in &vcfg.succs[bi] {
                            if s != bi && cur_states[s].af != cand {
                                cost = cost.saturating_add(bw);
                            }
                        }
                    }
                    cost
                };
                let next_af = if af_cost(RegBank::Alt, &states) < af_cost(RegBank::Main, &states) {
                    RegBank::Alt
                } else {
                    RegBank::Main
                };
                if next_af != states[bi].af {
                    states[bi].af = next_af;
                    changed = true;
                }
            } else if states[bi].af != RegBank::Main {
                states[bi].af = RegBank::Main;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    states
}

fn emit_transition(
    out: &mut Vec<VmirInst>,
    cur: &mut BankState,
    target: BankState,
    allow_af: bool,
    allow_gpr: bool,
    stats: &mut ShadowSwitchStats,
) {
    if allow_af && cur.af != target.af {
        out.push(VmirInst::ExAf);
        cur.af = target.af;
        stats.ex_af_inserted += 1;
    }
    if allow_gpr && cur.gpr != target.gpr {
        out.push(VmirInst::Exx);
        cur.gpr = target.gpr;
        stats.exx_inserted += 1;
    }
}

fn insert_lazy_switches(
    func: &mut VmirFunction,
    vcfg: &VmirCfg,
    flags: &super::flags::FlagLiveness,
    entry_states: &[BankState],
    stats: &mut ShadowSwitchStats,
) -> Result<(), String> {
    let mut next_bid = func.blocks.iter().map(|b| b.id.0).max().unwrap_or(0) + 1;
    let mut trampolines: Vec<VmirBlock> = Vec::new();
    let mut tramp_cache: HashMap<(BankState, VBlockId), VBlockId> = HashMap::new();
    // Snapshot empty unconditional `Ret` blocks so trampolines can emit `exx; ret` directly
    // instead of jumping through an extra block (`exx; jr ret_bb`).
    let empty_rets: HashMap<VBlockId, Vec<(VReg, PhysLoc)>> = func
        .blocks
        .iter()
        .filter_map(|b| {
            if b.insts.is_empty()
                && let VmirTerm::Ret { cond: None, vals } = &b.term
            {
                Some((b.id, vals.clone()))
            } else {
                None
            }
        })
        .collect();
    let nb = func.blocks.len();

    let mut make_trampoline = |from_state: BankState,
                               to_bb: VBlockId,
                               to_state: BankState,
                               stats: &mut ShadowSwitchStats|
     -> VBlockId {
        if let Some(&existing) = tramp_cache.get(&(from_state, to_bb)) {
            return existing;
        }
        let mut cur = from_state;
        let mut insts = Vec::new();
        let term = if let Some(ret_vals) = empty_rets.get(&to_bb)
            && to_state == BankState::MAIN
        {
            emit_transition(&mut insts, &mut cur, BankState::MAIN, true, true, stats);
            VmirTerm::Ret {
                cond: None,
                vals: ret_vals.clone(),
            }
        } else {
            emit_transition(&mut insts, &mut cur, to_state, true, true, stats);
            VmirTerm::Jump(to_bb)
        };
        let tid = VBlockId(next_bid);
        next_bid += 1;
        trampolines.push(VmirBlock {
            id: tid,
            label: None,
            insts,
            term,
        });
        tramp_cache.insert((from_state, to_bb), tid);
        stats.split_edges += 1;
        tid
    };

    for bi in 0..nb {
        let mut cur = entry_states[bi];
        let mut flag_bank: Option<RegBank> = flags.has_live_in(bi).then_some(cur.af);
        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len() + 4);

        for inst in old_insts {
            match inst {
                VmirInst::ExAf => {
                    cur.af = match cur.af {
                        RegBank::Main => RegBank::Alt,
                        _ => RegBank::Main,
                    };
                    new_insts.push(inst);
                    continue;
                }
                VmirInst::Exx => {
                    cur.gpr = match cur.gpr {
                        RegBank::Main => RegBank::Alt,
                        _ => RegBank::Main,
                    };
                    new_insts.push(inst);
                    continue;
                }
                _ => {}
            }
            let (need_af, need_gpr) = inst_bank_need(func, &inst);
            let want_af = if inst_reads_flags(&inst)
                && let Some(fb) = flag_bank
            {
                if let Some(naf) = need_af
                    && naf != fb
                {
                    return Err(format!(
                        "{}: bb{}: flag consumer requires AF bank {:?} but live flags are in {:?}",
                        func.name, func.blocks[bi].id.0, naf, fb
                    ));
                }
                fb
            } else {
                need_af.unwrap_or(cur.af)
            };
            let want = BankState {
                af: want_af,
                gpr: need_gpr.unwrap_or(cur.gpr),
            };
            emit_transition(&mut new_insts, &mut cur, want, true, true, stats);
            let writes_flags = inst_writes_flags(&inst);
            let clobbers_flags = match inst {
                VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. } => {
                    true
                }
                VmirInst::PopAf(b) => flag_bank == Some(b),
                _ => false,
            };
            new_insts.push(inst);
            if writes_flags {
                flag_bank = Some(cur.af);
            } else if clobbers_flags {
                flag_bank = None;
            }
        }

        // Satisfy terminator's own bank needs and reconcile outgoing edges with successor entry states.
        let mut term = std::mem::replace(&mut func.blocks[bi].term, VmirTerm::Unreachable);
        match &mut term {
            VmirTerm::Ret { cond, .. } => {
                if cond.is_some()
                    && let Some(fb) = flag_bank
                    && cur.af != fb
                {
                    let cur_gpr = cur.gpr;
                    emit_transition(
                        &mut new_insts,
                        &mut cur,
                        BankState {
                            af: fb,
                            gpr: cur_gpr,
                        },
                        true,
                        false,
                        stats,
                    );
                }
                if cond.is_some() && cur.af != RegBank::Main {
                    return Err(format!(
                        "{}: conditional Ret encountered in Alt AF bank (unsupported)",
                        func.name
                    ));
                }
                emit_transition(
                    &mut new_insts,
                    &mut cur,
                    BankState::MAIN,
                    cond.is_none(),
                    true,
                    stats,
                );
            }
            VmirTerm::Reti => {
                emit_transition(&mut new_insts, &mut cur, BankState::MAIN, true, true, stats);
            }
            VmirTerm::JpInd(v) => {
                let g = func
                    .allocated
                    .get(v)
                    .and_then(|l| l.gpr_bank())
                    .filter(|&b| b != RegBank::Shared)
                    .unwrap_or(cur.gpr);
                let want = BankState { af: cur.af, gpr: g };
                emit_transition(&mut new_insts, &mut cur, want, false, true, stats);
            }
            VmirTerm::Jump(target) => {
                let want = entry_states[vcfg.block_idx[target]];
                emit_transition(&mut new_insts, &mut cur, want, true, true, stats);
            }
            VmirTerm::CondJump {
                then_bb, else_bb, ..
            } => {
                // If an intervening instruction switched AF bank after the flag producer,
                // switch back to `flag_bank` BEFORE CondJump so it tests the producer's `F`!
                if let Some(fb) = flag_bank
                    && cur.af != fb
                {
                    let cur_gpr = cur.gpr;
                    emit_transition(
                        &mut new_insts,
                        &mut cur,
                        BankState {
                            af: fb,
                            gpr: cur_gpr,
                        },
                        true,
                        false,
                        stats,
                    );
                }
                let st_then = entry_states[vcfg.block_idx[then_bb]];
                let st_else = entry_states[vcfg.block_idx[else_bb]];
                // `exx` preserves Z80 flags, so if both targets agree on GPR bank, switch before branch!
                if st_then.gpr == st_else.gpr && st_then.gpr != cur.gpr {
                    let want = BankState {
                        af: cur.af,
                        gpr: st_then.gpr,
                    };
                    emit_transition(&mut new_insts, &mut cur, want, false, true, stats);
                }
                // NEVER emit `ex af, af'` away from `flag_bank` before CondJump; split edges instead.
                if cur != st_then {
                    *then_bb = make_trampoline(cur, *then_bb, st_then, stats);
                }
                if cur != st_else {
                    *else_bb = make_trampoline(cur, *else_bb, st_else, stats);
                }
            }
            VmirTerm::Djnz {
                counter_in,
                counter_out,
                target,
                fallthrough,
            } => {
                // `djnz` requires the counter's GPR bank (`B` or `B'`) and does NOT read/write F.
                let cin = *counter_in;
                let cout = *counter_out;
                let tgt = *target;
                let fall = *fallthrough;
                let need_g = func
                    .allocated
                    .get(&cin)
                    .and_then(|l| l.gpr_bank())
                    .filter(|&b| b != RegBank::Shared)
                    .unwrap_or(cur.gpr);
                let st_target = entry_states[vcfg.block_idx[&tgt]];
                let st_fall = entry_states[vcfg.block_idx[&fall]];
                let pre_af = if st_target.af == st_fall.af {
                    st_target.af
                } else {
                    cur.af
                };
                if need_g != st_target.gpr && st_target.gpr == st_fall.gpr {
                    // Counter lives in the opposite GPR bank (e.g. `B'` across a Main-bank loop
                    // body & call). Since Z80 `exx` preserves `F` flags, `exx; dec b; exx; jr nz`
                    // avoids splitting both loop-back and exit edges into trampoline blocks!
                    emit_transition(
                        &mut new_insts,
                        &mut cur,
                        BankState {
                            af: pre_af,
                            gpr: need_g,
                        },
                        true,
                        true,
                        stats,
                    );
                    new_insts.push(VmirInst::Dec8 {
                        dst: cout,
                        src: cin,
                    });
                    let cur_af = cur.af;
                    emit_transition(
                        &mut new_insts,
                        &mut cur,
                        BankState {
                            af: cur_af,
                            gpr: st_target.gpr,
                        },
                        false,
                        true,
                        stats,
                    );
                    let mut then_bb = tgt;
                    let mut else_bb = fall;
                    if cur != st_target {
                        then_bb = make_trampoline(cur, tgt, st_target, stats);
                    }
                    if cur != st_fall {
                        else_bb = make_trampoline(cur, fall, st_fall, stats);
                    }
                    term = VmirTerm::CondJump {
                        cond: Cond::NZ,
                        then_bb,
                        else_bb,
                    };
                } else {
                    emit_transition(
                        &mut new_insts,
                        &mut cur,
                        BankState {
                            af: pre_af,
                            gpr: need_g,
                        },
                        true,
                        true,
                        stats,
                    );
                    if cur != st_target {
                        *target = make_trampoline(cur, tgt, st_target, stats);
                    }
                    if cur != st_fall {
                        *fallthrough = make_trampoline(cur, fall, st_fall, stats);
                    }
                }
            }
            VmirTerm::Unreachable => {}
        }

        func.blocks[bi].insts = new_insts;
        func.blocks[bi].term = term;
    }

    func.blocks.extend(trampolines);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lower_cross_bank_moves_uses_phys_liveness_after_elim() {
        // Simulate post-allocation VMIR after `eliminate_redundant_moves` deleted `a_alias = Mov8(a_src)`:
        // `a_alias` is still referenced in `Ret` (so VReg-level `VmirLiveness` would falsely treat
        // `a_alias` / `RegMask::A` as live across the cross-bank `Mov8`), while `a_live` is
        // overwritten right after the cross-bank copy so physical `A` is genuinely dead across it.
        let mut f = VmirFunction::new(0, "phys_live", "phys_live");
        let a_ghost = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
        let b_main = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
        let d_alt = f.new_vreg(RegClass::Fixed8(PhysReg8::DAlt));
        f.entry_params.push((b_main, PhysLoc::Reg8(PhysReg8::B)));
        f.allocated.insert(a_ghost, PhysLoc::Reg8(PhysReg8::A));
        f.allocated.insert(b_main, PhysLoc::Reg8(PhysReg8::B));
        f.allocated.insert(d_alt, PhysLoc::Reg8(PhysReg8::DAlt));
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Mov8 {
                    dst: d_alt,
                    src: b_main,
                },
                VmirInst::Const8 {
                    dst: a_ghost,
                    val: 0x42,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(a_ghost, PhysLoc::Reg8(PhysReg8::A))],
            },
        });
        let stats = run_shadow_mode_switching(&mut f, RegMask::SHADOW_ALL)
            .expect("shadow mode switching should succeed");
        assert_eq!(stats.cross_bank_moves_lowered, 1);
        assert_eq!(
            stats.ex_af_inserted, 0,
            "physical `A` is dead across the cross-bank copy, so no `ex af, af'` should be emitted"
        );
        assert!(
            !f.clobber_mask.intersects(RegMask::SHADOW_AF),
            "must not clobber A' when A is dead"
        );
    }

    #[test]
    fn lower_cross_bank_moves_batches_consecutive_same_direction_mov16() {
        let mut f = VmirFunction::new(0, "batch16", "batch16");
        let bc_m = f.new_vreg(RegClass::Fixed16(PhysReg16::BC));
        let de_m = f.new_vreg(RegClass::Fixed16(PhysReg16::DE));
        let bc_a = f.new_vreg(RegClass::Fixed16(PhysReg16::BCAlt));
        let de_a = f.new_vreg(RegClass::Fixed16(PhysReg16::DEAlt));
        let hl_a = f.new_vreg(RegClass::Fixed16(PhysReg16::HLAlt));
        let ret = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
        f.entry_params.push((bc_m, PhysLoc::Reg16(PhysReg16::BC)));
        f.entry_params.push((de_m, PhysLoc::Reg16(PhysReg16::DE)));
        f.allocated.insert(bc_m, PhysLoc::Reg16(PhysReg16::BC));
        f.allocated.insert(de_m, PhysLoc::Reg16(PhysReg16::DE));
        f.allocated.insert(bc_a, PhysLoc::Reg16(PhysReg16::BCAlt));
        f.allocated.insert(de_a, PhysLoc::Reg16(PhysReg16::DEAlt));
        f.allocated.insert(hl_a, PhysLoc::Reg16(PhysReg16::HLAlt));
        f.allocated.insert(ret, PhysLoc::Reg16(PhysReg16::HL));
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Mov16 {
                    dst: bc_a,
                    src: bc_m,
                },
                VmirInst::Mov16 {
                    dst: de_a,
                    src: de_m,
                },
                VmirInst::Const16 {
                    dst: hl_a,
                    val: SymExpr::Addr(0x1000),
                },
                VmirInst::Add16 {
                    dst: hl_a,
                    lhs: hl_a,
                    rhs: bc_a,
                },
                VmirInst::Add16 {
                    dst: hl_a,
                    lhs: hl_a,
                    rhs: de_a,
                },
                VmirInst::Mov16 {
                    dst: ret,
                    src: hl_a,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(ret, PhysLoc::Reg16(PhysReg16::HL))],
            },
        });
        let stats = run_shadow_mode_switching(&mut f, RegMask::SHADOW_ALL)
            .expect("batched Mov16 lowering should succeed");
        assert_eq!(stats.cross_bank_moves_lowered, 3);
        // Two batched `Main -> Alt` copies share one `exx`, then one `Alt -> Main` copy uses one
        // `exx` to return to Main (2 `exx` total instead of 4!).
        assert_eq!(
            stats.exx_inserted, 2,
            "consecutive same-direction Mov16 copies should share a single `exx` transition"
        );
        // Verify LIFO stack order: Push16(bc_m), Push16(de_m), Exx, Pop16(de_a), Pop16(bc_a).
        let insts = &f.blocks[0].insts;
        assert!(matches!(insts[0], VmirInst::Push16(v) if v == bc_m));
        assert!(matches!(insts[1], VmirInst::Push16(v) if v == de_m));
        assert!(matches!(insts[2], VmirInst::Exx));
        assert!(matches!(insts[3], VmirInst::Pop16(v) if v == de_a));
        assert!(matches!(insts[4], VmirInst::Pop16(v) if v == bc_a));
    }

    #[test]
    fn lower_cross_bank_moves_uses_push_pop_for_matched_mov8_pair() {
        let mut f = VmirFunction::new(0, "pair_mov8", "pair_mov8");
        let b_m = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
        let c_m = f.new_vreg(RegClass::Fixed8(PhysReg8::C));
        let d_a = f.new_vreg(RegClass::Fixed8(PhysReg8::DAlt));
        let e_a = f.new_vreg(RegClass::Fixed8(PhysReg8::EAlt));
        let a_m = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
        f.entry_params.push((b_m, PhysLoc::Reg8(PhysReg8::B)));
        f.entry_params.push((c_m, PhysLoc::Reg8(PhysReg8::C)));
        f.allocated.insert(b_m, PhysLoc::Reg8(PhysReg8::B));
        f.allocated.insert(c_m, PhysLoc::Reg8(PhysReg8::C));
        f.allocated.insert(d_a, PhysLoc::Reg8(PhysReg8::DAlt));
        f.allocated.insert(e_a, PhysLoc::Reg8(PhysReg8::EAlt));
        f.allocated.insert(a_m, PhysLoc::Reg8(PhysReg8::A));
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Mov8 { dst: d_a, src: b_m },
                VmirInst::Mov8 { dst: e_a, src: c_m },
                VmirInst::Mov8 { dst: a_m, src: d_a },
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(a_m),
                    lhs: a_m,
                    rhs: VOp8::VReg(e_a),
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(a_m, PhysLoc::Reg8(PhysReg8::A))],
            },
        });
        let stats = run_shadow_mode_switching(&mut f, RegMask::SHADOW_GPR)
            .expect("matched Mov8 pair should lower via push/pop");
        assert_eq!(stats.cross_bank_moves_lowered, 2);
        assert_eq!(
            stats.exx_inserted, 2,
            "matched pair should enter Alt once for pop+alu and return to Main at ret"
        );
        let insts = &f.blocks[0].insts;
        assert!(
            matches!(insts[0], VmirInst::Push16(v) if f.allocated[&v] == PhysLoc::Reg16(PhysReg16::BC))
        );
        assert!(matches!(insts[1], VmirInst::Exx));
        assert!(
            matches!(insts[2], VmirInst::Pop16(v) if f.allocated[&v] == PhysLoc::Reg16(PhysReg16::DEAlt))
        );
    }

    #[test]
    fn lower_cross_bank_moves_uses_push_pop_when_a_live_and_partner_dead() {
        let mut f = VmirFunction::new(0, "live_a_mov8", "live_a_mov8");
        let a_m = f.new_vreg(RegClass::Fixed8(PhysReg8::A));
        let b_m = f.new_vreg(RegClass::Fixed8(PhysReg8::B));
        let d_a = f.new_vreg(RegClass::Fixed8(PhysReg8::DAlt));
        f.entry_params.push((a_m, PhysLoc::Reg8(PhysReg8::A)));
        f.entry_params.push((b_m, PhysLoc::Reg8(PhysReg8::B)));
        f.allocated.insert(a_m, PhysLoc::Reg8(PhysReg8::A));
        f.allocated.insert(b_m, PhysLoc::Reg8(PhysReg8::B));
        f.allocated.insert(d_a, PhysLoc::Reg8(PhysReg8::DAlt));
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::Mov8 { dst: d_a, src: b_m },
                VmirInst::Alu8 {
                    op: AluOp8::Add,
                    dst: Some(a_m),
                    lhs: a_m,
                    rhs: VOp8::VReg(d_a),
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(a_m, PhysLoc::Reg8(PhysReg8::A))],
            },
        });
        // Disallow A' so A-live path must choose between Push16/Pop16 (4B/29T) and PushAf/PopAf (6B/41T).
        let stats = run_shadow_mode_switching(&mut f, RegMask::SHADOW_GPR)
            .expect("same-half dead-partner Mov8 should lower via push/pop");
        assert_eq!(stats.cross_bank_moves_lowered, 1);
        assert!(
            !f.blocks[0]
                .insts
                .iter()
                .any(|i| matches!(i, VmirInst::PushAf(_) | VmirInst::PopAf(_))),
            "should avoid PushAf/PopAf when half positions match and destination partner is dead"
        );
        assert!(
            f.blocks[0].insts.iter().any(|i| matches!(
                i,
                VmirInst::Push16(v) if f.allocated[v] == PhysLoc::Reg16(PhysReg16::BC)
            )) && f.blocks[0].insts.iter().any(|i| matches!(
                i,
                VmirInst::Pop16(v) if f.allocated[v] == PhysLoc::Reg16(PhysReg16::DEAlt)
            ))
        );
    }

    #[test]
    fn bank_scheduler_disambiguates_private_frame_slots_to_eliminate_exx() {
        let mut f = VmirFunction::new(0, "slot_sched", "slot_sched");
        let s0 = f.new_frame_slot(2, FrameSlotKind::Spill, "s0", false);
        let s1 = f.new_frame_slot(2, FrameSlotKind::Spill, "s1", false);
        let hl_m = f.new_vreg(RegClass::Fixed16(PhysReg16::HL));
        let de_m = f.new_vreg(RegClass::Fixed16(PhysReg16::DE));
        let hl_a = f.new_vreg(RegClass::Fixed16(PhysReg16::HLAlt));
        f.entry_params.push((hl_m, PhysLoc::Reg16(PhysReg16::HL)));
        f.entry_params.push((de_m, PhysLoc::Reg16(PhysReg16::DE)));
        f.allocated.insert(hl_m, PhysLoc::Reg16(PhysReg16::HL));
        f.allocated.insert(de_m, PhysLoc::Reg16(PhysReg16::DE));
        f.allocated.insert(hl_a, PhysLoc::Reg16(PhysReg16::HLAlt));
        // Interleaved Alt/Main ops touching distinct non-addr-taken slots `s0` and `s1`:
        // without slot disambiguation, `StoreFrame16(s0)` and `LoadFrame16(s1)` falsely serialize
        // and force 4 `exx` transitions instead of 2.
        f.blocks.push(VmirBlock {
            id: VBlockId(0),
            label: None,
            insts: vec![
                VmirInst::StoreFrame16 {
                    slot: s0,
                    offset: 0,
                    src: hl_m,
                },
                VmirInst::LoadFrame16 {
                    dst: hl_a,
                    slot: s1,
                    offset: 0,
                },
                VmirInst::Inc16 {
                    dst: de_m,
                    src: de_m,
                },
                VmirInst::Inc16 {
                    dst: hl_a,
                    src: hl_a,
                },
                VmirInst::StoreFrame16 {
                    slot: s1,
                    offset: 0,
                    src: hl_a,
                },
            ],
            term: VmirTerm::Ret {
                cond: None,
                vals: vec![(de_m, PhysLoc::Reg16(PhysReg16::DE))],
            },
        });
        let stats = run_shadow_mode_switching(&mut f, RegMask::SHADOW_GPR)
            .expect("slot-disambiguated scheduling should succeed");
        assert_eq!(
            stats.exx_inserted, 2,
            "independent Main/Alt ops on distinct private slots should batch into 1 Alt region (2 exx)"
        );
    }
}
