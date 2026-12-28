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

use super::liveness::{VmirCfg, VmirLiveness};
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

    // Step 2: pick loop-friendly per-block entry bank states.
    let vcfg = VmirCfg::build(func);
    let entry_states = compute_block_entry_states(func, &vcfg);

    // Step 3: lazily insert ExAf / Exx inside blocks and split any conflicting edges cleanly.
    insert_lazy_switches(func, &vcfg, &entry_states, &mut stats)?;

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
    let liveness = VmirLiveness::compute(func, &vcfg);

    let nb = func.blocks.len();
    for bi in 0..nb {
        let n_insts = func.blocks[bi].insts.len();
        // Compute physical RegMask live *across* each instruction (i.e. live after inst minus defs).
        let mut live_after_mask = vec![RegMask::NONE; n_insts];
        let mut live = liveness.live_out[bi].clone();
        func.blocks[bi].term.for_each_def(|v| {
            live.remove(v.0 as usize);
        });
        func.blocks[bi].term.for_each_use(|v| {
            live.insert(v.0 as usize);
        });
        for ii in (0..n_insts).rev() {
            let inst = &func.blocks[bi].insts[ii];
            let mut m = RegMask::NONE;
            let mut defs = Vec::new();
            inst.for_each_def(|d| defs.push(d.0 as usize));
            for vi in live.iter() {
                if !defs.contains(&vi)
                    && let Some(&loc) = func.allocated.get(&VReg(vi as u32))
                {
                    m = m.union(loc.mask());
                }
            }
            live_after_mask[ii] = m;
            for d in defs {
                live.remove(d);
            }
            inst.for_each_use(|u| {
                live.insert(u.0 as usize);
            });
        }

        let old_insts = std::mem::take(&mut func.blocks[bi].insts);
        let mut new_insts = Vec::with_capacity(old_insts.len());
        for (ii, inst) in old_insts.into_iter().enumerate() {
            match inst {
                VmirInst::Mov16 { dst, src } => {
                    let dl = func.allocated[&dst];
                    let sl = func.allocated[&src];
                    let cross_gpr = matches!(
                        (dl.gpr_bank(), sl.gpr_bank()),
                        (Some(RegBank::Main), Some(RegBank::Alt))
                            | (Some(RegBank::Alt), Some(RegBank::Main))
                    );
                    if cross_gpr {
                        // `push src` (in src's GPR bank) + `pop dst` (in dst's GPR bank):
                        // 3 bytes, 25T, zero scratch registers clobbered, zero RAM!
                        new_insts.push(VmirInst::Push16(src));
                        new_insts.push(VmirInst::Pop16(dst));
                        stats.cross_bank_moves_lowered += 1;
                    } else {
                        new_insts.push(inst);
                    }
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
                        // Transfer between Main GPR and Alt GPR via A (or A' if allowed & free),
                        // falling back to PushAf(Main) / PopAf(Main) if A is live.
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
                        } else {
                            let tmp_a = alloc_temp_vreg(func, PhysLoc::Reg8(PhysReg8::A));
                            new_insts.push(VmirInst::PushAf(RegBank::Main));
                            new_insts.push(VmirInst::Mov8 { dst: tmp_a, src });
                            new_insts.push(VmirInst::Mov8 { dst, src: tmp_a });
                            new_insts.push(VmirInst::PopAf(RegBank::Main));
                        }
                        stats.cross_bank_moves_lowered += 1;
                    } else if cross_af {
                        // Transfer between A and A': prefer any free Main GPR (3B, 12T, 0 stack),
                        // else PushAf(src_bank); PopAf(dst_bank) (3B, 25T, 0 scratch GPRs).
                        let free_gpr = PhysReg8::ALL_MAIN_GPR
                            .into_iter()
                            .find(|r| !live_m.intersects(r.mask()));
                        if let Some(r) = free_gpr {
                            let tmp_r = alloc_temp_vreg(func, PhysLoc::Reg8(r));
                            new_insts.push(VmirInst::Mov8 { dst: tmp_r, src });
                            new_insts.push(VmirInst::Mov8 { dst, src: tmp_r });
                        } else {
                            let sb = sl.af_bank().unwrap();
                            let db = dl.af_bank().unwrap();
                            new_insts.push(VmirInst::PushAf(sb));
                            new_insts.push(VmirInst::PopAf(db));
                        }
                        stats.cross_bank_moves_lowered += 1;
                    } else {
                        new_insts.push(inst);
                    }
                }
                _ => new_insts.push(inst),
            }
        }
        func.blocks[bi].insts = new_insts;
    }
}

/// Computes `(need_af, need_gpr)` required before executing `inst`.
fn inst_bank_need(func: &VmirFunction, inst: &VmirInst) -> (Option<RegBank>, Option<RegBank>) {
    match inst {
        VmirInst::PushAf(b) | VmirInst::PopAf(b) => return (Some(*b), None),
        VmirInst::ExAf | VmirInst::Exx => return (None, None),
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

/// Chooses per-block canonical entry [`BankState`]s so pure-`Alt` loops and blocks stay in `Alt`
/// without redundant `ex af, af'` / `exx` inside hot loops, while avoiding pulling a `Main`-bank
/// loop's latch block into `Alt` solely for a shadow `djnz` counter.
fn compute_block_entry_states(func: &VmirFunction, vcfg: &VmirCfg) -> Vec<BankState> {
    let nb = func.blocks.len();
    let mut states = vec![BankState::MAIN; nb];
    let mut djnz_alt_candidates: Vec<(usize, VBlockId)> = Vec::new();
    for (bi, bb) in func.blocks.iter().enumerate() {
        if bi == 0 {
            continue;
        }
        let mut uses_main_af = false;
        let mut uses_alt_af = false;
        let mut uses_main_gpr = false;
        let mut uses_alt_gpr = false;
        let mut first_af = None;
        let mut first_gpr = None;

        for inst in &bb.insts {
            let (af, gpr) = inst_bank_need(func, inst);
            if let Some(b) = af {
                first_af.get_or_insert(b);
                if b == RegBank::Main {
                    uses_main_af = true;
                } else if b == RegBank::Alt {
                    uses_alt_af = true;
                }
            }
            if let Some(b) = gpr {
                first_gpr.get_or_insert(b);
                if b == RegBank::Main {
                    uses_main_gpr = true;
                } else if b == RegBank::Alt {
                    uses_alt_gpr = true;
                }
            }
        }
        if let VmirTerm::Djnz { target, .. } = bb.term {
            let (_, tgpr) = term_bank_need(func, &bb.term);
            if !uses_main_gpr && !uses_alt_gpr && tgpr == Some(RegBank::Alt) {
                // Only enter a Djnz-only latch in Alt if the loop target itself runs in Alt.
                djnz_alt_candidates.push((bi, target));
            }
        } else {
            let (taf, tgpr) = term_bank_need(func, &bb.term);
            if let Some(b) = taf {
                first_af.get_or_insert(b);
                if b == RegBank::Main {
                    uses_main_af = true;
                } else if b == RegBank::Alt {
                    uses_alt_af = true;
                }
            }
            if let Some(b) = tgpr {
                first_gpr.get_or_insert(b);
                if b == RegBank::Main {
                    uses_main_gpr = true;
                } else if b == RegBank::Alt {
                    uses_alt_gpr = true;
                }
            }
        }

        // Pure-Alt blocks (especially inner loops!) enter in Alt so bank switches hoist out!
        if uses_alt_af && !uses_main_af && first_af == Some(RegBank::Alt) {
            states[bi].af = RegBank::Alt;
        }
        if uses_alt_gpr && !uses_main_gpr && first_gpr == Some(RegBank::Alt) {
            states[bi].gpr = RegBank::Alt;
        }
    }
    for (bi, target) in djnz_alt_candidates {
        if states[vcfg.block_idx[&target]].gpr == RegBank::Alt {
            states[bi].gpr = RegBank::Alt;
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
            let want = BankState {
                af: need_af.unwrap_or(cur.af),
                gpr: need_gpr.unwrap_or(cur.gpr),
            };
            emit_transition(&mut new_insts, &mut cur, want, true, true, stats);
            new_insts.push(inst);
        }

        // Satisfy terminator's own bank needs and reconcile outgoing edges with successor entry states.
        let mut term = std::mem::replace(&mut func.blocks[bi].term, VmirTerm::Unreachable);
        match &mut term {
            VmirTerm::Ret { cond, .. } => {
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
                // NEVER emit `ex af, af'` before CondJump (it swaps F flags!); split edges instead.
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
