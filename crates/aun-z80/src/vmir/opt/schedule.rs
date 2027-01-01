//! Pre-allocation VMIR live-range and copy-bracket cleanups:
//! 1. Collapse strictly-local in-place RMW copy brackets (`Mov(tmp, var) ... ops(tmp) ... Mov(var, tmp)`)
//!    so multi-step updates (e.g. chained `Shift8::Rl` accumulators or `Add16` cursors) operate
//!    directly on `var` without an intermediate copy vreg stealing a register during coloring.
//! 2. Fold single-use `Mov8` copies feeding `StoreInd8` through a `Ptr16`/`Hl16`/`Index16` base,
//!    avoiding an unnecessary `Acc8` round-trip (`ld a, r; ld (hl), a` -> `ld (hl), r`).
//! 3. Shrink preheader live ranges in `Jump` blocks by sinking unused pure `Const8`/`Const16`
//!    initializations past address arithmetic and hoisting `LoadFrame8; Mov8` pairs above
//!    trailing pure non-accumulator 8-bit setup instructions.

use super::*;
use std::collections::HashMap;

pub(super) fn rewrite_vreg_def_in_inst(inst: &mut VmirInst, from: VReg, to: VReg) {
    let rd = |v: &mut VReg| {
        if *v == from {
            *v = to;
        }
    };
    match inst {
        VmirInst::Mov8 { dst, .. }
        | VmirInst::Mov16 { dst, .. }
        | VmirInst::Const8 { dst, .. }
        | VmirInst::ConstHi8 { dst, .. }
        | VmirInst::Const16 { dst, .. }
        | VmirInst::FrameAddr { dst, .. }
        | VmirInst::LoadFrame8 { dst, .. }
        | VmirInst::LoadFrame16 { dst, .. }
        | VmirInst::LoadMem8 { dst, .. }
        | VmirInst::LoadMem16 { dst, .. }
        | VmirInst::LoadInd8 { dst, .. }
        | VmirInst::LoadInd16 { dst, .. }
        | VmirInst::Inc8 { dst, .. }
        | VmirInst::Dec8 { dst, .. }
        | VmirInst::Inc16 { dst, .. }
        | VmirInst::Dec16 { dst, .. }
        | VmirInst::Add16 { dst, .. }
        | VmirInst::AdcHl { dst, .. }
        | VmirInst::SbcHl { dst, .. }
        | VmirInst::Shift8 { dst, .. }
        | VmirInst::Set { dst, .. }
        | VmirInst::Res { dst, .. }
        | VmirInst::Neg { dst, .. }
        | VmirInst::Cpl { dst, .. }
        | VmirInst::Rlca { dst, .. }
        | VmirInst::Rrca { dst, .. }
        | VmirInst::Rla { dst, .. }
        | VmirInst::Rra { dst, .. }
        | VmirInst::PairJoin { dst, .. }
        | VmirInst::Pop16(dst)
        | VmirInst::RestoreWord(dst)
        | VmirInst::RestoreByte(dst)
        | VmirInst::PortIn { dst, .. }
        | VmirInst::PortInReg { dst, .. } => rd(dst),
        VmirInst::Alu8 { dst: Some(dst), .. } => rd(dst),
        VmirInst::PairSplit { hi, lo, .. } => {
            rd(hi);
            rd(lo);
        }
        _ => {}
    }
}

fn is_single_reg_pinned(cls: RegClass) -> bool {
    matches!(
        cls,
        RegClass::Acc8
            | RegClass::B8
            | RegClass::Hl16
            | RegClass::Index16
            | RegClass::Fixed8(_)
            | RegClass::Fixed16(_)
    )
}

fn fixed_class_for_loc(loc: PhysLoc) -> Option<RegClass> {
    match loc {
        PhysLoc::Reg8(r) => Some(RegClass::Fixed8(r)),
        PhysLoc::Reg16(r) => Some(RegClass::Fixed16(r)),
        PhysLoc::Frame(_) => None,
    }
}

/// Collapses intra-block `Mov(tmp, var) ... ops(tmp) ... Mov(var, tmp)` brackets into in-place
/// updates on `var` when `tmp` is strictly private to `[start..=end]`, `var` is untouched in
/// between, and intersecting their effective classes does not over-pin `var` to a single register.
pub(super) fn collapse_local_inplace_rmw_brackets(func: &mut VmirFunction) {
    let nv = func.vregs.len();
    if nv == 0 {
        return;
    }
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let (mut eff, mut conflict) = infer_operand_eff_classes(func);
    let mut is_entry_param = vec![false; nv];
    let mut has_fixed_abi_site = vec![false; nv];
    let mut is_ind_base = vec![false; nv];
    let mut needs_strict_hl = vec![false; nv];
    let mut req_fixed = |v: VReg, loc: PhysLoc| {
        let vi = v.0 as usize;
        has_fixed_abi_site[vi] = true;
        if let Some(fcls) = fixed_class_for_loc(loc) {
            if let Some(inter) = eff[vi].intersect(fcls) {
                eff[vi] = inter;
            } else {
                conflict[vi] = true;
            }
        }
    };
    for &(v, loc) in &func.entry_params {
        is_entry_param[v.0 as usize] = true;
        req_fixed(v, loc);
    }
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                VmirInst::LoadInd8 { base, .. }
                | VmirInst::LoadInd16 { base, .. }
                | VmirInst::StoreInd16 { base, .. }
                | VmirInst::RmwInd { base, .. } => {
                    is_ind_base[base.0 as usize] = true;
                }
                VmirInst::StoreInd8 { base, src, .. } => {
                    is_ind_base[base.0 as usize] = true;
                    if let VOp8::Ind { base: ib, .. } = *src {
                        is_ind_base[ib.0 as usize] = true;
                    }
                }
                VmirInst::Alu8 {
                    rhs: VOp8::Ind { base, .. },
                    ..
                }
                | VmirInst::Bit {
                    target: VOp8::Ind { base, .. },
                    ..
                } => {
                    is_ind_base[base.0 as usize] = true;
                }
                VmirInst::AdcHl { dst, lhs, rhs } | VmirInst::SbcHl { dst, lhs, rhs } => {
                    needs_strict_hl[dst.0 as usize] = true;
                    needs_strict_hl[lhs.0 as usize] = true;
                    if rhs == lhs {
                        needs_strict_hl[rhs.0 as usize] = true;
                    }
                }
                VmirInst::Call { args, rets, .. }
                | VmirInst::CallInd { args, rets, .. }
                | VmirInst::InlineAsm {
                    uses: args,
                    defs: rets,
                    ..
                } => {
                    for &(v, loc) in args.iter().chain(rets.iter()) {
                        req_fixed(v, loc);
                    }
                }
                _ => {}
            }
        }
        if let VmirTerm::Ret { vals, .. } = &bb.term {
            for &(v, loc) in vals {
                req_fixed(v, loc);
            }
        }
    }

    let mov_pair = |inst: &VmirInst| -> Option<(bool, VReg, VReg)> {
        match *inst {
            VmirInst::Mov8 { dst, src } => Some((false, dst, src)),
            VmirInst::Mov16 { dst, src } => Some((true, dst, src)),
            _ => None,
        }
    };

    for bi in 0..func.blocks.len() {
        let n = func.blocks[bi].insts.len();
        if n < 3 {
            continue;
        }
        let mut dead = vec![false; n];
        let mut in_volatile = 0usize;
        let mut vol_at = vec![false; n];
        for (ii, inst) in func.blocks[bi].insts.iter().enumerate() {
            match inst {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    vol_at[ii] = true;
                }
                VmirInst::VolatileEnd => {
                    vol_at[ii] = true;
                    in_volatile = in_volatile.saturating_sub(1);
                }
                _ => vol_at[ii] = in_volatile > 0,
            }
        }

        let mut changed = false;
        let mut i = 0usize;
        while i + 2 < n {
            if dead[i] || vol_at[i] {
                i += 1;
                continue;
            }
            let Some((is16, tmp, var)) = mov_pair(&func.blocks[bi].insts[i]) else {
                i += 1;
                continue;
            };
            let (ti, vi) = (tmp.0 as usize, var.0 as usize);
            if tmp == var
                || is_entry_param[ti]
                || has_fixed_abi_site[ti]
                || func.vregs[ti].unspillable
                || func.vregs[vi].unspillable
                || conflict[ti]
                || conflict[vi]
            {
                i += 1;
                continue;
            }
            // A 16-bit integer `Add16` temporary starts as `Hl16` in ISel when the MIR type is
            // `u16` (e.g. a pointer-OSR cursor), even though `Add16` accepts any `Ptr16` (`HL`,
            // `IX`, `IY`). Relax `Hl16` -> `Ptr16` when `var` is an indirect memory base and
            // `tmp` has no `AdcHl`/`SbcHl` requirement.
            let tmp_eff =
                if is16 && eff[ti] == RegClass::Hl16 && is_ind_base[vi] && !needs_strict_hl[ti] {
                    RegClass::Ptr16
                } else {
                    eff[ti]
                };
            let Some(merged) = eff[vi].intersect(tmp_eff) else {
                i += 1;
                continue;
            };
            if is_single_reg_pinned(merged) && merged != eff[vi] {
                i += 1;
                continue;
            }

            // Scan forward for the matching `Mov(var, tmp)` within the same non-volatile region,
            // counting exact local defs/uses of `tmp` and ensuring `var` is untouched inside.
            let mut local_defs = 1u32;
            let mut local_uses = 0u32;
            let mut end_idx: Option<usize> = None;
            let mut ok = true;
            for j in (i + 1)..n {
                if dead[j] {
                    continue;
                }
                if vol_at[j] {
                    ok = false;
                    break;
                }
                let inst = &func.blocks[bi].insts[j];
                if let Some((e16, edst, esrc)) = mov_pair(inst)
                    && e16 == is16
                    && edst == var
                    && esrc == tmp
                {
                    local_uses += 1;
                    end_idx = Some(j);
                    break;
                }
                let mut touches_var = false;
                let mut touches_tmp_forbidden = false;
                let forbidden_inst = matches!(
                    inst,
                    VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
                );
                inst.for_each_use(|u| {
                    if u == var {
                        touches_var = true;
                    }
                    if u == tmp {
                        local_uses += 1;
                        if forbidden_inst {
                            touches_tmp_forbidden = true;
                        }
                    }
                });
                inst.for_each_def(|d| {
                    if d == var {
                        touches_var = true;
                    }
                    if d == tmp {
                        local_defs += 1;
                        if forbidden_inst {
                            touches_tmp_forbidden = true;
                        }
                    }
                });
                if touches_var || touches_tmp_forbidden {
                    ok = false;
                    break;
                }
            }

            let Some(end) = end_idx else {
                i += 1;
                continue;
            };
            if !ok || local_defs != defs[ti] || local_uses != uses[ti] || end <= i + 1 {
                i += 1;
                continue;
            }

            let mut repl = HashMap::with_capacity(1);
            repl.insert(tmp, var);
            for inst in &mut func.blocks[bi].insts[(i + 1)..end] {
                rewrite_vreg_uses_in_inst(inst, &repl);
                rewrite_vreg_def_in_inst(inst, tmp, var);
            }
            // A register that only an argument asks for is the allocator's choice for pointers,
            // and an index register always is.
            let by_argument = is16
                && is_single_reg_pinned(merged)
                && (is_ind_base[vi]
                    || matches!(
                        merged,
                        RegClass::Fixed16(PhysReg16::IX) | RegClass::Fixed16(PhysReg16::IY)
                    ));
            let wide = func.vregs[vi].class.intersect(tmp_eff);
            func.vregs[vi].class = wide.filter(|_| by_argument).unwrap_or(merged);
            eff[vi] = merged;
            dead[i] = true;
            dead[end] = true;
            changed = true;
            i = end + 1;
        }

        if changed {
            let mut k = 0usize;
            func.blocks[bi].insts.retain(|_| {
                let keep = !dead[k];
                k += 1;
                keep
            });
        }
    }
}

/// Folds `Mov8 { dst: tmp, src: orig }; ...; StoreInd8 { base, disp: 0, src: VReg(tmp) }`
/// when `base` is already a `Ptr16`/`Hl16`/`Index16` pointer, eliminating an unnecessary `Acc8`
/// copy (`ld a, r; ld (hl), a` -> `ld (hl), r`) and leaving `A` free for loop accumulators.
pub(super) fn fold_ptr_store_ind8_copy(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let is_ptr_base = |cls: RegClass| {
        matches!(
            cls,
            RegClass::Ptr16
                | RegClass::Hl16
                | RegClass::Index16
                | RegClass::Fixed16(
                    PhysReg16::HL | PhysReg16::HLAlt | PhysReg16::IX | PhysReg16::IY
                )
        )
    };
    for bb in &mut func.blocks {
        let n = bb.insts.len();
        if n < 2 {
            continue;
        }
        let mut dead = vec![false; n];
        let mut in_volatile = 0usize;
        let mut last_mov: HashMap<VReg, (usize, VReg)> = HashMap::new();
        let mut changed = false;

        for ii in 0..n {
            match bb.insts[ii] {
                VmirInst::VolatileBegin => {
                    in_volatile = in_volatile.saturating_add(1);
                    continue;
                }
                VmirInst::VolatileEnd => {
                    in_volatile = in_volatile.saturating_sub(1);
                    continue;
                }
                _ => {}
            }
            if let VmirInst::StoreInd8 {
                base,
                disp: 0,
                src: VOp8::VReg(tmp),
            } = bb.insts[ii]
                && is_ptr_base(func.vregs[base.0 as usize].class)
                && uses[tmp.0 as usize] == 1
                && defs[tmp.0 as usize] == 1
                && !func.vregs[tmp.0 as usize].unspillable
                && let Some(&(def_ii, orig)) = last_mov.get(&tmp)
                && !matches!(func.vregs[orig.0 as usize].class, RegClass::Fixed8(_))
            {
                if let VmirInst::StoreInd8 { src, .. } = &mut bb.insts[ii] {
                    *src = VOp8::VReg(orig);
                }
                dead[def_ii] = true;
                last_mov.remove(&tmp);
                changed = true;
            }

            if matches!(
                bb.insts[ii],
                VmirInst::Call { .. } | VmirInst::CallInd { .. } | VmirInst::InlineAsm { .. }
            ) {
                last_mov.clear();
            } else {
                bb.insts[ii].for_each_def(|d| {
                    last_mov.retain(|&k, &mut (_, src)| k != d && src != d);
                });
                if in_volatile == 0
                    && let VmirInst::Mov8 { dst, src } = bb.insts[ii]
                    && dst != src
                {
                    last_mov.insert(dst, (ii, src));
                }
            }
        }

        if changed {
            let mut k = 0usize;
            bb.insts.retain(|_| {
                let keep = !dead[k];
                k += 1;
                keep
            });
        }
    }
}

/// Shrinks live ranges inside straight-line `Jump` blocks (such as loop preheaders and entry
/// blocks) without altering observable behavior:
/// 1. Bubbles `LoadFrame8 { dst: a }; Mov8 { dst: v, src: a }` pairs above immediately preceding
///    pure 8-bit non-accumulator setup ops (`Shift8`, `Inc8`, `Dec8`, `Mov8`, `Set`, `Res`,
///    `Const8`) that do not touch `v`, avoiding false `A` interference with loop accumulators.
/// 2. Sinks pure `Const8`/`Const16` initializations whose output is unread in the remainder of
///    the block to the end of the block (past `PairJoin`/`Add16` address setup).
pub(super) fn schedule_jump_preheader_defs(func: &mut VmirFunction) {
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let is_acc = |v: VReg| is_acc_class_opt(func.vregs[v.0 as usize].class);

    for bb in &mut func.blocks {
        if !matches!(bb.term, VmirTerm::Jump(_)) || bb.insts.len() < 2 {
            continue;
        }
        if bb
            .insts
            .iter()
            .any(|i| matches!(i, VmirInst::VolatileBegin | VmirInst::VolatileEnd))
        {
            continue;
        }

        // 1. Bubble `LoadFrame8(a); Mov8(v, a)` above preceding pure non-acc 8-bit register ops.
        let mut i = 1usize;
        while i + 1 < bb.insts.len() {
            let pair = match (bb.insts[i].clone(), bb.insts[i + 1].clone()) {
                (VmirInst::LoadFrame8 { dst: a, .. }, VmirInst::Mov8 { dst: v, src: a2 })
                    if a == a2
                        && v != a
                        && defs[a.0 as usize] == 1
                        && uses[a.0 as usize] == 1
                        && is_acc(a)
                        && !is_acc(v) =>
                {
                    Some(v)
                }
                _ => None,
            };
            let Some(v) = pair else {
                i += 1;
                continue;
            };
            let mut pos = i;
            while pos > 0 {
                let prev = &bb.insts[pos - 1];
                let is_pure_non_acc_8 = matches!(
                    prev,
                    VmirInst::Shift8 { .. }
                        | VmirInst::Inc8 { .. }
                        | VmirInst::Dec8 { .. }
                        | VmirInst::Mov8 { .. }
                        | VmirInst::Set { .. }
                        | VmirInst::Res { .. }
                        | VmirInst::Const8 { .. }
                        | VmirInst::ConstHi8 { .. }
                );
                if !is_pure_non_acc_8 {
                    break;
                }
                let mut blocked = false;
                prev.for_each_use(|u| {
                    if u == v || is_acc(u) {
                        blocked = true;
                    }
                });
                prev.for_each_def(|d| {
                    if d == v || is_acc(d) {
                        blocked = true;
                    }
                });
                if blocked {
                    break;
                }
                pos -= 1;
            }
            if pos < i {
                bb.insts[pos..=(i + 1)].rotate_right(2);
            }
            i += 2;
        }

        // 2. Sink pure `Const8`/`Const16` defs unread in the rest of the block to the end.
        let n = bb.insts.len();
        let mut sink_idxs: Vec<usize> = Vec::new();
        for ii in 0..n {
            let Some(dst) = (match bb.insts[ii] {
                VmirInst::Const8 { dst, .. }
                | VmirInst::ConstHi8 { dst, .. }
                | VmirInst::Const16 { dst, .. } => Some(dst),
                _ => None,
            }) else {
                continue;
            };
            let mut touched_later = false;
            for later in &bb.insts[(ii + 1)..] {
                later.for_each_use(|u| {
                    if u == dst {
                        touched_later = true;
                    }
                });
                later.for_each_def(|d| {
                    if d == dst {
                        touched_later = true;
                    }
                });
                if touched_later {
                    break;
                }
            }
            if !touched_later {
                sink_idxs.push(ii);
            }
        }
        if !sink_idxs.is_empty() && sink_idxs.len() < n {
            let mut is_sunk = vec![false; n];
            for &idx in &sink_idxs {
                is_sunk[idx] = true;
            }
            let old = std::mem::take(&mut bb.insts);
            let mut next = Vec::with_capacity(n);
            let mut sunk = Vec::with_capacity(sink_idxs.len());
            for (idx, inst) in old.into_iter().enumerate() {
                if is_sunk[idx] {
                    sunk.push(inst);
                } else {
                    next.push(inst);
                }
            }
            next.extend(sunk);
            bb.insts = next;
        }
    }

    // 3. In `Jump(target)` preheaders, sink a pure 8-bit definition feeding an `Acc8`-preferred
    //    live-out vreg (one copied into `Acc8` in `target`, such as a loop accumulator) to the
    //    end of the preheader so later reloads of other operands do not clobber `A` while it is
    //    live.
    let block_idx: HashMap<VBlockId, usize> = func
        .blocks
        .iter()
        .enumerate()
        .map(|(i, b)| (b.id, i))
        .collect();
    let (uses, defs) = compute_vreg_use_def_counts(func);
    let is_acc = |v: VReg| is_acc_class_opt(func.vregs[v.0 as usize].class);

    // A predicated store can put a register-only bit test between the
    // preheader and the accumulator use. Index preferences once per block.
    let mut first_acc: Vec<_> = func
        .blocks
        .iter()
        .map(|bb| {
            // A result explicitly copied out to a GPR cannot stay in A
            // across the carry branch, so do not propagate that preference.
            if !matches!(
                bb.term,
                VmirTerm::CondJump {
                    cond: Cond::C | Cond::NC,
                    ..
                }
            ) {
                return None;
            }
            if bb.insts.iter().any(|i| {
                matches!(i, VmirInst::Mov8 { dst, src }
                    if is_acc(*src) && func.vregs[dst.0 as usize].class == RegClass::Gpr8)
            }) {
                return None;
            }
            bb.insts.iter().find_map(|i| {
                if let VmirInst::Mov8 { dst, src } = *i
                    && is_acc(dst)
                    && func.vregs[src.0 as usize].class == RegClass::Any8
                {
                    Some(src)
                } else {
                    None
                }
            })
        })
        .collect();
    // Propagate the nearest preference backwards across control flow. This
    // only ranks local scheduling candidates; no definition crosses an edge.
    // Each block enters the queue at most once.
    let cfg = crate::vmir::liveness::VmirCfg::build(func);
    let mut queue: std::collections::VecDeque<_> = first_acc
        .iter()
        .enumerate()
        .filter_map(|(i, v)| v.map(|_| i))
        .collect();
    while let Some(i) = queue.pop_front() {
        for &pred in &cfg.preds[i] {
            if first_acc[pred].is_none() {
                first_acc[pred] = first_acc[i];
                queue.push_back(pred);
            }
        }
    }
    for bi in 0..func.blocks.len() {
        let VmirTerm::Jump(target_id) = func.blocks[bi].term else {
            continue;
        };
        let Some(&tbi) = block_idx.get(&target_id) else {
            continue;
        };
        if tbi == bi
            || func.blocks[bi].insts.len() < 3
            || func.blocks[bi]
                .insts
                .iter()
                .any(|i| matches!(i, VmirInst::VolatileBegin | VmirInst::VolatileEnd))
        {
            continue;
        }
        // Collect `Any8` vregs copied directly into `Acc8` in `target`.
        let mut acc_preferred: Vec<VReg> = Vec::new();
        for inst in &func.blocks[tbi].insts {
            if let VmirInst::Mov8 { dst, src } = *inst
                && is_acc(dst)
                && func.vregs[src.0 as usize].class == RegClass::Any8
                && !acc_preferred.contains(&src)
            {
                acc_preferred.push(src);
            }
        }
        if acc_preferred.is_empty()
            && let Some(v) = first_acc[tbi]
        {
            acc_preferred.push(v);
        }
        if acc_preferred.is_empty() {
            continue;
        }
        let bb = &mut func.blocks[bi];
        // Keep trailing 16-bit loads (`LoadFrame16`/`LoadMem16`) at the very end of the preheader:
        // they never clobber `A`, and sinking an 8-bit op past them would make its temporary live
        // across the loaded 16-bit pair (evicting a `BcDe16` stride from `DE`).
        let sink_end = bb
            .insts
            .iter()
            .rposition(|inst| {
                !matches!(
                    inst,
                    VmirInst::LoadFrame16 { .. } | VmirInst::LoadMem16 { .. }
                )
            })
            .map_or(0, |k| k + 1);
        // Match a 2-inst pure 8-bit def `(op -> tmp; Mov8(acc_v, tmp))` or single pure op
        // defining `acc_v` whose operands are never redefined in the remainder of `bb`.
        for acc_v in acc_preferred {
            let Some(end_ii) = bb.insts[..sink_end].iter().rposition(|inst| {
                let mut is_def = false;
                inst.for_each_def(|d| {
                    if d == acc_v {
                        is_def = true;
                    }
                });
                is_def
            }) else {
                continue;
            };
            if end_ii + 1 >= sink_end {
                continue;
            }
            let start_ii = if end_ii > 0
                && let VmirInst::Mov8 { dst, src: tmp } = bb.insts[end_ii]
                && dst == acc_v
                && tmp != acc_v
                && defs[tmp.0 as usize] == 1
                && uses[tmp.0 as usize] == 1
                && matches!(
                    bb.insts[end_ii - 1],
                    VmirInst::Shift8 { dst: td, .. }
                        | VmirInst::Inc8 { dst: td, .. }
                        | VmirInst::Dec8 { dst: td, .. }
                        | VmirInst::Set { dst: td, .. }
                        | VmirInst::Res { dst: td, .. }
                        | VmirInst::Mov8 { dst: td, .. }
                        if td == tmp
                ) {
                end_ii - 1
            } else if matches!(
                bb.insts[end_ii],
                VmirInst::Shift8 { .. }
                    | VmirInst::Inc8 { .. }
                    | VmirInst::Dec8 { .. }
                    | VmirInst::Set { .. }
                    | VmirInst::Res { .. }
                    | VmirInst::Mov8 { .. }
            ) {
                end_ii
            } else {
                continue;
            };
            // Collect all inputs read by `[start_ii..=end_ii]` (excluding internal `tmp`).
            let internal_tmp = if start_ii < end_ii {
                match bb.insts[end_ii] {
                    VmirInst::Mov8 { src, .. } => Some(src),
                    _ => None,
                }
            } else {
                None
            };
            let mut inputs: Vec<VReg> = Vec::new();
            for inst in &bb.insts[start_ii..=end_ii] {
                inst.for_each_use(|u| {
                    if Some(u) != internal_tmp && !inputs.contains(&u) {
                        inputs.push(u);
                    }
                });
            }
            // Verify nothing after `end_ii` reads/writes `acc_v` or redefines any input or has
            // calls/asm/side-effect barriers.
            let can_sink = bb.insts[(end_ii + 1)..sink_end].iter().all(|later| {
                if matches!(
                    later,
                    VmirInst::Call { .. }
                        | VmirInst::CallInd { .. }
                        | VmirInst::InlineAsm { .. }
                        | VmirInst::VolatileBegin
                        | VmirInst::VolatileEnd
                ) {
                    return false;
                }
                let mut bad = false;
                later.for_each_use(|u| {
                    if u == acc_v || Some(u) == internal_tmp {
                        bad = true;
                    }
                });
                later.for_each_def(|d| {
                    if d == acc_v || Some(d) == internal_tmp || inputs.contains(&d) {
                        bad = true;
                    }
                });
                !bad
            });
            if can_sink {
                let count = end_ii - start_ii + 1;
                bb.insts[start_ii..sink_end].rotate_left(count);
            }
        }
    }
}
