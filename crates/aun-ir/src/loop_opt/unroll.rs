//! Small constant-trip SSA inner loop unrolling (#299, #300).
//!
//! Unrolls tiny call-free constant-trip inner loops (`0..N`) in Pruned SSA form:
//! - Full unrolling (`factor = N`) for tiny `2..=8` loops that index a local array
//!   (e.g. `for j in 0..8 { h[j] = ... }` around FDN Hadamard), turning dynamic indices
//!   into constants so `sroa_local_arrays` promotes `h: [i32; 8]` into 8 scalar registers.
//! - Partial exact-divisor unrolling (`U in {5, 4, 2}` where `U | N`) for single-block
//!   and small multi-block (`<= 5` blocks, single latch) inner loops (e.g. SDM `0..25`
//!   5x unroll and SVF `0..32` 2x unroll), eliminating phi-swap `mov`s with zero epilogue.

use crate::cfg::Cfg;
use crate::{
    BasicBlock, BlockId, IntType, IrBinOp, IrFunction, IrInst, IrType, Terminator, ValueId,
};
use std::collections::{HashMap, HashSet};

/// Selects the smallest exact divisor `U | trip_n` achieving at least `target_pct`% useful work
/// (`B / (B + J / U) >= target_pct / 100`), subject to `total_body_insts * U <= max_expanded_insts`
/// and `body_blocks * U <= max_expanded_blocks`.
#[allow(clippy::too_many_arguments)]
fn select_unroll_factor_for_efficiency(
    trip_n: usize,
    body_work: usize,
    total_body_insts: usize,
    body_blocks: usize,
    target_pct: u8,
    max_expanded_insts: usize,
    max_expanded_blocks: usize,
    allow_full: bool,
) -> usize {
    if target_pct == 0 || trip_n <= 1 || total_body_insts == 0 {
        return 1;
    }
    const LOOP_CTRL_OVERHEAD: usize = 4; // cmp + taken branch + IV step
    let b = body_work.max(1);
    let mut best_fit: usize = 1;
    let mut chosen: Option<usize> = None;

    for u in 1..=trip_n {
        if !trip_n.is_multiple_of(u) {
            continue;
        }
        if u == trip_n && !allow_full {
            continue;
        }
        if u > 1
            && (total_body_insts.saturating_mul(u) > max_expanded_insts
                || body_blocks.saturating_mul(u) > max_expanded_blocks)
        {
            break;
        }
        best_fit = u;
        if target_pct < 100 {
            let p = usize::from(target_pct);
            let lhs = b.saturating_mul(u).saturating_mul(100 - p);
            let rhs = p.saturating_mul(LOOP_CTRL_OVERHEAD);
            if lhs >= rhs {
                chosen = Some(u);
                break;
            }
        }
    }

    chosen.unwrap_or(best_fit)
}

/// Returns `true` when `body_ids` is a single-block byte-copy loop (`dst[i] = src[i]`:
/// one `u8` `LoadPtr` feeding one `u8` `StorePtr`, no other memory ops), which Z80 lowers
/// into `LDI` / `8x LDI + jp pe` / `jp (iy)` slides much faster than scalar unrolling (#873, #881).
fn is_simple_byte_copy_body(
    func: &IrFunction,
    id_to_idx: &HashMap<BlockId, usize>,
    body_ids: &[BlockId],
) -> bool {
    if body_ids.len() != 1 {
        return false;
    }
    let b_idx = id_to_idx[&body_ids[0]];
    let mut u8_loads = 0usize;
    let mut u8_stores = 0usize;
    let mut other_mem = false;
    let mut loaded_val = None;
    let mut stored_loaded = false;
    for inst in &func.blocks[b_idx].insts {
        match inst {
            IrInst::LoadPtr { dst, ty, .. } => {
                if matches!(ty, crate::IrType::Int(crate::IntType::U8)) {
                    u8_loads += 1;
                    loaded_val = Some(*dst);
                } else {
                    other_mem = true;
                }
            }
            IrInst::StorePtr { val, ty, .. } => {
                if matches!(ty, crate::IrType::Int(crate::IntType::U8)) {
                    u8_stores += 1;
                    if loaded_val == Some(*val) {
                        stored_loaded = true;
                    }
                } else {
                    other_mem = true;
                }
            }
            IrInst::MemCopy { .. } | IrInst::MemFill { .. } | IrInst::MemSet { .. } => {
                other_mem = true;
            }
            _ => {}
        }
    }
    !other_mem && u8_loads == 1 && u8_stores == 1 && stored_loaded
}

/// Unrolls eligible small constant-trip inner loops in SSA form (automatic + explicit hints).
/// Returns `true` if any loop was unrolled.
pub fn unroll_small_constant_loops(func: &mut IrFunction) -> bool {
    unroll_small_constant_loops_with_mode(func, true)
}

/// Unrolls constant-trip inner loops in SSA form.
/// When `allow_auto` is `false` (e.g. `size` mode), only loops carrying an explicit
/// `#[unroll(P%)]` hint (`P > 0`) are unrolled.
pub fn unroll_small_constant_loops_with_mode(func: &mut IrFunction, allow_auto: bool) -> bool {
    unroll_small_constant_loops_with_policy(func, allow_auto, false, false)
}

pub(crate) fn unroll_small_constant_loops_with_policy(
    func: &mut IrFunction,
    allow_auto: bool,
    preserve_byte_copy_loops: bool,
    compact: bool,
) -> bool {
    let cfg = Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    for (i, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, i);
    }

    // Collect integer constants and local-array `AddrLocal` values in SSA.
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    let mut local_arr_ptrs: HashSet<ValueId> = HashSet::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            match inst {
                IrInst::ConstInt { dst, val, .. } => {
                    const_ints.insert(*dst, *val);
                }
                IrInst::AddrLocal { dst, slot } => {
                    if let Some(loc) = func.locals.get(*slot as usize)
                        && matches!(loc.ty, crate::IrType::Array { .. })
                    {
                        local_arr_ptrs.insert(*dst);
                    }
                }
                _ => {}
            }
        }
    }

    let loops = cfg.natural_loops().to_vec();
    let mut all_headers: HashSet<BlockId> = HashSet::new();
    for nl in &loops {
        all_headers.insert(nl.header);
    }

    let mut unrolled_any = false;
    for nl in loops {
        if nl.body.len() < 2 || nl.body.len() > 24 {
            continue;
        }
        let header_id = nl.header;
        let latch_id = nl.latch;
        if header_id == latch_id {
            continue;
        }
        let explicit_hint = func.unroll_hints.get(&header_id).copied();
        if explicit_hint == Some(0) {
            continue;
        }
        if !allow_auto && explicit_hint.is_none() {
            continue;
        }
        // Only innermost loops (no nested loop header inside `nl.body \ {header}`).
        if nl
            .body
            .iter()
            .any(|&b| b != header_id && all_headers.contains(&b))
        {
            continue;
        }
        let Some(&h_idx) = id_to_idx.get(&header_id) else {
            continue;
        };

        // Header must have exactly 2 reachable preds: preheader outside loop + single `latch_id`.
        let h_preds = cfg.reachable_preds(header_id);
        if h_preds.len() != 2 || !h_preds.contains(&latch_id) {
            continue;
        }
        let pre_id = if h_preds[0] == latch_id {
            h_preds[1]
        } else {
            h_preds[0]
        };

        // Header must end in `Branch` with one target inside `nl.body` and one outside (`exit_id`).
        // Supports both `iv < N ? body : exit` AND inverted `iv >= N ? exit : body` (#302).
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[h_idx].term
        else {
            continue;
        };
        let (body_entry_id, exit_id, inverted) = if nl.body.contains(&then_bb)
            && then_bb != header_id
            && !nl.body.contains(&else_bb)
        {
            (then_bb, else_bb, false)
        } else if nl.body.contains(&else_bb) && else_bb != header_id && !nl.body.contains(&then_bb)
        {
            (else_bb, then_bb, true)
        } else {
            continue;
        };

        // Verify latch ends in `Goto(header_id)` and all other body blocks stay strictly inside
        // `nl.body \ {header_id}` with no outside exits or extra back-edges.
        let body_ids: Vec<BlockId> = {
            let mut v = vec![body_entry_id];
            for &b in &nl.body {
                if b != header_id && b != body_entry_id {
                    v.push(b);
                }
            }
            v
        };
        let mut topology_ok = true;
        for &bid in &body_ids {
            let Some(&b_idx) = id_to_idx.get(&bid) else {
                topology_ok = false;
                break;
            };
            // No outside predecessors into non-header body blocks.
            for p in cfg.reachable_preds(bid) {
                if !nl.body.contains(&p) {
                    topology_ok = false;
                    break;
                }
            }
            if !topology_ok {
                break;
            }
            if bid == latch_id {
                if !matches!(func.blocks[b_idx].term, Terminator::Goto(t) if t == header_id) {
                    topology_ok = false;
                    break;
                }
            } else {
                match func.blocks[b_idx].term {
                    Terminator::Goto(t) => {
                        if !nl.body.contains(&t) || t == header_id {
                            topology_ok = false;
                            break;
                        }
                    }
                    Terminator::Branch {
                        then_bb, else_bb, ..
                    } => {
                        if !nl.body.contains(&then_bb)
                            || !nl.body.contains(&else_bb)
                            || then_bb == header_id
                            || else_bb == header_id
                        {
                            topology_ok = false;
                            break;
                        }
                    }
                    Terminator::Return(_) | Terminator::Unreachable => {
                        topology_ok = false;
                        break;
                    }
                }
            }
        }
        if !topology_ok {
            continue;
        }

        // Collect header Phis and verify `cond` is `iv_phi < trip_n` with `iv_init == 0`.
        let mut phis: Vec<(ValueId, ValueId, ValueId)> = Vec::new();
        let mut header_non_phi_defs: HashSet<ValueId> = HashSet::new();
        let mut cond_cmp: Option<(ValueId, i64)> = None;
        let mut header_ok = true;
        for inst in &func.blocks[h_idx].insts {
            match inst {
                IrInst::Phi { dst, incoming, .. } => {
                    let mut init_v = None;
                    let mut back_v = None;
                    for &(p, v) in incoming {
                        if p == pre_id {
                            init_v = Some(v);
                        } else if p == latch_id {
                            back_v = Some(v);
                        }
                    }
                    if let (Some(iv), Some(bv)) = (init_v, back_v) {
                        phis.push((*dst, iv, bv));
                    } else {
                        header_ok = false;
                        break;
                    }
                }
                IrInst::BinOp {
                    dst, op, lhs, rhs, ..
                } if *dst == cond => {
                    header_non_phi_defs.insert(*dst);
                    let op_ok = if inverted {
                        matches!(op, IrBinOp::Ge | IrBinOp::Eq)
                    } else {
                        matches!(op, IrBinOp::Lt | IrBinOp::Ne)
                    };
                    if op_ok && let Some(&bound) = const_ints.get(rhs) {
                        cond_cmp = Some((*lhs, bound));
                    }
                }
                IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                    header_non_phi_defs.insert(*dst);
                }
                _ => {
                    header_ok = false;
                    break;
                }
            }
        }
        if !header_ok {
            continue;
        }
        let Some((iv_phi, trip_n)) = cond_cmp else {
            continue;
        };
        if !(2..=256).contains(&trip_n) {
            continue;
        }
        let Some(&(_, iv_init, iv_back)) = phis.iter().find(|&&(d, _, _)| d == iv_phi) else {
            continue;
        };
        if const_ints.get(&iv_init).copied() != Some(0) {
            continue;
        }
        // Skip simple single-block byte-copy loops so Z80 `LDI` / `8x LDI + jp pe` lowering
        // can honor `#[unroll(P%)]` directly instead of scalar-unrolling (#881).
        if preserve_byte_copy_loops && is_simple_byte_copy_body(func, &id_to_idx, &body_ids) {
            continue;
        }

        // Inspect all body blocks: no calls/asm/traps, count insts, detect `iv_phi + 1`,
        // local array indexing, and IV-dependent branches (which fold statically upon unroll, #523).
        let mut total_body_insts = 0usize;
        let mut body_work_insts = 0usize;
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        let mut iv_derived: HashSet<ValueId> = HashSet::from([iv_phi]);
        let mut iv_step_ok = false;
        let mut indexes_local_array = false;
        let mut branches_on_iv = false;
        let mut body_ok = true;
        for &bid in &body_ids {
            let b_idx = id_to_idx[&bid];
            total_body_insts += func.blocks[b_idx].insts.len();
            for inst in &func.blocks[b_idx].insts {
                if !matches!(
                    inst,
                    IrInst::ConstInt { .. }
                        | IrInst::ConstBool { .. }
                        | IrInst::Cast { .. }
                        | IrInst::AddrGlobal { .. }
                        | IrInst::AddrLocal { .. }
                        | IrInst::FieldAddr { .. }
                ) && inst.dst() != Some(iv_back)
                {
                    body_work_insts += 1;
                }
                match inst {
                    IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::Panic { .. }
                    | IrInst::PoolAlloc { .. }
                    | IrInst::PoolFree { .. }
                    | IrInst::QueuePush { .. }
                    | IrInst::QueuePop { .. }
                    | IrInst::BankEnter { .. }
                    | IrInst::BankExit { .. } => {
                        body_ok = false;
                        break;
                    }
                    IrInst::IndexAddr { base, .. } => {
                        if local_arr_ptrs.contains(base) {
                            indexes_local_array = true;
                        }
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } if *dst == iv_back => {
                        if (*lhs == iv_phi && const_ints.get(rhs).copied() == Some(1))
                            || (*rhs == iv_phi && const_ints.get(lhs).copied() == Some(1))
                        {
                            iv_step_ok = true;
                        }
                    }
                    _ => {}
                }
                if let Some(d) = inst.dst() {
                    body_defs.insert(d);
                    if matches!(
                        inst,
                        IrInst::BinOp { .. } | IrInst::UnOp { .. } | IrInst::Cast { .. }
                    ) {
                        let mut uses_iv = false;
                        inst.for_each_use(|u| {
                            if iv_derived.contains(&u) {
                                uses_iv = true;
                            }
                        });
                        if uses_iv {
                            iv_derived.insert(d);
                        }
                    }
                }
                inst.for_each_use(|u| {
                    if header_non_phi_defs.contains(&u) {
                        body_ok = false;
                    }
                });
            }
            if let Terminator::Branch { cond: b_cond, .. } = func.blocks[b_idx].term
                && iv_derived.contains(&b_cond)
            {
                branches_on_iv = true;
            }
            if !body_ok {
                break;
            }
        }
        // Full unroll drops the header compare, so it must have no use besides the header branch.
        let cond_used_elsewhere = func.blocks.iter().any(|bb| {
            let mut used = false;
            for inst in &bb.insts {
                inst.for_each_use(|u| used |= u == cond);
            }
            used || (bb.id != header_id
                && matches!(bb.term, Terminator::Branch { cond: c, .. } | Terminator::Return(Some(c)) if c == cond))
        });
        let full_local_or_iv_branch = trip_n <= 8
            && !cond_used_elsewhere
            && (indexes_local_array || (func.is_hot && branches_on_iv));
        if !full_local_or_iv_branch && !func.is_hot && explicit_hint.is_none() && nl.body.len() > 8
        {
            continue;
        }
        let max_body_insts = if explicit_hint.is_some() {
            256
        } else if indexes_local_array && branches_on_iv && trip_n <= 8 {
            192
        } else if full_local_or_iv_branch {
            128
        } else if func.is_hot {
            96
        } else {
            48
        };
        if !body_ok || !iv_step_ok || total_body_insts == 0 || total_body_insts > max_body_insts {
            continue;
        }

        // Ensure no body-defined value escapes outside `nl.body` (except via header Phis).
        let mut escapes = false;
        for bb in &func.blocks {
            if nl.body.contains(&bb.id) && bb.id != header_id {
                continue;
            }
            for inst in &bb.insts {
                if bb.id == header_id && matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                inst.for_each_use(|u| {
                    if body_defs.contains(&u) {
                        escapes = true;
                    }
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if body_defs.contains(&v) {
                        escapes = true;
                    }
                }
                _ => {}
            }
        }
        if escapes {
            continue;
        }

        // Preserve pure byte fill/copy loops (`for i in 0..N { dst[i] = v; }` / `dst[i] = src[i]`)
        // for post-SSA `lower_memset_memcpy`, which lowers them to word-stride `MemSet`/`MemCopy`
        // rather than repeated byte stores (#535), unless the user explicitly requested unrolling.
        if explicit_hint.is_none()
            && !full_local_or_iv_branch
            && trip_n >= 8
            && body_ids.len() == 1
            && phis.len() == 1
        {
            let b_insts = &func.blocks[id_to_idx[&body_ids[0]]].insts;
            let mut n_byte_stores = 0usize;
            let mut n_byte_loads = 0usize;
            let mut has_byte_idx = false;
            let mut pure_mem_idiom = true;
            for inst in b_insts {
                match inst {
                    IrInst::StorePtr {
                        ty: IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool,
                        volatile: false,
                        ..
                    } => n_byte_stores += 1,
                    IrInst::LoadPtr {
                        ty: IrType::Int(IntType::U8 | IntType::I8) | IrType::Bool,
                        volatile: false,
                        ..
                    } => n_byte_loads += 1,
                    IrInst::IndexAddr { elem_size: 1, .. } => has_byte_idx = true,
                    IrInst::ConstInt { .. }
                    | IrInst::ConstBool { .. }
                    | IrInst::AddrGlobal { .. }
                    | IrInst::AddrLocal { .. }
                    | IrInst::FieldAddr { .. }
                    | IrInst::Cast { .. } => {}
                    IrInst::BinOp { dst, .. } if *dst == iv_back => {}
                    _ => {
                        pure_mem_idiom = false;
                        break;
                    }
                }
            }
            if pure_mem_idiom && has_byte_idx && n_byte_stores == 1 && n_byte_loads <= 1 {
                continue;
            }
        }

        // Choose exact divisor unroll factor `U` (zero epilogue required).
        let factor: usize = if let Some(target_pct) = explicit_hint {
            let f = select_unroll_factor_for_efficiency(
                trip_n as usize,
                body_work_insts,
                total_body_insts,
                body_ids.len(),
                target_pct,
                2048,
                64,
                !cond_used_elsewhere,
            );
            if f <= 1 {
                continue;
            }
            f
        } else if full_local_or_iv_branch && total_body_insts <= max_body_insts {
            // Full unroll of tiny 2..=8 local-array / IV-branching loops folds static IV branches
            // and unlocks whole-function SROA (#300, #302, #332, #523).
            trip_n as usize
        } else if compact
            && trip_n > 8
            && func.blocks.iter().map(|b| b.insts.len()).sum::<usize>() > 96
        {
            // In large functions, expanding inner loops pushes private slots
            // beyond short displacement range. Keep explicit hints and SROA.
            continue;
        } else if func.is_hot {
            // Automatic efficiency-based unrolling for `#[hot]` loops in `speed` mode:
            // target 95% useful work (`B / (B + J/U) >= 0.95`) within a 512-inst safety cap.
            let f = select_unroll_factor_for_efficiency(
                trip_n as usize,
                body_work_insts,
                total_body_insts,
                body_ids.len(),
                95,
                512,
                32,
                !cond_used_elsewhere,
            );
            if f <= 1 {
                continue;
            }
            f
        } else if trip_n % 5 == 0 && trip_n >= 10 && total_body_insts <= 32 {
            5
        } else if trip_n % 4 == 0 && trip_n >= 8 && total_body_insts <= 20 {
            4
        } else if trip_n % 2 == 0 && trip_n >= 4 && total_body_insts <= 32 {
            2
        } else {
            continue;
        };

        let full_unroll = factor == trip_n as usize;
        let final_latch: BlockId;
        let final_phi_vals: HashMap<ValueId, ValueId>;

        if body_ids.len() == 1 {
            // Fast path: single-block body (inline copies directly into `body_entry_id`).
            let b_idx = id_to_idx[&body_entry_id];
            let orig_body = func.blocks[b_idx].insts.clone();
            let mut next_val = func.next_val;
            let mut new_body = Vec::with_capacity(orig_body.len() * factor);
            let mut cur_phi: HashMap<ValueId, ValueId> = if full_unroll {
                phis.iter().map(|&(d, init_v, _)| (d, init_v)).collect()
            } else {
                phis.iter().map(|&(d, _, _)| (d, d)).collect()
            };

            for copy_k in 0..factor {
                let mut vmap: HashMap<ValueId, ValueId> = cur_phi.clone();
                for inst in &orig_body {
                    let mut cloned = inst.clone();
                    cloned.for_each_use_mut(|v| {
                        if let Some(&mapped) = vmap.get(v) {
                            *v = mapped;
                        }
                    });
                    if copy_k > 0
                        && let Some(d_ref) = cloned.dst_mut()
                    {
                        let old_d = *d_ref;
                        let new_d = next_val;
                        next_val += 1;
                        *d_ref = new_d;
                        vmap.insert(old_d, new_d);
                    }
                    new_body.push(cloned);
                }
                cur_phi = phis
                    .iter()
                    .map(|&(phi_dst, _, back_v)| {
                        (phi_dst, vmap.get(&back_v).copied().unwrap_or(back_v))
                    })
                    .collect();
            }

            func.blocks[b_idx].insts = new_body;
            if full_unroll {
                func.blocks[b_idx].term = Terminator::Goto(exit_id);
            }
            func.next_val = next_val;
            final_latch = body_entry_id;
            final_phi_vals = cur_phi;
        } else {
            // Multi-block single-latch body: clone `body_ids` for copies `1..factor`, chaining
            // copy `k`'s latch -> copy `k+1`'s entry and final latch -> `exit_id` (if full) or `header_id`.
            let orig_blocks: Vec<BasicBlock> = body_ids
                .iter()
                .map(|bid| func.blocks[id_to_idx[bid]].clone())
                .collect();
            let mut next_bb_id = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
            let mut next_val = func.next_val;

            // Pre-allocate block IDs for copies 1..factor so copy k's latch knows copy k+1's entry.
            let mut copy_bb_maps: Vec<HashMap<BlockId, BlockId>> = Vec::with_capacity(factor);
            let map0: HashMap<BlockId, BlockId> = body_ids.iter().map(|&b| (b, b)).collect();
            copy_bb_maps.push(map0);
            for _ in 1..factor {
                let mut m = HashMap::with_capacity(body_ids.len());
                for &bid in &body_ids {
                    m.insert(bid, next_bb_id);
                    next_bb_id += 1;
                }
                copy_bb_maps.push(m);
            }

            let mut cur_phi: HashMap<ValueId, ValueId> = if full_unroll {
                phis.iter().map(|&(d, init_v, _)| (d, init_v)).collect()
            } else {
                phis.iter().map(|&(d, _, _)| (d, d)).collect()
            };
            let mut extra_blocks: Vec<BasicBlock> =
                Vec::with_capacity(body_ids.len() * (factor - 1));

            for copy_k in 0..factor {
                let mut vmap: HashMap<ValueId, ValueId> = cur_phi.clone();
                // Pre-allocate ValueIds for all defs in this copy (handles internal Phis cleanly).
                if copy_k > 0 {
                    for ob in &orig_blocks {
                        for inst in &ob.insts {
                            if let Some(old_d) = inst.dst() {
                                let new_d = next_val;
                                next_val += 1;
                                vmap.insert(old_d, new_d);
                            }
                        }
                    }
                }
                let bmap = &copy_bb_maps[copy_k];
                let next_entry = if copy_k + 1 < factor {
                    copy_bb_maps[copy_k + 1][&body_entry_id]
                } else if full_unroll {
                    exit_id
                } else {
                    header_id
                };

                for ob in &orig_blocks {
                    let mut nb = ob.clone();
                    nb.id = bmap[&ob.id];
                    for inst in &mut nb.insts {
                        if let IrInst::Phi { incoming, .. } = inst {
                            for (pred, val) in incoming {
                                if let Some(&np) = bmap.get(pred) {
                                    *pred = np;
                                }
                                if let Some(&nv) = vmap.get(val) {
                                    *val = nv;
                                }
                            }
                        } else {
                            inst.for_each_use_mut(|v| {
                                if let Some(&nv) = vmap.get(v) {
                                    *v = nv;
                                }
                            });
                        }
                        if copy_k > 0
                            && let Some(d_ref) = inst.dst_mut()
                        {
                            *d_ref = vmap[d_ref];
                        }
                    }
                    nb.term = if ob.id == latch_id {
                        Terminator::Goto(next_entry)
                    } else {
                        match nb.term {
                            Terminator::Goto(t) => Terminator::Goto(bmap[&t]),
                            Terminator::Branch {
                                cond,
                                then_bb,
                                else_bb,
                            } => Terminator::Branch {
                                cond: vmap.get(&cond).copied().unwrap_or(cond),
                                then_bb: bmap[&then_bb],
                                else_bb: bmap[&else_bb],
                            },
                            other => other,
                        }
                    };
                    if copy_k == 0 {
                        let idx = id_to_idx[&ob.id];
                        func.blocks[idx] = nb;
                    } else {
                        extra_blocks.push(nb);
                    }
                }

                cur_phi = phis
                    .iter()
                    .map(|&(phi_dst, _, back_v)| {
                        (phi_dst, vmap.get(&back_v).copied().unwrap_or(back_v))
                    })
                    .collect();
            }

            final_latch = copy_bb_maps[factor - 1][&latch_id];
            func.blocks.extend(extra_blocks);
            func.next_val = next_val;
            final_phi_vals = cur_phi;
        }

        if full_unroll {
            // Eliminate the loop back-edge and header Phis completely so SCCP folds all
            // constant IV branches (`j == 0`, `j == 4`, `j & 1`) and unlocks SROA (#523).
            // Keep any `ConstInt`/`ConstBool` in `header_id` so dominance is preserved.
            func.blocks[h_idx]
                .insts
                .retain(|i| matches!(i, IrInst::ConstInt { .. } | IrInst::ConstBool { .. }));
            func.blocks[h_idx].term = Terminator::Goto(body_entry_id);
            func.loop_bounds.remove(&header_id);
            for bb in &mut func.blocks {
                if bb.id == header_id {
                    continue;
                }
                for inst in &mut bb.insts {
                    if let IrInst::Phi { incoming, .. } = inst {
                        for (pred, val) in incoming {
                            if *pred == header_id {
                                *pred = final_latch;
                            }
                            if let Some(&fv) = final_phi_vals.get(val) {
                                *val = fv;
                            }
                        }
                    } else {
                        inst.for_each_use_mut(|v| {
                            if let Some(&fv) = final_phi_vals.get(v) {
                                *v = fv;
                            }
                        });
                    }
                }
                match &mut bb.term {
                    Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                        if let Some(&fv) = final_phi_vals.get(v) {
                            *v = fv;
                        }
                    }
                    _ => {}
                }
            }
        } else {
            for inst in &mut func.blocks[h_idx].insts {
                if let IrInst::Phi { dst, incoming, .. } = inst
                    && let Some(&final_v) = final_phi_vals.get(dst)
                {
                    for (pred, val) in incoming {
                        if *pred == latch_id {
                            *pred = final_latch;
                            *val = final_v;
                        }
                    }
                }
            }
        }

        func.unroll_hints.remove(&header_id);
        unrolled_any = true;
        // Re-running on a second loop in the same function would see stale `id_to_idx` after
        // `func.blocks.extend`; break so the caller's outer loop / next pass handles any others.
        break;
    }

    unrolled_any
}

/// 2x-unrolls compact `#[hot]` runtime-bound counted inner loops (`0..limit`) in Pruned SSA form
/// with a 1-iteration remainder epilogue (#392).
///
/// Transforms `for i in 0..limit` into:
/// - `unroll_pre`: `limit_even = limit & !1; goto header`
/// - `header`: `if i < limit_even { body_copy0; body_copy1; goto header } else { goto epi_check }`
/// - `epi_check`: `if i < limit { epi_body; goto epi_merge } else { goto epi_merge }`
/// - `epi_merge`: merges header Phis with epilogue outputs and jumps to `exit`.
///
/// Overflow-free for all `u8`/`u16`/`u32`/`i32` values (including `0`, `1`, `MAX`, and `< 0`).
pub fn unroll_hot_runtime_loops_2x(func: &mut IrFunction) -> bool {
    unroll_hot_runtime_loops_2x_with_mode(func, true)
}

pub fn unroll_hot_runtime_loops_2x_with_mode(func: &mut IrFunction, allow_auto: bool) -> bool {
    unroll_hot_runtime_loops_2x_with_policy(func, allow_auto, false)
}

pub(crate) fn unroll_hot_runtime_loops_2x_with_policy(
    func: &mut IrFunction,
    allow_auto: bool,
    preserve_byte_copy_loops: bool,
) -> bool {
    if !((allow_auto && func.is_hot) || func.unroll_hints.values().any(|&p| p > 0)) {
        return false;
    }
    let cfg = Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    let mut def_block: HashMap<ValueId, BlockId> = HashMap::new();
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for (i, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, i);
        for inst in &bb.insts {
            if let Some(d) = inst.dst() {
                def_block.insert(d, bb.id);
            }
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }

    let loops = cfg.natural_loops().to_vec();
    let all_headers: HashSet<BlockId> = loops.iter().map(|nl| nl.header).collect();

    for nl in loops {
        if nl.body.len() < 2 || nl.body.len() > 6 {
            continue;
        }
        let header_id = nl.header;
        let latch_id = nl.latch;
        let explicit_hint = func.unroll_hints.get(&header_id).copied();
        if explicit_hint == Some(0) {
            continue;
        }
        if !((allow_auto && func.is_hot) || explicit_hint.is_some_and(|p| p > 0)) {
            continue;
        }
        if header_id == latch_id
            || nl
                .body
                .iter()
                .any(|&b| b != header_id && all_headers.contains(&b))
        {
            continue;
        }
        let Some(&h_idx) = id_to_idx.get(&header_id) else {
            continue;
        };
        let h_preds = cfg.reachable_preds(header_id);
        if h_preds.len() != 2 || !h_preds.contains(&latch_id) {
            continue;
        }
        let pre_id = if h_preds[0] == latch_id {
            h_preds[1]
        } else {
            h_preds[0]
        };

        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[h_idx].term
        else {
            continue;
        };
        let (body_entry_id, exit_id, inverted) = if nl.body.contains(&then_bb)
            && then_bb != header_id
            && !nl.body.contains(&else_bb)
        {
            (then_bb, else_bb, false)
        } else if nl.body.contains(&else_bb) && else_bb != header_id && !nl.body.contains(&then_bb)
        {
            (else_bb, then_bb, true)
        } else {
            continue;
        };

        let body_ids: Vec<BlockId> = {
            let mut v = vec![body_entry_id];
            for &b in &nl.body {
                if b != header_id && b != body_entry_id {
                    v.push(b);
                }
            }
            v
        };
        let mut topology_ok = true;
        for &bid in &body_ids {
            let Some(&b_idx) = id_to_idx.get(&bid) else {
                topology_ok = false;
                break;
            };
            if cfg
                .reachable_preds(bid)
                .iter()
                .any(|p| !nl.body.contains(p))
            {
                topology_ok = false;
                break;
            }
            if bid == latch_id {
                if !matches!(func.blocks[b_idx].term, Terminator::Goto(t) if t == header_id) {
                    topology_ok = false;
                    break;
                }
            } else {
                match func.blocks[b_idx].term {
                    Terminator::Goto(t) if nl.body.contains(&t) && t != header_id => {}
                    Terminator::Branch {
                        then_bb, else_bb, ..
                    } if nl.body.contains(&then_bb)
                        && nl.body.contains(&else_bb)
                        && then_bb != header_id
                        && else_bb != header_id => {}
                    _ => {
                        topology_ok = false;
                        break;
                    }
                }
            }
        }
        if !topology_ok {
            continue;
        }

        // Collect header Phis and verify `cond` is `iv_phi < limit` (or inverted `iv_phi >= limit`)
        // with `iv_init == 0` and loop-invariant non-constant `limit`.
        let mut phis: Vec<(ValueId, crate::IrType, ValueId, ValueId)> = Vec::new();
        let mut header_non_phi_defs: HashSet<ValueId> = HashSet::new();
        let mut cond_info: Option<(usize, ValueId, ValueId, crate::IrType, IrBinOp)> = None;
        let mut header_ok = true;
        for (ii, inst) in func.blocks[h_idx].insts.iter().enumerate() {
            match inst {
                IrInst::Phi {
                    dst, ty, incoming, ..
                } => {
                    let mut init_v = None;
                    let mut back_v = None;
                    for &(p, v) in incoming {
                        if p == pre_id {
                            init_v = Some(v);
                        } else if p == latch_id {
                            back_v = Some(v);
                        }
                    }
                    if let (Some(iv), Some(bv)) = (init_v, back_v) {
                        phis.push((*dst, ty.clone(), iv, bv));
                    } else {
                        header_ok = false;
                        break;
                    }
                }
                IrInst::BinOp {
                    dst,
                    op,
                    ty,
                    lhs,
                    rhs,
                    ..
                } if *dst == cond => {
                    header_non_phi_defs.insert(*dst);
                    let op_ok = if inverted {
                        matches!(op, IrBinOp::Ge)
                    } else {
                        matches!(op, IrBinOp::Lt)
                    };
                    let ty_ok = matches!(
                        ty,
                        crate::IrType::Int(
                            crate::IntType::U8
                                | crate::IntType::U16
                                | crate::IntType::U32
                                | crate::IntType::I32
                        )
                    );
                    if op_ok && ty_ok && !const_ints.contains_key(rhs) {
                        cond_info = Some((ii, *lhs, *rhs, ty.clone(), *op));
                    }
                }
                IrInst::ConstInt { dst, .. } | IrInst::ConstBool { dst, .. } => {
                    header_non_phi_defs.insert(*dst);
                }
                _ => {
                    header_ok = false;
                    break;
                }
            }
        }
        if !header_ok {
            continue;
        }
        let Some((cond_ii, iv_phi, limit_v, iv_ty, cmp_op)) = cond_info else {
            continue;
        };
        // `limit_v` must dominate `pre_id` (defined outside the loop).
        if !def_block
            .get(&limit_v)
            .is_some_and(|&db| !nl.body.contains(&db) && cfg.dominates(db, pre_id))
        {
            continue;
        }
        let Some(&(_, _, iv_init, iv_back)) = phis.iter().find(|&&(d, _, _, _)| d == iv_phi) else {
            continue;
        };
        if const_ints.get(&iv_init).copied() != Some(0) {
            continue;
        }
        // Skip simple single-block byte-copy loops so Z80 `LDI` / `8x LDI + jp pe` lowering
        // can honor `#[unroll(P%)]` directly instead of scalar-unrolling (#881).
        if preserve_byte_copy_loops && is_simple_byte_copy_body(func, &id_to_idx, &body_ids) {
            continue;
        }

        // Without an explicit `#[unroll(P%)]` hint, skip volatile memory loops so Z80
        // `ld (hl), imm; inc hl; djnz` loops are not scalar-unrolled (#881).
        if explicit_hint.is_none()
            && body_ids.iter().any(|&bid| {
                func.blocks[id_to_idx[&bid]].insts.iter().any(|inst| {
                    matches!(
                        inst,
                        IrInst::LoadPtr { volatile: true, .. }
                            | IrInst::StorePtr { volatile: true, .. }
                    )
                })
            })
        {
            continue;
        }

        // Verify compact call-free body with `iv_back = iv_phi + 1` and no escaping body defs.
        let mut total_body_insts = 0usize;
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        let mut iv_step_ok = false;
        let mut body_ok = true;
        for &bid in &body_ids {
            let b_idx = id_to_idx[&bid];
            total_body_insts += func.blocks[b_idx].insts.len();
            for inst in &func.blocks[b_idx].insts {
                match inst {
                    IrInst::Call { .. }
                    | IrInst::ExternCall { .. }
                    | IrInst::CallIndirect { .. }
                    | IrInst::InlineAsm { .. }
                    | IrInst::StateDispatch { .. }
                    | IrInst::StateTransition { .. }
                    | IrInst::Panic { .. }
                    | IrInst::PoolAlloc { .. }
                    | IrInst::PoolFree { .. }
                    | IrInst::QueuePush { .. }
                    | IrInst::QueuePop { .. }
                    | IrInst::BankEnter { .. }
                    | IrInst::BankExit { .. } => {
                        body_ok = false;
                        break;
                    }
                    IrInst::BinOp {
                        dst,
                        op: IrBinOp::Add,
                        lhs,
                        rhs,
                        ..
                    } if *dst == iv_back => {
                        if (*lhs == iv_phi && const_ints.get(rhs).copied() == Some(1))
                            || (*rhs == iv_phi && const_ints.get(lhs).copied() == Some(1))
                        {
                            iv_step_ok = true;
                        }
                    }
                    _ => {}
                }
                if let Some(d) = inst.dst() {
                    body_defs.insert(d);
                }
                inst.for_each_use(|u| {
                    if header_non_phi_defs.contains(&u) {
                        body_ok = false;
                    }
                });
            }
            if !body_ok {
                break;
            }
        }
        if !body_ok || !iv_step_ok || total_body_insts == 0 || total_body_insts > 36 {
            continue;
        }

        let mut escapes = false;
        for bb in &func.blocks {
            if nl.body.contains(&bb.id) && bb.id != header_id {
                continue;
            }
            for inst in &bb.insts {
                if bb.id == header_id && matches!(inst, IrInst::Phi { .. }) {
                    continue;
                }
                inst.for_each_use(|u| {
                    if body_defs.contains(&u) {
                        escapes = true;
                    }
                });
            }
            match bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if body_defs.contains(&v) {
                        escapes = true;
                    }
                }
                _ => {}
            }
        }
        if escapes {
            continue;
        }

        // All checks passed! Build `unroll_pre`, 2x unrolled body, `epi_check`, `epi_body`, `epi_merge`.
        let orig_blocks: Vec<BasicBlock> = body_ids
            .iter()
            .map(|bid| func.blocks[id_to_idx[bid]].clone())
            .collect();
        let mut next_bb_id = func.blocks.iter().map(|b| b.id).max().unwrap_or(0) + 1;
        let mut next_val = func.next_val;
        let mut alloc_bb = || {
            let id = next_bb_id;
            next_bb_id += 1;
            id
        };
        let mut alloc_val = || {
            let v = next_val;
            next_val += 1;
            v
        };

        let unroll_pre_id = alloc_bb();
        let epi_check_id = alloc_bb();
        let epi_merge_id = alloc_bb();

        // Clone `orig_blocks` helper: maps `cur_in` (header Phis -> values), allocates fresh
        // BlockIds & ValueIds, redirects `latch_id -> target_after_latch`, returns `(blocks, final_latch, outputs)`.
        let clone_body_copy =
            |orig_blocks: &[BasicBlock],
             body_ids: &[BlockId],
             latch_id: BlockId,
             phis: &[(ValueId, crate::IrType, ValueId, ValueId)],
             cur_in: &HashMap<ValueId, ValueId>,
             target_after_latch: BlockId,
             alloc_bb: &mut dyn FnMut() -> BlockId,
             alloc_val: &mut dyn FnMut() -> ValueId|
             -> (Vec<BasicBlock>, BlockId, BlockId, HashMap<ValueId, ValueId>) {
                let mut bmap: HashMap<BlockId, BlockId> = HashMap::with_capacity(body_ids.len());
                for &bid in body_ids {
                    bmap.insert(bid, alloc_bb());
                }
                let mut vmap: HashMap<ValueId, ValueId> = cur_in.clone();
                for ob in orig_blocks {
                    for inst in &ob.insts {
                        if let Some(old_d) = inst.dst() {
                            vmap.insert(old_d, alloc_val());
                        }
                    }
                }
                let mut out_blocks = Vec::with_capacity(orig_blocks.len());
                for ob in orig_blocks {
                    let mut nb = ob.clone();
                    nb.id = bmap[&ob.id];
                    for inst in &mut nb.insts {
                        if let IrInst::Phi { incoming, .. } = inst {
                            for (pred, val) in incoming {
                                if let Some(&np) = bmap.get(pred) {
                                    *pred = np;
                                }
                                if let Some(&nv) = vmap.get(val) {
                                    *val = nv;
                                }
                            }
                        } else {
                            inst.for_each_use_mut(|v| {
                                if let Some(&nv) = vmap.get(v) {
                                    *v = nv;
                                }
                            });
                        }
                        if let Some(d_ref) = inst.dst_mut() {
                            *d_ref = vmap[d_ref];
                        }
                    }
                    nb.term = if ob.id == latch_id {
                        Terminator::Goto(target_after_latch)
                    } else {
                        match nb.term {
                            Terminator::Goto(t) => Terminator::Goto(bmap[&t]),
                            Terminator::Branch {
                                cond,
                                then_bb,
                                else_bb,
                            } => Terminator::Branch {
                                cond: vmap.get(&cond).copied().unwrap_or(cond),
                                then_bb: bmap[&then_bb],
                                else_bb: bmap[&else_bb],
                            },
                            other => other,
                        }
                    };
                    out_blocks.push(nb);
                }
                let outputs: HashMap<ValueId, ValueId> = phis
                    .iter()
                    .map(|&(phi_d, _, _, back_v)| {
                        (phi_d, vmap.get(&back_v).copied().unwrap_or(back_v))
                    })
                    .collect();
                (out_blocks, bmap[&body_ids[0]], bmap[&latch_id], outputs)
            };

        // 1. Copy 1 of main loop: inputs are Copy 0's `back_v`s, latch jumps back to `header_id`.
        let copy0_outputs: HashMap<ValueId, ValueId> =
            phis.iter().map(|&(d, _, _, bv)| (d, bv)).collect();
        let (copy1_blocks, copy1_entry, copy1_latch, copy1_outputs) = clone_body_copy(
            &orig_blocks,
            &body_ids,
            latch_id,
            &phis,
            &copy0_outputs,
            header_id,
            &mut alloc_bb,
            &mut alloc_val,
        );

        // Redirect original Copy 0 latch -> `copy1_entry`.
        func.blocks[id_to_idx[&latch_id]].term = Terminator::Goto(copy1_entry);

        // 2. `unroll_pre_id`: splice between `pre_id` and `header_id`, computing `limit_even = limit & !1`.
        let mask_val = match iv_ty {
            crate::IrType::Int(crate::IntType::U8) => 0xFEi64,
            crate::IrType::Int(crate::IntType::U16) => 0xFFFEi64,
            crate::IrType::Int(crate::IntType::U32) => 0xFFFF_FFFEi64,
            _ => -2i64,
        };
        let mask_v = alloc_val();
        let limit_even_v = alloc_val();
        let unroll_pre_bb = BasicBlock {
            id: unroll_pre_id,
            insts: vec![
                IrInst::ConstInt {
                    dst: mask_v,
                    ty: iv_ty.clone(),
                    val: mask_val,
                },
                IrInst::BinOp {
                    dst: limit_even_v,
                    op: IrBinOp::BitAnd,
                    mode: crate::ArithMode::Wrapping,
                    ty: iv_ty.clone(),
                    lhs: limit_v,
                    rhs: mask_v,
                    site_id: 0,
                },
            ],
            term: Terminator::Goto(header_id),
        };

        // 3. Epilogue copy: inputs are header Phis directly, except for an unsigned IV whose
        //    post-loop value is guaranteed to equal `limit_even_v` (decoupling the main-loop IV
        //    from epilogue uses so OSR/countdown passes see it as dead at loop exit, #501).
        let is_unsigned_iv = matches!(
            iv_ty,
            crate::IrType::Int(crate::IntType::U8 | crate::IntType::U16 | crate::IntType::U32)
        );
        let epi_iv_val = if is_unsigned_iv { limit_even_v } else { iv_phi };
        let header_phi_id_map: HashMap<ValueId, ValueId> = phis
            .iter()
            .map(|&(d, _, _, _)| (d, if d == iv_phi { epi_iv_val } else { d }))
            .collect();
        let (epi_blocks, epi_entry, epi_latch, epi_outputs) = clone_body_copy(
            &orig_blocks,
            &body_ids,
            latch_id,
            &phis,
            &header_phi_id_map,
            epi_merge_id,
            &mut alloc_bb,
            &mut alloc_val,
        );
        // Redirect `pre_id` -> `unroll_pre_id` (only the edge that went to `header_id`).
        if let Some(&p_idx) = id_to_idx.get(&pre_id) {
            match &mut func.blocks[p_idx].term {
                Terminator::Goto(t) if *t == header_id => *t = unroll_pre_id,
                Terminator::Branch {
                    then_bb, else_bb, ..
                } => {
                    if *then_bb == header_id {
                        *then_bb = unroll_pre_id;
                    }
                    if *else_bb == header_id {
                        *else_bb = unroll_pre_id;
                    }
                }
                _ => {}
            }
        }

        // 4. Update `header_id`: Phis use `(unroll_pre_id, init_v)` and `(copy1_latch, copy1_out)`,
        //    comparison uses `limit_even_v`, and exit edge goes to `epi_check_id`.
        for inst in &mut func.blocks[h_idx].insts {
            if let IrInst::Phi { dst, incoming, .. } = inst {
                for (pred, val) in incoming {
                    if *pred == pre_id {
                        *pred = unroll_pre_id;
                    } else if *pred == latch_id {
                        *pred = copy1_latch;
                        if let Some(&cv) = copy1_outputs.get(dst) {
                            *val = cv;
                        }
                    }
                }
            }
        }
        if let IrInst::BinOp { rhs, .. } = &mut func.blocks[h_idx].insts[cond_ii] {
            *rhs = limit_even_v;
        }
        func.blocks[h_idx].term = if inverted {
            Terminator::Branch {
                cond,
                then_bb: epi_check_id,
                else_bb: body_entry_id,
            }
        } else {
            Terminator::Branch {
                cond,
                then_bb: body_entry_id,
                else_bb: epi_check_id,
            }
        };

        // 5. `epi_check_id`: check `epi_iv_val < limit_v` -> `epi_entry` else `epi_merge_id`.
        let rem_cond_v = alloc_val();
        let epi_check_bb = BasicBlock {
            id: epi_check_id,
            insts: vec![IrInst::BinOp {
                dst: rem_cond_v,
                op: cmp_op,
                mode: crate::ArithMode::Wrapping,
                ty: iv_ty.clone(),
                lhs: epi_iv_val,
                rhs: limit_v,
                site_id: 0,
            }],
            term: if inverted {
                Terminator::Branch {
                    cond: rem_cond_v,
                    then_bb: epi_merge_id,
                    else_bb: epi_entry,
                }
            } else {
                Terminator::Branch {
                    cond: rem_cond_v,
                    then_bb: epi_entry,
                    else_bb: epi_merge_id,
                }
            },
        };

        // 6. `epi_merge_id`: merge header Phis with epilogue outputs and jump to `exit_id`.
        let mut merge_map: HashMap<ValueId, ValueId> = HashMap::with_capacity(phis.len());
        let mut merge_insts = Vec::with_capacity(phis.len());
        for &(phi_d, ref phi_ty, _, _) in &phis {
            let mv = alloc_val();
            merge_map.insert(phi_d, mv);
            let skip_val = if phi_d == iv_phi { epi_iv_val } else { phi_d };
            merge_insts.push(IrInst::Phi {
                dst: mv,
                ty: phi_ty.clone(),
                incoming: vec![(epi_check_id, skip_val), (epi_latch, epi_outputs[&phi_d])],
            });
        }
        let epi_merge_bb = BasicBlock {
            id: epi_merge_id,
            insts: merge_insts,
            term: Terminator::Goto(exit_id),
        };

        // 7. Rewrite uses of header Phis outside the loop + epilogue, and update `exit_id`'s Phi preds.
        for bb in &mut func.blocks {
            if nl.body.contains(&bb.id) {
                continue;
            }
            for inst in &mut bb.insts {
                if bb.id == exit_id
                    && let IrInst::Phi { incoming, .. } = inst
                {
                    for (pred, val) in incoming {
                        if *pred == header_id {
                            *pred = epi_merge_id;
                            if let Some(&mv) = merge_map.get(val) {
                                *val = mv;
                            }
                        }
                    }
                } else {
                    inst.for_each_use_mut(|v| {
                        if let Some(&mv) = merge_map.get(v) {
                            *v = mv;
                        }
                    });
                }
            }
            match &mut bb.term {
                Terminator::Return(Some(v)) | Terminator::Branch { cond: v, .. } => {
                    if let Some(&mv) = merge_map.get(v) {
                        *v = mv;
                    }
                }
                _ => {}
            }
        }

        func.blocks.push(unroll_pre_bb);
        func.blocks.extend(copy1_blocks);
        func.blocks.push(epi_check_bb);
        func.blocks.extend(epi_blocks);
        func.blocks.push(epi_merge_bb);
        func.next_val = next_val;
        func.unroll_hints.remove(&header_id);
        return true;
    }

    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ArithMode, IntType, IrType, LocalSlot};

    #[test]
    fn issue392_unrolls_hot_runtime_counted_loop_2x_and_verifies_ssa() {
        // `#[hot] fn sum_n(n: u32) -> u32 { let mut s = 0; for i in 0..n { s += i; } s }`
        let u32t = IrType::Int(IntType::U32);
        let mut f = IrFunction {
            id: 0,
            name: "sum_n".into(),
            is_pub: true,
            inline_hint: crate::InlineHint::default(),
            is_hot: true,
            param_count: 1,
            locals: vec![LocalSlot {
                id: 0,
                name: "n".into(),
                ty: u32t.clone(),
                mutable: false,
            }],
            ret_ty: u32t.clone(),
            is_test: false,
            expected_panic: None,
            is_reentrant: false,
            interrupt_source: None,
            isr_using: None,
            requires_banks: vec![],
            requires_di: false,
            overlay_state: None,
            owner_state: None,
            mock_target: None,
            export_name: None,
            cycle_budget: None,
            loop_bounds: HashMap::new(),
            branch_hints: HashMap::new(),
            unroll_hints: Default::default(),
            blocks: vec![
                BasicBlock {
                    id: 0,
                    insts: vec![
                        IrInst::LoadLocal {
                            dst: 1,
                            slot: 0,
                            ty: u32t.clone(),
                        },
                        IrInst::ConstInt {
                            dst: 2,
                            ty: u32t.clone(),
                            val: 0,
                        },
                        IrInst::ConstInt {
                            dst: 3,
                            ty: u32t.clone(),
                            val: 1,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 1,
                    insts: vec![
                        IrInst::Phi {
                            dst: 4,
                            ty: u32t.clone(),
                            incoming: vec![(0, 2), (2, 7)],
                        },
                        IrInst::Phi {
                            dst: 5,
                            ty: u32t.clone(),
                            incoming: vec![(0, 2), (2, 8)],
                        },
                        IrInst::BinOp {
                            dst: 6,
                            op: IrBinOp::Lt,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 1,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Branch {
                        cond: 6,
                        then_bb: 2,
                        else_bb: 3,
                    },
                },
                BasicBlock {
                    id: 2,
                    insts: vec![
                        IrInst::BinOp {
                            dst: 8,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 5,
                            rhs: 4,
                            site_id: 0,
                        },
                        IrInst::BinOp {
                            dst: 7,
                            op: IrBinOp::Add,
                            mode: ArithMode::Wrapping,
                            ty: u32t.clone(),
                            lhs: 4,
                            rhs: 3,
                            site_id: 0,
                        },
                    ],
                    term: Terminator::Goto(1),
                },
                BasicBlock {
                    id: 3,
                    insts: vec![],
                    term: Terminator::Return(Some(5)),
                },
            ],
            next_val: 9,
        };

        assert!(unroll_hot_runtime_loops_2x(&mut f));
        crate::verify::verify_function(&crate::IrProgram::default(), &f)
            .expect("unrolled SSA must verify");
        // Must not re-unroll a second time (step is now +2, not +1).
        assert!(!unroll_hot_runtime_loops_2x(&mut f));
    }

    #[test]
    fn efficiency_unroll_factor_selects_expected_divisors_and_caps() {
        // 0% suppresses unrolling.
        assert_eq!(
            select_unroll_factor_for_efficiency(25, 8, 10, 1, 0, 512, 32, true),
            1
        );
        // 95% on tiny 25-iter SDM loop (B=8, J=4): U=5 gives 40/40.8? No, 8/(8+4/5)=90.9% < 95%,
        // so selects full unroll U=25 (10*25=250 <= 512).
        assert_eq!(
            select_unroll_factor_for_efficiency(25, 8, 10, 1, 95, 512, 32, true),
            25
        );
        // 95% on 32-iter DSP loop (B=26, J=4): U=2 gives 26/28=92.9%, U=4 gives 26/27=96.3% >= 95%.
        assert_eq!(
            select_unroll_factor_for_efficiency(32, 26, 38, 1, 95, 512, 32, true),
            4
        );
        // 100% requests full unroll within cap.
        assert_eq!(
            select_unroll_factor_for_efficiency(25, 8, 10, 1, 100, 2048, 64, true),
            25
        );
        // Large body already >= 95% efficient (B=80, J=4 -> 80/84=95.2%) needs no unrolling.
        assert_eq!(
            select_unroll_factor_for_efficiency(32, 80, 90, 1, 95, 512, 32, true),
            1
        );
    }

    #[test]
    fn unroll_hint_overrides_size_mode_and_zero_suppresses_hot() {
        let u32t = IrType::Int(IntType::U32);
        let make_const_loop = |trip_n: i64, is_hot: bool, hint: Option<u8>| {
            let mut unroll_hints = HashMap::new();
            if let Some(p) = hint {
                unroll_hints.insert(1, p);
            }
            IrFunction {
                id: 0,
                name: "f".into(),
                is_pub: true,
                inline_hint: crate::InlineHint::default(),
                is_hot,
                param_count: 0,
                locals: vec![],
                ret_ty: u32t.clone(),
                is_test: false,
                expected_panic: None,
                is_reentrant: false,
                interrupt_source: None,
                isr_using: None,
                requires_banks: vec![],
                requires_di: false,
                overlay_state: None,
                owner_state: None,
                mock_target: None,
                export_name: None,
                cycle_budget: None,
                loop_bounds: HashMap::new(),
                branch_hints: HashMap::new(),
                unroll_hints,
                blocks: vec![
                    BasicBlock {
                        id: 0,
                        insts: vec![
                            IrInst::ConstInt {
                                dst: 1,
                                val: 0,
                                ty: u32t.clone(),
                            },
                            IrInst::ConstInt {
                                dst: 2,
                                val: 1,
                                ty: u32t.clone(),
                            },
                            IrInst::ConstInt {
                                dst: 3,
                                val: trip_n,
                                ty: u32t.clone(),
                            },
                        ],
                        term: Terminator::Goto(1),
                    },
                    BasicBlock {
                        id: 1,
                        insts: vec![
                            IrInst::Phi {
                                dst: 4,
                                ty: u32t.clone(),
                                incoming: vec![(0, 1), (2, 7)],
                            },
                            IrInst::Phi {
                                dst: 5,
                                ty: u32t.clone(),
                                incoming: vec![(0, 1), (2, 8)],
                            },
                            IrInst::BinOp {
                                dst: 6,
                                op: IrBinOp::Lt,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
                                lhs: 4,
                                rhs: 3,
                                site_id: 0,
                            },
                        ],
                        term: Terminator::Branch {
                            cond: 6,
                            then_bb: 2,
                            else_bb: 3,
                        },
                    },
                    BasicBlock {
                        id: 2,
                        insts: vec![
                            IrInst::BinOp {
                                dst: 8,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
                                lhs: 5,
                                rhs: 4,
                                site_id: 0,
                            },
                            IrInst::BinOp {
                                dst: 7,
                                op: IrBinOp::Add,
                                mode: ArithMode::Wrapping,
                                ty: u32t.clone(),
                                lhs: 4,
                                rhs: 2,
                                site_id: 0,
                            },
                        ],
                        term: Terminator::Goto(1),
                    },
                    BasicBlock {
                        id: 3,
                        insts: vec![],
                        term: Terminator::Return(Some(5)),
                    },
                ],
                next_val: 9,
            }
        };

        // 1. `#[unroll(0%)]` suppresses unrolling even on a `#[hot]` loop in speed mode.
        let mut f_zero = make_const_loop(25, true, Some(0));
        assert!(!unroll_small_constant_loops_with_mode(&mut f_zero, true));

        // 2. In `size` mode (`allow_auto = false`), unhinted loop is untouched,
        //    while `#[unroll(100%)]` fully unrolls it.
        let mut f_size_no_hint = make_const_loop(25, true, None);
        assert!(!unroll_small_constant_loops_with_mode(
            &mut f_size_no_hint,
            false
        ));
        let mut f_size_100 = make_const_loop(25, false, Some(100));
        assert!(unroll_small_constant_loops_with_mode(
            &mut f_size_100,
            false
        ));
        // Header now jumps directly into the fully-unrolled body (`Goto(2)`).
        assert!(matches!(f_size_100.blocks[1].term, Terminator::Goto(2)));
        crate::verify::verify_function(&crate::IrProgram::default(), &f_size_100)
            .expect("fully unrolled SSA must verify");
    }
}
