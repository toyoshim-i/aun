//! Small constant-trip single-block SSA inner loop unrolling (#299).
//!
//! Unrolls tiny call-free constant-trip inner loops (`0..N` with exact divisor `U in {5, 4, 2}`)
//! in Pruned SSA form so loop-carried state shifts (e.g. `e2 = e1; e1 = next` in Sigma-Delta
//! modulation or `ic1`/`ic2` in SVF) eliminate register-swap `mov`s and amortize the loop
//! branch 2x-5x with zero epilogue code.

use crate::cfg::Cfg;
use crate::{BlockId, IrBinOp, IrFunction, IrInst, Terminator, ValueId};
use std::collections::{HashMap, HashSet};

/// Unrolls eligible small constant-trip single-block inner loops in SSA form.
/// Returns `true` if any loop was unrolled.
pub fn unroll_small_constant_loops(func: &mut IrFunction) -> bool {
    let cfg = Cfg::build(func);
    let mut id_to_idx: HashMap<BlockId, usize> = HashMap::with_capacity(func.blocks.len());
    for (i, bb) in func.blocks.iter().enumerate() {
        id_to_idx.insert(bb.id, i);
    }

    // Collect integer constants defined anywhere in `func` (valid in SSA).
    let mut const_ints: HashMap<ValueId, i64> = HashMap::new();
    for bb in &func.blocks {
        for inst in &bb.insts {
            if let IrInst::ConstInt { dst, val, .. } = inst {
                const_ints.insert(*dst, *val);
            }
        }
    }

    let mut unrolled_any = false;
    let loops = cfg.natural_loops().to_vec();
    for nl in loops {
        if nl.body.len() != 2 {
            continue;
        }
        let header_id = nl.header;
        let body_id = nl.latch;
        if header_id == body_id {
            continue;
        }
        let (Some(&h_idx), Some(&b_idx)) = (id_to_idx.get(&header_id), id_to_idx.get(&body_id))
        else {
            continue;
        };

        // Header must have exactly 2 reachable preds: one preheader outside loop, one latch (`body_id`).
        let h_preds = cfg.reachable_preds(header_id);
        if h_preds.len() != 2 || !h_preds.contains(&body_id) {
            continue;
        }
        let pre_id = if h_preds[0] == body_id {
            h_preds[1]
        } else {
            h_preds[0]
        };

        // Body must have only `header_id` as predecessor and end in `Goto(header_id)`.
        let b_preds = cfg.reachable_preds(body_id);
        if b_preds.len() != 1 || b_preds[0] != header_id {
            continue;
        }
        if !matches!(func.blocks[b_idx].term, Terminator::Goto(t) if t == header_id) {
            continue;
        }

        // Header must end in `Branch { cond, then_bb: body_id, else_bb: exit_id }`.
        let Terminator::Branch {
            cond,
            then_bb,
            else_bb,
        } = func.blocks[h_idx].term
        else {
            continue;
        };
        if then_bb != body_id || nl.body.contains(&else_bb) {
            continue;
        }

        // Collect header Phis and non-Phi defs; ensure no non-Phi header def is used inside body.
        let mut phis: Vec<(ValueId, ValueId, ValueId)> = Vec::new(); // (phi_dst, init_v, back_v)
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
                        } else if p == body_id {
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
                    dst,
                    op: IrBinOp::Lt,
                    lhs,
                    rhs,
                    ..
                } if *dst == cond => {
                    header_non_phi_defs.insert(*dst);
                    if let Some(&bound) = const_ints.get(rhs) {
                        cond_cmp = Some((*lhs, bound));
                    }
                }
                IrInst::ConstInt { dst, .. } => {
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
        if !(4..=256).contains(&trip_n) {
            continue;
        }
        let Some(&(_, iv_init, iv_back)) = phis.iter().find(|&&(d, _, _)| d == iv_phi) else {
            continue;
        };
        if const_ints.get(&iv_init).copied() != Some(0) {
            continue;
        }

        // Verify `iv_back` is `iv_phi + 1` in `body`, and check body eligibility.
        let body_insts = &func.blocks[b_idx].insts;
        if body_insts.is_empty() || body_insts.len() > 24 {
            continue;
        }
        let mut body_defs: HashSet<ValueId> = HashSet::new();
        let mut iv_step_ok = false;
        let mut body_ok = true;
        for inst in body_insts {
            match inst {
                IrInst::Phi { .. }
                | IrInst::Call { .. }
                | IrInst::ExternCall { .. }
                | IrInst::CallIndirect { .. }
                | IrInst::InlineAsm { .. }
                | IrInst::StateDispatch { .. }
                | IrInst::StateTransition { .. }
                | IrInst::Assert { .. }
                | IrInst::Check { .. }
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
        if !body_ok || !iv_step_ok {
            continue;
        }

        // Ensure no body-defined value escapes outside the loop (except via header Phis).
        let mut escapes = false;
        for (bi, bb) in func.blocks.iter().enumerate() {
            if bi == b_idx {
                continue;
            }
            for inst in &bb.insts {
                if bi == h_idx && matches!(inst, IrInst::Phi { .. }) {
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

        // Choose exact divisor unroll factor `U` (zero epilogue required).
        let n_len = body_insts.len();
        let factor: usize = if trip_n % 5 == 0 && trip_n >= 10 && n_len <= 18 {
            5
        } else if trip_n % 4 == 0 && trip_n >= 8 && n_len <= 14 {
            4
        } else if trip_n % 2 == 0 && trip_n >= 4 && n_len <= 24 {
            2
        } else {
            continue;
        };

        // Perform exact `factor`-way unrolling of `body_insts`.
        let orig_body = func.blocks[b_idx].insts.clone();
        let mut next_val = func.next_val;
        let mut new_body = Vec::with_capacity(orig_body.len() * factor);
        let mut cur_phi: HashMap<ValueId, ValueId> = phis.iter().map(|&(d, _, _)| (d, d)).collect();

        for copy_k in 0..factor {
            let mut vmap: HashMap<ValueId, ValueId> = cur_phi.clone();
            for inst in &orig_body {
                let mut cloned = inst.clone();
                if copy_k > 0 || !vmap.is_empty() {
                    cloned.for_each_use_mut(|v| {
                        if let Some(&mapped) = vmap.get(v) {
                            *v = mapped;
                        }
                    });
                }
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
            let mut next_phi = HashMap::with_capacity(phis.len());
            for &(phi_dst, _, back_v) in &phis {
                let mapped = vmap.get(&back_v).copied().unwrap_or(back_v);
                next_phi.insert(phi_dst, mapped);
            }
            cur_phi = next_phi;
        }

        func.blocks[b_idx].insts = new_body;
        func.next_val = next_val;
        for inst in &mut func.blocks[h_idx].insts {
            if let IrInst::Phi { dst, incoming, .. } = inst
                && let Some(&final_v) = cur_phi.get(dst)
            {
                for (pred, val) in incoming {
                    if *pred == body_id {
                        *val = final_v;
                    }
                }
            }
        }
        unrolled_any = true;
    }

    unrolled_any
}
