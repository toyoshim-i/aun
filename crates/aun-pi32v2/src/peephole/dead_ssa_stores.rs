//! Dead store elimination for function-private SSA temporary offsets (`fn_ssa_offs`)
//! and intra-BB dead pure GPR def cleanup on typed [`Pi32Inst`] (#445, #451, #476, #512, #539, #916).

use crate::lir::{AluRhs, BinOp, Gpr, Pi32Inst};
use std::collections::{HashMap, HashSet};

pub(super) fn dead_ssa_stores(
    insts: &mut Vec<Pi32Inst>,
    fn_ssa_offs: &HashMap<String, HashSet<u32>>,
) {
    if fn_ssa_offs.is_empty() {
        return;
    }
    let mut drop = vec![false; insts.len()];

    // Partition into top-level function spans.
    let mut fn_spans: Vec<(usize, usize, String)> = Vec::new();
    let mut cur: Option<(usize, String)> = None;
    for (idx, inst) in insts.iter().enumerate() {
        if let Some(lbl) = inst.fn_label() {
            if let Some((s, name)) = cur.take() {
                fn_spans.push((s, idx, name));
            }
            cur = Some((idx, lbl.to_string()));
        }
    }
    if let Some((s, name)) = cur {
        fn_spans.push((s, insts.len(), name));
    }

    let r14_is_barrier = |inst: &Pi32Inst| -> bool {
        inst.is_control()
            || matches!(
                inst,
                Pi32Inst::Compound { dst: Gpr::R14, .. } | Pi32Inst::Raw(_)
            )
    };

    let r14_dead_after = |insts: &[Pi32Inst], drop: &[bool], from: usize, end: usize| -> bool {
        for k in from..end {
            if drop[k] || insts[k].is_trivia() {
                continue;
            }
            if insts[k].is_return() {
                return true;
            }
            if let Pi32Inst::Goto(tgt) = &insts[k]
                && tgt.starts_with(".L_f")
            {
                return true;
            }
            if let Some(lbl) = insts[k].local_label()
                && lbl.starts_with(".L_f")
            {
                return true;
            }
            if r14_is_barrier(&insts[k]) {
                return false;
            }
            if insts[k].reads_reg(Gpr::R14) {
                return false;
            }
            if insts[k].writes_reg(Gpr::R14) {
                return true;
            }
        }
        false
    };

    for &(start, end, ref fn_name) in &fn_spans {
        let Some(ssa_offs) = fn_ssa_offs.get(fn_name) else {
            continue;
        };
        if ssa_offs.is_empty() {
            continue;
        }

        // Collect all `[r15+off]` byte ranges read anywhere in `[start..end)`.
        let mut read_offs: HashSet<u32> = HashSet::new();
        let mut r14_imm: Option<u32> = None;
        let mut unknown_r15_read = false;
        for inst in &insts[start..end] {
            if let Pi32Inst::LoadImm { dst: Gpr::R14, imm } = *inst
                && let Ok(off) = u32::try_from(imm)
            {
                r14_imm = Some(off);
                continue;
            }
            if r14_is_barrier(inst) {
                r14_imm = None;
                continue;
            }
            if let Some((_, w, _, off)) = inst.r15_imm_load() {
                for b in 0..u32::from(w.bytes()) {
                    read_offs.insert(off + b);
                }
            } else if let Some((_, w, _)) = inst.r15_r14_load() {
                if let Some(off) = r14_imm {
                    for b in 0..u32::from(w.bytes()) {
                        read_offs.insert(off + b);
                    }
                } else {
                    unknown_r15_read = true;
                }
            }
            if inst.writes_reg(Gpr::R14) {
                r14_imm = None;
            }
        }
        if unknown_r15_read {
            continue;
        }

        // Pass 1: drop stores to any `off` in `ssa_offs` never read in `[start..end)`.
        let mut r14_def: Option<(usize, u32)> = None;
        for idx in start..end {
            let inst = &insts[idx];
            if let Pi32Inst::LoadImm { dst: Gpr::R14, imm } = *inst
                && let Ok(off) = u32::try_from(imm)
            {
                r14_def = Some((idx, off));
                continue;
            }
            if r14_is_barrier(inst) {
                r14_def = None;
                continue;
            }
            if let Some((w, off, _)) = inst.r15_imm_store()
                && ssa_offs.contains(&off)
                && (0..u32::from(w.bytes())).all(|b| !read_offs.contains(&(off + b)))
            {
                drop[idx] = true;
                continue;
            }
            if let Some((w, _)) = inst.r15_r14_store()
                && let Some((r14_idx, off)) = r14_def
                && ssa_offs.contains(&off)
                && (0..u32::from(w.bytes())).all(|b| !read_offs.contains(&(off + b)))
            {
                drop[idx] = true;
                if r14_idx + 1 == idx && r14_dead_after(insts, &drop, idx + 1, end) {
                    drop[r14_idx] = true;
                }
                continue;
            }
            if inst.writes_reg(Gpr::R14) {
                r14_def = None;
            }
        }

        // Pass 2 (#451 / #476 / #484 / #485 / #512): Intra-BB backward dead-store elimination.
        let mut r14_at: Vec<Option<(usize, u32)>> = vec![None; end - start];
        let mut cur_r14: Option<(usize, u32)> = None;
        for idx in start..end {
            if drop[idx] {
                continue;
            }
            let inst = &insts[idx];
            if let Pi32Inst::LoadImm { dst: Gpr::R14, imm } = *inst
                && let Ok(off) = u32::try_from(imm)
            {
                r14_at[idx - start] = cur_r14;
                cur_r14 = Some((idx, off));
                continue;
            }
            if r14_is_barrier(inst) {
                cur_r14 = None;
                continue;
            }
            r14_at[idx - start] = cur_r14;
            if inst.writes_reg(Gpr::R14) {
                cur_r14 = None;
            }
        }

        let mut bb_def: HashSet<(usize, u32)> = HashSet::new();
        let mut read_without_def: HashSet<u32> = HashSet::new();
        let mut unknown_read = false;
        let mut cur_bb_id = 0usize;
        let mut fwd_pred_depth = 0usize;
        for (rel, inst) in insts[start..end].iter().enumerate() {
            if inst.label_name().is_some() {
                cur_bb_id += 1;
                fwd_pred_depth = 0;
                continue;
            }
            if matches!(inst, Pi32Inst::PredBegin { .. }) {
                fwd_pred_depth += 1;
                continue;
            }
            if matches!(inst, Pi32Inst::PredEnd) {
                fwd_pred_depth = fwd_pred_depth.saturating_sub(1);
                continue;
            }
            let read = if let Some((_, w, _, off)) = inst.r15_imm_load() {
                Some((off, u32::from(w.bytes())))
            } else if let Some((_, w, _)) = inst.r15_r14_load() {
                match r14_at[rel] {
                    Some((_, off)) => Some((off, u32::from(w.bytes()))),
                    None => {
                        unknown_read = true;
                        None
                    }
                }
            } else {
                None
            };
            if let Some((off, w)) = read {
                for b in off..off + w {
                    if !bb_def.contains(&(cur_bb_id, b)) {
                        read_without_def.insert(b);
                    }
                }
            }
            if fwd_pred_depth > 0 {
                continue;
            }
            let def = if let Some((w, off, _)) = inst.r15_imm_store() {
                Some((off, u32::from(w.bytes())))
            } else if let Some((w, _)) = inst.r15_r14_store() {
                r14_at[rel].map(|(_, off)| (off, u32::from(w.bytes())))
            } else {
                None
            };
            if let Some((off, w)) = def
                && ssa_offs.contains(&off)
            {
                for b in off..off + w {
                    bb_def.insert((cur_bb_id, b));
                }
            }
        }
        let mut exit_dead: HashMap<usize, HashSet<u32>> = HashMap::new();
        if !unknown_read {
            for &(bb, b) in &bb_def {
                if !read_without_def.contains(&b) {
                    exit_dead.entry(bb).or_default().insert(b);
                }
            }
        }
        let no_dead: HashSet<u32> = HashSet::new();

        let mut killed_bytes: HashSet<u32> = HashSet::new();
        let mut pred_depth = 0usize;
        let mut rev_bb_id = cur_bb_id;
        for idx in (start..end).rev() {
            if drop[idx] || insts[idx].is_trivia() {
                continue;
            }
            let inst = &insts[idx];
            if inst.label_name().is_some() {
                rev_bb_id = rev_bb_id.saturating_sub(1);
                killed_bytes = exit_dead.get(&rev_bb_id).cloned().unwrap_or_default();
                pred_depth = 0;
                continue;
            }
            if inst.is_return() {
                killed_bytes.clear();
                for &off in ssa_offs {
                    for b in 0..4 {
                        killed_bytes.insert(off + b);
                    }
                }
                continue;
            }
            let bb_exit_dead = exit_dead.get(&rev_bb_id).unwrap_or(&no_dead);
            if matches!(inst, Pi32Inst::PredEnd) {
                pred_depth += 1;
                continue;
            }
            if matches!(inst, Pi32Inst::PredBegin { .. }) {
                pred_depth = pred_depth.saturating_sub(1);
                continue;
            }
            if (matches!(inst, Pi32Inst::Goto(_)) && pred_depth == 0)
                || matches!(inst, Pi32Inst::Directive(_))
            {
                killed_bytes = bb_exit_dead.clone();
                continue;
            }
            if matches!(
                inst,
                Pi32Inst::Call(_)
                    | Pi32Inst::CallInd(_)
                    | Pi32Inst::CondGoto { .. }
                    | Pi32Inst::DjnzGoto { .. }
                    | Pi32Inst::Goto(_)
            ) {
                killed_bytes.retain(|b| bb_exit_dead.contains(b));
                continue;
            }
            // Reads before writes
            if let Some((_, w, _, off)) = inst.r15_imm_load() {
                for b in 0..u32::from(w.bytes()) {
                    killed_bytes.remove(&(off + b));
                }
                continue;
            }
            if let Some((_, w, _)) = inst.r15_r14_load() {
                if let Some((_, off)) = r14_at[idx - start] {
                    for b in 0..u32::from(w.bytes()) {
                        killed_bytes.remove(&(off + b));
                    }
                } else {
                    killed_bytes.clear();
                }
                continue;
            }
            if let Some((w, off, _)) = inst.r15_imm_store()
                && ssa_offs.contains(&off)
            {
                let wb = u32::from(w.bytes());
                if (0..wb).all(|b| killed_bytes.contains(&(off + b))) {
                    drop[idx] = true;
                } else if pred_depth == 0 {
                    for b in 0..wb {
                        killed_bytes.insert(off + b);
                    }
                }
                continue;
            }
            if let Some((w, _)) = inst.r15_r14_store()
                && let Some((r14_idx, off)) = r14_at[idx - start]
                && ssa_offs.contains(&off)
            {
                let wb = u32::from(w.bytes());
                if (0..wb).all(|b| killed_bytes.contains(&(off + b))) {
                    drop[idx] = true;
                    if r14_idx + 1 == idx && r14_dead_after(insts, &drop, idx + 1, end) {
                        drop[r14_idx] = true;
                    }
                } else if pred_depth == 0 {
                    for b in 0..wb {
                        killed_bytes.insert(off + b);
                    }
                }
            }
        }
    }

    // #916: Backward intra-BB dead pure GPR def sweep (bitmask-based).
    let mut changed = true;
    while changed {
        changed = false;
        for &(start, end, _) in &fn_spans {
            let mut overwritten: u16 = 0;
            let mut pred_depth = 0usize;
            for idx in (start..end).rev() {
                if drop[idx] || insts[idx].is_trivia() {
                    continue;
                }
                let inst = &insts[idx];
                if matches!(inst, Pi32Inst::PredEnd) {
                    pred_depth += 1;
                    overwritten = 0;
                    continue;
                }
                if matches!(inst, Pi32Inst::PredBegin { .. }) {
                    pred_depth = pred_depth.saturating_sub(1);
                    overwritten = 0;
                    continue;
                }
                if pred_depth > 0 || inst.is_control() || matches!(inst, Pi32Inst::Raw(_)) {
                    overwritten = 0;
                    continue;
                }
                let pure_dst = match inst {
                    Pi32Inst::LoadImm { dst, .. } if *dst != Gpr::R15 => Some(*dst),
                    Pi32Inst::LoadSym { dst, sym }
                        if *dst != Gpr::R15 && sym.starts_with("__aun_ro_") =>
                    {
                        Some(*dst)
                    }
                    Pi32Inst::BinAlu {
                        dst,
                        lhs: Gpr::R15,
                        op: BinOp::Add,
                        ..
                    } if *dst != Gpr::R15 => Some(*dst),
                    Pi32Inst::BinAlu {
                        dst,
                        op: BinOp::Add,
                        rhs: AluRhs::Imm(_),
                        ..
                    } if *dst != Gpr::R15 => Some(*dst),
                    _ => None,
                };
                if let Some(d) = pure_dst
                    && (overwritten & d.mask()) != 0
                {
                    drop[idx] = true;
                    changed = true;
                    continue;
                }
                let reads = inst.reads_mask();
                let writes = inst.writes_mask() & !Gpr::R15.mask();
                // Any single-GPR pure overwrite `rD = <rhs not reading rD>` marks `rD` dead above.
                let pure_write = writes & !reads;
                overwritten = (overwritten | pure_write) & !reads;
            }
        }
    }

    let mut out = Vec::with_capacity(insts.len());
    for (idx, inst) in insts.drain(..).enumerate() {
        if !drop[idx] {
            out.push(inst);
        }
    }
    *insts = out;
}
