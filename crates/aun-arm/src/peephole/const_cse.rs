//! Typed LIR `movw`/`movt` constant CSE, nearby base-address derivation, and loop-invariant
//! 32-bit constant hoisting (#675, #717).

use std::collections::HashMap;

use crate::lir::{ArmInst, ArmReg, DpOp, DpRhs, Mov16Imm, MovSrc, reg_list_mask};
use crate::lir_cfg::{
    ArmFnCfg, as_movw_movt_imm, branch_target, can_substitute_const_source, is_bb_barrier,
    is_non_code, next_insn_in_bb, substitute_const_source, widen_leaf_push_pop,
};

use super::cfg_cleanup::retain_not_deleted;

/// Intra-BB `movw`/`movt` constant CSE & nearby base-address sharing after `ssat` collapse,
/// block merging, DSP fusion, and loop-invariant hoisting (#675, #717):
/// - Eliminates or copies repeated 32-bit constants (e.g. `smmla` `0x5A82_0000`).
/// - Rewrites nearby 32-bit addresses/constants within `±4095` of a live known register into a
///   single `add`/`sub rD, rK, #diff` instead of a 2-insn `movw`/`movt` pair (#717).
/// - Preserves `known_const` across `it*` blocks (invalidating only predicated defs) and
///   conditional branches (fallthrough dominates subsequent straight-line code).
pub(crate) fn cse_movw_movt_after_cfg(insts: &mut Vec<ArmInst>) {
    if insts.len() < 2 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut delete = vec![false; insts.len()];
    let mut known_const: [Option<u32>; 13] = [None; 13];
    let mut i = 0usize;

    while i < insts.len() {
        if cfg.in_asm[i] {
            known_const = [None; 13];
            i += 1;
            continue;
        }
        if is_non_code(&insts[i]) {
            i += 1;
            continue;
        }
        if matches!(insts[i], ArmInst::Label(_) | ArmInst::Directive(_)) {
            known_const = [None; 13];
            i += 1;
            continue;
        }
        if cfg.it_mask[i] {
            if is_bb_barrier(&insts[i]) {
                known_const = [None; 13];
            } else {
                // Predicated instructions conditionally write their destinations: invalidate them.
                let (_, def_mask) = insts[i].use_def_masks(false);
                for (r, slot) in known_const.iter_mut().enumerate() {
                    if (def_mask & (1u16 << r)) != 0 {
                        *slot = None;
                    }
                }
            }
            i += 1;
            continue;
        }
        if matches!(insts[i], ArmInst::It { .. }) {
            i += 1;
            continue;
        }
        // Conditional branches preserve `known_const` on the dominating fallthrough path.
        if let Some((Some(_), _)) = branch_target(&insts[i]) {
            i += 1;
            continue;
        }
        if is_bb_barrier(&insts[i]) {
            known_const = [None; 13];
            i += 1;
            continue;
        }

        if let Some((false, rd, lo)) = as_movw_movt_imm(&insts[i]) {
            let rd_idx = rd.0 as usize;
            if let Some(next_i) = next_insn_in_bb(insts, i + 1)
                && !cfg.in_asm[next_i]
                && !cfg.it_mask[next_i]
                && let Some((true, rd2, hi)) = as_movw_movt_imm(&insts[next_i])
                && rd2 == rd
            {
                let full = (hi << 16) | lo;
                if known_const[rd_idx] == Some(full) {
                    delete[i] = true;
                    delete[next_i] = true;
                } else if let Some(rk) = known_const.iter().position(|&c| c == Some(full)) {
                    insts[i] = ArmInst::Mov {
                        dst: rd,
                        src: MovSrc::Reg(ArmReg(rk as u8)),
                        set_flags: false,
                        cond: None,
                    };
                    delete[next_i] = true;
                    known_const[rd_idx] = Some(full);
                } else if let Some((rk, base)) = known_const
                    .iter()
                    .enumerate()
                    .filter_map(|(r, c)| {
                        let base = (*c)?;
                        if r == 9 {
                            return None;
                        }
                        let diff = full.abs_diff(base);
                        (diff <= 4095).then_some((r, base, diff))
                    })
                    .min_by_key(|&(r, base, diff)| {
                        (diff, u8::from(r != rd_idx), u8::from(full < base))
                    })
                    .map(|(r, base, _)| (r, base))
                {
                    let (op, diff) = if full >= base {
                        (DpOp::Add, i64::from(full - base))
                    } else {
                        (DpOp::Sub, i64::from(base - full))
                    };
                    insts[i] = ArmInst::Dp {
                        op,
                        dst: rd,
                        lhs: ArmReg(rk as u8),
                        rhs: DpRhs::Imm {
                            val: diff,
                            hex: false,
                        },
                        set_flags: false,
                        cond: None,
                    };
                    delete[next_i] = true;
                    known_const[rd_idx] = Some(full);
                } else {
                    known_const[rd_idx] = Some(full);
                }
                i = next_i + 1;
                continue;
            }
            if known_const[rd_idx] == Some(lo) {
                delete[i] = true;
            } else {
                known_const[rd_idx] = Some(lo);
            }
            i += 1;
            continue;
        }

        if let ArmInst::Mov {
            dst,
            src,
            cond: None,
            ..
        } = insts[i]
            && dst.is_gp()
        {
            let rd = dst.0 as usize;
            known_const[rd] = match src {
                MovSrc::Imm { val, .. } => Some(val as u32),
                MovSrc::Reg(rs) if rs.is_gp() => known_const[rs.0 as usize],
                MovSrc::Reg(_) => None,
            };
            i += 1;
            continue;
        }

        if let ArmInst::Dp {
            op: op @ (DpOp::Add | DpOp::Sub),
            dst,
            lhs,
            rhs: DpRhs::Imm { val: imm, .. },
            cond: None,
            ..
        } = insts[i]
            && dst.is_gp()
            && lhs.is_gp()
        {
            let rd = dst.0 as usize;
            let rn = lhs.0 as usize;
            let imm_u = imm as u32;
            known_const[rd] = known_const[rn].map(|base| {
                if op == DpOp::Add {
                    base.wrapping_add(imm_u)
                } else {
                    base.wrapping_sub(imm_u)
                }
            });
            i += 1;
            continue;
        }

        let (_, def_mask) = insts[i].use_def_masks(false);
        for (r, slot) in known_const.iter_mut().enumerate() {
            if (def_mask & (1u16 << r)) != 0 {
                *slot = None;
            }
        }
        i += 1;
    }

    retain_not_deleted(insts, &delete);
}

/// Hoists loop-invariant `movw rX, #lo; movt rX, #hi` pairs out of call-free natural loops:
/// 1. When `rX` is dead on entry and defined nowhere else in the loop (and in the header BB),
///    hoists `movw`/`movt` in place before the header label.
/// 2. When the same 32-bit constant is materialized >= 2 times in the loop (even across `it`
///    blocks / internal branches), hoists it once into a free register (`pushed_cs`, saved `r14`,
///    or widened leaf `unpushed_cs`) and substitutes it directly into consumers (#675, #717).
pub(crate) fn hoist_loop_movw_movt(insts: &mut Vec<ArmInst>) {
    if insts.len() < 6 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let loops = cfg.find_call_free_natural_loops(insts);
    if loops.is_empty() {
        return;
    }

    const CS_REGS: [ArmReg; 7] = [
        ArmReg(11),
        ArmReg(10),
        ArmReg(8),
        ArmReg(7),
        ArmReg(6),
        ArmReg(5),
        ArmReg(4),
    ];

    let entry_push_idx = insts.iter().position(|i| matches!(i, ArmInst::Push(_)));
    let pushed_mask = entry_push_idx
        .and_then(|idx| match &insts[idx] {
            ArmInst::Push(list) => Some(reg_list_mask(list)),
            _ => None,
        })
        .unwrap_or(0);
    let pushed_cs: Vec<ArmReg> = CS_REGS
        .iter()
        .copied()
        .filter(|r| (pushed_mask & r.mask()) != 0)
        .collect();
    let fn_r14_ok = ArmFnCfg::can_reuse_saved_r14(insts);
    let widen_push_idx = cfg.can_widen_leaf_push_pop(insts);
    let unpushed_cs: Vec<ArmReg> = if widen_push_idx.is_some() {
        let fn_used = cfg.fn_body_used_mask(insts);
        CS_REGS
            .iter()
            .copied()
            .filter(|r| (pushed_mask & r.mask()) == 0 && (fn_used & r.mask()) == 0)
            .collect()
    } else {
        Vec::new()
    };

    // Pre-collect branch targets so Pass 1 knows when an internal label ends the header BB.
    let referenced_labels = crate::lir_cfg::collect_label_refs(insts);

    let mut newly_pushed: Vec<ArmReg> = Vec::new();
    let mut r14_loops: Vec<(usize, usize)> = Vec::new();
    let mut cs_loops: Vec<(ArmReg, usize, usize)> = Vec::new();
    let mut delete = vec![false; insts.len()];
    let mut prepend: HashMap<usize, Vec<ArmInst>> = HashMap::new();

    for lp in loops {
        let h_off = lp.header;
        let latch = lp.latch;
        type Mov32Site = (usize, usize, ArmReg);
        let mut prefix: Vec<ArmInst> = Vec::new();
        let mut in_header_bb = true;
        let mut repeated: HashMap<(u32, u32), Vec<Mov32Site>> = HashMap::new();

        let mut o = h_off + 1;
        while o < latch {
            if is_non_code(&insts[o]) {
                o += 1;
                continue;
            }
            if let ArmInst::Label(lbl) = &insts[o] {
                if referenced_labels.contains(lbl) {
                    in_header_bb = false;
                }
                o += 1;
                continue;
            }
            if cfg.it_mask[o] || matches!(insts[o], ArmInst::It { .. }) {
                o += 1;
                continue;
            }
            if is_bb_barrier(&insts[o]) {
                in_header_bb = false;
                o += 1;
                continue;
            }
            if let Some((false, rd, lo)) = as_movw_movt_imm(&insts[o])
                && let Some(next_o) = next_insn_in_bb(insts, o + 1)
                && next_o < latch
                && !cfg.it_mask[next_o]
                && let Some((true, rd2, hi)) = as_movw_movt_imm(&insts[next_o])
                && rd2 == rd
            {
                let rm = rd.mask();
                let other_def = (h_off + 1..=latch)
                    .any(|k| k != o && k != next_o && (insts[k].use_def_masks(false).1 & rm) != 0);
                if in_header_bb && (cfg.live_before[h_off] & rm) == 0 && !other_def {
                    prefix.push(insts[o].clone());
                    prefix.push(insts[next_o].clone());
                    delete[o] = true;
                    delete[next_o] = true;
                } else {
                    repeated.entry((lo, hi)).or_default().push((o, next_o, rd));
                }
                o = next_o + 1;
                continue;
            }
            o += 1;
        }

        // Pass 2: hoist the most-repeated 32-bit constant(s) (>= 2 sites) into a free reg.
        let mut loop_used_mask = cfg.live_before[h_off];
        for inst in &insts[h_off + 1..=latch] {
            let (u, d) = inst.use_def_masks(false);
            loop_used_mask |= u | d;
        }
        let mut cands: Vec<((u32, u32), Vec<Mov32Site>)> = repeated
            .into_iter()
            .filter(|(_, sites)| sites.len() >= 2)
            .collect();
        cands.sort_unstable_by(|a, b| b.1.len().cmp(&a.1.len()).then_with(|| a.0.cmp(&b.0)));

        for ((lo, hi), sites) in cands {
            let mut chosen: Option<(ArmReg, bool, bool)> = None;
            for &r in &pushed_cs {
                if (loop_used_mask & r.mask()) == 0
                    && cs_loops
                        .iter()
                        .all(|&(cr, a, b)| cr != r || latch < a || h_off > b)
                {
                    chosen = Some((r, false, false));
                    break;
                }
            }
            if chosen.is_none()
                && fn_r14_ok
                && r14_loops.iter().all(|&(a, b)| latch < a || h_off > b)
            {
                chosen = Some((ArmReg::LR, true, false));
            }
            if chosen.is_none() {
                for &r in &unpushed_cs {
                    if (loop_used_mask & r.mask()) == 0
                        && cs_loops
                            .iter()
                            .all(|&(cr, a, b)| cr != r || latch < a || h_off > b)
                    {
                        chosen = Some((r, false, true));
                        break;
                    }
                }
            }
            let Some((hoist_reg, is_r14, needs_push)) = chosen else {
                break;
            };
            prefix.push(ArmInst::Movw {
                dst: hoist_reg,
                imm: Mov16Imm::Imm { val: lo, hex: true },
                cond: None,
            });
            prefix.push(ArmInst::Movt {
                dst: hoist_reg,
                imm: Mov16Imm::Imm { val: hi, hex: true },
                cond: None,
            });
            if is_r14 {
                r14_loops.push((h_off, latch));
            } else {
                loop_used_mask |= hoist_reg.mask();
                cs_loops.push((hoist_reg, h_off, latch));
                if needs_push && !newly_pushed.contains(&hoist_reg) {
                    newly_pushed.push(hoist_reg);
                }
            }

            for (w_off, t_off, rd) in sites {
                let rd_m = rd.mask();
                let mut consumers: Vec<usize> = Vec::new();
                let mut can_direct = true;
                let mut last_killed_by_def = false;
                for (k, inst_k) in insts.iter().enumerate().take(latch + 1).skip(t_off + 1) {
                    if is_non_code(inst_k) {
                        continue;
                    }
                    if matches!(inst_k, ArmInst::Label(_)) {
                        can_direct = false;
                        break;
                    }
                    if cfg.it_mask[k]
                        || matches!(inst_k, ArmInst::It { .. })
                        || is_bb_barrier(inst_k)
                    {
                        if (inst_k.use_def_masks(false).0 & rd_m) != 0 {
                            can_direct = false;
                        }
                        break;
                    }
                    let (cu, cd) = inst_k.use_def_masks(false);
                    if (cu & rd_m) != 0 {
                        if !can_substitute_const_source(inst_k, rd) {
                            can_direct = false;
                            break;
                        }
                        consumers.push(k);
                    }
                    if (cd & rd_m) != 0 {
                        last_killed_by_def = true;
                        break;
                    }
                }
                let dead_after = last_killed_by_def
                    || consumers
                        .last()
                        .is_some_and(|&lk| (cfg.live_after[lk] & rd_m) == 0);
                if can_direct && !consumers.is_empty() && dead_after {
                    for k in consumers {
                        substitute_const_source(&mut insts[k], rd, hoist_reg);
                    }
                    delete[w_off] = true;
                    delete[t_off] = true;
                } else {
                    insts[w_off] = ArmInst::Mov {
                        dst: rd,
                        src: MovSrc::Reg(hoist_reg),
                        set_flags: false,
                        cond: None,
                    };
                    delete[t_off] = true;
                }
            }
        }

        if !prefix.is_empty() {
            prepend.entry(h_off).or_default().extend(prefix);
        }
    }

    if let Some(push_idx) = widen_push_idx {
        widen_leaf_push_pop(insts, push_idx, &newly_pushed);
    }

    if delete.iter().any(|&d| d) || !prepend.is_empty() {
        let mut rebuilt = Vec::with_capacity(insts.len() + prepend.len() * 2);
        for (idx, inst) in std::mem::take(insts).into_iter().enumerate() {
            if let Some(mut extra) = prepend.remove(&idx) {
                rebuilt.append(&mut extra);
            }
            if !delete[idx] {
                rebuilt.push(inst);
            }
        }
        *insts = rebuilt;
    }
}
