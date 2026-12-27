//! Typed LIR loop/frame register-pressure passes (#769, #781, #783, #940).
//!
//! Replaces the remaining string-based frame/loop passes from legacy `peephole_loop.rs` with
//! pure typed `Vec<ArmInst>` passes using [`ArmFnCfg`], structured [`ArmFnMeta`], and structural
//! register renaming.

use std::collections::HashMap;

use crate::lir::{
    ArmAddr, ArmInst, ArmMemOp, ArmReg, DpOp, DpRhs, MovSrc, ShiftOp, parse_stream, render_stream,
};
use crate::lir_cfg::{
    ArmFnCfg, as_r9_mem, branch_target, collect_label_refs, is_bb_barrier, is_non_code,
    next_insn_in_bb, reg_list_mask_from_push, rename_reg,
};

use super::cfg_cleanup::retain_not_deleted;

/// #769: Folds a short-lived scratch ALU op feeding `ssat`/`usat` in place into `rDst`
/// whenever `rTmp` is dead after `ssat`/`usat` and neither `rTmp` nor `rDst` is touched in
/// between, freeing `rTmp` for loop-invariant `[r9]` hoisting.
pub(crate) fn fold_in_place_sat_temp_lir(insts: &mut [ArmInst]) {
    let len = insts.len();
    if len < 2 || !insts.iter().any(|i| matches!(i, ArmInst::Sat { .. })) {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    let mut i = 0usize;
    while i < len {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        let r_tmp_opt = match insts[i] {
            ArmInst::Dp {
                op: DpOp::Rsb | DpOp::Add | DpOp::Sub | DpOp::Orr | DpOp::And | DpOp::Eor,
                dst,
                set_flags: false,
                cond: None,
                ..
            }
            | ArmInst::Shift {
                op: ShiftOp::Lsl | ShiftOp::Asr | ShiftOp::Lsr,
                dst,
                set_flags: false,
                cond: None,
                ..
            } if dst.is_scratch() || dst == ArmReg::R12 => Some(dst),
            _ => None,
        };
        let Some(r_tmp) = r_tmp_opt else {
            i += 1;
            continue;
        };
        let tmp_m = r_tmp.mask();
        let (u_def, d_def) = insts[i].use_def_masks(false);
        if d_def != tmp_m || (u_def & tmp_m) != 0 {
            i += 1;
            continue;
        }

        let mut mid_touched = 0u16;
        let mut matched: Option<(usize, ArmReg)> = None;
        let scan_end = (i + 7).min(len);
        for (use_i, use_inst) in insts.iter().enumerate().take(scan_end).skip(i + 1) {
            if cfg.in_asm[use_i] || cfg.it_mask[use_i] {
                break;
            }
            if is_non_code(use_inst) {
                continue;
            }
            if is_bb_barrier(use_inst) {
                break;
            }
            if let ArmInst::Sat {
                dst: r_dst,
                src,
                cond: None,
                ..
            } = *use_inst
                && src == r_tmp
            {
                if r_dst.is_gp()
                    && r_dst != r_tmp
                    && (mid_touched & r_dst.mask()) == 0
                    && (cfg.live_after[use_i] & tmp_m) == 0
                {
                    matched = Some((use_i, r_dst));
                }
                break;
            }
            let (u, d) = use_inst.use_def_masks(false);
            if ((u | d) & tmp_m) != 0 {
                break;
            }
            mid_touched |= u | d;
        }

        if let Some((use_i, r_dst)) = matched {
            match &mut insts[i] {
                ArmInst::Dp { dst, .. } | ArmInst::Shift { dst, .. } => *dst = r_dst,
                _ => {}
            }
            if let ArmInst::Sat { src, .. } = &mut insts[use_i] {
                *src = r_dst;
            }
            i = use_i + 1;
            continue;
        }
        i += 1;
    }
}

/// Returns `true` if `insts` contains any non-frame escape of `r9` (other than `[r9, #off]` or
/// `movw/movt r9` init).
fn has_r9_escape(insts: &[ArmInst]) -> bool {
    insts.iter().any(|inst| match inst {
        ArmInst::FnHeader(_)
        | ArmInst::Label(_)
        | ArmInst::Comment(_)
        | ArmInst::Blank
        | ArmInst::Directive(_)
        | ArmInst::Push(_)
        | ArmInst::Pop(_) => false,
        ArmInst::Movw {
            dst: ArmReg::R9, ..
        }
        | ArmInst::Movt {
            dst: ArmReg::R9, ..
        } => false,
        _ if as_r9_mem(inst).is_some() => false,
        _ => {
            let (u, d) = inst.use_def_masks(false);
            ((u | d) & ArmReg::R9.mask()) != 0
        }
    })
}

/// Promotes a function-local `[r9, #off]` word spill pair (`str rSrc, [r9, #off]; ...;
/// ldr rDst, [r9, #off]`) in the same straight-line BB into `mov rDst, rSrc` when `off` lies in
/// `[r9_vals: lo..hi)` and `rDst` is dead at `str` and untouched between `str` and `ldr` (#783).
fn promote_bb_r9_spill_to_reload_reg_lir(insts: &mut Vec<ArmInst>) -> bool {
    let cfg = ArmFnCfg::build(insts);
    let Some((v_lo, v_hi)) = cfg.meta.as_ref().and_then(|m| m.r9_vals) else {
        return false;
    };
    if v_lo >= v_hi {
        return false;
    }
    let mut slot_refs: HashMap<u32, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((op, _, off)) = as_r9_mem(inst) {
            let weight = if matches!(op, ArmMemOp::Ldr | ArmMemOp::Str) {
                1
            } else {
                2
            };
            *slot_refs.entry(off).or_default() += weight;
        }
    }

    let mut changed = false;
    let mut delete = vec![false; insts.len()];
    let mut insert_after: HashMap<usize, ArmInst> = HashMap::new();
    let mut i = 0usize;
    while i < insts.len() {
        if cfg.in_asm[i] || cfg.it_mask[i] {
            i += 1;
            continue;
        }
        let Some((ArmMemOp::Str, rsrc, off)) = as_r9_mem(&insts[i]) else {
            i += 1;
            continue;
        };
        if off < v_lo || off >= v_hi || slot_refs.get(&off).copied().unwrap_or(0) < 2 {
            i += 1;
            continue;
        }
        if (off.saturating_sub(3)..=off.saturating_add(3))
            .any(|o2| o2 != off && slot_refs.contains_key(&o2))
        {
            i += 1;
            continue;
        }

        let mut found_ldr: Option<(usize, ArmReg)> = None;
        for (j, inst_j) in insts.iter().enumerate().skip(i + 1) {
            if cfg.in_asm[j] || cfg.it_mask[j] {
                break;
            }
            if is_non_code(inst_j) || matches!(inst_j, ArmInst::Directive(_)) {
                continue;
            }
            if let Some((op, rdst, loff)) = as_r9_mem(inst_j)
                && loff == off
                && matches!(op, ArmMemOp::Ldr | ArmMemOp::Str)
            {
                if op == ArmMemOp::Ldr {
                    found_ldr = Some((j, rdst));
                }
                break;
            }
            if is_bb_barrier(inst_j) {
                break;
            }
        }

        if let Some((j, rdst)) = found_ldr {
            let rdst_m = rdst.mask();
            if rdst.is_gp() && (cfg.live_before[i] & rdst_m) == 0 {
                let untouched = ((i + 1)..j).all(|k| {
                    let (u, d) = insts[k].use_def_masks(false);
                    ((u | d) & rdst_m) == 0
                });
                if untouched {
                    if slot_refs.get(&off).copied().unwrap_or(0) == 2 {
                        if rdst == rsrc {
                            delete[i] = true;
                        } else {
                            insts[i] = ArmInst::Mov {
                                dst: rdst,
                                src: MovSrc::Reg(rsrc),
                                set_flags: false,
                                cond: None,
                            };
                        }
                    } else if rdst != rsrc {
                        insert_after.insert(
                            i,
                            ArmInst::Mov {
                                dst: rdst,
                                src: MovSrc::Reg(rsrc),
                                set_flags: false,
                                cond: None,
                            },
                        );
                    }
                    delete[j] = true;
                    changed = true;
                    i = j + 1;
                    continue;
                }
            }
        }
        i += 1;
    }

    if changed {
        let mut rebuilt = Vec::with_capacity(insts.len() + insert_after.len());
        for (idx, inst) in std::mem::take(insts).into_iter().enumerate() {
            if !delete[idx] {
                rebuilt.push(inst);
            }
            if let Some(extra) = insert_after.remove(&idx) {
                rebuilt.push(extra);
            }
        }
        *insts = rebuilt;
    }
    changed
}

/// Frees a scratch register in a single-BB call-free loop that still contains read-only
/// `[r9, #off]` loads so `hoist_loop_r9_loads_cfg` can hoist more loop-invariant loads (#781).
pub(crate) fn retarget_multi_r9_reload_reg_lir(insts: &mut Vec<ArmInst>) -> bool {
    if insts.len() < 6 {
        return false;
    }
    if insts.iter().find_map(reg_list_mask_from_push).is_none() || has_r9_escape(insts) {
        return false;
    }
    let mut changed = promote_bb_r9_spill_to_reload_reg_lir(insts);

    let mut branch_srcs: HashMap<String, Vec<usize>> = HashMap::new();
    let mut headers: Vec<(String, usize)> = Vec::new();
    for (off, inst) in insts.iter().enumerate() {
        if let ArmInst::Label(lbl) = inst {
            headers.push((lbl.clone(), off));
        } else if let Some((_, tgt)) = branch_target(inst) {
            branch_srcs.entry(tgt.to_string()).or_default().push(off);
        }
    }

    const SCRATCH_REGS: [ArmReg; 6] = [
        ArmReg(11),
        ArmReg(3),
        ArmReg(2),
        ArmReg(0),
        ArmReg(1),
        ArmReg(12),
    ];

    for (hdr_lbl, h_off) in headers {
        if h_off == 0 {
            continue;
        }
        let Some(srcs) = branch_srcs.get(&hdr_lbl) else {
            continue;
        };
        let back_edges: Vec<usize> = srcs.iter().copied().filter(|&s| s > h_off).collect();
        if back_edges.len() != 1 || srcs.iter().any(|&s| s < h_off) {
            continue;
        }
        let latch_off = back_edges[0];
        let body = &insts[h_off..=latch_off];
        let has_r9_load = body
            .iter()
            .any(|i| matches!(as_r9_mem(i), Some((op, _, _)) if op.is_load()));
        let has_r9_store = body
            .iter()
            .any(|i| matches!(as_r9_mem(i), Some((op, _, _)) if !op.is_load()));
        if !has_r9_load || has_r9_store {
            continue;
        }

        // Require a straight-line single-BB call-free, IT-free loop body.
        let single_bb = body[..body.len() - 1].iter().all(|inst| {
            matches!(inst, ArmInst::Label(_) | ArmInst::Directive(_))
                || is_non_code(inst)
                || !is_bb_barrier(inst)
        }) && body[1..].iter().all(|inst| match inst {
            ArmInst::Label(lbl) => branch_srcs
                .get(lbl)
                .is_none_or(|ss| ss.iter().all(|&s| s >= h_off && s <= latch_off)),
            _ => true,
        });
        if !single_bb {
            continue;
        }

        // Phase 1: Consolidate any single-def short-lived scratch reg into another loop scratch.
        loop {
            let cfg = ArmFnCfg::build(insts);
            let mut loop_touched = 0u16;
            for inst in &insts[h_off..=latch_off] {
                let (u, d) = inst.use_def_masks(false);
                loop_touched |= u | d;
            }
            let mut did_any = false;
            for rc in [
                ArmReg(2),
                ArmReg(3),
                ArmReg(0),
                ArmReg(1),
                ArmReg(12),
                ArmReg(11),
            ] {
                let rc_m = rc.mask();
                if (cfg.live_before[h_off] & rc_m) != 0 || (loop_touched & rc_m) == 0 {
                    continue;
                }
                let mut first_o: Option<usize> = None;
                let mut last_o: usize = 0;
                let mut defs = 0usize;
                for (o, inst) in insts.iter().enumerate().take(latch_off + 1).skip(h_off) {
                    let (u, d) = inst.use_def_masks(false);
                    if ((u | d) & rc_m) != 0 {
                        if first_o.is_none() {
                            first_o = Some(o);
                        }
                        last_o = o;
                        if (d & rc_m) != 0 {
                            defs += 1;
                        }
                    }
                }
                let Some(def_o) = first_o else { continue };
                if defs != 1 || last_o <= def_o || last_o - def_o > 4 {
                    continue;
                }
                if (cfg.live_after[last_o] & rc_m) != 0 {
                    continue;
                }
                let (u_def, d_def) = insts[def_o].use_def_masks(false);
                if (d_def & rc_m) == 0 || (u_def & rc_m) != 0 {
                    continue;
                }
                let mut span_touched = 0u16;
                for inst in &insts[def_o..last_o] {
                    let (u, d) = inst.use_def_masks(false);
                    span_touched |= u | d;
                }
                let (u_last, d_last) = insts[last_o].use_def_masks(false);
                let cand = SCRATCH_REGS.into_iter().find(|&r_alt| {
                    if r_alt == rc {
                        return false;
                    }
                    let m = r_alt.mask();
                    (loop_touched & m) != 0
                        && (cfg.live_before[def_o] & m) == 0
                        && (span_touched & m) == 0
                        && (u_last & m) == 0
                        && ((d_last & m) != 0 || (cfg.live_after[last_o] & m) == 0)
                });
                if let Some(r_alt) = cand {
                    for inst in &mut insts[def_o..=last_o] {
                        let _ = rename_reg(inst, rc, r_alt);
                    }
                    changed = true;
                    did_any = true;
                    break;
                }
            }
            if !did_any {
                break;
            }
        }

        // Phase 2: Split a register whose only loop defs are `K >= 2` read-only `[r9, #off]` loads.
        let cfg = ArmFnCfg::build(insts);
        let mut loop_touched = 0u16;
        let mut stored_offs: Vec<u32> = Vec::new();
        for inst in &insts[h_off..=latch_off] {
            let (u, d) = inst.use_def_masks(false);
            loop_touched |= u | d;
            if let Some((ArmMemOp::Str, _, off)) = as_r9_mem(inst) {
                stored_offs.push(off);
            }
        }
        for r_dst in [ArmReg(1), ArmReg(0), ArmReg(2), ArmReg(3), ArmReg(12)] {
            let rd_m = r_dst.mask();
            if (cfg.live_before[h_off] & rd_m) != 0 || (loop_touched & rd_m) == 0 {
                continue;
            }
            let mut r9_defs: Vec<(usize, u32)> = Vec::new();
            let mut non_r9_def = false;
            for (o, inst) in insts.iter().enumerate().take(latch_off + 1).skip(h_off) {
                let (_, d) = inst.use_def_masks(false);
                if (d & rd_m) == 0 {
                    continue;
                }
                if let Some((ArmMemOp::Ldr, dst, off)) = as_r9_mem(inst)
                    && dst == r_dst
                    && !stored_offs.contains(&off)
                {
                    r9_defs.push((o, off));
                } else {
                    non_r9_def = true;
                    break;
                }
            }
            if non_r9_def || r9_defs.len() < 2 {
                continue;
            }
            let mut rewrites: Vec<(usize, usize, ArmReg)> = Vec::new();
            for i in 0..r9_defs.len() {
                let def_o = r9_defs[i].0;
                let next_def = if i + 1 < r9_defs.len() {
                    r9_defs[i + 1].0
                } else {
                    latch_off + 1
                };
                let mut last_use = def_o;
                for (o, inst) in insts.iter().enumerate().take(next_def).skip(def_o + 1) {
                    let (u, _) = inst.use_def_masks(false);
                    if (u & rd_m) != 0 {
                        last_use = o;
                    }
                }
                if last_use == def_o || (cfg.live_after[last_use] & rd_m) != 0 {
                    continue;
                }
                let mut span_touched = 0u16;
                for inst in &insts[def_o..last_use] {
                    let (u, d) = inst.use_def_masks(false);
                    span_touched |= u | d;
                }
                let (u_last, d_last) = insts[last_use].use_def_masks(false);
                let cand = SCRATCH_REGS.into_iter().find(|&r_alt| {
                    if r_alt == r_dst {
                        return false;
                    }
                    let m = r_alt.mask();
                    (loop_touched & m) != 0
                        && (cfg.live_before[def_o] & m) == 0
                        && (span_touched & m) == 0
                        && (u_last & m) == 0
                        && ((d_last & m) != 0 || (cfg.live_after[last_use] & m) == 0)
                });
                if let Some(r_alt) = cand {
                    rewrites.push((def_o, last_use, r_alt));
                }
            }
            let need = r9_defs.len() - 1;
            if rewrites.len() >= need {
                for &(def_o, last_use, r_alt) in rewrites.iter().take(need) {
                    for inst in &mut insts[def_o..=last_use] {
                        let _ = rename_reg(inst, r_dst, r_alt);
                    }
                }
                changed = true;
                break;
            }
        }
    }
    changed
}

/// Forward entry-block stores of function-invariant callee-saved registers (`r4..=r11`, excluding
/// `r9`) — both direct `str rK, [r9, #off]` and constant-offset `add rT, rK, #imm; str rT, [r9, #off]`
/// — to all reloads `ldr rD, [r9, #off]` across the function (#940).
pub(crate) fn forward_entry_invariant_reg_frame_spills_lir(insts: &mut Vec<ArmInst>) {
    let len = insts.len();
    if len < 4 {
        return;
    }
    let cfg = ArmFnCfg::build(insts);
    if cfg.in_asm.iter().any(|&x| x) || has_r9_escape(insts) {
        return;
    }

    let mut r9_store_bytes: HashMap<u32, usize> = HashMap::new();
    for inst in insts.iter() {
        if let Some((op, _, off)) = as_r9_mem(inst)
            && !op.is_load()
        {
            for b in off..off + op.size_bytes() {
                *r9_store_bytes.entry(b).or_default() += 1;
            }
        }
    }
    let label_refs = collect_label_refs(insts);

    const CS_REGS: [ArmReg; 7] = [
        ArmReg(4),
        ArmReg(5),
        ArmReg(6),
        ArmReg(7),
        ArmReg(8),
        ArmReg(10),
        ArmReg(11),
    ];
    let mut cs_def_count = [0usize; 7];
    let mut cs_def_off = [usize::MAX; 7];
    for (off, inst) in insts.iter().enumerate() {
        if matches!(inst, ArmInst::Push(_) | ArmInst::Pop(_)) {
            continue;
        }
        let (_, d) = inst.use_def_masks(false);
        for (ci, &r) in CS_REGS.iter().enumerate() {
            if (d & r.mask()) != 0 {
                cs_def_count[ci] += 1;
                if cs_def_off[ci] == usize::MAX {
                    cs_def_off[ci] = off;
                }
            }
        }
    }
    let mut invariant_cs: HashMap<ArmReg, usize> = HashMap::new();
    for (ci, &r) in CS_REGS.iter().enumerate() {
        if cs_def_count[ci] == 1 {
            invariant_cs.insert(r, cs_def_off[ci]);
        }
    }
    if invariant_cs.is_empty() {
        return;
    }

    // Scan entry BB for single-store `[r9, #slot]` holding `rK` or `rK + #imm`.
    let mut slot_expr: HashMap<u32, (ArmReg, u32, usize)> = HashMap::new();
    let mut temp_add: HashMap<ArmReg, (ArmReg, u32)> = HashMap::new();
    for (off, inst) in insts.iter().enumerate() {
        if is_non_code(inst) || matches!(inst, ArmInst::Directive(_)) {
            continue;
        }
        if let ArmInst::Label(lbl) = inst {
            if off > 0 && label_refs.contains(lbl) {
                break;
            }
            continue;
        }
        if matches!(inst, ArmInst::Push(_)) {
            continue;
        }
        if is_bb_barrier(inst) {
            break;
        }
        if let Some((ArmMemOp::Str, reg, r9off)) = as_r9_mem(inst)
            && (r9off..r9off + 4).all(|b| r9_store_bytes.get(&b).copied() == Some(1))
        {
            if let Some(&def_o) = invariant_cs.get(&reg)
                && def_o < off
            {
                slot_expr.insert(r9off, (reg, 0, off));
            } else if let Some(&(rk, imm)) = temp_add.get(&reg) {
                slot_expr.insert(r9off, (rk, imm, off));
            }
            continue;
        }
        let (_, def_m) = inst.use_def_masks(false);
        temp_add.retain(|r, _| (def_m & r.mask()) == 0);
        if let ArmInst::Dp {
            op: DpOp::Add,
            dst,
            lhs,
            rhs: DpRhs::Imm { val: imm, .. },
            cond: None,
            ..
        } = *inst
            && let Some(&def_o) = invariant_cs.get(&lhs)
            && def_o < off
            && dst != lhs
            && (1..=4095).contains(&imm)
        {
            temp_add.insert(dst, (lhs, imm as u32));
        }
    }
    if slot_expr.is_empty() {
        return;
    }

    let mut delete = vec![false; len];
    for off in 0..len {
        if cfg.it_mask[off] {
            continue;
        }
        let Some((ArmMemOp::Ldr, rd, r9off)) = as_r9_mem(&insts[off]) else {
            continue;
        };
        if !rd.is_gp() || rd == ArmReg::R9 {
            continue;
        }
        let Some(&(rk, imm, store_off)) = slot_expr.get(&r9off) else {
            continue;
        };
        if off <= store_off {
            continue;
        }

        let mut folded = false;
        if let Some(no) = next_insn_in_bb(insts, off + 1)
            && !cfg.it_mask[no]
            && let ArmInst::Mem {
                reg: nrd,
                addr,
                cond: None,
                ..
            } = &mut insts[no]
            && *nrd != rd
            && (cfg.live_after[no] & rd.mask()) == 0
        {
            if imm == 0 {
                match addr {
                    ArmAddr::BaseImm { base, .. } if *base == rd => {
                        *base = rk;
                        delete[off] = true;
                        folded = true;
                    }
                    ArmAddr::PostIdx { base, .. } if *base == rd => {
                        *base = rk;
                        delete[off] = true;
                        folded = true;
                    }
                    ArmAddr::BaseReg { base, .. } if *base == rd => {
                        *base = rk;
                        delete[off] = true;
                        folded = true;
                    }
                    _ => {}
                }
            } else if let ArmAddr::BaseImm {
                base,
                off: disp,
                explicit_zero,
            } = addr
                && *base == rd
                && *disp >= 0
                && imm + (*disp as u32) <= 4095
            {
                *base = rk;
                *disp += imm as i32;
                *explicit_zero = false;
                delete[off] = true;
                folded = true;
            }
        }
        if !folded {
            if imm == 0 {
                if rd == rk {
                    delete[off] = true;
                } else {
                    insts[off] = ArmInst::Mov {
                        dst: rd,
                        src: MovSrc::Reg(rk),
                        set_flags: false,
                        cond: None,
                    };
                }
            } else {
                insts[off] = ArmInst::Dp {
                    op: DpOp::Add,
                    dst: rd,
                    lhs: rk,
                    rhs: DpRhs::Imm {
                        val: i64::from(imm),
                        hex: false,
                    },
                    set_flags: false,
                    cond: None,
                };
            }
        }
    }
    retain_not_deleted(insts, &delete);
}

// Transitional line-slice bridges for `peephole_cfg::run_cfg_post_opts` until Phase 4.3.2f
// runs the entire ARM peephole pipeline on a single typed `Vec<ArmInst>` stream.

pub(crate) fn fold_in_place_sat_temp_lines(lines: Vec<String>) -> Vec<String> {
    let text = lines.join("\n");
    let mut insts = parse_stream(&text);
    fold_in_place_sat_temp_lir(&mut insts);
    render_stream(&insts, false)
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect()
}

pub(crate) fn forward_entry_invariant_reg_frame_spills_lines(lines: Vec<String>) -> Vec<String> {
    let text = lines.join("\n");
    let mut insts = parse_stream(&text);
    forward_entry_invariant_reg_frame_spills_lir(&mut insts);
    render_stream(&insts, false)
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect()
}

pub(crate) fn retarget_multi_r9_reload_reg_lines(lines: Vec<String>) -> (Vec<String>, bool) {
    let text = lines.join("\n");
    let mut insts = parse_stream(&text);
    let changed = retarget_multi_r9_reload_reg_lir(&mut insts);
    if !changed {
        return (lines, false);
    }
    let out = render_stream(&insts, false)
        .lines()
        .filter(|l| !l.is_empty())
        .map(str::to_string)
        .collect();
    (out, true)
}
