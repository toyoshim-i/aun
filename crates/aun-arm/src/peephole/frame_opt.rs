//! Typed LIR Uchiguri `[r9, #off]` frame-load CSE and CFG-aware dead frame-store elimination
//! (#305, #336, #337, #715, #723, #938).

use std::collections::{HashMap, HashSet};

use crate::lir::{
    ArmAddr, ArmInst, ArmMemOp, ArmReg, MovSrc, parse_stream, render_stream, split_fn_units,
};
use crate::lir_cfg::{as_r9_mem, branch_target, collect_label_refs, is_non_code, is_uncond_term};

use super::dsp::is_reg_dead_after_lir;

/// Returns `true` if `insts` contains any non-frame-access, non-`movw`/`movt r9` reference to `r9`.
fn fn_has_r9_escape(insts: &[ArmInst]) -> bool {
    insts.iter().any(|inst| {
        if is_non_code(inst) || as_r9_mem(inst).is_some() {
            return false;
        }
        if matches!(
            inst,
            ArmInst::Movw {
                dst: ArmReg::R9,
                ..
            } | ArmInst::Movt {
                dst: ArmReg::R9,
                ..
            }
        ) {
            return false;
        }
        let (u, d) = inst.unpredicated_use_def_masks();
        ((u | d) & ArmReg::R9.mask()) != 0
    })
}

/// Same-BB `[r9, #off]` frame-load CSE (#305, #715, #723) on a single function's typed LIR.
///
/// Tracks which GP registers (`r0..=r12`) currently hold the value of each `[r9, #off]`
/// Uchiguri frame slot. Redundant reloads into the same register are elided; reloads live in
/// another register `rK` become `mov rD, rK`.
pub(crate) fn cse_frame_loads_lir(insts: &mut Vec<ArmInst>) {
    let has_r9_escape = fn_has_r9_escape(insts);
    let referenced_labels = collect_label_refs(insts);
    let mut cache: [Option<(ArmMemOp, u32)>; 13] = [None; 13];
    let mut it_skip = 0usize;
    let mut in_asm = false;
    let mut prev_was_uncond_term = true;
    let mut out = Vec::with_capacity(insts.len());

    for inst in insts.drain(..) {
        match &inst {
            ArmInst::InlineAsmBegin(_) => {
                in_asm = true;
                cache = [None; 13];
                it_skip = 0;
                out.push(inst);
                continue;
            }
            ArmInst::InlineAsmEnd(_) => {
                in_asm = false;
                cache = [None; 13];
                it_skip = 0;
                out.push(inst);
                continue;
            }
            _ if in_asm => {
                out.push(inst);
                continue;
            }
            ArmInst::Blank | ArmInst::Comment(_) | ArmInst::FnHeader(_) => {
                out.push(inst);
                continue;
            }
            ArmInst::Label(lbl) => {
                let fallthrough_only = lbl.contains("__bb")
                    && !prev_was_uncond_term
                    && !referenced_labels.contains(lbl.as_str());
                if !fallthrough_only {
                    cache = [None; 13];
                }
                it_skip = 0;
                out.push(inst);
                continue;
            }
            ArmInst::Directive(_) => {
                cache = [None; 13];
                it_skip = 0;
                out.push(inst);
                continue;
            }
            _ => {}
        }

        prev_was_uncond_term = is_uncond_term(&inst, it_skip > 0);

        if it_skip > 0 {
            it_skip -= 1;
            // Only invalidate the destination register of conditional ALU/mov/load ops inside IT
            // blocks so untouched cached `[r9, #off]` regs survive (#715).
            let cond_dest = match &inst {
                ArmInst::Mem { op, .. } if !op.is_load() => None,
                ArmInst::B { .. }
                | ArmInst::Cbz { .. }
                | ArmInst::Bl(_)
                | ArmInst::Blx(_)
                | ArmInst::Bx(_)
                | ArmInst::Pop(_)
                | ArmInst::Push(_)
                | ArmInst::Raw(_) => None,
                _ => {
                    let (_, d) = inst.unpredicated_use_def_masks();
                    let gp_d = d & 0x1FFF;
                    if gp_d.count_ones() == 1 {
                        Some(gp_d.trailing_zeros() as usize)
                    } else {
                        None
                    }
                }
            };
            if let Some(rd_idx) = cond_dest {
                cache[rd_idx] = None;
            } else {
                cache = [None; 13];
            }
            out.push(inst);
            continue;
        }

        if let ArmInst::It { .. } = &inst {
            it_skip = inst.it_slot_count();
            out.push(inst);
            continue;
        }

        if let Some((op, reg, off)) = as_r9_mem(&inst) {
            if op.is_load() {
                if reg.is_gp() {
                    let rd_idx = reg.0 as usize;
                    if cache[rd_idx] == Some((op, off)) {
                        // Redundant reload into same register: elide completely.
                        continue;
                    }
                    if let Some(rk_idx) = cache.iter().position(|&c| c == Some((op, off))) {
                        out.push(ArmInst::Mov {
                            dst: reg,
                            src: MovSrc::Reg(ArmReg(rk_idx as u8)),
                            set_flags: false,
                            cond: None,
                        });
                        cache[rd_idx] = Some((op, off));
                        continue;
                    }
                    cache[rd_idx] = Some((op, off));
                }
                out.push(inst);
                continue;
            } else {
                // Direct store to `[r9, #off]` only aliases overlapping offsets `[off-3..off+3]`,
                // even when `r9` escapes elsewhere (#715).
                for entry in &mut cache {
                    if let Some((_, coff)) = *entry
                        && coff.abs_diff(off) < 4
                    {
                        *entry = None;
                    }
                }
                if op == ArmMemOp::Str && reg.is_gp() {
                    cache[reg.0 as usize] = Some((ArmMemOp::Ldr, off));
                }
                out.push(inst);
                continue;
            }
        }

        match &inst {
            ArmInst::Cmp { .. }
            | ArmInst::B { cond: Some(_), .. }
            | ArmInst::Cbz { .. }
            | ArmInst::Nop => {}
            ArmInst::Mem { op, addr, .. } if !op.is_load() => {
                if has_r9_escape {
                    cache = [None; 13];
                }
                let wb = addr.writeback_mask();
                for (r, slot) in cache.iter_mut().enumerate() {
                    if (wb & (1u16 << r)) != 0 {
                        *slot = None;
                    }
                }
            }
            ArmInst::Mov {
                dst,
                src: MovSrc::Reg(src),
                set_flags: false,
                cond: None,
            } if dst.is_gp() && src.is_gp() => {
                cache[dst.0 as usize] = cache[src.0 as usize];
            }
            ArmInst::Mov { .. }
            | ArmInst::Mvn { .. }
            | ArmInst::Movw { .. }
            | ArmInst::Movt { .. }
            | ArmInst::Dp { .. }
            | ArmInst::Shift { .. }
            | ArmInst::Ext { .. }
            | ArmInst::BitField { .. }
            | ArmInst::Sat { .. }
            | ArmInst::Mul3 { .. }
            | ArmInst::Mul4 { .. }
            | ArmInst::WideMul { .. }
            | ArmInst::Mem { .. } => {
                let (_, d) = inst.use_def_masks(false);
                for (r, slot) in cache.iter_mut().enumerate() {
                    if (d & (1u16 << r)) != 0 {
                        *slot = None;
                    }
                }
            }
            _ => {
                cache = [None; 13];
            }
        }
        out.push(inst);
    }

    *insts = out;
}

/// CFG-aware dead Uchiguri `[r9, #off]` frame-store elimination + same-BB store-to-copy
/// coalescing (#336, #337, #938) on a single function's typed LIR.
pub(crate) fn eliminate_dead_frame_stores_cfg_lir(insts: &mut Vec<ArmInst>) {
    let priv_val_range = insts.iter().find_map(|i| match i {
        ArmInst::FnHeader(m) => m.r9_vals,
        _ => None,
    });
    let has_call = insts.iter().any(|i| {
        matches!(
            i,
            ArmInst::Bl(_) | ArmInst::Blx(_) | ArmInst::InlineAsmBegin(_)
        )
    });
    let has_r9_escape = fn_has_r9_escape(insts);
    let can_drop = |off: u32, w: u32| -> bool {
        match priv_val_range {
            Some((lo, hi)) => off >= lo && off.saturating_add(w) <= hi,
            None => !has_call && !has_r9_escape,
        }
    };

    // Split function into basic blocks: each label starts a new block.
    let mut bb_ranges: Vec<(usize, usize)> = Vec::new();
    let mut lbl_to_bb: HashMap<String, usize> = HashMap::new();
    let mut bb_start = 0usize;
    for (idx, inst) in insts.iter().enumerate() {
        if let ArmInst::Label(lbl) = inst {
            if idx > bb_start {
                bb_ranges.push((bb_start, idx));
            }
            lbl_to_bb.insert(lbl.clone(), bb_ranges.len());
            bb_start = idx;
        }
    }
    if bb_start < insts.len() {
        bb_ranges.push((bb_start, insts.len()));
    }
    let n_bbs = bb_ranges.len();
    if n_bbs == 0 {
        return;
    }

    // Build CFG successors (including first-class `ArmInst::Tbb` targets) and byte-level gen/kill.
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n_bbs];
    let mut use_set: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];
    let mut kill: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];

    for (bi, &(s, e)) in bb_ranges.iter().enumerate() {
        let mut falls_through = true;
        let mut in_asm = false;
        let mut it_rem = 0usize;
        for inst in &insts[s..e] {
            match inst {
                ArmInst::InlineAsmBegin(_) => {
                    in_asm = true;
                    continue;
                }
                ArmInst::InlineAsmEnd(_) => {
                    in_asm = false;
                    continue;
                }
                _ if in_asm => continue,
                ArmInst::Blank
                | ArmInst::Comment(_)
                | ArmInst::FnHeader(_)
                | ArmInst::Directive(_) => continue,
                ArmInst::It { .. } => {
                    it_rem = inst.it_slot_count();
                    continue;
                }
                _ => {}
            }
            let in_it = it_rem > 0;
            if in_it {
                it_rem -= 1;
            }
            if let Some((op, _, off)) = as_r9_mem(inst) {
                let w = op.size_bytes();
                if op.is_load() {
                    for b in off..off + w {
                        if !kill[bi].contains(&b) {
                            use_set[bi].insert(b);
                        }
                    }
                } else if !in_it {
                    for b in off..off + w {
                        kill[bi].insert(b);
                    }
                }
                continue;
            }
            if in_it {
                continue;
            }
            if let Some((cond, tgt)) = branch_target(inst) {
                if let Some(&ti) = lbl_to_bb.get(tgt)
                    && !succs[bi].contains(&ti)
                {
                    succs[bi].push(ti);
                }
                if cond.is_none() {
                    falls_through = false;
                }
            } else if let ArmInst::Tbb { targets, .. } = inst {
                falls_through = false;
                for tgt in targets {
                    if let Some(&ti) = lbl_to_bb.get(tgt.as_str())
                        && !succs[bi].contains(&ti)
                    {
                        succs[bi].push(ti);
                    }
                }
            } else if is_uncond_term(inst, false) {
                falls_through = false;
            }
        }
        if falls_through && bi + 1 < n_bbs && !succs[bi].contains(&(bi + 1)) {
            succs[bi].push(bi + 1);
        }
    }

    // Fixed-point backward liveness over `[r9, #off]` bytes.
    let mut live_in: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];
    let mut live_out: Vec<HashSet<u32>> = vec![HashSet::new(); n_bbs];
    for _ in 0..32 {
        let mut changed = false;
        for bi in (0..n_bbs).rev() {
            let mut new_out = HashSet::new();
            for &si in &succs[bi] {
                new_out.extend(live_in[si].iter().copied());
            }
            let mut new_in = use_set[bi].clone();
            for &b in &new_out {
                if !kill[bi].contains(&b) {
                    new_in.insert(b);
                }
            }
            if new_out != live_out[bi] || new_in != live_in[bi] {
                live_out[bi] = new_out;
                live_in[bi] = new_in;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Eliminate dead stores backward in each BB, then coalesce same-BB `[r9]` store->copy (#337).
    let mut out = Vec::with_capacity(insts.len());
    for (bi, &(s, e)) in bb_ranges.iter().enumerate() {
        let mut live = live_out[bi].clone();
        let mut keep = vec![true; e - s];
        for idx in (s..e).rev() {
            if let Some((op, _, off)) = as_r9_mem(&insts[idx]) {
                let w = op.size_bytes();
                if !op.is_load() {
                    let any_live = (off..off + w).any(|b| live.contains(&b));
                    if !any_live && can_drop(off, w) {
                        keep[idx - s] = false;
                    } else {
                        for b in off..off + w {
                            live.remove(&b);
                        }
                    }
                } else {
                    for b in off..off + w {
                        live.insert(b);
                    }
                }
            }
        }

        let mut bb_insts: Vec<ArmInst> = insts[s..e]
            .iter()
            .enumerate()
            .filter(|&(k, _)| keep[k])
            .map(|(_, inst)| inst.clone())
            .collect();

        // Same-BB `[r9]` store-to-copy coalescing (#337):
        // `str rA, [r9, #X]; ...; ldr rT, [r9, #X]; str rT, [r9, #Y]` -> `str rA, [r9, #Y]`.
        let mut changed_coal = true;
        while changed_coal {
            changed_coal = false;
            let m = bb_insts.len();
            'outer: for p in 0..m {
                let Some((ArmMemOp::Str, ra, off_x)) = as_r9_mem(&bb_insts[p]) else {
                    continue;
                };
                if !can_drop(off_x, 4) {
                    continue;
                }
                for q in (p + 1)..m.saturating_sub(1) {
                    if matches!(
                        bb_insts[q],
                        ArmInst::Bl(_)
                            | ArmInst::Blx(_)
                            | ArmInst::It { .. }
                            | ArmInst::InlineAsmBegin(_)
                            | ArmInst::InlineAsmEnd(_)
                    ) {
                        break;
                    }
                    if let Some((ArmMemOp::Ldr, rt, loff)) = as_r9_mem(&bb_insts[q])
                        && loff == off_x
                        && let Some((ArmMemOp::Str, st_reg, off_y)) = as_r9_mem(&bb_insts[q + 1])
                        && st_reg == rt
                        && off_y.abs_diff(off_x) >= 4
                    {
                        let ArmInst::Mem {
                            addr: ref addr_y, ..
                        } = bb_insts[q + 1]
                        else {
                            unreachable!()
                        };
                        let addr_y = addr_y.clone();
                        let inter_conflict = bb_insts[p + 1..q].iter().any(|mid| {
                            as_r9_mem(mid).is_some_and(|(mop, _, moff)| {
                                let mw = mop.size_bytes();
                                (moff < off_x + 4 && off_x < moff + mw)
                                    || (moff < off_y + 4 && off_y < moff + mw)
                            })
                        });
                        if inter_conflict {
                            break;
                        }
                        let mut x_reloaded = false;
                        let mut x_overwritten = false;
                        for tail in &bb_insts[q + 2..] {
                            if let Some((top, _, toff)) = as_r9_mem(tail) {
                                let tw = top.size_bytes();
                                if toff < off_x + 4 && off_x < toff + tw {
                                    if top.is_load() {
                                        x_reloaded = true;
                                        break;
                                    }
                                    if top == ArmMemOp::Str && toff == off_x {
                                        x_overwritten = true;
                                        break;
                                    }
                                }
                            }
                        }
                        let x_dead = !x_reloaded
                            && (x_overwritten
                                || !(off_x..off_x + 4).any(|b| live_out[bi].contains(&b)));
                        let rt_dead = is_reg_dead_after_lir(&bb_insts, q + 1, rt, None)
                            || (bi + 1 < n_bbs
                                && rt.is_scratch()
                                && bb_insts[q + 2..].iter().all(|l| {
                                    let (u, d) = l.unpredicated_use_def_masks();
                                    ((u | d) & rt.mask()) == 0
                                }));
                        if x_dead && rt_dead {
                            let new_addr = match addr_y {
                                ArmAddr::BaseImm {
                                    base,
                                    off,
                                    explicit_zero,
                                } => ArmAddr::BaseImm {
                                    base,
                                    off,
                                    explicit_zero,
                                },
                                other => other,
                            };
                            bb_insts[p] = ArmInst::Mem {
                                op: ArmMemOp::Str,
                                reg: ra,
                                addr: new_addr,
                                cond: None,
                            };
                            bb_insts.remove(q + 1);
                            bb_insts.remove(q);
                            changed_coal = true;
                            break 'outer;
                        }
                    }
                    if let Some((mop, _, moff)) = as_r9_mem(&bb_insts[q]) {
                        let mw = mop.size_bytes();
                        if moff < off_x + 4 && off_x < moff + mw {
                            break;
                        }
                    }
                }
            }
        }
        out.extend(bb_insts);
    }
    *insts = out;
}

/// Text bridge until Phase 4.3.2g unifies `peephole_arm` onto a single typed LIR pipeline.
pub(crate) fn cse_frame_loads(asm: &str) -> String {
    let units = split_fn_units(parse_stream(asm));
    let mut out = Vec::new();
    for mut unit in units {
        cse_frame_loads_lir(&mut unit.items);
        out.extend(unit.items);
    }
    render_stream(&out, true)
}

/// Text bridge until Phase 4.3.2g unifies `peephole_arm` onto a single typed LIR pipeline.
pub(crate) fn eliminate_dead_frame_stores_cfg(asm: &str) -> String {
    let units = split_fn_units(parse_stream(asm));
    let mut out = Vec::new();
    for mut unit in units {
        eliminate_dead_frame_stores_cfg_lir(&mut unit.items);
        out.extend(unit.items);
    }
    render_stream(&out, true)
}
