//! Intra-BB local move, extension, fallthrough-goto, and Uchiguri `[r15+off]` /
//! `[r15+r14]` store-to-reload forwarding on typed [`Pi32Inst`].

use super::ext_already_satisfied;
use crate::lir::{Gpr, MemWidth, Pi32Inst};
use std::collections::{HashMap, HashSet};

pub(super) fn forward_and_local(
    insts: &mut Vec<Pi32Inst>,
    fn_ssa_offs: &HashMap<String, HashSet<u32>>,
) {
    let no_private: HashSet<u32> = HashSet::new();
    let mut private: &HashSet<u32> = &no_private;
    let mut out: Vec<Pi32Inst> = Vec::with_capacity(insts.len());
    let mut prev_mov: Option<(Gpr, Option<Gpr>)> = None;
    let mut word_stores: HashMap<u32, Gpr> = HashMap::new();
    let mut subword_stores: HashMap<(MemWidth, u32), Gpr> = HashMap::new();
    let mut reg_ext: [Option<(MemWidth, bool)>; 16] = [None; 16];
    let mut last_r14_imm: Option<u32> = None;
    let mut last_r14_store: Option<(MemWidth, u32, Gpr)> = None;
    let mut pred_depth = 0usize;

    let inv_reg = |reg: Gpr,
                   ws: &mut HashMap<u32, Gpr>,
                   ss: &mut HashMap<(MemWidth, u32), Gpr>,
                   re: &mut [Option<(MemWidth, bool)>; 16],
                   l14i: &mut Option<u32>,
                   l14s: &mut Option<(MemWidth, u32, Gpr)>| {
        ws.retain(|_, v| *v != reg);
        ss.retain(|_, v| *v != reg);
        re[reg.idx()] = None;
        if l14s.is_some_and(|(_, _, r)| r == reg) {
            *l14s = None;
        }
        if reg == Gpr::R14 {
            *l14i = None;
        }
        if reg == Gpr::R15 {
            ws.clear();
            ss.clear();
            *l14s = None;
        }
    };

    let clear_all = |pm: &mut Option<(Gpr, Option<Gpr>)>,
                     ws: &mut HashMap<u32, Gpr>,
                     ss: &mut HashMap<(MemWidth, u32), Gpr>,
                     re: &mut [Option<(MemWidth, bool)>; 16],
                     l14i: &mut Option<u32>,
                     l14s: &mut Option<(MemWidth, u32, Gpr)>| {
        *pm = None;
        ws.clear();
        ss.clear();
        *re = [None; 16];
        *l14i = None;
        *l14s = None;
    };

    let mut i = 0;
    while i < insts.len() {
        if let Some(name) = insts[i].fn_label() {
            private = fn_ssa_offs.get(name).unwrap_or(&no_private);
        }

        // #537: Predicated blocks `if/ifs (...) { ... }` are straight-line conditional writes;
        // preserve cached slots/loads for untouched registers instead of flushing the whole cache.
        if matches!(insts[i], Pi32Inst::PredBegin { .. }) {
            pred_depth += 1;
            prev_mov = None;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }
        if matches!(insts[i], Pi32Inst::PredEnd) {
            pred_depth = pred_depth.saturating_sub(1);
            prev_mov = None;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }
        if pred_depth > 0 {
            prev_mov = None;
            match &insts[i] {
                Pi32Inst::Comment(_) | Pi32Inst::Blank => {}
                Pi32Inst::Store { .. } => {
                    word_stores.clear();
                    subword_stores.clear();
                    last_r14_store = None;
                    if let Some(pn) = insts[i].post_inc_base() {
                        inv_reg(
                            pn,
                            &mut word_stores,
                            &mut subword_stores,
                            &mut reg_ext,
                            &mut last_r14_imm,
                            &mut last_r14_store,
                        );
                    }
                }
                Pi32Inst::WideMul { hi, lo, .. } | Pi32Inst::WideShift { hi, lo, .. } => {
                    word_stores.clear();
                    subword_stores.clear();
                    last_r14_store = None;
                    reg_ext[hi.idx()] = None;
                    reg_ext[lo.idx()] = None;
                }
                Pi32Inst::Mov { dst, .. }
                | Pi32Inst::LoadImm { dst, .. }
                | Pi32Inst::LoadSym { dst, .. }
                | Pi32Inst::Ext { dst, .. }
                | Pi32Inst::BinAlu { dst, .. }
                | Pi32Inst::Unary { dst, .. }
                | Pi32Inst::Load { dst, .. } => {
                    if let Some(pn) = insts[i].post_inc_base() {
                        inv_reg(
                            pn,
                            &mut word_stores,
                            &mut subword_stores,
                            &mut reg_ext,
                            &mut last_r14_imm,
                            &mut last_r14_store,
                        );
                    }
                    inv_reg(
                        *dst,
                        &mut word_stores,
                        &mut subword_stores,
                        &mut reg_ext,
                        &mut last_r14_imm,
                        &mut last_r14_store,
                    );
                }
                _ => {
                    word_stores.clear();
                    subword_stores.clear();
                    reg_ext = [None; 16];
                    last_r14_imm = None;
                    last_r14_store = None;
                }
            }
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // Fallthrough `goto .L` immediately before `.L:`
        if let Pi32Inst::Goto(target) = &insts[i]
            && i + 1 < insts.len()
            && insts[i + 1].label_name() == Some(target.as_str())
        {
            clear_all(
                &mut prev_mov,
                &mut word_stores,
                &mut subword_stores,
                &mut reg_ext,
                &mut last_r14_imm,
                &mut last_r14_store,
            );
            i += 1;
            continue;
        }

        // Labels, directives, blank lines, calls, branches, stack ops, barriers clear tracking.
        if matches!(insts[i], Pi32Inst::Blank) || insts[i].is_control() {
            clear_all(
                &mut prev_mov,
                &mut word_stores,
                &mut subword_stores,
                &mut reg_ext,
                &mut last_r14_imm,
                &mut last_r14_store,
            );
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        if matches!(insts[i], Pi32Inst::Comment(_)) {
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // Track `r14 = imm` for large-offset `[r15+r14]` store-to-reload forwarding.
        if let Pi32Inst::LoadImm { dst: Gpr::R14, imm } = insts[i]
            && let Ok(off) = u32::try_from(imm)
        {
            if let Some((sw, soff, sreg)) = last_r14_store
                && soff == off
                && i + 1 < insts.len()
                && let Some((ld_dst, ld_w, ld_signed)) = insts[i + 1].r15_r14_load()
                && ld_w == sw
                && !ld_signed
            {
                if ld_w == MemWidth::Word {
                    if ld_dst != sreg {
                        out.push(Pi32Inst::Mov {
                            dst: ld_dst,
                            src: sreg,
                        });
                        let saved_ext = reg_ext[sreg.idx()];
                        inv_reg(
                            ld_dst,
                            &mut word_stores,
                            &mut subword_stores,
                            &mut reg_ext,
                            &mut last_r14_imm,
                            &mut last_r14_store,
                        );
                        reg_ext[ld_dst.idx()] = saved_ext;
                        last_r14_store = None;
                    }
                    i += 2;
                    continue;
                }
                // Subword unsigned load (`b` or `h`)
                let saved_ext = reg_ext[sreg.idx()];
                if ext_already_satisfied(saved_ext, ld_w, false) {
                    if ld_dst != sreg {
                        out.push(Pi32Inst::Mov {
                            dst: ld_dst,
                            src: sreg,
                        });
                        inv_reg(
                            ld_dst,
                            &mut word_stores,
                            &mut subword_stores,
                            &mut reg_ext,
                            &mut last_r14_imm,
                            &mut last_r14_store,
                        );
                        reg_ext[ld_dst.idx()] = saved_ext;
                    }
                } else {
                    out.push(Pi32Inst::Ext {
                        dst: ld_dst,
                        src: sreg,
                        width: ld_w,
                        signed: false,
                    });
                    inv_reg(
                        ld_dst,
                        &mut word_stores,
                        &mut subword_stores,
                        &mut reg_ext,
                        &mut last_r14_imm,
                        &mut last_r14_store,
                    );
                    reg_ext[ld_dst.idx()] = Some((ld_w, false));
                }
                last_r14_store = None;
                i += 2;
                continue;
            }
            if last_r14_imm == Some(off) {
                i += 1;
                continue;
            }
            word_stores.retain(|_, v| *v != Gpr::R14);
            subword_stores.retain(|_, v| *v != Gpr::R14);
            if last_r14_store.is_some_and(|(_, _, r)| r == Gpr::R14) {
                last_r14_store = None;
            }
            last_r14_imm = Some(off);
            reg_ext[Gpr::R14.idx()] = None;
            prev_mov = None;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // 1. Self-move & 2. Ping-pong move: `rA = rB`
        if let Pi32Inst::Mov { dst, src } = insts[i] {
            if dst == src {
                i += 1;
                continue;
            }
            if prev_mov == Some((src, Some(dst))) {
                i += 1;
                continue;
            }
            prev_mov = Some((dst, Some(src)));
            let saved_ext = reg_ext[src.idx()];
            inv_reg(
                dst,
                &mut word_stores,
                &mut subword_stores,
                &mut reg_ext,
                &mut last_r14_imm,
                &mut last_r14_store,
            );
            reg_ext[dst.idx()] = saved_ext;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // 2b. Redundant sign/zero-extension elimination: `rD = rS.l (s)` / `rD = rS.b0 (u)`
        if let Pi32Inst::Ext {
            dst,
            src,
            width,
            signed,
        } = insts[i]
        {
            if ext_already_satisfied(reg_ext[src.idx()], width, signed) {
                if dst == src {
                    i += 1;
                    continue;
                }
                let saved_ext = reg_ext[src.idx()];
                inv_reg(
                    dst,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
                reg_ext[dst.idx()] = saved_ext;
                prev_mov = Some((dst, Some(src)));
                out.push(Pi32Inst::Mov { dst, src });
                i += 1;
                continue;
            }
            inv_reg(
                dst,
                &mut word_stores,
                &mut subword_stores,
                &mut reg_ext,
                &mut last_r14_imm,
                &mut last_r14_store,
            );
            reg_ext[dst.idx()] = Some((width, signed));
            prev_mov = None;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // Store via `[r15+r14]`
        if let Some((w, src)) = insts[i].r15_r14_store() {
            if let Some(off) = last_r14_imm {
                let wb = u32::from(w.bytes());
                word_stores.retain(|&wo, _| off + wb <= wo || wo + 4 <= off);
                subword_stores
                    .retain(|&(sw, so), _| off + wb <= so || so + u32::from(sw.bytes()) <= off);
                if w == MemWidth::Word {
                    word_stores.insert(off, src);
                }
                last_r14_store = Some((w, off, src));
            } else {
                word_stores.clear();
                subword_stores.clear();
                last_r14_store = None;
            }
            prev_mov = None;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // 3. Direct Uchiguri `[r15+off] = rA` (word or subword)
        if let Some((w, off, src)) = insts[i].r15_imm_store() {
            let wb = u32::from(w.bytes());
            word_stores.retain(|&wo, _| off + wb <= wo || wo + 4 <= off);
            subword_stores
                .retain(|&(sw, so), _| off + wb <= so || so + u32::from(sw.bytes()) <= off);
            if w == MemWidth::Word {
                word_stores.insert(off, src);
            } else {
                subword_stores.insert((w, off), src);
            }
            if last_r14_store
                .is_some_and(|(sw, so, _)| !(off + wb <= so || so + u32::from(sw.bytes()) <= off))
            {
                last_r14_store = None;
            }
            prev_mov = None;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // Arbitrary non-r15 memory store: invalidates non-private cache entries (#523, #537)
        // and any post-incremented base register (#539).
        if let Pi32Inst::Store { addr, .. } = insts[i] {
            word_stores.retain(|&wo, _| private.contains(&wo));
            subword_stores.retain(|&(_, so), _| private.contains(&so));
            if last_r14_store.is_some_and(|(_, so, _)| !private.contains(&so)) {
                last_r14_store = None;
            }
            if let Some(pn) = addr.post_inc_base() {
                inv_reg(
                    pn,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
            }
            prev_mov = None;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }

        // 3b & 3c. Direct Uchiguri `[r15+off]` load forwarding + load caching (#474, #537)
        if let Some((dst, w, signed, off)) = insts[i].r15_imm_load() {
            if w == MemWidth::Word {
                if let Some(&sreg) = word_stores.get(&off) {
                    if dst == sreg {
                        i += 1;
                        continue;
                    }
                    let saved_ext = reg_ext[sreg.idx()];
                    inv_reg(
                        dst,
                        &mut word_stores,
                        &mut subword_stores,
                        &mut reg_ext,
                        &mut last_r14_imm,
                        &mut last_r14_store,
                    );
                    word_stores.insert(off, dst);
                    reg_ext[dst.idx()] = saved_ext;
                    prev_mov = Some((dst, None));
                    out.push(Pi32Inst::Mov { dst, src: sreg });
                    i += 1;
                    continue;
                }
                inv_reg(
                    dst,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
                word_stores.insert(off, dst);
                prev_mov = None;
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
            if let Some(is_signed) = signed {
                if let Some(&sreg) = subword_stores.get(&(w, off)) {
                    let sreg_ext = reg_ext[sreg.idx()];
                    inv_reg(
                        dst,
                        &mut word_stores,
                        &mut subword_stores,
                        &mut reg_ext,
                        &mut last_r14_imm,
                        &mut last_r14_store,
                    );
                    if ext_already_satisfied(sreg_ext, w, is_signed) {
                        if dst != sreg {
                            reg_ext[dst.idx()] = sreg_ext;
                            subword_stores.insert((w, off), dst);
                            prev_mov = Some((dst, None));
                            out.push(Pi32Inst::Mov { dst, src: sreg });
                        }
                    } else {
                        reg_ext[dst.idx()] = Some((w, is_signed));
                        subword_stores.insert((w, off), dst);
                        prev_mov = None;
                        out.push(Pi32Inst::Ext {
                            dst,
                            src: sreg,
                            width: w,
                            signed: is_signed,
                        });
                    }
                    i += 1;
                    continue;
                }
                inv_reg(
                    dst,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
                subword_stores.insert((w, off), dst);
                reg_ext[dst.idx()] = Some((w, is_signed));
                prev_mov = None;
                out.push(insts[i].clone());
                i += 1;
                continue;
            }
        }

        // 3d (#537). `rD = b/h/[r15+r14]` reload forwarding when `r14` already holds `off`
        if let Some(off) = last_r14_imm
            && let Some((ld_dst, ld_w, ld_signed)) = insts[i].r15_r14_load()
        {
            if ld_w == MemWidth::Word
                && let Some(&sreg) = word_stores.get(&off)
            {
                if ld_dst != sreg {
                    let saved_ext = reg_ext[sreg.idx()];
                    inv_reg(
                        ld_dst,
                        &mut word_stores,
                        &mut subword_stores,
                        &mut reg_ext,
                        &mut last_r14_imm,
                        &mut last_r14_store,
                    );
                    word_stores.insert(off, ld_dst);
                    reg_ext[ld_dst.idx()] = saved_ext;
                    out.push(Pi32Inst::Mov {
                        dst: ld_dst,
                        src: sreg,
                    });
                }
                i += 1;
                continue;
            }
            if matches!(ld_w, MemWidth::Byte | MemWidth::Half)
                && let Some(&sreg) = subword_stores.get(&(ld_w, off))
            {
                let sreg_ext = reg_ext[sreg.idx()];
                inv_reg(
                    ld_dst,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
                if ext_already_satisfied(sreg_ext, ld_w, ld_signed) {
                    if ld_dst != sreg {
                        reg_ext[ld_dst.idx()] = sreg_ext;
                        subword_stores.insert((ld_w, off), ld_dst);
                        out.push(Pi32Inst::Mov {
                            dst: ld_dst,
                            src: sreg,
                        });
                    }
                } else {
                    reg_ext[ld_dst.idx()] = Some((ld_w, ld_signed));
                    subword_stores.insert((ld_w, off), ld_dst);
                    out.push(Pi32Inst::Ext {
                        dst: ld_dst,
                        src: sreg,
                        width: ld_w,
                        signed: ld_signed,
                    });
                }
                i += 1;
                continue;
            }
        }

        // General instruction invalidation via typed patterns & write bitmask.
        match &insts[i] {
            Pi32Inst::Load {
                dst,
                width,
                signed,
                addr,
            } => {
                inv_reg(
                    *dst,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
                if let Some(is_signed) = *signed
                    && matches!(width, MemWidth::Byte | MemWidth::Half)
                {
                    reg_ext[dst.idx()] = Some((*width, is_signed));
                }
                if let Some(pn) = addr.post_inc_base() {
                    inv_reg(
                        pn,
                        &mut word_stores,
                        &mut subword_stores,
                        &mut reg_ext,
                        &mut last_r14_imm,
                        &mut last_r14_store,
                    );
                }
            }
            Pi32Inst::LoadImm { dst, .. }
            | Pi32Inst::LoadSym { dst, .. }
            | Pi32Inst::BinAlu { dst, .. }
            | Pi32Inst::Unary { dst, .. } => {
                inv_reg(
                    *dst,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
            }
            Pi32Inst::Compound {
                dst,
                op: crate::lir::CompoundOp::Add,
                ..
            } => {
                inv_reg(
                    *dst,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
            }
            Pi32Inst::MemRmw { addr, .. } => {
                word_stores.retain(|&wo, _| private.contains(&wo));
                subword_stores.retain(|&(_, so), _| private.contains(&so));
                if last_r14_store.is_some_and(|(_, so, _)| !private.contains(&so)) {
                    last_r14_store = None;
                }
                if let Some(pn) = addr.post_inc_base() {
                    inv_reg(
                        pn,
                        &mut word_stores,
                        &mut subword_stores,
                        &mut reg_ext,
                        &mut last_r14_imm,
                        &mut last_r14_store,
                    );
                }
            }
            Pi32Inst::SpAdjust(_) => {
                word_stores.retain(|&wo, _| private.contains(&wo));
                subword_stores.retain(|&(_, so), _| private.contains(&so));
                if last_r14_store.is_some_and(|(_, so, _)| !private.contains(&so)) {
                    last_r14_store = None;
                }
            }
            Pi32Inst::WideMul { hi, lo, .. } | Pi32Inst::WideShift { hi, lo, .. } => {
                inv_reg(
                    *hi,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
                inv_reg(
                    *lo,
                    &mut word_stores,
                    &mut subword_stores,
                    &mut reg_ext,
                    &mut last_r14_imm,
                    &mut last_r14_store,
                );
            }
            _ => {
                word_stores.clear();
                subword_stores.clear();
                reg_ext = [None; 16];
                last_r14_imm = None;
                last_r14_store = None;
            }
        }

        prev_mov = None;
        out.push(insts[i].clone());
        i += 1;
    }

    *insts = out;
}
