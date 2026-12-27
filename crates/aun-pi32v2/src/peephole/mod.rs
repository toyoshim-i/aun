//! Post-codegen typed LIR peephole optimizer for `pi32v2`.
//!
//! Operates directly on typed [`crate::lir::Pi32Inst`] streams per function via
//! [`aun_ir::lir_opt::run_parallel_fn_peephole`], using exact `u16` GPR bitmasks
//! and $O(1)$ [`aun_ir::lir_opt::LabelIndex`] lookups rather than assembly text
//! parsing.
//!
//! **IR-First Policy (see `AGENTS.md`)**: Keep this pass strictly local to `pi32v2` encoding
//! cleanups. Put CFG/loop/range/algebraic optimizations in `aun-ir`, not here.

use crate::lir::{self, Gpr, MemWidth, PackKind, Pi32Inst};
use std::collections::{HashMap, HashSet};

pub(crate) mod ac79;
mod const_track;
mod copy_coalesce;
mod dead_ssa_stores;
mod local_fwd;
mod loop_const;
mod loop_step;
mod post_inc;
mod rotate;

#[cfg(test)]
mod tests;

/// Runs all `pi32v2` LIR peephole passes in parallel per function on a typed
/// [`Pi32Inst`] stream, preserving canonical ordering across `--jobs`.
pub(crate) fn optimize_pi32v2_lir(
    insts: Vec<Pi32Inst>,
    fn_ssa_offs: &HashMap<String, HashSet<u32>>,
) -> Vec<Pi32Inst> {
    let units = lir::split_fn_units(insts);
    aun_ir::lir_opt::run_parallel_fn_peephole("pi32v2::peephole", units, |chunk| {
        optimize_pi32v2_fn_chunk(chunk, fn_ssa_offs)
    })
}

/// Text convenience wrapper (parses once into typed [`Pi32Inst`], runs the typed
/// pipeline, and renders once). Primarily used by unit tests.
#[cfg_attr(not(test), allow(dead_code))]
pub fn peephole_pi32v2(asm: &str, fn_ssa_offs: &HashMap<String, HashSet<u32>>) -> String {
    let insts = lir::parse_stream(asm);
    let optimized = optimize_pi32v2_lir(insts, fn_ssa_offs);
    lir::render_stream(&optimized, asm.ends_with('\n'))
}

#[cfg(test)]
fn peephole_forward_and_local(asm: &str, fn_ssa_offs: &HashMap<String, HashSet<u32>>) -> String {
    let mut insts = lir::parse_stream(asm);
    local_fwd::forward_and_local(&mut insts, fn_ssa_offs);
    lir::render_stream(&insts, asm.ends_with('\n'))
}

#[cfg(test)]
fn peephole_dead_ssa_stores(asm: &str, fn_ssa_offs: &HashMap<String, HashSet<u32>>) -> String {
    let mut insts = lir::parse_stream(asm);
    dead_ssa_stores::dead_ssa_stores(&mut insts, fn_ssa_offs);
    lir::render_stream(&insts, asm.ends_with('\n'))
}

#[cfg(test)]
fn peephole_rotate_loops(asm: &str) -> String {
    let mut insts = lir::parse_stream(asm);
    rotate::rotate_loops(&mut insts);
    lir::render_stream(&insts, asm.ends_with('\n'))
}

#[cfg(test)]
fn peephole_thread_empty_gotos(asm: &str) -> String {
    let mut insts = lir::parse_stream(asm);
    thread_empty_gotos(&mut insts);
    lir::render_stream(&insts, asm.ends_with('\n'))
}

fn optimize_pi32v2_fn_chunk(
    mut insts: Vec<Pi32Inst>,
    fn_ssa_offs: &HashMap<String, HashSet<u32>>,
) -> Vec<Pi32Inst> {
    local_fwd::forward_and_local(&mut insts, fn_ssa_offs);
    dead_ssa_stores::dead_ssa_stores(&mut insts, fn_ssa_offs);
    const_track::const_reg_tracking(&mut insts);
    loop_step::loop_and_step(&mut insts);
    const_track::const_reg_tracking(&mut insts);
    rotate::rotate_loops(&mut insts);
    loop_step::djnz_loops(&mut insts);
    copy_coalesce::coalesce_copy_into_def(&mut insts);
    local_fwd::forward_and_local(&mut insts, fn_ssa_offs);
    drop_ext_before_subword_store(&mut insts);
    dead_ssa_stores::dead_ssa_stores(&mut insts, fn_ssa_offs);
    const_track::const_reg_tracking(&mut insts);
    copy_coalesce::coalesce_copy_into_def(&mut insts);
    post_inc::fold_private_cursors(&mut insts, fn_ssa_offs);
    loop_const::loop_const_r14(&mut insts, fn_ssa_offs);
    thread_empty_gotos(&mut insts);
    merge_predicated_groups(&mut insts);
    parallel_pack(&mut insts);
    ac79::enforce(&mut insts);
    insts
}

/// Returns `true` if a known extension `(known_w, known_signed)` already guarantees
/// `(req_w, req_signed)` without another `.b0`/`.l` instruction.
pub(super) fn ext_already_satisfied(
    known: Option<(MemWidth, bool)>,
    req_w: MemWidth,
    req_signed: bool,
) -> bool {
    let Some((kw, ks)) = known else {
        return false;
    };
    (kw == req_w && ks == req_signed) || (!ks && kw.bytes() < req_w.bytes())
}

/// Conservative forward check: returns `true` if `reg` is definitely overwritten or
/// unreachable before any read in the immediately following straight-line instructions.
pub(super) fn is_reg_dead_after(rest: &[Pi32Inst], reg: Gpr) -> bool {
    for inst in rest.iter().take(6) {
        if inst.is_trivia() {
            continue;
        }
        // Calls read their register arguments implicitly.
        if matches!(inst, Pi32Inst::Call(_) | Pi32Inst::CallInd(_)) {
            return false;
        }
        if inst.is_return() {
            return reg != Gpr::R0;
        }
        match inst {
            Pi32Inst::Goto(tgt) if tgt.starts_with(".L_f") => {
                // `r0..r3` are strictly intra-BB scratch registers in generated Aun functions.
                return reg.is_scratch();
            }
            Pi32Inst::Label { name, .. } if name.starts_with(".L_f") => {
                return reg.is_scratch();
            }
            Pi32Inst::Goto(_) | Pi32Inst::Label { .. } => return false,
            Pi32Inst::CondGoto { target, .. } => {
                if inst.mentions_reg(reg) {
                    return false;
                }
                if target.starts_with(".L_f") && reg.is_scratch() {
                    continue;
                }
                return false;
            }
            Pi32Inst::DjnzGoto { .. }
            | Pi32Inst::PredBegin { .. }
            | Pi32Inst::PredEnd
            | Pi32Inst::Directive(_)
            | Pi32Inst::Push(_)
            | Pi32Inst::Pop(_)
            | Pi32Inst::Barrier(_)
            | Pi32Inst::SpAdjust(_) => return false,
            _ => {
                if inst.reads_reg(reg) {
                    return false;
                }
                if inst.writes_reg(reg) {
                    return true;
                }
            }
        }
    }
    false
}

/// #917: Drops redundant `.l (s)/(u)` before `h[...] = rD` and `.b0 (s)/(u)` before `b[...] = rD`
/// (including chains separated from the store by up to 2 unrelated address-setup instructions).
fn drop_ext_before_subword_store(insts: &mut Vec<Pi32Inst>) {
    let mut changed = true;
    while changed {
        changed = false;
        let mut out: Vec<Pi32Inst> = Vec::with_capacity(insts.len());
        let mut j = 0usize;
        while j < insts.len() {
            if let Pi32Inst::Ext {
                dst: rt,
                src: rs,
                width: ext_w,
                ..
            } = insts[j]
                && matches!(ext_w, MemWidth::Byte | MemWidth::Half)
            {
                let mut found_store: Option<usize> = None;
                let max_k = (j + 4).min(insts.len());
                for (k, inst_k) in insts.iter().enumerate().take(max_k).skip(j + 1) {
                    if inst_k.is_trivia() {
                        continue;
                    }
                    if inst_k.is_control() {
                        break;
                    }
                    if let Pi32Inst::Store { width, addr, src } = *inst_k
                        && src == rt
                        && width == ext_w
                        && (addr.reads_mask() & rt.mask()) == 0
                        && is_reg_dead_after(&insts[k + 1..], rt)
                    {
                        found_store = Some(k);
                        break;
                    }
                    if inst_k.mentions_reg(rt) || (rs != rt && inst_k.writes_reg(rs)) {
                        break;
                    }
                }
                if let Some(sk) = found_store {
                    let Pi32Inst::Store { width, addr, .. } = insts[sk] else {
                        unreachable!();
                    };
                    out.extend(insts[j + 1..sk].iter().cloned());
                    out.push(Pi32Inst::Store {
                        width,
                        addr,
                        src: rs,
                    });
                    j = sk + 1;
                    changed = true;
                    continue;
                }
            }
            out.push(insts[j].clone());
            j += 1;
        }
        *insts = out;
    }
}

/// #920: Merges back-to-back predicated groups with identical `if/ifs (cond) {` headers into
/// one predicated group (up to 3 instructions) when the first group does not modify any register
/// read by `cond` or perform control flow.
fn merge_predicated_groups(insts: &mut Vec<Pi32Inst>) {
    let mut out: Vec<Pi32Inst> = Vec::with_capacity(insts.len());
    let mut i = 0usize;
    while i < insts.len() {
        if let Pi32Inst::PredBegin {
            signed,
            lhs,
            op,
            rhs,
        } = insts[i]
            && let Some(close1) =
                (i + 1..insts.len()).find(|&k| matches!(insts[k], Pi32Inst::PredEnd))
        {
            let cond_mask = lhs.mask() | rhs.reads_mask();
            let body1 = &insts[i + 1..close1];
            let body1_safe = !body1.is_empty()
                && body1.len() < 3
                && body1.iter().all(|inst| {
                    if inst.is_trivia() {
                        return true;
                    }
                    if inst.is_control() {
                        return false;
                    }
                    (inst.writes_mask() & cond_mask) == 0
                });
            if body1_safe
                && close1 + 1 < insts.len()
                && insts[close1 + 1]
                    == (Pi32Inst::PredBegin {
                        signed,
                        lhs,
                        op,
                        rhs,
                    })
                && let Some(close2) =
                    (close1 + 2..insts.len()).find(|&k| matches!(insts[k], Pi32Inst::PredEnd))
            {
                let body2 = &insts[close1 + 2..close2];
                let count1 = body1.iter().filter(|x| !x.is_trivia()).count();
                let count2 = body2.iter().filter(|x| !x.is_trivia()).count();
                if count1 + count2 <= 3 {
                    out.push(insts[i].clone());
                    out.extend(body1.iter().cloned());
                    out.extend(body2.iter().cloned());
                    out.push(Pi32Inst::PredEnd);
                    i = close2 + 1;
                    continue;
                }
            }
        }
        out.push(insts[i].clone());
        i += 1;
    }
    *insts = out;
}

/// #520: Threads jumps past empty `.L_f*: goto .L_f*` trampolines left by self-move
/// and dead-store elimination, then drops fallthrough gotos.
fn thread_empty_gotos(insts: &mut Vec<Pi32Inst>) {
    let mut tramp: HashMap<String, String> = HashMap::new();
    for i in 0..insts.len() {
        let Some(lbl) = insts[i].local_label().filter(|l| l.starts_with(".L_f")) else {
            continue;
        };
        for next in &insts[i + 1..] {
            if next.is_trivia() {
                continue;
            }
            if let Pi32Inst::Goto(dst) = next
                && dst.starts_with(".L_f")
                && dst != lbl
            {
                tramp.insert(lbl.to_string(), dst.clone());
            }
            break;
        }
    }
    if tramp.is_empty() {
        return;
    }
    let resolve = |start: &str| -> String {
        let mut lbl = start;
        for _ in 0..16 {
            if let Some(next) = tramp.get(lbl)
                && next != lbl
            {
                lbl = next.as_str();
            } else {
                break;
            }
        }
        lbl.to_string()
    };
    for inst in insts.iter_mut() {
        match inst {
            Pi32Inst::Goto(tgt)
            | Pi32Inst::CondGoto { target: tgt, .. }
            | Pi32Inst::DjnzGoto { target: tgt, .. }
                if tramp.contains_key(tgt.as_str()) =>
            {
                *tgt = resolve(tgt);
            }
            _ => {}
        }
    }
    // Drop fallthrough `goto .L` immediately followed by `.L:` (ignoring trivia).
    let mut out = Vec::with_capacity(insts.len());
    for i in 0..insts.len() {
        if let Pi32Inst::Goto(dst) = &insts[i]
            && dst.starts_with(".L_f")
        {
            let next_lbl = insts[i + 1..]
                .iter()
                .find(|x| !x.is_trivia())
                .and_then(Pi32Inst::label_name);
            if next_lbl == Some(dst.as_str()) {
                continue;
            }
        }
        out.push(insts[i].clone());
    }
    *insts = out;
}

/// #490: Conservative intra-BB dual-issue parallel instruction packer (`alu # mem`).
/// Pairs independent adjacent ALU+Mem instructions while never packing `WideMul`
/// (AC79 360 MHz silicon erratum) or two memory operations.
fn parallel_pack(insts: &mut Vec<Pi32Inst>) {
    let mut out = Vec::with_capacity(insts.len());
    let mut i = 0usize;
    let mut in_pred_block = false;

    while i < insts.len() {
        if matches!(insts[i], Pi32Inst::PredBegin { .. }) {
            in_pred_block = true;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }
        if matches!(insts[i], Pi32Inst::PredEnd) {
            in_pred_block = false;
            out.push(insts[i].clone());
            i += 1;
            continue;
        }
        if !in_pred_block
            && i + 1 < insts.len()
            && !matches!(insts[i + 1], Pi32Inst::PredBegin { .. })
            && let Some((ka, ra, wa)) = insts[i].classify_packable()
            && let Some((kb, rb, wb)) = insts[i + 1].classify_packable()
            && ka != kb
            && (wa & wb) == 0
            && (wa & rb) == 0
            && (ra & wb) == 0
        {
            let packet = if ka == PackKind::Alu {
                Pi32Inst::Packet(Box::new(insts[i].clone()), Box::new(insts[i + 1].clone()))
            } else {
                Pi32Inst::Packet(Box::new(insts[i + 1].clone()), Box::new(insts[i].clone()))
            };
            out.push(packet);
            i += 2;
            continue;
        }
        out.push(insts[i].clone());
        i += 1;
    }

    *insts = out;
}
