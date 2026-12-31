//! Post-allocation loop-invariant `IX`/`IY` frame-base hoisting for VMIR -> LIR lowering.
//!
//! When an innermost natural loop only touches `IX` (or `IY`) via `FrameAddr` reloads feeding
//! indexed `(ix+d)` / `(iy+d)` memory operands whose resolved Uchiguri addresses fit within a
//! single signed 8-bit displacement window, hoists one `ld ix/iy, anchor` into the loop preheader
//! and folds every in-loop operand into `(ix+delta)` / `(iy+delta)`.

use super::super::liveness::{VmirCfg, VmirLiveness};
use super::super::*;
use super::sym_with_offset;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

fn dominates_bb(vcfg: &VmirCfg, dom: usize, mut node: usize) -> bool {
    if vcfg.idom[node].is_none() || vcfg.idom[dom].is_none() {
        return false;
    }
    loop {
        if node == dom {
            return true;
        }
        let parent = vcfg.idom[node].unwrap();
        if parent == node {
            return false;
        }
        node = parent;
    }
}

fn split_sym(expr: &SymExpr) -> (Option<&str>, i32) {
    match expr {
        SymExpr::Sym(s) => (Some(s.as_str()), 0),
        SymExpr::SymOffset(s, off) => (Some(s.as_str()), i32::from(*off)),
        SymExpr::Addr(a) => (None, i32::from(*a)),
    }
}

/// Hoists loop-invariant `FrameAddr` reloads allocated to `IX`/`IY` out of innermost call-free
/// natural loops into their dedicated `Jump` preheaders and folds all displacements.
pub(super) fn hoist_loop_index_frame_base(
    func: &mut VmirFunction,
    frame_addrs: &HashMap<FrameSlotId, SymExpr>,
) {
    let nb = func.blocks.len();
    if nb < 2 || frame_addrs.is_empty() {
        return;
    }
    let has_frame_addr = func.blocks.iter().any(|bb| {
        bb.insts
            .iter()
            .any(|i| matches!(i, VmirInst::FrameAddr { .. }))
    });
    if !has_frame_addr {
        return;
    }

    let vcfg = VmirCfg::build(func);
    let liveness = VmirLiveness::compute(func, &vcfg);

    let mut header_latches: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in &vcfg.rpo {
        for &h in &vcfg.succs[u] {
            if dominates_bb(&vcfg, h, u) {
                header_latches.entry(h).or_default().push(u);
            }
        }
    }
    if header_latches.is_empty() {
        return;
    }

    struct NatLoop {
        header: usize,
        depth: u32,
        body: Vec<usize>,
        in_loop: Vec<bool>,
    }

    let mut loops: Vec<NatLoop> = Vec::with_capacity(header_latches.len());
    for (h, latches) in header_latches {
        let mut in_loop = vec![false; nb];
        in_loop[h] = true;
        let mut wl = VecDeque::new();
        for l in latches {
            if !in_loop[l] {
                in_loop[l] = true;
                wl.push_back(l);
            }
        }
        while let Some(cur) = wl.pop_front() {
            for &p in &vcfg.preds[cur] {
                if vcfg.idom[p].is_some() && !in_loop[p] {
                    in_loop[p] = true;
                    wl.push_back(p);
                }
            }
        }
        let body: Vec<usize> = (0..nb).filter(|&b| in_loop[b]).collect();
        loops.push(NatLoop {
            header: h,
            depth: vcfg.loop_depth[h],
            body,
            in_loop,
        });
    }

    for lp in loops {
        if lp.body.iter().any(|&b| vcfg.loop_depth[b] > lp.depth) {
            continue;
        }
        let outside_preds: Vec<usize> = vcfg.preds[lp.header]
            .iter()
            .copied()
            .filter(|&p| !lp.in_loop[p] && vcfg.idom[p].is_some())
            .collect();
        if outside_preds.len() != 1 {
            continue;
        }
        let pre = outside_preds[0];
        let hdr_id = func.blocks[lp.header].id;
        if !matches!(func.blocks[pre].term, VmirTerm::Jump(t) if t == hdr_id) {
            continue;
        }

        for idx_reg in [PhysReg16::IX, PhysReg16::IY] {
            let idx_loc = PhysLoc::Reg16(idx_reg);
            let idx_mask = idx_reg.mask();
            let is_idx = |v: VReg| func.allocated.get(&v) == Some(&idx_loc);

            // `idx_reg` must carry no live value into the loop header or out of any loop exit.
            let live_at_entry = liveness.live_in[lp.header]
                .iter()
                .any(|vi| is_idx(VReg(vi as u32)));
            if live_at_entry {
                continue;
            }
            let live_at_exit = lp.body.iter().any(|&bi| {
                vcfg.succs[bi].iter().any(|&si| {
                    !lp.in_loop[si]
                        && liveness.live_in[si]
                            .iter()
                            .any(|vi| is_idx(VReg(vi as u32)))
                })
            });
            if live_at_exit {
                continue;
            }

            // Collect every `FrameAddr` def and every `Ind` use of `idx_reg` in `lp.body`,
            // rejecting if anything else in the loop reads, writes, or clobbers `idx_reg`.
            let mut valid = true;
            let mut fa_defs: HashMap<VReg, (usize, usize, FrameSlotId, i16, i32)> = HashMap::new();
            let mut base_sym: Option<Option<String>> = None;
            let mut ind_uses: Vec<(usize, usize, VReg, i8, i32)> = Vec::new();
            let mut fa_vregs: HashSet<VReg> = HashSet::new();

            'body_scan: for &bi in &lp.body {
                let bb = &func.blocks[bi];
                let mut term_uses_idx = false;
                bb.term.for_each_use(|v| {
                    if is_idx(v) {
                        term_uses_idx = true;
                    }
                });
                bb.term.for_each_def(|v| {
                    if is_idx(v) {
                        term_uses_idx = true;
                    }
                });
                if term_uses_idx {
                    valid = false;
                    break;
                }

                let mut in_volatile = 0usize;
                for (ii, inst) in bb.insts.iter().enumerate() {
                    match inst {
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
                    if inst.extra_clobbers().intersects(idx_mask)
                        || matches!(
                            inst,
                            VmirInst::Call { .. }
                                | VmirInst::CallInd { .. }
                                | VmirInst::InlineAsm { .. }
                        )
                    {
                        valid = false;
                        break 'body_scan;
                    }

                    let mut touches_idx = false;
                    inst.for_each_use(|v| {
                        if is_idx(v) {
                            touches_idx = true;
                        }
                    });
                    inst.for_each_def(|v| {
                        if is_idx(v) {
                            touches_idx = true;
                        }
                    });
                    if !touches_idx {
                        continue;
                    }
                    if in_volatile > 0 {
                        valid = false;
                        break 'body_scan;
                    }

                    match *inst {
                        VmirInst::FrameAddr { dst, slot, offset } if is_idx(dst) => {
                            let Some(slot_sym) = frame_addrs.get(&slot) else {
                                valid = false;
                                break 'body_scan;
                            };
                            let resolved = sym_with_offset(slot_sym, offset);
                            let (sym_name, abs_off) = split_sym(&resolved);
                            let sym_owned = sym_name.map(str::to_string);
                            if let Some(ref expected) = base_sym {
                                if *expected != sym_owned {
                                    valid = false;
                                    break 'body_scan;
                                }
                            } else {
                                base_sym = Some(sym_owned);
                            }
                            if fa_defs
                                .insert(dst, (bi, ii, slot, offset, abs_off))
                                .is_some()
                            {
                                valid = false;
                                break 'body_scan;
                            }
                            fa_vregs.insert(dst);
                        }
                        VmirInst::Alu8 {
                            rhs: VOp8::Ind { base, disp },
                            ..
                        }
                        | VmirInst::Bit {
                            target: VOp8::Ind { base, disp },
                            ..
                        }
                        | VmirInst::BitRmwInd { base, disp, .. }
                            if is_idx(base) =>
                        {
                            ind_uses.push((bi, ii, base, disp, 0));
                        }
                        VmirInst::LoadInd8 { dst, base, disp } if is_idx(base) && !is_idx(dst) => {
                            ind_uses.push((bi, ii, base, disp, 0));
                        }
                        VmirInst::StoreInd8 {
                            base,
                            disp,
                            src: VOp8::VReg(s),
                        } if is_idx(base) && !is_idx(s) => {
                            ind_uses.push((bi, ii, base, disp, 0));
                        }
                        VmirInst::StoreInd8 {
                            base,
                            disp,
                            src: VOp8::Imm(_),
                        } if is_idx(base) => {
                            ind_uses.push((bi, ii, base, disp, 0));
                        }
                        VmirInst::LoadInd16 { dst, base, disp } if is_idx(base) && !is_idx(dst) => {
                            ind_uses.push((bi, ii, base, disp, 1));
                        }
                        VmirInst::StoreInd16 { base, disp, src }
                            if is_idx(base) && !is_idx(src) =>
                        {
                            ind_uses.push((bi, ii, base, disp, 1));
                        }
                        _ => {
                            valid = false;
                            break 'body_scan;
                        }
                    }
                }
            }

            if !valid || fa_defs.is_empty() || ind_uses.is_empty() {
                continue;
            }
            // Ensure every `ind_use` reads one of our loop `FrameAddr` defs, and no matched
            // `FrameAddr` vreg is referenced outside `lp.body`.
            if !ind_uses
                .iter()
                .all(|&(_, _, base, _, _)| fa_defs.contains_key(&base))
            {
                continue;
            }
            let used_outside = func.blocks.iter().enumerate().any(|(bi, bb)| {
                if lp.in_loop[bi] {
                    return false;
                }
                let mut found = false;
                for inst in &bb.insts {
                    inst.for_each_use(|v| {
                        if fa_vregs.contains(&v) {
                            found = true;
                        }
                    });
                    inst.for_each_def(|v| {
                        if fa_vregs.contains(&v) {
                            found = true;
                        }
                    });
                }
                bb.term.for_each_use(|v| {
                    if fa_vregs.contains(&v) {
                        found = true;
                    }
                });
                found
            });
            if used_outside {
                continue;
            }

            // Pick the minimum-offset `FrameAddr` as the hoisted anchor and verify every
            // folded displacement fits in Z80's signed 8-bit `i8` range (`-128..=127`).
            let Some(&(_, _, anchor_slot, anchor_off, anchor_abs)) = fa_defs
                .values()
                .min_by_key(|&&(_, _, _, _, abs_off)| abs_off)
            else {
                continue;
            };
            let mut new_disps: Vec<(usize, usize, i8)> = Vec::with_capacity(ind_uses.len());
            let mut disps_ok = true;
            for &(bi, ii, base, old_disp, extra_byte) in &ind_uses {
                let (_, _, _, _, base_abs) = fa_defs[&base];
                let d = (base_abs - anchor_abs) + i32::from(old_disp);
                let d_hi = d + extra_byte;
                if let (Ok(d8), Ok(_)) = (i8::try_from(d), i8::try_from(d_hi)) {
                    new_disps.push((bi, ii, d8));
                } else {
                    disps_ok = false;
                    break;
                }
            }
            if !disps_ok {
                continue;
            }

            let base_v = func.new_unspillable_vreg(RegClass::Fixed16(idx_reg));
            func.allocated.insert(base_v, idx_loc);
            func.blocks[pre].insts.push(VmirInst::FrameAddr {
                dst: base_v,
                slot: anchor_slot,
                offset: anchor_off,
            });

            for (bi, ii, d8) in new_disps {
                match &mut func.blocks[bi].insts[ii] {
                    VmirInst::Alu8 {
                        rhs: VOp8::Ind { base, disp },
                        ..
                    }
                    | VmirInst::Bit {
                        target: VOp8::Ind { base, disp },
                        ..
                    }
                    | VmirInst::BitRmwInd { base, disp, .. }
                    | VmirInst::LoadInd8 { base, disp, .. }
                    | VmirInst::StoreInd8 { base, disp, .. }
                    | VmirInst::LoadInd16 { base, disp, .. }
                    | VmirInst::StoreInd16 { base, disp, .. } => {
                        *base = base_v;
                        *disp = d8;
                    }
                    _ => unreachable!(),
                }
            }

            let mut del_by_bb: HashMap<usize, HashSet<usize>> = HashMap::new();
            for &(bi, ii, _, _, _) in fa_defs.values() {
                del_by_bb.entry(bi).or_default().insert(ii);
            }
            for (bi, dels) in del_by_bb {
                let mut k = 0usize;
                func.blocks[bi].insts.retain(|_| {
                    let keep = !dels.contains(&k);
                    k += 1;
                    keep
                });
            }
        }
    }
}
